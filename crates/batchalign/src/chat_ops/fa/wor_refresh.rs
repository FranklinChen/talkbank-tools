//! Producer-owned timing refresh in Chatter's canonical word-slot domain.

use std::sync::{Arc, OnceLock};

use talkbank_model::UtteranceIdx;
use talkbank_model::alignment::helpers::{
    TierDomain, WordItem, WordItemMut, walk_words, walk_words_mut,
};
use talkbank_model::alignment::{
    CompleteWorTimings, WorRecordedInterval, WorSlotMembershipPolicy, WorTimingHull,
    WorTimingSequence, assess_wor_timing_sequence,
};
use talkbank_model::model::dependent_tier::WorTier;
use talkbank_model::model::{Bullet, ChatFile, DependentTier, Line, MainTier, Utterance};

use super::grouping::SourceIdentity;
use super::orchestrate::{corroborated_wor, strip_internal_bullet_tokens};
use super::{
    ExistingWorBoundaryPolicy, RecordingPresence, SourceBoundDocument, TimeSpan, WordTiming,
    count_alignable_main_words, update_utterance_bullet_with_boundary_policy,
};

/// Exact source document and the complete refresh selection that admitted it.
/// Route selection can hand the proof through unchanged until the no-audio
/// task consumes this very model.
pub(crate) struct CompleteWorDocument {
    source: SourceBoundDocument,
    selection: Vec<LocatedWorRefresh>,
}

pub(crate) enum CompleteWorAdmission {
    Complete(CompleteWorDocument),
    NeedsAudio {
        source: SourceBoundDocument,
        assessment: Box<PartialWorAssessment>,
    },
}

pub(crate) struct RefreshedWorDocument {
    pub(crate) file: talkbank_model::ChatFileEdit,
    pub(crate) touched: Vec<UtteranceIdx>,
}

impl CompleteWorDocument {
    pub(crate) fn admit(source: SourceBoundDocument) -> CompleteWorAdmission {
        let mut prefix = Vec::new();
        let mut remainder = WorRemainder::Exhausted;
        for (ordinal, decision) in assess_reuse_from(&source, 0).enumerate() {
            match decision {
                WorRefreshDecision::OutsideScope => {}
                WorRefreshDecision::Refused => {
                    remainder = WorRemainder::Suffix {
                        first_unexamined: ordinal + 1,
                        accepted: OnceLock::new(),
                    };
                    break;
                }
                WorRefreshDecision::Admitted(entry) => prefix.push(entry),
            }
        }
        if matches!(remainder, WorRemainder::Exhausted) && !prefix.is_empty() {
            CompleteWorAdmission::Complete(Self {
                source,
                selection: prefix,
            })
        } else {
            let assessment = Box::new(PartialWorAssessment {
                identity: source.identity().clone(),
                prefix,
                remainder,
            });
            CompleteWorAdmission::NeedsAudio { source, assessment }
        }
    }

    pub(crate) fn refresh(self, policy: ExistingWorBoundaryPolicy) -> RefreshedWorDocument {
        let mut file = self.source.into_document();
        let touched = apply_selection(&mut file, self.selection.iter(), policy, |index, _| index);
        RefreshedWorDocument { file, touched }
    }
}

struct LocatedWorRefresh {
    utterance: UtteranceIdx,
    slots: WorRefreshSlots,
}

enum WorRefreshDecision {
    OutsideScope,
    Refused,
    Admitted(LocatedWorRefresh),
}

/// The decisions already made on the admitted source before the first refusal.
/// The ordinary audio route alone may complete the suffix. Retry attempts
/// clone the same submitted model and share the completed assessment.
pub(crate) struct PartialWorAssessment {
    identity: SourceIdentity,
    prefix: Vec<LocatedWorRefresh>,
    remainder: WorRemainder,
}

enum WorRemainder {
    Exhausted,
    Suffix {
        first_unexamined: usize,
        accepted: OnceLock<Vec<LocatedWorRefresh>>,
    },
}

impl PartialWorAssessment {
    pub(crate) fn refresh(
        &self,
        file: &mut SourceBoundDocument,
    ) -> Result<Vec<RefreshedWorEntry>, crate::error::AlignmentSourceBindingFailure> {
        if !self.identity.same_source(file.identity()) {
            return Err(
                crate::error::AlignmentSourceBindingFailure::WorAssessmentFromDifferentSource,
            );
        }
        let suffix = match &self.remainder {
            WorRemainder::Exhausted => &[][..],
            WorRemainder::Suffix {
                first_unexamined,
                accepted,
            } => accepted
                .get_or_init(|| {
                    assess_reuse_from(file, *first_unexamined)
                        .filter_map(WorRefreshDecision::admitted)
                        .collect()
                })
                .as_slice(),
        };
        Ok(apply_selection(
            file,
            self.prefix.iter().chain(suffix),
            ExistingWorBoundaryPolicy::Preserve,
            |utterance, slots| RefreshedWorEntry { utterance, slots },
        ))
    }
}

impl WorRefreshDecision {
    fn admitted(self) -> Option<LocatedWorRefresh> {
        match self {
            Self::Admitted(entry) => Some(entry),
            Self::OutsideScope | Self::Refused => None,
        }
    }
}

fn assess_reuse_from(
    file: &ChatFile,
    first_unexamined: usize,
) -> impl Iterator<Item = WorRefreshDecision> + '_ {
    let mut starts = file
        .utterances()
        .enumerate()
        .skip(first_unexamined)
        .filter_map(|(index, utterance)| {
            utterance
                .main
                .content
                .bullet
                .as_ref()?
                .as_parsed()
                .map(|bullet| (index, bullet.timing.start_ms))
        })
        .peekable();
    file.utterances()
        .enumerate()
        .skip(first_unexamined)
        .map(move |(index, utterance)| {
            if matches!(
                RecordingPresence::of(utterance),
                RecordingPresence::NotInRecording(_)
            ) || count_alignable_main_words(utterance) == 0
            {
                return WorRefreshDecision::OutsideScope;
            }
            let Some(slots) = collect_wor_backed_timings(utterance) else {
                return WorRefreshDecision::Refused;
            };
            while starts.peek().is_some_and(|&(other, _)| other <= index) {
                starts.next();
            }
            if starts
                .peek()
                .is_some_and(|&(_, start)| slots.hull.end().get() > start)
            {
                return WorRefreshDecision::Refused;
            }
            WorRefreshDecision::Admitted(LocatedWorRefresh {
                utterance: UtteranceIdx::new(index),
                slots,
            })
        })
}

fn apply_selection<'a, T>(
    file: &mut ChatFile,
    selection: impl Iterator<Item = &'a LocatedWorRefresh>,
    policy: ExistingWorBoundaryPolicy,
    mut finish: impl FnMut(UtteranceIdx, RefreshedWordSlots) -> T,
) -> Vec<T> {
    let mut refreshed = Vec::with_capacity(selection.size_hint().0);
    let mut utterances = file
        .lines_mut()
        .as_mut_slice()
        .iter_mut()
        .filter_map(|line| match line {
            Line::Utterance(utterance) => Some(utterance.as_mut()),
            _ => None,
        })
        .enumerate();
    for entry in selection {
        if let Some((_, utterance)) =
            utterances.find(|(ordinal, _)| *ordinal == entry.utterance.raw())
        {
            let slots = entry.slots.apply_to(utterance, policy);
            refreshed.push(finish(entry.utterance, slots));
        }
    }
    refreshed
}

pub(crate) struct RefreshedWorEntry {
    utterance: UtteranceIdx,
    slots: RefreshedWordSlots,
}

impl RefreshedWorEntry {
    pub(crate) fn into_parts(self) -> (UtteranceIdx, RefreshedWordSlots) {
        (self.utterance, self.slots)
    }
}

/// Fixtures that exercise refresh directly without route selection.
#[cfg(test)]
pub(crate) fn refresh_submitted_wor(chat_file: &mut ChatFile) -> Vec<RefreshedWorEntry> {
    let selection: Vec<_> = assess_reuse_from(chat_file, 0)
        .filter_map(WorRefreshDecision::admitted)
        .collect();
    apply_selection(
        chat_file,
        selection.iter(),
        ExistingWorBoundaryPolicy::Preserve,
        |utterance, slots| RefreshedWorEntry { utterance, slots },
    )
}

/// Apply admitted timings from the submitted tier and retain the slots that
/// were used. An absent or rejected tier leaves the utterance unchanged.
pub(crate) fn refresh_existing_alignment_for_utterance(
    utterance: &mut Utterance,
) -> Option<RefreshedWordSlots> {
    let refresh = AdmittedWorRefresh::admit(utterance, WorRefreshSource::Submitted)?;
    Some(refresh.apply(ExistingWorBoundaryPolicy::Preserve))
}

enum WorRefreshSource<'prior> {
    Submitted,
    Prior(&'prior WorTier),
}

/// Own the matched timings and the exact destination they were checked against.
struct AdmittedWorRefresh<'utterance, 'prior> {
    utterance: &'utterance mut Utterance,
    source: WorRefreshSource<'prior>,
    timings: WorRefreshSlots,
}

impl<'utterance, 'prior> AdmittedWorRefresh<'utterance, 'prior> {
    fn admit(
        utterance: &'utterance mut Utterance,
        source: WorRefreshSource<'prior>,
    ) -> Option<Self> {
        let wor = match &source {
            WorRefreshSource::Submitted => utterance.wor_tier()?,
            WorRefreshSource::Prior(wor) => *wor,
        };
        let timings = admit_wor_backed_timings(utterance, wor)?;
        Some(Self {
            utterance,
            source,
            timings,
        })
    }

    fn apply(self, policy: ExistingWorBoundaryPolicy) -> RefreshedWordSlots {
        if let WorRefreshSource::Prior(wor) = self.source {
            batchalign_transform::inject::replace_or_add_tier(
                &mut self.utterance.edit_tiers().dependent_tiers,
                DependentTier::Wor(wor.clone()),
            );
        }
        self.timings.apply_to(self.utterance, policy)
    }
}

/// Adopt the prior tier only if its intervals match the current utterance and
/// pass the reuse policy. A rejected candidate leaves the destination intact.
pub(crate) fn adopt_prior_wor(
    utterance: &mut Utterance,
    prior: &WorTier,
) -> Option<RefreshedWordSlots> {
    let refresh = AdmittedWorRefresh::admit(utterance, WorRefreshSource::Prior(prior))?;
    Some(refresh.apply(ExistingWorBoundaryPolicy::Preserve))
}

/// Exact canonical slots from a completed refresh. They can be shared by
/// reuse admissions without reading any word timings from the AST again.
#[derive(Debug, Clone)]
pub(crate) struct RefreshedWordSlots(Arc<[WorRecordedInterval]>);

impl RefreshedWordSlots {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn timings_for_ledger(&self) -> impl Iterator<Item = Option<WordTiming>> + '_ {
        self.0.iter().map(|interval| {
            let origin = super::origin::Origin::TranscriptBullet;
            Some(WordTiming {
                span: TimeSpan::new(interval.start().get(), interval.end().get()),
                request_bounds: super::WordRequestBounds::Unbound,
                model_score: None,
                start_origin: origin.clone(),
                end_origin: origin,
            })
        })
    }
}

/// Intervals for the canonical CHAT slots of one corroborated main tier,
/// and the time `%wor` recorded for each of its untranscribed stretches.
/// A compound filler owns one of the word slots, regardless of how many
/// model tokens a fresh FA request would use for the same word.
struct WorRefreshSlots {
    membership: WorSlotMembershipPolicy,
    intervals: Arc<[WorRecordedInterval]>,
    stretches: MainStretchTimes,
    hull: WorTimingHull,
}

/// One entry per main-tier untranscribed stretch marker (`xxx`, `yyy`,
/// `www`), in `%wor` walk order: the time its `%wor` slot recorded, or
/// `None` when the slot was omitted or written without a bullet.
///
/// Chatter reports only the stretches whose slot the tier writes, so each
/// is bound to its marker by identity, never by ordinal: an omitted marker
/// never takes a neighbour's time.
struct MainStretchTimes(Box<[Option<WorRecordedInterval>]>);

impl MainStretchTimes {
    /// Place each stretch `complete` bound on the main-tier marker it is.
    ///
    /// `complete` was derived from this very `main`, so every bound stretch
    /// is one of its markers and is met in order. Should one not be, the
    /// pairing is not trusted: `None` refuses reuse, and the utterance takes
    /// the recording route like any other refused one.
    fn bind(main: &MainTier, complete: &CompleteWorTimings<'_>) -> Option<Self> {
        let membership = complete.membership_policy();
        let mut bound = complete.untranscribed_stretches().iter().peekable();
        let mut times = Vec::new();
        walk_words(&main.content.content, Some(TierDomain::Wor), &mut |item| {
            let word = match item {
                WordItem::Word(word) => word,
                WordItem::ReplacedWord(replaced) => &replaced.word,
                WordItem::Separator(_) => return,
            };
            if membership.is_untranscribed_stretch(word) {
                // Identity, not spelling: two `xxx` on one tier are
                // different markers.
                let placed = bound.next_if(|stretch| std::ptr::eq(stretch.main_word(), word));
                times.push(placed.and_then(|stretch| stretch.interval()));
            }
        });
        bound.peek().is_none().then(|| Self(times.into()))
    }
}

impl WorRefreshSlots {
    fn apply_to(
        &self,
        utterance: &mut Utterance,
        policy: ExistingWorBoundaryPolicy,
    ) -> RefreshedWordSlots {
        strip_internal_bullet_tokens(&mut utterance.edit_tiers().main.content.content);
        self.write_to(&mut utterance.edit_tiers().main);
        update_utterance_bullet_with_boundary_policy(utterance, policy);
        RefreshedWordSlots(Arc::clone(&self.intervals))
    }

    /// Write every admitted time onto the main tier it was admitted from:
    /// each word slot's interval, and each untranscribed stretch's time
    /// (or its absence) on the marker itself, where `generate_wor_tier`
    /// reads it. Both sequences were derived from this main tier, so the
    /// walk meets exactly as many slots and markers as they hold.
    fn write_to(&self, main: &mut MainTier) {
        // Named in full so a field added to the slots cannot go unwritten.
        let Self {
            membership,
            intervals,
            stretches: MainStretchTimes(stretches),
            hull: _,
        } = self;
        let mut intervals = intervals.iter().copied();
        let mut stretches = stretches.iter().copied();
        walk_words_mut(
            main.content.content.as_mut_slice(),
            Some(TierDomain::Wor),
            &mut |item| {
                let word = match item {
                    WordItemMut::Word(word) => word,
                    WordItemMut::ReplacedWord(replaced) => &mut replaced.word,
                    WordItemMut::Separator(_) => return,
                };
                if membership.admits(word)
                    && let Some(timing) = intervals.next()
                {
                    word.inline_bullet = Some(recorded_bullet(timing));
                } else if membership.is_untranscribed_stretch(word) {
                    word.inline_bullet = stretches.next().flatten().map(recorded_bullet);
                }
            },
        );
    }
}

/// The unlocated bullet that writes one admitted `%wor` interval back.
fn recorded_bullet(timing: WorRecordedInterval) -> Bullet {
    Bullet::new(
        talkbank_model::Location::Unlocated,
        timing.start().get(),
        timing.end().get(),
    )
}

fn collect_wor_backed_timings(utterance: &Utterance) -> Option<WorRefreshSlots> {
    admit_wor_backed_timings(utterance, utterance.wor_tier()?)
}

fn admit_wor_backed_timings(utterance: &Utterance, wor: &WorTier) -> Option<WorRefreshSlots> {
    const MAX_REUSABLE_WOR_WORD_DURATION_PROPORTION: f64 = 0.4;
    const MIN_WORDS_FOR_DOMINANCE_CHECK: usize = 3;
    const MIN_REUSABLE_WOR_WORD_DURATION_MS: u64 = 40;

    let corroborated = corroborated_wor(&utterance.main, wor)?;
    let complete = match assess_wor_timing_sequence(corroborated) {
        WorTimingSequence::Complete(complete) => complete,
        WorTimingSequence::Empty(_) | WorTimingSequence::Rejected(_) => return None,
    };
    let slots = complete.slots();
    let hull = complete.hull();
    let max_duration = slots.iter().try_fold(0, |max: u64, slot| {
        let duration = slot.duration().get();
        (duration >= MIN_REUSABLE_WOR_WORD_DURATION_MS).then(|| max.max(duration))
    })?;
    if slots.len() >= MIN_WORDS_FOR_DOMINANCE_CHECK
        && max_duration as f64 / hull.duration().get() as f64
            > MAX_REUSABLE_WOR_WORD_DURATION_PROPORTION
    {
        return None;
    }

    Some(WorRefreshSlots {
        membership: complete.membership_policy(),
        intervals: slots.iter().map(|slot| slot.timing()).collect(),
        stretches: MainStretchTimes::bind(&utterance.main, &complete)?,
        hull,
    })
}
