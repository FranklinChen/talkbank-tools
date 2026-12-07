//! Producer-owned timing refresh in Chatter's canonical word-slot domain.

use std::ops::ControlFlow;
use std::sync::{Arc, OnceLock};

use talkbank_model::UtteranceIdx;
use talkbank_model::alignment::helpers::{TierDomain, WordItemMut, walk_words_mut};
use talkbank_model::alignment::{
    CompleteWorTimings, CountMatchedWorTimings, WorMainStretchDisposition, WorRecordedInterval,
    WorSlotMembershipPolicy, WorTimingCorrespondence, WorTimingHull, WorTimingSequence,
    assess_wor_timing_sequence, corroborate_wor_timing,
};
use talkbank_model::model::dependent_tier::{WorItem, WorTier};
use talkbank_model::model::{Bullet, ChatFile, DependentTier, Line, MainTier, Utterance};

use super::coordinates::{FileMs, Recording};
use super::extraction::try_walk_wor_units;
use super::grouping::{SourceIdentity, WithheldWor};
use super::orchestrate::strip_internal_bullet_tokens;
use super::{
    ExistingWorBoundaryPolicy, RecordingPresence, SourceBoundDocument, TimeSpan, WordTiming,
    update_utterance_bullet_with_boundary_policy,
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

/// Reuse whose saved prefix has been invalidated at every edited word tier.
/// The suffix can now finish only on a fork of that source.
pub(crate) struct RecordingWorAssessment(Box<PartialWorAssessment>);

enum WorRemainder {
    Exhausted,
    Suffix {
        first_unexamined: usize,
        accepted: OnceLock<Vec<LocatedWorRefresh>>,
    },
}

impl PartialWorAssessment {
    pub(crate) fn after_clock(
        mut self: Box<Self>,
        withheld: WithheldWor,
    ) -> RecordingWorAssessment {
        self.prefix
            .retain(|entry| !withheld.contains(entry.utterance));
        RecordingWorAssessment(self)
    }
}

impl RecordingWorAssessment {
    pub(crate) fn refresh(
        &self,
        file: &mut SourceBoundDocument,
    ) -> Result<Vec<RefreshedWorEntry>, crate::error::AlignmentSourceBindingFailure> {
        let PartialWorAssessment {
            identity,
            prefix,
            remainder,
        } = self.0.as_ref();
        if !identity.same_source(file.identity()) {
            return Err(
                crate::error::AlignmentSourceBindingFailure::WorAssessmentFromDifferentSource,
            );
        }
        let suffix = match remainder {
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
            prefix.iter().chain(suffix),
            ExistingWorBoundaryPolicy::Preserve,
            |utterance, slots| RefreshedWorEntry { utterance, slots },
        ))
    }
}

/// Clear out-of-clock intervals on the working tier, retaining its words,
/// separators and other intervals. Return whether earlier reuse is stale.
pub(super) fn withhold_wor_past_end(
    utterance: &mut Utterance,
    ordinal: UtteranceIdx,
    recording: Recording,
) -> bool {
    let mut changed = false;
    if utterance.wor_tier().is_none() {
        return changed;
    }
    for tier in utterance.edit_tiers().dependent_tiers.iter_mut() {
        let DependentTier::Wor(wor) = &mut tier.tier else {
            continue;
        };
        for (item_index, item) in wor.items.iter_mut().enumerate() {
            let word = match item {
                WorItem::Word(word) => &**word,
                WorItem::Untranscribed(stretch) => stretch.word(),
                WorItem::Separator { .. } => continue,
            };
            let Some(bullet) = &word.inline_bullet else {
                continue;
            };
            if recording
                .overshoot_of(FileMs::new(bullet.timing.end_ms))
                .is_some()
            {
                tracing::debug!(
                    utterance = ordinal.raw(),
                    item_index,
                    start_ms = bullet.timing.start_ms,
                    end_ms = bullet.timing.end_ms,
                    recording_ms = recording.duration().get(),
                    "Submitted word-tier interval withheld from alignment"
                );
                let mut untimed = word.clone();
                untimed.inline_bullet = None;
                *item = WorItem::from_word(untimed);
                changed = true;
            }
        }
    }
    changed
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
            assess_submitted(utterance, UtteranceIdx::new(index), || {
                while starts.peek().is_some_and(|&(other, _)| other <= index) {
                    starts.next();
                }
                starts.peek().map(|&(_, start)| start)
            })
        })
}

fn assess_submitted(
    utterance: &Utterance,
    ordinal: UtteranceIdx,
    next_main_start: impl FnOnce() -> Option<u64>,
) -> WorRefreshDecision {
    if let RecordingPresence::NotInRecording(_) = RecordingPresence::of(utterance) {
        return WorRefreshDecision::OutsideScope;
    }
    let Some(wor) = utterance.wor_tier() else {
        return match try_walk_wor_units(&utterance.main.content.content, |_| ControlFlow::Break(()))
        {
            ControlFlow::Break(()) => WorRefreshDecision::Refused,
            ControlFlow::Continue(()) => WorRefreshDecision::OutsideScope,
        };
    };

    // The projection both decides scope and owns the exact lexical sequence
    // that binding must consume. A stretch-only tier owes no lexical timing.
    let projection = utterance.main.wor_projection();
    if projection.slot_count().get() == 0 {
        return WorRefreshDecision::OutsideScope;
    }
    let Some(slots) = projection
        .bind_present_timing(wor)
        .ok()
        .and_then(admit_wor_backed_timings)
    else {
        return WorRefreshDecision::Refused;
    };
    if next_main_start().is_some_and(|start| slots.hull.end().get() > start) {
        return WorRefreshDecision::Refused;
    }
    WorRefreshDecision::Admitted(LocatedWorRefresh {
        utterance: ordinal,
        slots,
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
        let matched = utterance
            .main
            .wor_projection()
            .bind_present_timing(wor)
            .ok()?;
        let timings = admit_wor_backed_timings(matched)?;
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
/// Chatter's completed placement carries every marker, including omissions.
struct MainStretchTimes(Box<[Option<WorRecordedInterval>]>);

impl MainStretchTimes {
    /// Carry the admitted marker order across the borrow into writeback.
    fn from_complete(complete: &CompleteWorTimings<'_>) -> Self {
        Self(
            complete
                .main_stretch_dispositions()
                .map(|disposition| match disposition {
                    WorMainStretchDisposition::Omitted(_) => None,
                    WorMainStretchDisposition::Written(stretch) => stretch.interval(),
                })
                .collect(),
        )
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

fn admit_wor_backed_timings(matched: CountMatchedWorTimings<'_>) -> Option<WorRefreshSlots> {
    const MAX_REUSABLE_WOR_WORD_DURATION_PROPORTION: f64 = 0.4;
    const MIN_WORDS_FOR_DOMINANCE_CHECK: usize = 3;
    const MIN_REUSABLE_WOR_WORD_DURATION_MS: u64 = 40;

    let WorTimingCorrespondence::Corroborated(corroborated) = corroborate_wor_timing(matched)
    else {
        return None;
    };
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
        stretches: MainStretchTimes::from_complete(&complete),
        hull,
    })
}
