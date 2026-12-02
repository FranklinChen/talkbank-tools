//! Post-processing a single utterance's word timings: supply the ends an
//! engine did not report, rebalance collapsed words against their
//! neighbours, optionally bound the words to an authoritative utterance
//! bullet, and settle what survives into the AST.
//!
//! The write pass carries settled word coverage forward to the main-bullet
//! projection. Kept bullets and kept absence grant no mutable destination.

#[cfg(test)]
use talkbank_model::alignment::helpers::{WordItem, walk_words};
use talkbank_model::alignment::helpers::{WordItemMut, walk_words_mut};
use talkbank_model::model::{Utterance, Word};

use super::bullet_extent::{
    ExistingWordTier, MainBulletProjection, TranscriptBoundary, WordCoverage,
};
use super::coordinates::{FileMs, Ms};
#[cfg(test)]
use super::get_word_timing;
use super::injection::{TimingCursor, WordRole, project_word};
use super::main_bullets::GivenMutability;
use super::origin::{ClampBound, Origin, ProvenanceTally};
use super::{
    DegenerateWordTiming, DroppedWordTimings, ExistingWorBoundaryPolicy, TimeSpan, WordEndPolicy,
    WordRequestBounds, WordTiming,
};
#[cfg(test)]
use talkbank_model::model::UtteranceContent;

/// A word's extent while post-processing is still deciding it, WITH the record
/// of how it got there.
///
/// # Why this exists
///
/// This module used to work on bare `TimeSpan`, deliberately: an extent under
/// construction may not satisfy `end > start` yet, so `WordTiming`'s invariant
/// cannot hold mid-computation. But dropping the invariant also dropped the
/// PROVENANCE, and that was not deliberate. Every pass below adjusts timings,
/// and a `TimeSpan` cannot say whether a value is what an engine measured, the
/// utterance bullet standing in for it, or a fabricated 500 ms; so the
/// distinction was destroyed here and reconstructed nowhere.
///
/// It derefs to the span, so reads are unchanged. Only the sites that CREATE a
/// value have to say what they did, which is the point.
///
/// # Why this is NOT merged into [`WordTiming`], though the fields match
///
/// Three review rounds have proposed collapsing the two on the grounds that
/// they hold the same three fields. They are a PHASE PAIR, and the fields are
/// the same on purpose: what differs is the invariant, which is the whole
/// reason both exist. A `WordTiming` guarantees `end > start`; a
/// `PendingTiming` does not, because the passes below move a boundary BETWEEN
/// two words and compute the new positions arithmetically. Those computations
/// are guarded, but the guard is arithmetic rather than proof, and
/// [`PendingTiming::settle`] is the single checked transition out.
///
/// Merging them costs one of two things and neither is worth it. Making
/// `WordTiming` the intermediate drops its invariant, which is what protects
/// the cache and every `%wor` tier. Making the intermediate carry the invariant
/// makes every `remeasured` call site fallible, so a repair that transiently
/// inverts a span could not be expressed at all and each site would grow a
/// `Result` for a case that `settle` already reports once.
///
/// Stated here rather than left for a fourth round to rediscover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PendingTiming {
    span: TimeSpan,
    request_bounds: WordRequestBounds,
    model_score: Option<super::ModelAlignmentScore>,
    start_origin: Origin,
    end_origin: Origin,
}

impl TranscriptBoundary {
    fn extend_derived_end(self, timing: PendingTiming) -> PendingTiming {
        let end_ms = self.span().end_ms;
        if end_ms > timing.end_ms {
            timing.with_end(
                end_ms,
                Origin::InheritedFromNeighbour {
                    from: FileMs::new(end_ms),
                },
            )
        } else {
            timing
        }
    }
}

/// What post-processing did, and what it learned.
///
/// # Why the tally rides along
///
/// The CHAT bullet carries numerical endpoints. The writer receives the
/// settled `WordTiming` by word position at the same transition, and decides
/// whether to retain the per-boundary evidence. The tally summarizes these
/// same timings for alignment diagnostics on either route.
pub struct PostprocessOutcome {
    /// Words that lost their timing, by reason.
    pub dropped: DroppedWordTimings,
    /// How the surviving timings were produced.
    pub provenance: ProvenanceTally,
}

/// One boundary of a word that a pass has just moved.
///
/// Handed to the closure in [`PendingTiming::remeasured`] so the new origin is
/// built from what actually happened rather than from what the call site
/// believed. Carrying `original` here is what fixed the two rebalance passes:
/// each captured a single `original` for two words whose boundaries moved in
/// opposite directions, so one of the two recorded the wrong end of the word.
pub(super) struct MovedBoundary {
    /// What this boundary meant before it moved. The new origin wraps it.
    pub was: Origin,
    /// Where the boundary was.
    pub original: FileMs,
    /// Where it is now.
    pub now: FileMs,
}

impl MovedBoundary {
    /// How far the boundary travelled, in whichever direction it went.
    ///
    /// A distance, so it is meaningful for a start pushed later and an end
    /// pulled earlier alike; the previous code could only express the latter
    /// and reported `Ms(0)` for the former.
    fn distance(&self) -> Ms {
        if self.original >= self.now {
            self.original.since(self.now)
        } else {
            self.now.since(self.original)
        }
    }
}

impl PendingTiming {
    /// A timing this run produced, keeping the provenance it was given.
    fn from_aligned(timing: WordTiming) -> Self {
        let WordTiming {
            span,
            request_bounds,
            model_score,
            start_origin,
            end_origin,
        } = timing;
        Self {
            span,
            request_bounds,
            model_score,
            start_origin,
            end_origin,
        }
    }

    /// A span lifted off the transcript, before any pass has touched it.
    const fn from_transcript(span: TimeSpan) -> Self {
        Self {
            span,
            request_bounds: WordRequestBounds::Unbound,
            model_score: None,
            start_origin: Origin::TranscriptBullet,
            end_origin: Origin::TranscriptBullet,
        }
    }

    /// This word, re-timed by a pass, remembering what it was.
    ///
    /// The new origin WRAPS the old, so a value healed and then clamped still
    /// names the measurement underneath both.
    ///
    /// # Why the moved boundary is DERIVED and not stated
    ///
    /// This used to be `rederived(&self, ..)`, which rewrote `end_origin` and
    /// kept the start unconditionally, on the strength of a comment saying
    /// "every pass here moves a word's END". Three of its six call sites moved a
    /// START. So a boundary this program had just relocated kept the origin of
    /// the measurement it displaced, and `ProvenanceTally` counted the invented
    /// number as `Observed`: the exact defect the `Origin` type exists to
    /// prevent, one function below it. A second symptom of the same cause: each
    /// rebalance pass captured ONE `original` for two words whose boundaries
    /// moved in opposite directions, so half the recorded positions were the
    /// wrong end of the word.
    ///
    /// Comparing the new span against the old answers "which boundary moved"
    /// from the data, so no caller can get it wrong and no comment has to be
    /// believed. `why` is applied to each boundary that actually changed, and to
    /// neither when nothing did.
    fn remeasured(self, span: TimeSpan, why: impl Fn(MovedBoundary) -> Origin) -> Self {
        let was = self.span;
        Self {
            span,
            request_bounds: self.request_bounds,
            model_score: self.model_score,
            start_origin: if span.start_ms == was.start_ms {
                self.start_origin
            } else {
                why(MovedBoundary {
                    was: self.start_origin,
                    original: FileMs::new(was.start_ms),
                    now: FileMs::new(span.start_ms),
                })
            },
            end_origin: if span.end_ms == was.end_ms {
                self.end_origin
            } else {
                why(MovedBoundary {
                    was: self.end_origin,
                    original: FileMs::new(was.end_ms),
                    now: FileMs::new(span.end_ms),
                })
            },
        }
    }

    /// This word's END moved, and the pass is SUBSTITUTING its own account of
    /// what that boundary now means.
    ///
    /// Separate from [`PendingTiming::remeasured`] because these are different
    /// acts: `remeasured` WRAPS the previous origin, preserving the chain back
    /// to a measurement, while this REPLACES it, for passes that supply a value
    /// of their own (an inferred onset, an assumed duration) rather than
    /// adjusting the one that was there. It cannot touch the start, which is why
    /// it does not have to say which boundary it moved.
    ///
    /// Its three call sites previously passed `|_| ...` closures to `rederived`,
    /// ignoring the argument. A closure that discards its only parameter is the
    /// tell that the operation was the wrong shape.
    fn with_end(self, end_ms: u64, origin: Origin) -> Self {
        if end_ms == self.span.end_ms {
            return self;
        }
        Self {
            span: TimeSpan::new(self.span.start_ms, end_ms),
            request_bounds: self.request_bounds,
            model_score: self.model_score,
            start_origin: self.start_origin,
            end_origin: origin,
        }
    }

    /// Cut to the utterance bullet's boundary, saying so.
    ///
    /// Named rather than written as `.max(..).min(..)` at the call site so that
    /// a word cut down to fit its utterance is distinguishable from one that
    /// already fitted. Which bound was applied is carried by
    /// [`ClampBound::UtteranceBullet`] in the resulting origin; this docstring
    /// used to assert that distinction in prose while the code wrote
    /// `ClampedToRecording`, and the prose was the only thing that knew.
    ///
    /// EITHER boundary may move here, since the caller passes a lower and an
    /// upper bound. `remeasured` marks whichever did.
    fn clamped_to_bullet(self, start_ms: u64, end_ms: u64) -> Option<Self> {
        let span = TimeSpan::new(start_ms, end_ms);
        if end_ms <= start_ms {
            None
        } else {
            // When nothing was cut the span equals this one, so `remeasured`
            // wraps neither boundary and the origins pass through untouched.
            Some(self.remeasured(span, |moved| Origin::ClampedTo {
                bound: ClampBound::UtteranceBullet,
                overshoot: moved.distance(),
                original: moved.original,
                was: Box::new(moved.was),
            }))
        }
    }

    /// Settle the extent, or refuse. The phase transition out of this module.
    ///
    /// `Result`, not `Option`: the caller counts refusals, and
    /// `if settled.is_none() { count += 1 }` after building `settled` is
    /// recomputing what this function already knew.
    fn settle(mut self) -> Result<WordTiming, DegenerateWordTiming> {
        // Every postprocessing path converges here. Neither explicit healing,
        // a retained bullet, nor a rebalance can erase dispatch containment.
        // A clamp keeps the attempted derivation underneath its own origin.
        if let Some(start) = self.request_bounds.start()
            && self.span.start_ms < start.get()
        {
            let original = self.span.start_ms;
            self.span.start_ms = start.get();
            self.start_origin = Origin::ClampedTo {
                bound: ClampBound::RequestStart,
                was: Box::new(self.start_origin),
                original: FileMs::new(original),
                overshoot: Ms(self.span.start_ms - original),
            };
        }
        if let Some(limit) = self.request_bounds.end_limit()
            && self.span.end_ms > limit.at().get()
        {
            let original = self.span.end_ms;
            self.span.end_ms = limit.at().get();
            self.end_origin = Origin::ClampedTo {
                bound: limit.clamp_bound(),
                was: Box::new(self.end_origin),
                original: FileMs::new(original),
                overshoot: Ms(original - self.span.end_ms),
            };
        }
        WordTiming::new(
            self.span.start_ms,
            self.span.end_ms,
            self.start_origin,
            self.end_origin,
        )
        .map(|mut timing| {
            timing.request_bounds = self.request_bounds;
            match self.model_score {
                Some(score) => timing.with_model_score(score),
                None => timing,
            }
        })
        .ok_or(DegenerateWordTiming {
            start_ms: self.span.start_ms,
            end_ms: self.span.end_ms,
        })
    }
}

impl std::ops::Deref for PendingTiming {
    type Target = TimeSpan;

    fn deref(&self) -> &Self::Target {
        &self.span
    }
}

/// What clamping a transcript word's timing to a bound actually produced.
///
/// A word wholly past the bound cannot be trimmed to a positive extent, and
/// the old signature (`Option<WordTiming>`) answered `None` for that case
/// with no way for the caller to say what was lost. That is shape C (a total
/// function silently discarding information): the span this crate already
/// held before the clamp ran is a MEASURED fact (or, for a re-run word, the
/// transcript's own prior account of the word, which this crate treats as an
/// observation the same way `Origin::TranscriptBullet` does everywhere
/// else), and it went nowhere. `DroppedPastBound` carries it, so a caller
/// that counts drops can also say what each one was.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum WordClampOutcome {
    /// The word kept a positive extent after clamping.
    Trimmed(WordTiming),
    /// No positive extent survives the cut: the word lay wholly outside the
    /// bound (for a one-sided end clamp, its start was at or past it), or the
    /// bound itself is empty. `measured` is the span as it sat in the
    /// transcript immediately before this clamp ran.
    DroppedPastBound {
        /// The extent that was lost.
        measured: TimeSpan,
    },
}

/// Clamp a word's timing, as it already sits in the transcript AST, to
/// `[start_ms, end_ms)`.
///
/// This is the one route by which a pass running AFTER this module has
/// already lowered timings to AST bullets (the cross-utterance monotonicity
/// pass in `orchestrate.rs`) may cut a word's timing. It seeds a
/// [`PendingTiming`] with [`Origin::TranscriptBullet`] (the same meaning that
/// origin already carries above: "a span lifted off the transcript, before
/// any pass has touched it", exactly true here, since as far as this later
/// pass is concerned the span is a value it found already written to the
/// AST, not a fresh measurement) and runs the clamp through the same
/// [`PendingTiming::clamped_to_bullet`] and [`PendingTiming::settle`] every
/// other clamp in this crate uses. The returned timing's end origin is
/// therefore a real `Origin::ClampedTo { bound: ClampBound::UtteranceBullet,
/// .. }` produced by the actual arithmetic, never a hand-written
/// substitute, and a clamp that would leave no positive extent reports
/// [`WordClampOutcome::DroppedPastBound`] with the span it lost, rather than
/// writing a degenerate span or discarding the fact entirely.
///
/// `talkbank-model`'s `Bullet` has no field for an `Origin` (it is two
/// integers plus source metadata), so the caller cannot carry a `Trimmed`
/// timing's origin into the CHAT file it writes back to; the value exists so
/// the CLAMP ITSELF runs through the real, invariant-checked route rather
/// than a second hand-rolled `.max()`/`.min()`.
pub(super) fn clamp_transcript_word_to_bullet(
    span: TimeSpan,
    start_ms: u64,
    end_ms: u64,
) -> WordClampOutcome {
    match PendingTiming::from_transcript(span).clamped_to_bullet(start_ms, end_ms) {
        None => WordClampOutcome::DroppedPastBound { measured: span },
        Some(pending) => match pending.settle() {
            Ok(timing) => WordClampOutcome::Trimmed(timing),
            Err(_degenerate) => WordClampOutcome::DroppedPastBound { measured: span },
        },
    }
}

/// Maximum internal gap (ms) that gap healing may collapse into the
/// previous word.
///
/// Small word-to-word gaps are a useful smoothing target, but multi-second
/// silences or mistracked spans should remain visible instead of turning one
/// word into a dominant 10-second token.
const MAX_HEALED_INTERNAL_GAP_MS: u64 = 1_000;
const MIN_HEALABLE_WORD_DURATION_MS: u64 = 40;
const MAX_HEALED_WORD_PROPORTION_NUMERATOR: u64 = 2;
const MAX_HEALED_WORD_PROPORTION_DENOMINATOR: u64 = 5;
/// When a rerun already has `%wor`, authoritative-bullet clamping normally
/// keeps FA word timings inside the previous utterance window. However, some
/// stale rerun bullets truncate the final word to a near-zero tail. Allow the
/// last timed word to heal a small overrun instead of preserving the collapse.
const MIN_HEALED_FINAL_WORD_DURATION_MS: u64 = 100;
const MAX_HEALED_FINAL_WORD_OVERRUN_MS: u64 = 500;

/// The pending decision and the only word that can receive it stay together.
struct ProjectedWord<'chat> {
    destination: &'chat mut Word,
    role: WordRole,
    pending: Option<PendingTiming>,
}

/// The word projection owns the mutable CHAT slots it inspected. It consumes
/// itself to settle and write their timings once, without a second AST walk.
pub(super) struct ProjectedUtterance<'chat> {
    main_bullet: MainBulletProjection<'chat>,
    words: Vec<ProjectedWord<'chat>>,
}

impl<'chat> ProjectedUtterance<'chat> {
    pub(super) fn from_model(
        utterance: &'chat mut Utterance,
        cursor: &mut TimingCursor,
        main_bullet: GivenMutability,
    ) -> Self {
        Self::bind(utterance, main_bullet, |word| project_word(word, cursor))
    }

    fn bind(
        utterance: &'chat mut Utterance,
        mutability: GivenMutability,
        mut project: impl FnMut(&Word) -> (WordRole, Option<WordTiming>),
    ) -> Self {
        let prior_wor = ExistingWordTier::of(utterance);
        let content = &mut utterance.edit_tiers().main.content;
        let main_bullet = MainBulletProjection::bind(&mut content.bullet, prior_wor, mutability);
        let mut words = Vec::new();
        // Replaced words bind the original that the speaker said. Domain
        // None keeps the same container traversal as model-token extraction.
        walk_words_mut(content.content.as_mut_slice(), None, &mut |leaf| {
            let destination = match leaf {
                WordItemMut::Word(word) => word,
                WordItemMut::ReplacedWord(replaced) => &mut replaced.word,
                WordItemMut::Separator(_) => return,
            };
            let (role, timing) = project(destination);
            words.push(ProjectedWord {
                destination,
                role,
                pending: timing.map(PendingTiming::from_aligned),
            });
        });
        Self { main_bullet, words }
    }

    #[cfg(test)]
    pub(super) fn finish(
        self,
        policy: WordEndPolicy,
        existing_wor_boundaries: ExistingWorBoundaryPolicy,
    ) -> PostprocessOutcome {
        self.finish_with_origins(policy, existing_wor_boundaries, |_, _| {})
    }

    pub(super) fn finish_with_origins(
        self,
        policy: WordEndPolicy,
        existing_wor_boundaries: ExistingWorBoundaryPolicy,
        mut retain: impl FnMut(usize, WordTiming),
    ) -> PostprocessOutcome {
        let Self {
            main_bullet,
            mut words,
        } = self;
        let mut dropped = DroppedWordTimings::default();
        if policy.heals() {
            let utterance_span_ms = main_bullet.duration().or_else(|| {
                let first = words
                    .iter()
                    .find_map(|word| word.pending.as_ref().map(|span| span.start_ms))?;
                let last = words
                    .iter()
                    .rev()
                    .find_map(|word| word.pending.as_ref().map(|span| span.end_ms))?;
                Some(last.saturating_sub(first))
            });
            heal_word_ends(
                &mut words,
                policy,
                main_bullet.retained(),
                utterance_span_ms,
            );
            rebalance_near_zero_lexical_words_from_following_spans(&mut words);
            rebalance_near_zero_lexical_words_from_preceding_spans(&mut words);
        }

        // Bound by utterance bullet range, but ONLY when both conditions hold:
        //
        // 1. The bullet is `BulletSource::Authoritative` (not a runtime UTR hint).
        //    UTR-hinted bullets (`BulletSource::Utr`) are provisional estimates from
        //    ASR token timestamps.  They can be much narrower than the actual speech
        //    window: e.g., Rev.AI may produce a 220ms hint for a 3-second utterance
        //    when it only recognised the first word.  Clamping FA word timings to a
        //    UTR hint would drop every word beyond the first.
        //
        // 2. The utterance already has a `%wor` tier (i.e., this is a RE-alignment,
        //    not a first-time alignment).
        //    After `transcribe` + `utseg`, utterance bullets are ASR-derived (from
        //    UTR token matching) and are serialized as `Authoritative` (BulletSource
        //    is not persisted in CHAT text).  These bullets can be as narrow as the
        //    ASR-matched span for one word (e.g., 220ms for a 3-second sentence when
        //    Rev.AI only matched the first word).  FA, given a wider group audio
        //    window, correctly aligns all words, but clamping to the narrow bullet
        //    would drop all but the first, breaking the output.
        //    The `%wor` tier is only present after a previous FA run, which means the
        //    utterance bullet was established by FA from word timings and is wide
        //    enough to cover the speech.  That is the only case where clamping is safe.
        //
        // Self-healing: `update_utterance_bullet` overwrites UTR hints with the FA
        // word span after postprocess.  Clamping to a narrow UTR/ASR bullet before
        // that overwrite would prevent the self-healing from ever running.
        if let Some(boundary) = main_bullet.clamp_bound(existing_wor_boundaries) {
            let range = boundary.span();
            let utt_start = range.start_ms;
            let utt_end = range.end_ms;
            let last_timed_idx = words.iter().rposition(|word| word.pending.is_some());

            for (idx, word) in words.iter_mut().enumerate() {
                let timing = &mut word.pending;
                if let Some(span) = timing {
                    let clamped_start = span.start_ms.max(utt_start);
                    let mut clamped_end = span.end_ms.min(utt_end);
                    if Some(idx) == last_timed_idx
                        && clamped_end < span.end_ms
                        && clamped_end.saturating_sub(clamped_start)
                            < MIN_HEALED_FINAL_WORD_DURATION_MS
                    {
                        let overrun_ms = span.end_ms.saturating_sub(utt_end);
                        if overrun_ms <= MAX_HEALED_FINAL_WORD_OVERRUN_MS {
                            clamped_end = span.end_ms;
                        }
                    }
                    // Moved out rather than borrowed: `clamped_to_bullet` consumes
                    // the value so it can hand each moved boundary's origin to the
                    // new one without cloning either.
                    *timing = match timing
                        .take()
                        .and_then(|span| span.clamped_to_bullet(clamped_start, clamped_end))
                    {
                        Some(clamped) => Some(clamped),
                        None => {
                            // Counted, not logged per word. The count is RETURNED in
                            // `DroppedWordTimings`, which is the contract; a `warn!`
                            // inside the loop added nothing a caller could branch on
                            // and emitted one line per dropped word. Its aggregate
                            // now sits beside `without_extent` below, so the two drop
                            // reasons are reported the same way instead of one being
                            // per-word noise and the other a single summary.
                            dropped.clamped_to_utterance_boundary += 1;
                            None
                        }
                    };
                }
            }
        }

        // WordTiming settles extent and supplies the only way to turn this
        // pending value into a CHAT bullet. Record the origins at the same
        // transition, before lowering the result to numerical endpoints.
        let mut provenance = ProvenanceTally::default();
        let mut coverage = WordCoverage::default();
        for (ordinal, word) in words.into_iter().enumerate() {
            let settled = word.pending.and_then(|pending| {
                pending
                    .settle()
                    .inspect_err(|_| dropped.without_extent += 1)
                    .ok()
            });
            coverage.observe(word.role, settled.as_ref().map(|timing| timing.span));
            word.destination.inline_bullet = settled.map(|timing| {
                provenance.record(timing.start_origin());
                provenance.record(timing.end_origin());
                let bullet = timing.bullet();
                retain(ordinal, timing);
                bullet
            });
        }
        main_bullet.write(coverage, existing_wor_boundaries);
        if dropped.without_extent > 0 {
            tracing::warn!(
                without_extent = dropped.without_extent,
                "post-processing produced word timings with no extent; those words are left unaligned"
            );
        }
        if dropped.clamped_to_utterance_boundary > 0 {
            tracing::warn!(
                clamped_to_utterance_boundary = dropped.clamped_to_utterance_boundary,
                "word timings dropped: clamping to the utterance boundary left no extent"
            );
        }

        PostprocessOutcome {
            dropped,
            provenance,
        }
    }
}

/// The immediate successor in the spoken CHAT word sequence. An untimed
/// word uses up adjacency even though it supplies no boundary.
#[derive(Clone, Copy)]
enum FollowingWord {
    UtteranceEnd,
    Untimed,
    Timed { onset_ms: u64, role: WordRole },
}

/// Heal ends in one reverse pass. Only the final spoken word may inherit a
/// transcript boundary. An internal repair needs its adjacent spoken onset.
fn heal_word_ends(
    words: &mut [ProjectedWord<'_>],
    policy: WordEndPolicy,
    transcript_boundary: Option<TranscriptBoundary>,
    utterance_span_ms: Option<u64>,
) {
    let mut following = FollowingWord::UtteranceEnd;
    for word in words
        .iter_mut()
        .rev()
        .filter(|word| word.role != WordRole::Excluded)
    {
        let Some(span) = word.pending.as_ref() else {
            following = FollowingWord::Untimed;
            continue;
        };
        let onset_ms = span.start_ms;
        match following {
            FollowingWord::UtteranceEnd => {
                // A measured end, or an onset-derived end without a retained
                // transcript boundary, keeps its admitted producer value.
                if policy.ends_are_derived()
                    && let Some(boundary) = transcript_boundary
                {
                    word.pending = word
                        .pending
                        .take()
                        .map(|span| boundary.extend_derived_end(span));
                }
            }
            FollowingWord::Timed {
                onset_ms: next,
                role,
            } => {
                if word.role != WordRole::CompoundFiller
                    && adjacent_gap_is_healable(word.role, span, next, role, utterance_span_ms)
                {
                    word.pending = word
                        .pending
                        .take()
                        .map(|span| span.with_end(next, Origin::DerivedFromNextOnset));
                }
            }
            FollowingWord::Untimed => {}
        }
        following = FollowingWord::Timed {
            onset_ms,
            role: word.role,
        };
    }
}

fn adjacent_gap_is_healable(
    role: WordRole,
    span: &PendingTiming,
    next_onset_ms: u64,
    next_role: WordRole,
    utterance_span_ms: Option<u64>,
) -> bool {
    let Some(bridged_duration) = next_onset_ms
        .checked_sub(span.start_ms)
        .filter(|duration| *duration > 0)
    else {
        return false;
    };
    let within_proportion_cap =
        || bridged_duration_stays_within_proportion_cap(utterance_span_ms, bridged_duration);
    match (role.is_filler(), next_role.is_filler()) {
        (false, true) => {
            span.duration_ms() < MIN_HEALABLE_WORD_DURATION_MS && within_proportion_cap()
        }
        (true, true) => within_proportion_cap(),
        (is_filler, false) => {
            next_onset_ms.saturating_sub(span.end_ms) <= MAX_HEALED_INTERNAL_GAP_MS
                && (!is_filler || within_proportion_cap())
        }
    }
}

/// Wrap a boundary's origin to record that a rebalance pass moved it.
///
/// Shared by both rebalance passes, which previously wrote this closure twice.
/// It takes no `original`: [`MovedBoundary`] carries the position of whichever
/// boundary actually moved, which is exactly what the two hand-captured copies
/// got wrong.
///
/// Named `repaired_for_order` until 2026-09-07, after the origin variant it
/// builds, which was itself named for an ordering repair in
/// `chat_ops::fa::repair` that produces no origin at all. What actually
/// happens here is a rebalance against a neighbour; the name now says that on
/// both sides.
fn rebalanced_with_neighbour(moved: MovedBoundary) -> Origin {
    Origin::RebalancedWithNeighbour {
        was: Box::new(moved.was),
        original: moved.original,
    }
}

fn rebalance_near_zero_lexical_words_from_following_spans(words: &mut [ProjectedWord<'_>]) {
    for i in 0..words.len().saturating_sub(1) {
        let (before, after) = words.split_at_mut(i + 1);
        rebalance_boundary(&mut before[i], &mut after[0], DonorSide::Following);
    }
}

fn rebalance_near_zero_lexical_words_from_preceding_spans(words: &mut [ProjectedWord<'_>]) {
    for i in 1..words.len() {
        let (before, after) = words.split_at_mut(i);
        rebalance_boundary(&mut before[i - 1], &mut after[0], DonorSide::Preceding);
    }
}

enum DonorSide {
    Preceding,
    Following,
}

fn rebalance_boundary(
    left: &mut ProjectedWord<'_>,
    right: &mut ProjectedWord<'_>,
    donor: DonorSide,
) {
    if let Some(edit) = AdmittedNeighbourMove::admit(left, right, donor) {
        edit.apply();
    }
}

/// The two live word edges meet at a boundary that both producing
/// requests covered. A proposed heal can create numerical equality outside
/// one of the requests before settlement clamps it. Such a touch cannot
/// supply a shared boundary to rebalance.
struct SharedRequestBoundary {
    point: FileMs,
    limits: WordRequestBounds,
}

impl SharedRequestBoundary {
    fn admit(left: &PendingTiming, right: &PendingTiming) -> Option<Self> {
        let point = FileMs::new(left.end_ms);
        let limits = WordRequestBounds::from_limits(
            right.request_bounds.start(),
            left.request_bounds.end_limit(),
        );
        (left.end_ms == right.start_ms && Self::contains(limits, point))
            .then_some(Self { point, limits })
    }

    fn contains(limits: WordRequestBounds, point: FileMs) -> bool {
        limits.start().is_none_or(|start| start <= point)
            && limits.end_limit().is_none_or(|end| point <= end.at())
    }

    fn displaced(self, donor: DonorSide, amount_ms: u64) -> Option<u64> {
        let at = self.point.get();
        let moved = match donor {
            DonorSide::Preceding => at.checked_sub(amount_ms),
            DonorSide::Following => at.checked_add(amount_ms),
        }?;
        Self::contains(self.limits, FileMs::new(moved)).then_some(moved)
    }
}

/// Both words must admit the same new boundary. Applying the move consumes
/// the proof while it still owns both editable slots.
struct AdmittedNeighbourMove<'slots> {
    left: &'slots mut Option<PendingTiming>,
    right: &'slots mut Option<PendingTiming>,
    left_span: TimeSpan,
    right_span: TimeSpan,
}

impl<'slots> AdmittedNeighbourMove<'slots> {
    fn admit(
        left: &'slots mut ProjectedWord<'_>,
        right: &'slots mut ProjectedWord<'_>,
        donor: DonorSide,
    ) -> Option<Self> {
        let left_timing = left.pending.as_ref()?;
        let right_timing = right.pending.as_ref()?;
        let shared = SharedRequestBoundary::admit(left_timing, right_timing)?;
        let (recipient, recipient_role, donor_timing) = match donor {
            DonorSide::Preceding => (right_timing, right.role, left_timing),
            DonorSide::Following => (left_timing, left.role, right_timing),
        };
        if recipient_role.is_filler() || recipient.duration_ms() >= MIN_HEALABLE_WORD_DURATION_MS {
            return None;
        }
        let needed_ms = MIN_HEALABLE_WORD_DURATION_MS - recipient.duration_ms();
        if donor_timing.duration_ms() < needed_ms + MIN_HEALABLE_WORD_DURATION_MS {
            return None;
        }
        let boundary = shared.displaced(donor, needed_ms)?;
        let left_span = TimeSpan::new(left_timing.start_ms, boundary);
        let right_span = TimeSpan::new(boundary, right_timing.end_ms);
        Some(Self {
            left: &mut left.pending,
            right: &mut right.pending,
            left_span,
            right_span,
        })
    }

    fn apply(self) {
        *self.left = self
            .left
            .take()
            .map(|timing| timing.remeasured(self.left_span, rebalanced_with_neighbour));
        *self.right = self
            .right
            .take()
            .map(|timing| timing.remeasured(self.right_span, rebalanced_with_neighbour));
    }
}

fn bridged_duration_stays_within_proportion_cap(
    utterance_span_ms: Option<u64>,
    bridged_duration_ms: u64,
) -> bool {
    utterance_span_ms.is_some_and(|utterance_span_ms| {
        bridged_duration_ms.saturating_mul(MAX_HEALED_WORD_PROPORTION_DENOMINATOR)
            <= utterance_span_ms.saturating_mul(MAX_HEALED_WORD_PROPORTION_NUMERATOR)
    })
}

/// Collect current word timings in document order.
///
/// Visits ALL words (no alignability filter). For replaced words, only the
/// original (spoken) word's timing is collected.
#[cfg(test)]
pub(super) fn collect_word_timings(content: &[UtteranceContent], out: &mut Vec<Option<TimeSpan>>) {
    // domain=None: recurse into all groups unconditionally
    walk_words(content, None, &mut |leaf| match leaf {
        WordItem::Word(word) => {
            out.push(get_word_timing(word));
        }
        WordItem::ReplacedWord(replaced) => {
            out.push(get_word_timing(&replaced.word));
        }
        WordItem::Separator(_) => {}
    });
}

#[cfg(test)]
mod moved_boundary_tests {
    use super::*;
    use crate::chat_ops::fa::ModelAlignmentScore;

    fn measured(engine: &'static str) -> Origin {
        Origin::EngineMeasured {
            engine: super::super::origin::EngineId::new(engine),
        }
    }

    /// A word whose span is `[start, end)` with both boundaries measured.
    fn word(start_ms: u64, end_ms: u64) -> PendingTiming {
        PendingTiming {
            span: TimeSpan::new(start_ms, end_ms),
            request_bounds: WordRequestBounds::Unbound,
            model_score: None,
            start_origin: measured("wav2vec_fa"),
            end_origin: measured("wav2vec_fa"),
        }
    }

    /// Guards: Repair preserves measured provenance and respects a terminal decode limit even when the original assumption already fitted. Derived timing replay preserves that limit.
    /// Kind: policy
    /// Not a type: A valid request can admit intervals whose later repairs seek different out-of-window endpoints.
    /// State: Authored model reports cross projection, derived timing serialization and real settlement.
    /// Concurrency: Uses only owned timing values and no external state.
    #[test]
    fn request_containment_survives_repairs_and_retains_score_and_origins() {
        use super::super::coordinates::{FaWindow, Recording};
        let recording = Recording::of_duration(Ms(5_000)).unwrap();
        let window = FaWindow::within(&recording, FileMs::new(100), FileMs::new(300)).unwrap();
        let score = ModelAlignmentScore::try_from_f64(0.73).unwrap();
        let aligned = WordTiming::new(120, 280, measured("wav2vec_fa"), measured("wav2vec_fa"))
            .unwrap()
            .with_model_score(score)
            .bind_request(window)
            .unwrap();
        assert!(
            WordTiming::new(120, 301, measured("wav2vec_fa"), measured("wav2vec_fa"))
                .unwrap()
                .bind_request(window)
                .is_err(),
            "out-of-request measurements are refused"
        );
        let repaired = PendingTiming::from_aligned(aligned.clone())
            .remeasured(TimeSpan::new(80, 400), rebalanced_with_neighbour)
            .settle()
            .unwrap();
        assert_eq!((repaired.start_ms, repaired.end_ms), (100, 300));
        assert_eq!(repaired.model_score(), Some(score));
        assert!(matches!(repaired.start_origin(), Origin::ClampedTo {
            bound: ClampBound::RequestStart, was, ..
        } if matches!(was.as_ref(), Origin::RebalancedWithNeighbour { .. })));
        assert!(matches!(repaired.end_origin(), Origin::ClampedTo {
            bound: ClampBound::RequestEnd, was, ..
        } if matches!(was.as_ref(), Origin::RebalancedWithNeighbour { .. })));
        assert!(
            PendingTiming::from_aligned(aligned)
                .remeasured(TimeSpan::new(300, 400), rebalanced_with_neighbour)
                .settle()
                .is_err(),
            "containment must not manufacture positive duration"
        );
        use super::super::coordinates::FaProjectionWindow;
        use super::super::origin::EngineId;
        use crate::api::AudioPositionSeconds;
        use crate::chat_ops::nlp::{FaRawResponse, FaRawToken};
        let words = super::super::tests::make_fa_words(&["finish"]);
        let window = FaWindow::within(&recording, FileMs::new(100), FileMs::new(1_000)).unwrap();
        for (decoded_length, initial_end, bounded_end) in [(150, 250, 250), (700, 640, 800)] {
            let projected = super::super::align_fa_response_in(
                FaRawResponse::TokenLevel {
                    tokens: vec![FaRawToken {
                        text: "finish".into(),
                        time_s: AudioPositionSeconds::try_from(0.04).unwrap(),
                    }],
                },
                &words,
                FaProjectionWindow::from_decoded_length(window, Ms(decoded_length)),
                &EngineId::new("whisper_fa"),
            )
            .unwrap();
            let terminal = projected.into_iter().next().flatten().unwrap();
            assert_eq!(terminal.end_ms, initial_end);
            let stored = serde_json::to_value(&terminal).unwrap();
            let replayed: WordTiming = serde_json::from_value(stored.clone()).unwrap();
            let mut invalid = stored.clone();
            invalid["decoded_terminal_end_ms"] = serde_json::json!(initial_end - 1);
            assert!(serde_json::from_value::<WordTiming>(invalid).is_err());
            if initial_end == bounded_end {
                let mut legacy = stored;
                legacy
                    .as_object_mut()
                    .unwrap()
                    .remove("decoded_terminal_end_ms");
                assert_eq!(
                    serde_json::from_value::<WordTiming>(legacy).unwrap(),
                    replayed
                );
            }
            for timing in [terminal, replayed] {
                let admitted = timing.bind_request(window).unwrap();
                let extended = PendingTiming::from_aligned(admitted)
                    .remeasured(TimeSpan::new(140, 900), rebalanced_with_neighbour)
                    .settle()
                    .unwrap();
                assert_eq!((extended.start_ms, extended.end_ms), (140, bounded_end));
                assert!(matches!(
                    extended.end_origin(),
                    Origin::ClampedTo {
                        bound: ClampBound::DecodedPcmEnd,
                        ..
                    }
                ));
            }
        }
    }

    /// Guards: A shared move records the original measured endpoint on each affected word with its actual direction.
    /// Kind: policy
    /// Not a type: Two runtime intervals meet at a number the policy can move, and the report must preserve each displaced edge.
    /// State: Two measured timings bind to an authored CHAT pair before the real rebalance operation.
    /// Concurrency: The transcript and the pending timing ownership are private to this test.
    #[test]
    fn each_rebalanced_word_records_the_boundary_it_actually_lost() {
        // Both rebalance passes moved a boundary of two adjacent words in
        // OPPOSITE directions while deriving one `original` from one field, so
        // one of the pair always recorded the wrong end of itself.
        //
        // `current` is under the healable floor and abuts `next`, which is long
        // enough to donate. The shared boundary at 2_000 moves later.
        let timings = [
            word(1_980, 2_000).settle().ok(),
            word(2_000, 3_000).settle().ok(),
        ];
        use super::super::tests::{get_test_utterance, parse_chat, proof_chat};
        let mut chat = parse_chat(&proof_chat("alpha beta ."));
        let mut projected = ProjectedUtterance::from_model(
            get_test_utterance(&mut chat, 0),
            &mut TimingCursor::new(timings.into()),
            GivenMutability::ReadOnly,
        );
        rebalance_near_zero_lexical_words_from_following_spans(&mut projected.words);

        let (current, next) = (
            projected.words[0]
                .pending
                .as_ref()
                .expect("current survives"),
            projected.words[1].pending.as_ref().expect("next survives"),
        );
        // They still meet, at the new boundary.
        assert_eq!(current.span.end_ms, next.span.start_ms);
        let boundary = current.span.end_ms;
        assert!(boundary > 2_000, "the boundary should have moved later");

        // `current` lost its END: that is what must be recorded, at its OWN
        // former position, and its start must be untouched.
        assert_eq!(current.start_origin, measured("wav2vec_fa"));
        assert_eq!(
            current.end_origin,
            Origin::RebalancedWithNeighbour {
                was: Box::new(measured("wav2vec_fa")),
                original: FileMs::new(2_000),
            }
        );

        // `next` lost its START. Under the old code this word's END was stamped
        // instead, with `next.end_ms` as the position, and its moved start kept
        // a measured origin that `ProvenanceTally` then counted as observed.
        assert_eq!(next.end_origin, measured("wav2vec_fa"));
        assert_eq!(
            next.start_origin,
            Origin::RebalancedWithNeighbour {
                was: Box::new(measured("wav2vec_fa")),
                original: FileMs::new(2_000),
            }
        );
    }

    #[test]
    fn a_start_pushed_later_reports_the_distance_it_travelled() {
        // `overshoot` was computed as `end - new_end`, which is zero when only
        // the start moves, so a real adjustment reported itself as a no-op.
        let clamped = word(1_000, 2_000)
            .clamped_to_bullet(1_300, 2_000)
            .expect("still has extent");
        assert_eq!(
            clamped.start_origin,
            Origin::ClampedTo {
                bound: ClampBound::UtteranceBullet,
                overshoot: Ms(300),
                original: FileMs::new(1_000),
                was: Box::new(measured("wav2vec_fa")),
            }
        );
        assert_eq!(clamped.end_origin, measured("wav2vec_fa"));
    }
}

#[cfg(test)]
mod clamp_transcript_word_to_bullet_tests {
    use super::*;

    /// A word that starts at or past the bound cannot be trimmed to a
    /// positive extent, and the extent it HAD is a fact this module already
    /// possessed before the clamp ran. Throwing it away without recording it
    /// is shape C (a total function silently discarding information); this
    /// pins the cure: `DroppedPastBound` carries exactly the span the
    /// transcript held.
    #[test]
    fn a_word_wholly_past_the_bound_reports_dropped_with_its_measured_span() {
        let outcome = clamp_transcript_word_to_bullet(TimeSpan::new(4_200, 4_800), 4_200, 4_000);

        assert_eq!(
            outcome,
            WordClampOutcome::DroppedPastBound {
                measured: TimeSpan::new(4_200, 4_800),
            }
        );
    }

    /// A word straddling the bound keeps a positive extent, cut to it: the
    /// ordinary case, unchanged by the type carrying the other one.
    #[test]
    fn a_word_straddling_the_bound_is_trimmed() {
        let outcome = clamp_transcript_word_to_bullet(TimeSpan::new(3_000, 5_000), 3_000, 4_000);

        let WordClampOutcome::Trimmed(timing) = outcome else {
            panic!("a straddling word must trim, not drop: {outcome:?}");
        };
        assert_eq!(timing.start_ms, 3_000);
        assert_eq!(timing.end_ms, 4_000);
    }

    /// A word whose start already sits exactly at the bound has no positive
    /// extent left either, same as one further past it: the boundary case
    /// for the `end_ms > start_ms` cut.
    #[test]
    fn a_word_starting_exactly_at_the_bound_is_dropped_not_zero_length() {
        let outcome = clamp_transcript_word_to_bullet(TimeSpan::new(4_000, 4_500), 4_000, 4_000);

        assert_eq!(
            outcome,
            WordClampOutcome::DroppedPastBound {
                measured: TimeSpan::new(4_000, 4_500),
            }
        );
    }
}
