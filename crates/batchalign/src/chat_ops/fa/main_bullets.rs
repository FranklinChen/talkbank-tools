//! Main-tier utterance bullets the input carried, and whether a projection
//! may change them (`align --main-bullets {derive,keep}`).
//!
//! # Why the bullets are captured at the parse
//!
//! By the time FA evidence is projected, the working document's bullets are no
//! longer the input's. Several passes rewrite them first, for reasons of their
//! own: narrow-bullet rescue widens an under-budgeted bullet into the following
//! gap, edge-filler expansion widens a bullet to reach a filler, the partial
//! `%wor` refresh unions a bullet with its refreshed words, and two-pass UTR
//! writes an ordinary authoritative bullet onto an utterance the input left
//! UNBULLETED. No field on a `Bullet` tells those apart from a given one
//! (`BulletSource` cannot: the two-pass writer uses `Authoritative`). So the
//! bullets are captured by [`MainBulletAuthority::bind`] at the single parse in
//! the align dispatch, before any of those passes, and travel with the model.
//!
//! # The graph
//!
//! ```text
//! input bullet --classify--> GivenMainBullet::{Extent, Empty, Backward}
//!     Backward: bind refuses the file (GivenBulletError)
//!     Extent | Empty: KeptBullet, read-only for the run
//! utterance not in the recording ([+ diary]), with or without a bullet:
//!     Given::OffRecord, no bullet during the run (input admission removed
//!     it), skipped by impose, restored by restore_and_verify, last
//! input without a bullet: Given::Unbulleted, read through the document's ONE
//! AbsencePolicy (a binding cannot mix the two):
//!     keep  (AbsencePolicy::Derive): derives one from its words as by default
//!     exact (AbsencePolicy::Keep):   stays without one; its words lose timing
//! MainBulletPolicy + input --MainBulletAuthority::bind--> MainBulletAuthority
//! FaProjectionPolicy + MainBulletAuthority --FaProjection::new--> FaProjection
//! MainBulletAuthority --impose(chat)--> Imposition
//!     = ImposedBullets (proof: given bullets restored, words clamped)
//!     + KeptWordCuts   (utterances whose %wor must be regenerated)
//!     + records
//! ImposedBullets --required by--> bullet repair, monotonicity
//! MainBulletAuthority --restore_and_verify(chat)--> KeptBulletsHeld | KeptBulletError
//!     (restore off-record bullets, then verify_held)
//! ```
//!
//! Repair and monotonicity cannot run without an [`ImposedBullets`], and their
//! guards compare the LIVE bullet with the [`KeptBullet`] they carry, so a kept
//! bullet that drifted is an error at the first phase to see it rather than a
//! silent wrong answer. Those phases only ever ask about an utterance that HAS
//! a live bullet, so a kept absence is never one of their read-only nodes: an
//! absence that gained a bullet is [`KeptBulletError::GainedBullet`] instead.
//! The phases before `impose` ask [`MainBulletAuthority::given_mutability`],
//! whose [`GivenMutability::ReadOnly`] covers both, so the injection writes no
//! bullet onto a kept absence in the first place. The run ends with
//! [`MainBulletAuthority::verify_held`], whose [`KeptBulletsHeld`] proof
//! `FaFinalized` carries.

use std::fmt::Write as _;

use crate::types::traces::{KeptFitBoundTrace, RemovalEffectTrace, WordTimingRemovalTrace};
use batchalign_transform::decisions::{DecisionRecord, DecisionStrategy, FaStrategy};
use talkbank_model::UtteranceIdx;
use talkbank_model::model::{Bullet, ChatFile, Utterance};

mod fit_reviews;
use fit_reviews::{KeptFitCuts, KeptFitReviewTrace, LocatedKeptFit};

use super::boundary_evidence::{BoundaryEvidencePolicy, BoundaryStage, WorkingBoundaryOrigins};
use super::orchestrate::{ClampedWordCounts, WordTier, clamp_words_within};
use super::presence::RecordingPresence;
use super::{
    FaProjectionPolicy, MainBulletPolicy, TimeSpan, utterances_indexed, utterances_indexed_mut,
};

/// What one input bullet is, before the run decides what to do with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GivenMainBullet {
    /// A positive extent: kept exactly.
    Extent { start_ms: u64, end_ms: u64 },
    /// Start equals end. Kept exactly as written, with every word untimed
    /// (nothing fits in no time), and recorded.
    Empty { at_ms: u64 },
    /// End before start. No word can be placed against it and it cannot be
    /// kept "exactly" as a valid bullet, so the file is refused at bind.
    Backward { start_ms: u64, end_ms: u64 },
}

impl GivenMainBullet {
    fn classify(bullet: &Bullet) -> Self {
        let (start_ms, end_ms) = (bullet.timing.start_ms, bullet.timing.end_ms);
        match start_ms.cmp(&end_ms) {
            std::cmp::Ordering::Less => Self::Extent { start_ms, end_ms },
            std::cmp::Ordering::Equal => Self::Empty { at_ms: start_ms },
            std::cmp::Ordering::Greater => Self::Backward { start_ms, end_ms },
        }
    }
}

/// A given bullet the run keeps: the two admissible [`GivenMainBullet`] nodes.
///
/// Built only by [`MainBulletAuthority::bind`], so a value is always a bullet
/// read off the input. `Backward` has no variant here, which is what makes a
/// kept backward bullet unrepresentable rather than merely checked for. The
/// variants live in the private [`Kept`], so the sibling phases that receive a
/// `KeptBullet` can read it but cannot build one from raw milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct KeptBullet(Kept);

/// The two shapes of a [`KeptBullet`]; private to this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kept {
    /// A positive extent.
    Extent { start_ms: u64, end_ms: u64 },
    /// A zero-length bullet, kept as written.
    Empty { at_ms: u64 },
}

impl KeptBullet {
    /// Start, in milliseconds.
    pub(super) const fn start_ms(self) -> u64 {
        match self.0 {
            Kept::Extent { start_ms, .. } => start_ms,
            Kept::Empty { at_ms } => at_ms,
        }
    }

    /// End, in milliseconds.
    pub(super) const fn end_ms(self) -> u64 {
        match self.0 {
            Kept::Extent { end_ms, .. } => end_ms,
            Kept::Empty { at_ms } => at_ms,
        }
    }

    /// The span words are clamped into. Empty for an `Empty` bullet, so every
    /// timed word falls outside it.
    const fn span(self) -> TimeSpan {
        TimeSpan::new(self.start_ms(), self.end_ms())
    }

    /// The bullet as written back; `Bullet::new` serializes the same pair.
    fn to_bullet(self) -> Bullet {
        Bullet::new(
            talkbank_model::Location::Unlocated,
            self.start_ms(),
            self.end_ms(),
        )
    }

    /// Whether the live bullet is exactly this one.
    const fn is_live(self, live: Option<&Bullet>) -> bool {
        match live {
            Some(bullet) => {
                bullet.timing.start_ms == self.start_ms() && bullet.timing.end_ms == self.end_ms()
            }
            None => false,
        }
    }
}

/// What the input carried for one utterance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Given {
    /// No bullet. What that means is the document's [`AbsencePolicy`].
    Unbulleted,
    /// This bullet, which the run keeps.
    Kept(KeptBullet),
    /// An utterance not in the recording (`[+ diary]`), with the bullet the
    /// input gave it, if any. It takes no part in alignment: input
    /// admission removed its timing from the working model, no phase sees a
    /// bullet on it, and the given one is put back only after every phase
    /// that orders bullets has run ([`MainBulletAuthority::restore_off_record`]),
    /// so it is never a fixed point its neighbours are cut or ordered
    /// against.
    OffRecord(Option<KeptBullet>),
}

/// What the run does with an utterance the input left without a bullet. One
/// value per document, held beside the slots rather than in each, so a
/// binding cannot mix the two meanings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AbsencePolicy {
    /// `keep`: the utterance derives a bullet from its words, as by default.
    Derive,
    /// `exact`: the utterance stays without a bullet and its words are untimed.
    Keep,
}

/// What the run does with one utterance's bullet: [`Given`] read through the
/// document's [`AbsencePolicy`]. Computed by [`GivenMainBullets::slot`], never
/// stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GivenSlot {
    /// No bullet was given and the run derives one.
    Unbulleted,
    /// No bullet was given and the run keeps that absence.
    KeptAbsent,
    /// The input gave this bullet and the run keeps it.
    Kept(KeptBullet),
    /// Not in the recording: no bullet during the run, and the given one, if
    /// any, restored after it.
    OffRecord(Option<KeptBullet>),
}

/// The main bullets one input document carried, by utterance ordinal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GivenMainBullets {
    by_utterance: Vec<Given>,
    absence: AbsencePolicy,
}

impl GivenMainBullets {
    /// The slot for one ordinal. An ordinal past the input's utterances is a
    /// typed error: the working document has an utterance the input did not,
    /// and no given bullet can be attributed to it.
    fn slot(&self, utterance_idx: UtteranceIdx) -> Result<GivenSlot, KeptBulletError> {
        let given = self.by_utterance.get(utterance_idx.raw()).copied().ok_or(
            KeptBulletError::UtteranceOutsideInput {
                utterance_idx: utterance_idx.raw(),
                input_utterances: self.by_utterance.len(),
            },
        )?;
        Ok(match (given, self.absence) {
            (Given::Kept(kept), _) => GivenSlot::Kept(kept),
            (Given::OffRecord(kept), _) => GivenSlot::OffRecord(kept),
            (Given::Unbulleted, AbsencePolicy::Derive) => GivenSlot::Unbulleted,
            (Given::Unbulleted, AbsencePolicy::Keep) => GivenSlot::KeptAbsent,
        })
    }
}

/// Which main bullets a projection must leave exactly as the input gave them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MainBulletAuthority {
    /// No bullet is read-only: every bullet is a projection of its words.
    DeriveFromWords,
    /// The bullets the input carried are read-only (`keep`), and under
    /// `exact` so is the absence of one.
    Keep(GivenMainBullets),
}

/// What a phase running BEFORE [`MainBulletAuthority::impose`] may do to one
/// utterance's main bullet. `ReadOnly` covers a kept bullet and a kept
/// absence alike: either way the phase must not write one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GivenMutability {
    /// The input's bullet, or its absence, is kept.
    ReadOnly,
    /// This bullet is the projection's to derive, widen or strip.
    Revisable,
}

/// What a phase after [`MainBulletAuthority::impose`] may do to one
/// utterance's LIVE main bullet.
///
/// Matched exhaustively by every phase that writes a bullet, so a phase added
/// later has to say what it does with a read-only bullet before it compiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BulletMutability {
    /// The input gave this bullet and the run keeps given bullets.
    ReadOnly(KeptBullet),
    /// This bullet is the projection's to derive, cut or strip.
    Revisable,
}

/// A source bullet cannot enter the kept numeric-timing state.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GivenBulletError {
    /// Parsed numeric timing runs backwards.
    #[error(
        "--main-bullets keep: utterance {utterance_ordinal} (line {line_idx}) has a backward bullet {start_ms}_{end_ms}; a backward bullet cannot be kept"
    )]
    Backward {
        /// Utterance ordinal.
        utterance_ordinal: usize,
        /// Model line index.
        line_idx: usize,
        /// Observed start.
        start_ms: u64,
        /// Observed end.
        end_ms: u64,
    },
    /// Unparsed bullet syntax reached the binding: an internal fault.
    #[error(transparent)]
    Unparsed(#[from] UnparsedBullet),
}

/// Internal invariant: an admitted transcript, and every working copy made
/// from it, holds only parsed main-tier bullets, so this cannot happen. If it
/// does, it is a tool fault, reported, never read as an interval or as an
/// absence. The one statement of that failure for the binding and for the
/// working document's checks alike.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "internal fault: utterance {utterance_idx} holds unparsed bullet syntax {source_text:?} after admission"
)]
pub struct UnparsedBullet {
    /// Utterance ordinal.
    utterance_idx: usize,
    /// The rejected spelling.
    source_text: String,
}

/// An utterance's main-tier bullet, parsed, or the invariant failure above.
fn parsed_bullet(
    utterance_idx: UtteranceIdx,
    state: Option<&talkbank_model::BulletState>,
) -> Result<Option<&Bullet>, UnparsedBullet> {
    match state {
        None => Ok(None),
        Some(talkbank_model::BulletState::Parsed(bullet)) => Ok(Some(bullet)),
        Some(talkbank_model::BulletState::Unparsed { unparsed }) => Err(UnparsedBullet {
            utterance_idx: utterance_idx.raw(),
            source_text: unparsed.source().to_owned(),
        }),
    }
}

/// A kept bullet could not be attributed or did not hold.
///
/// Each is an internal invariant failure, never bad input: it fails the file
/// rather than writing a transcript whose kept bullets moved.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KeptBulletError {
    /// A retry target captured from the exclusively borrowed document vanished.
    #[error("supplied-window retry source utterance {utterance} is missing")]
    RetrySourceMissing {
        /// Utterance ordinal captured when the retry was planned.
        utterance: talkbank_model::UtteranceIdx,
    },
    /// Unparsed bullet syntax reached the working document: an internal
    /// fault.
    #[error(transparent)]
    Unparsed(#[from] UnparsedBullet),
    /// The working document has more utterances than the input did.
    #[error(
        "--main-bullets keep: utterance {utterance_idx} is not in the input, which has \
         {input_utterances} utterances"
    )]
    UtteranceOutsideInput {
        /// The working document's utterance ordinal.
        utterance_idx: usize,
        /// How many utterances the input had.
        input_utterances: usize,
    },
    /// The working document has fewer utterances than the input did.
    #[error(
        "--main-bullets keep: the input has {input_utterances} utterances but the output has \
         {working_utterances}"
    )]
    UtteranceMissing {
        /// How many utterances the input had.
        input_utterances: usize,
        /// How many the output has.
        working_utterances: usize,
    },
    /// A kept bullet is not what the input gave.
    #[error(
        "--main-bullets keep: utterance {utterance_idx} was given {given_start_ms}_{given_end_ms} \
         but now has {live}"
    )]
    Drifted {
        /// The utterance whose kept bullet moved.
        utterance_idx: usize,
        /// The given start.
        given_start_ms: u64,
        /// The given end.
        given_end_ms: u64,
        /// The live bullet, as `start_end`, or `no bullet`.
        live: String,
    },
    /// An utterance not in the recording has a bullet that is not the one
    /// the input gave it (or has one while the run is in progress).
    #[error(
        "--main-bullets keep: utterance {utterance_idx} is not in the recording but has \
         {start_ms}_{end_ms}, which the input did not give it"
    )]
    OffRecordBullet {
        /// The utterance.
        utterance_idx: usize,
        /// The live start.
        start_ms: u64,
        /// The live end.
        end_ms: u64,
    },
    /// An utterance the input left without a bullet, under `exact`, has one.
    #[error(
        "--main-bullets exact: utterance {utterance_idx} was given no bullet but now has \
         {start_ms}_{end_ms}"
    )]
    GainedBullet {
        /// The utterance that gained a bullet.
        utterance_idx: usize,
        /// The live start.
        start_ms: u64,
        /// The live end.
        end_ms: u64,
    },
}

/// Admit observed syntax before numeric kept-bullet consumers. Rejected
/// evidence cannot satisfy either a kept interval or a kept absence.
fn live_bullet(
    utterance_idx: UtteranceIdx,
    state: Option<&talkbank_model::BulletState>,
) -> Result<Option<&Bullet>, KeptBulletError> {
    Ok(parsed_bullet(utterance_idx, state)?)
}

impl KeptBulletError {
    fn off_record(utterance_idx: UtteranceIdx, live: &Bullet) -> Self {
        Self::OffRecordBullet {
            utterance_idx: utterance_idx.raw(),
            start_ms: live.timing.start_ms,
            end_ms: live.timing.end_ms,
        }
    }

    fn gained(utterance_idx: UtteranceIdx, live: &Bullet) -> Self {
        Self::GainedBullet {
            utterance_idx: utterance_idx.raw(),
            start_ms: live.timing.start_ms,
            end_ms: live.timing.end_ms,
        }
    }

    fn drifted(utterance_idx: UtteranceIdx, kept: KeptBullet, live: Option<&Bullet>) -> Self {
        Self::Drifted {
            utterance_idx: utterance_idx.raw(),
            given_start_ms: kept.start_ms(),
            given_end_ms: kept.end_ms(),
            live: match live {
                Some(bullet) => format!("{}_{}", bullet.timing.start_ms, bullet.timing.end_ms),
                None => "no bullet".to_string(),
            },
        }
    }
}

impl MainBulletAuthority {
    /// Capture original supplied windows and complete lexical populations.
    /// UTR-derived working bullets cannot create this retry authority.
    pub(crate) fn supplied_retry_sources(
        &self,
        chat: &ChatFile,
        recording: &super::coordinates::Recording,
    ) -> Result<SuppliedRetrySources, KeptBulletError> {
        let mut sources = Vec::new();
        if let Self::Keep(_) = self {
            for (_, index, utterance) in utterances_indexed(chat) {
                let Some(GivenSlot::Kept(kept)) = self.slot(index)? else {
                    continue;
                };
                let Kept::Extent { start_ms, end_ms } = kept.0 else {
                    continue;
                };
                let Ok(window) = super::coordinates::FaWindow::within(
                    recording,
                    super::coordinates::FileMs::new(start_ms),
                    super::coordinates::FileMs::new(end_ms),
                ) else {
                    continue;
                };
                let mut text = Vec::new();
                super::collect_fa_words(&utterance.main.content.content, &mut text);
                let words = text
                    .into_iter()
                    .enumerate()
                    .map(|(word, text)| super::FaWord {
                        utterance_index: index,
                        utterance_word_index: talkbank_model::WordIdx::new(word),
                        text,
                    })
                    .collect();
                if let Some(words) = super::split::NonEmptyWords::from_vec(words) {
                    sources.push(SuppliedRetrySource {
                        index,
                        words,
                        window,
                    });
                }
            }
        }
        Ok(SuppliedRetrySources(sources))
    }

    /// Own the imposed authority across an asynchronous source retry without a
    /// self-reference or a second source-fit pass.
    pub(super) fn impose_owned(
        self,
        chat: &mut ChatFile,
    ) -> Result<(OwnedImposedBullets, KeptWordCuts, Vec<DecisionRecord>), KeptBulletError> {
        let (_, cuts, records) = self.impose(chat)?.into_parts();
        Ok((OwnedImposedBullets(self), cuts, records))
    }
    /// Bind the policy to the input document AS PARSED, before any pre-pass.
    ///
    /// The one place [`MainBulletPolicy`] is read for the projection. The
    /// default reads nothing and cannot fail; `keep` and `exact` classify
    /// every input bullet and refuse a backward one, and differ only in what
    /// an utterance WITHOUT a bullet becomes.
    pub fn bind(policy: MainBulletPolicy, input: &ChatFile) -> Result<Self, GivenBulletError> {
        let absence = match policy {
            MainBulletPolicy::DeriveFromWords => return Ok(Self::DeriveFromWords),
            MainBulletPolicy::KeepGiven => AbsencePolicy::Derive,
            MainBulletPolicy::KeepExact => AbsencePolicy::Keep,
        };
        let by_utterance = utterances_indexed(input)
            .map(|(line_idx, utterance_idx, utterance)| {
                let kept =
                    match parsed_bullet(utterance_idx, utterance.main.content.bullet.as_ref())?
                        .map(GivenMainBullet::classify)
                    {
                        None => None,
                        Some(GivenMainBullet::Extent { start_ms, end_ms }) => {
                            Some(KeptBullet(Kept::Extent { start_ms, end_ms }))
                        }
                        Some(GivenMainBullet::Empty { at_ms }) => {
                            Some(KeptBullet(Kept::Empty { at_ms }))
                        }
                        Some(GivenMainBullet::Backward { start_ms, end_ms }) => {
                            return Err(GivenBulletError::Backward {
                                utterance_ordinal: utterance_idx.raw(),
                                line_idx,
                                start_ms,
                                end_ms,
                            });
                        }
                    };
                Ok(match (RecordingPresence::of(utterance), kept) {
                    (RecordingPresence::NotInRecording(_), kept) => Given::OffRecord(kept),
                    (RecordingPresence::InRecording, None) => Given::Unbulleted,
                    (RecordingPresence::InRecording, Some(kept)) => Given::Kept(kept),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::Keep(GivenMainBullets {
            by_utterance,
            absence,
        }))
    }

    /// What a phase running BEFORE [`Self::impose`] may do to a bullet. No
    /// live comparison: a pre-grouping pass may legitimately have widened it.
    pub(super) fn given_mutability(
        &self,
        utterance_idx: UtteranceIdx,
    ) -> Result<GivenMutability, KeptBulletError> {
        match self.slot(utterance_idx)? {
            None | Some(GivenSlot::Unbulleted) => Ok(GivenMutability::Revisable),
            Some(GivenSlot::Kept(_) | GivenSlot::KeptAbsent | GivenSlot::OffRecord(_)) => {
                Ok(GivenMutability::ReadOnly)
            }
        }
    }

    /// The input's slot for one utterance, or `None` when no bullet is kept
    /// at all (the default policy).
    fn slot(&self, utterance_idx: UtteranceIdx) -> Result<Option<GivenSlot>, KeptBulletError> {
        match self {
            Self::DeriveFromWords => Ok(None),
            Self::Keep(given) => given.slot(utterance_idx).map(Some),
        }
    }

    /// Put every kept bullet of an utterance in the recording back exactly as
    /// given and clamp its words into it (an off-record bullet waits for
    /// [`Self::restore_and_verify`]).
    ///
    /// The first step of `FaApplied::then_finalize`, on every route to
    /// finalization (a fresh injection, the all-`%wor` fast path, a partially
    /// reused utterance no group re-aligned, the incremental path). Words are
    /// clamped on BOTH tiers by [`clamp_words_within`]: a word crossing an edge
    /// is cut to it, a word wholly outside (or left with no extent) loses its
    /// timing. Clamping `%wor` in place is what keeps the contract when no
    /// `%wor` write is requested (`--nowor`, CA transcripts): the existing
    /// tier is never left with words outside its bullet. Utterances whose
    /// MAIN-tier words were cut are returned as [`KeptWordCuts`], for the
    /// write phase to regenerate `%wor` from; a cut on `%wor` alone is already
    /// in place and regenerating from an untimed main tier would erase it.
    ///
    /// Under [`Self::DeriveFromWords`] this touches nothing.
    pub(super) fn impose(
        &self,
        chat_file: &mut ChatFile,
    ) -> Result<Imposition<'_>, KeptBulletError> {
        let mut cuts = KeptWordCuts::default();
        let mut records = Vec::new();
        if let Self::Keep(given) = self {
            for (line_idx, utterance_idx, utterance) in utterances_indexed_mut(chat_file) {
                let kept = match given.slot(utterance_idx)? {
                    GivenSlot::Unbulleted => continue,
                    // Not in the recording: the working model holds no timing
                    // for it, and its given bullet waits for
                    // `restore_off_record`, after every ordering phase.
                    GivenSlot::OffRecord(_) => continue,
                    GivenSlot::KeptAbsent => {
                        // No bullet, and no word timing a later reader could
                        // derive one from. An empty bound fits no word, so
                        // `clamp_words_within` untimes every word on both
                        // tiers, recording where the aligner had put each.
                        utterance.edit_tiers().main.content.bullet = None;
                        let untimed = clamp_words_within(utterance, TimeSpan::new(0, 0));
                        if let Some(reason) = absence_reason(&untimed) {
                            records.push(DecisionRecord::new_and_trace(
                                line_idx,
                                utterance.main.speaker.as_str().to_string(),
                                DecisionStrategy::Fa(FaStrategy::WordsUntimedForKeptAbsence),
                                reason,
                                false,
                            ));
                        }
                        cuts.record(
                            utterance_idx,
                            utterance,
                            KeptFitBoundTrace::Absent,
                            KeptFitCuts::classify(untimed),
                        );
                        continue;
                    }
                    GivenSlot::Kept(kept) => kept,
                };
                utterance.edit_tiers().main.content.bullet = Some(kept.to_bullet().into());
                let clamped = KeptFitCuts::classify(clamp_words_within(utterance, kept.span()));
                if let Some(assessment) = KeptFitAssessment::from_cuts(kept, &clamped) {
                    records.push(assessment.into_record(line_idx, &utterance.main.speaker));
                }
                cuts.record(utterance_idx, utterance, kept.into(), clamped);
            }
        }
        Ok(Imposition {
            proof: ImposedBullets { authority: self },
            cuts,
            records,
        })
    }

    /// The last step of finalization: put back the bullet the input gave
    /// each utterance not in the recording, then check every kept bullet
    /// held ([`Self::verify_held`]). One consuming step, so the restoration
    /// cannot be skipped before the check.
    pub(super) fn restore_and_verify(
        &self,
        chat_file: &mut ChatFile,
    ) -> Result<KeptBulletsHeld, KeptBulletError> {
        self.restore_off_record(chat_file)?;
        self.verify_held(chat_file)
    }

    /// Put back the bullet the input gave each utterance not in the
    /// recording, after every phase that orders or cuts bullets has run.
    ///
    /// Under `keep` and `exact` such a bullet is kept exactly as given, like
    /// any other, but it locates nothing in the recording, so no phase may
    /// order a neighbour against it: input admission removed it from the
    /// working model, [`Self::impose`] leaves it out, and it returns here,
    /// last. Under the default policy nothing is kept and this does nothing.
    fn restore_off_record(&self, chat_file: &mut ChatFile) -> Result<(), KeptBulletError> {
        let Self::Keep(given) = self else {
            return Ok(());
        };
        for (_, utterance_idx, utterance) in utterances_indexed_mut(chat_file) {
            live_bullet(utterance_idx, utterance.main.content.bullet.as_ref())?;
            match given.slot(utterance_idx)? {
                GivenSlot::OffRecord(Some(kept)) => {
                    utterance.edit_tiers().main.content.bullet = Some(kept.to_bullet().into());
                }
                GivenSlot::OffRecord(None)
                | GivenSlot::Unbulleted
                | GivenSlot::KeptAbsent
                | GivenSlot::Kept(_) => {}
            }
        }
        Ok(())
    }

    /// The bullet an utterance not in the recording may carry in the output:
    /// the one the input gave it, under a policy that keeps given bullets;
    /// otherwise none.
    pub(crate) fn off_record_bullet(
        &self,
        utterance_idx: UtteranceIdx,
    ) -> Result<Option<Bullet>, KeptBulletError> {
        Ok(match self.slot(utterance_idx)? {
            Some(GivenSlot::OffRecord(Some(kept))) => Some(kept.to_bullet()),
            Some(
                GivenSlot::OffRecord(None)
                | GivenSlot::Unbulleted
                | GivenSlot::KeptAbsent
                | GivenSlot::Kept(_),
            )
            | None => None,
        })
    }

    /// Whether any utterance not in the recording will carry a bullet in the
    /// output: one the input gave it, under a policy that keeps given
    /// bullets. Such a bullet is timing the output carries whatever
    /// alignment finds.
    pub(crate) fn restores_off_record_bullet(&self) -> bool {
        match self {
            Self::DeriveFromWords => false,
            Self::Keep(given) => given
                .by_utterance
                .iter()
                .any(|slot| matches!(slot, Given::OffRecord(Some(_)))),
        }
    }

    /// Check, after every phase has run, that each kept bullet is exactly the
    /// given one and that the output has exactly the input's utterances.
    pub(super) fn verify_held(
        &self,
        chat_file: &ChatFile,
    ) -> Result<KeptBulletsHeld, KeptBulletError> {
        let given = match self {
            Self::DeriveFromWords => return Ok(KeptBulletsHeld(HeldBullets::NoneKept)),
            Self::Keep(given) => given,
        };
        let mut working_utterances = 0usize;
        let mut kept_count = 0usize;
        let mut kept_absent = 0usize;
        for (_, utterance_idx, utterance) in utterances_indexed(chat_file) {
            working_utterances += 1;
            let live = live_bullet(utterance_idx, utterance.main.content.bullet.as_ref())?;
            match given.slot(utterance_idx)? {
                GivenSlot::Unbulleted => {}
                GivenSlot::KeptAbsent => match live {
                    None => kept_absent += 1,
                    Some(live) => return Err(KeptBulletError::gained(utterance_idx, live)),
                },
                GivenSlot::Kept(kept) => {
                    if kept.is_live(live) {
                        kept_count += 1
                    } else {
                        return Err(KeptBulletError::drifted(utterance_idx, kept, live));
                    }
                }
                GivenSlot::OffRecord(given) => match (given, live) {
                    (None, None) => {}
                    (Some(kept), live) if kept.is_live(live) => kept_count += 1,
                    (Some(kept), live) => {
                        return Err(KeptBulletError::drifted(utterance_idx, kept, live));
                    }
                    (None, Some(live)) => {
                        return Err(KeptBulletError::off_record(utterance_idx, live));
                    }
                },
            }
        }
        if working_utterances == given.by_utterance.len() {
            Ok(KeptBulletsHeld(HeldBullets::AllHeld {
                kept: kept_count,
                kept_absent,
            }))
        } else {
            Err(KeptBulletError::UtteranceMissing {
                input_utterances: given.by_utterance.len(),
                working_utterances,
            })
        }
    }
}

/// Source-bound retry candidates; only original main-bullet admission builds it.
pub struct SuppliedRetrySources(Vec<SuppliedRetrySource>);

/// Complete original words paired with one positive, recording-contained,
/// supplied window. Only the original main-bullet authority constructs it.
pub struct SuppliedRetrySource {
    index: UtteranceIdx,
    words: super::split::NonEmptyWords,
    window: super::coordinates::FaWindow,
}

impl SuppliedRetrySource {
    pub(crate) const fn index(&self) -> UtteranceIdx {
        self.index
    }
    pub(crate) fn words(&self) -> &[super::FaWord] {
        self.words.as_slice()
    }
    pub(crate) const fn window(&self) -> super::coordinates::FaWindow {
        self.window
    }
    pub(crate) fn request(&self) -> super::GroupUnit<'_> {
        super::GroupUnit::from_supplied(self)
    }
}

impl SuppliedRetrySources {
    #[cfg(test)]
    pub(crate) fn sources(&self) -> &[SuppliedRetrySource] {
        &self.0
    }
    pub(crate) fn into_sources(self) -> Vec<SuppliedRetrySource> {
        self.0
    }
}

pub(super) struct OwnedImposedBullets(MainBulletAuthority);

impl OwnedImposedBullets {
    pub(super) const fn proof(&self) -> ImposedBullets<'_> {
        ImposedBullets { authority: &self.0 }
    }
    pub(super) fn restore_and_verify(
        self,
        chat: &mut ChatFile,
    ) -> Result<KeptBulletsHeld, KeptBulletError> {
        self.0.restore_and_verify(chat)
    }
}

/// The decision reason for one kept utterance, or `None` when nothing needs
/// saying (a positive-extent bullet whose words already fitted).
enum KeptFitAssessment {
    SingleEdgeTrims(String),
    ReviewRequired(String),
}

impl KeptFitAssessment {
    fn from_cuts(kept: KeptBullet, fit: &KeptFitCuts) -> Option<Self> {
        let mut reason = String::new();
        let two_edge_trims = fit.review_count();
        let clamped = fit.edits();
        match kept.0 {
            Kept::Extent { start_ms, end_ms } => {
                if clamped.trimmed.is_empty() && clamped.dropped.is_empty() {
                    return None;
                }
                let _ = write!(reason, "kept_main_bullet={start_ms}_{end_ms}");
            }
            // An empty bullet always gets a review record.
            Kept::Empty { at_ms } => {
                let _ = write!(reason, "kept_empty_main_bullet={at_ms}_{at_ms}");
            }
        }
        let _ = write!(
            reason,
            " words_trimmed={} words_dropped={} ",
            clamped.trimmed.len(),
            clamped.dropped.len()
        );
        write_dropped(&mut reason, clamped);
        let _ = write!(reason, " cause=word_outside_kept_bullet");
        if two_edge_trims > 0 {
            let _ = write!(reason, " words_trimmed_at_both_edges={two_edge_trims}");
        }
        if matches!(kept.0, Kept::Empty { .. }) || !clamped.dropped.is_empty() || two_edge_trims > 0
        {
            Some(Self::ReviewRequired(reason))
        } else {
            Some(Self::SingleEdgeTrims(reason))
        }
    }

    fn into_record(self, line: usize, speaker: &talkbank_model::SpeakerCode) -> DecisionRecord {
        let (reason, needs_review) = match self {
            Self::SingleEdgeTrims(reason) => (reason, false),
            Self::ReviewRequired(reason) => (reason, true),
        };
        DecisionRecord::new_and_trace(
            line,
            speaker.as_str().to_owned(),
            DecisionStrategy::Fa(FaStrategy::WordsClampedToKeptBullet),
            reason,
            needs_review,
        )
    }
}

/// The decision reason for one kept absence whose words the aligner had
/// timed, or `None` when none was timed.
fn absence_reason(untimed: &ClampedWordCounts) -> Option<String> {
    if untimed.dropped.is_empty() {
        return None;
    }
    let mut reason = format!(
        "kept_absent_main_bullet words_untimed={} ",
        untimed.dropped.len()
    );
    write_dropped(&mut reason, untimed);
    let _ = write!(reason, " cause=utterance_given_no_bullet");
    Some(reason)
}

/// `dropped=[tier:word:start_end,...]`, the one spelling both reasons use for
/// where each word had been placed before its timing was removed.
fn write_dropped(reason: &mut String, clamped: &ClampedWordCounts) {
    reason.push_str("dropped=[");
    for (i, dropped) in clamped.dropped.iter().enumerate() {
        let tier = match dropped.tier {
            WordTier::MainTier => "main",
            WordTier::Wor => "wor",
        };
        let separator = if i == 0 { "" } else { "," };
        let _ = write!(
            reason,
            "{separator}{tier}:{}:{}_{}",
            dropped.word_index, dropped.measured.start_ms, dropped.measured.end_ms
        );
    }
    reason.push(']');
}

/// What [`MainBulletAuthority::impose`] did, consumed by `then_finalize`.
#[must_use = "the proof gates repair and monotonicity; the cuts must reach the %wor plan"]
pub(super) struct Imposition<'a> {
    proof: ImposedBullets<'a>,
    cuts: KeptWordCuts,
    records: Vec<DecisionRecord>,
}

impl<'a> Imposition<'a> {
    /// The proof, the `%wor` rewrites, and the decision records.
    pub(super) fn into_parts(self) -> (ImposedBullets<'a>, KeptWordCuts, Vec<DecisionRecord>) {
        (self.proof, self.cuts, self.records)
    }
}

/// Numeric word edits produced while fitting timing to the submitted bullets.
/// The same owner supplies the rewrite targets and the debug evidence.
#[derive(Default)]
#[must_use = "kept-bullet word edits must reach the %wor plan and evidence"]
pub(crate) struct KeptWordCuts(Vec<KeptUtteranceCut>);

struct KeptUtteranceCut {
    utterance: UtteranceIdx,
    bound: KeptFitBoundTrace,
    fit: LocatedKeptFit,
}

impl From<KeptBullet> for KeptFitBoundTrace {
    fn from(kept: KeptBullet) -> Self {
        match kept.0 {
            Kept::Extent { start_ms, end_ms } => Self::Extent { start_ms, end_ms },
            Kept::Empty { at_ms } => Self::Empty { at_ms },
        }
    }
}

impl KeptWordCuts {
    pub(super) fn apply_boundary_edits(&self, origins: &mut WorkingBoundaryOrigins) {
        for fit in &self.0 {
            origins.edits(
                fit.utterance,
                BoundaryStage::KeptBulletFit,
                &fit.fit.edits().trimmed,
                &fit.fit.edits().dropped,
            );
        }
    }

    fn record(
        &mut self,
        index: UtteranceIdx,
        utterance: &Utterance,
        bound: KeptFitBoundTrace,
        fit: KeptFitCuts,
    ) {
        let cuts = fit.edits();
        if !cuts.trimmed.is_empty() || !cuts.dropped.is_empty() {
            self.0.push(KeptUtteranceCut {
                utterance: index,
                bound,
                fit: fit.locate(utterance),
            });
        }
    }

    /// Attribute a fit drop only after resolving its source to a final,
    /// required and still-untimed word-tier slot at the same utterance.
    pub(crate) fn unresolved_removal(
        &self,
        final_slots: crate::fa::FinalUntimedSlots<'_>,
    ) -> Option<WordTimingRemovalTrace> {
        let (index, utterance, missing) = final_slots.into_parts();
        let found = self
            .0
            .binary_search_by_key(&index, |edit| edit.utterance)
            .ok()?;
        let edit = &self.0[found];
        let measured = edit.fit.unresolved_drops(utterance, missing);
        (!measured.is_empty()).then_some(WordTimingRemovalTrace {
            effect: RemovalEffectTrace::KeptBulletFit { bound: edit.bound },
            measured,
        })
    }

    /// Existing `%wor`-only edits already took effect in place.
    pub(super) fn main_tier_utterances(&self) -> impl Iterator<Item = UtteranceIdx> + '_ {
        self.0
            .iter()
            .filter(|edit| edit.fit.edits().cut_main_tier())
            .map(|edit| edit.utterance)
    }

    pub(crate) fn debug_evidence<'a>(
        &'a self,
        output: Option<&'a crate::pipeline::post_validate::StampedAlignOutput>,
    ) -> Option<impl serde::Serialize + 'a> {
        use crate::types::traces::{DroppedWordTimingTrace, TrimmedWordTimingTrace};

        #[derive(serde::Serialize)]
        struct Evidence<'a> {
            schema_version: u8,
            utterances: Vec<Edit<'a>>,
        }

        #[derive(serde::Serialize)]
        struct Edit<'a> {
            utterance: usize,
            bound: &'a KeptFitBoundTrace,
            trimmed: Vec<Trim>,
            dropped: Vec<DroppedWordTimingTrace>,
        }

        #[derive(serde::Serialize)]
        struct Trim {
            #[serde(flatten)]
            edit: TrimmedWordTimingTrace,
            #[serde(skip_serializing_if = "Option::is_none")]
            review: Option<KeptFitReviewTrace>,
        }

        (!self.0.is_empty()).then(|| {
            let mut output = output
                .into_iter()
                .flat_map(|output| output.document().utterances())
                .enumerate()
                .peekable();
            let utterances = self
                .0
                .iter()
                .map(|edit| {
                    let ordinal = edit.utterance.raw();
                    let final_utterance = if edit.fit.needs_output() {
                        while output.peek().is_some_and(|(index, _)| *index < ordinal) {
                            output.next();
                        }
                        output
                            .next_if(|(index, _)| *index == ordinal)
                            .map(|(_, utterance)| utterance)
                    } else {
                        None
                    };
                    let mut reviews = edit.fit.written(final_utterance).peekable();
                    Edit {
                        utterance: ordinal,
                        bound: &edit.bound,
                        trimmed: edit
                            .fit
                            .edits()
                            .trimmed
                            .iter()
                            .enumerate()
                            .map(|(index, timing)| Trim {
                                edit: timing.into(),
                                review: reviews
                                    .next_if(|(at, _)| *at == index)
                                    .map(|(_, review)| review),
                            })
                            .collect(),
                        dropped: edit.fit.edits().dropped.iter().map(Into::into).collect(),
                    }
                })
                .collect();
            Evidence {
                schema_version: 1,
                utterances,
            }
        })
    }
}

/// Proof that [`MainBulletAuthority::impose`] ran: every kept bullet was put
/// back and its words fitted. Required by bullet repair and monotonicity.
///
/// The private field is what makes it a proof: the only constructors are
/// `impose` and, for the test-only derive entry points, [`Self::deriving`].
#[derive(Clone, Copy)]
pub(super) struct ImposedBullets<'a> {
    authority: &'a MainBulletAuthority,
}

impl ImposedBullets<'_> {
    /// What a phase may do to this utterance's bullet, checked against the
    /// LIVE bullet: a kept bullet that is no longer the given one is an error
    /// here, at the first phase to see it.
    ///
    /// Only an utterance with a live bullet is asked about, so a kept absence
    /// here has gained one, which is [`KeptBulletError::GainedBullet`].
    pub(super) fn mutability(
        &self,
        utterance_idx: UtteranceIdx,
        live: &Bullet,
    ) -> Result<BulletMutability, KeptBulletError> {
        match self.authority.slot(utterance_idx)? {
            None | Some(GivenSlot::Unbulleted) => Ok(BulletMutability::Revisable),
            Some(GivenSlot::KeptAbsent) => Err(KeptBulletError::gained(utterance_idx, live)),
            // No bullet until `restore_off_record`, after every phase that asks.
            Some(GivenSlot::OffRecord(_)) => Err(KeptBulletError::off_record(utterance_idx, live)),
            Some(GivenSlot::Kept(kept)) => {
                if kept.is_live(Some(live)) {
                    Ok(BulletMutability::ReadOnly(kept))
                } else {
                    Err(KeptBulletError::drifted(utterance_idx, kept, Some(live)))
                }
            }
        }
    }
}

#[cfg(test)]
static DERIVE_FROM_WORDS: MainBulletAuthority = MainBulletAuthority::DeriveFromWords;

#[cfg(test)]
impl ImposedBullets<'static> {
    /// The proof under the default policy, for the test-only derive entry
    /// points. Imposing nothing is all `impose` does under that policy.
    pub(super) fn deriving() -> Self {
        Self {
            authority: &DERIVE_FROM_WORDS,
        }
    }
}

/// Proof, carried by `FaFinalized`, that every kept bullet held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeptBulletsHeld(HeldBullets);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeldBullets {
    /// The run kept no bullets (the default policy).
    NoneKept,
    /// Every given bullet, this many, is exactly the one written, and every
    /// kept absence, this many, is still without one.
    AllHeld { kept: usize, kept_absent: usize },
}

impl KeptBulletsHeld {
    /// How many given bullets were verified unchanged (0 under the default).
    #[must_use]
    pub const fn kept(self) -> usize {
        match self.0 {
            HeldBullets::NoneKept => 0,
            HeldBullets::AllHeld { kept, .. } => kept,
        }
    }

    /// How many kept absences were verified still without a bullet (0 unless
    /// `exact`).
    #[must_use]
    pub const fn kept_absent(self) -> usize {
        match self.0 {
            HeldBullets::NoneKept => 0,
            HeldBullets::AllHeld { kept_absent, .. } => kept_absent,
        }
    }
}

/// A projection policy together with the bullets its main-bullet choice binds.
///
/// Every projection entry point takes this, so a phase cannot consult a
/// policy without the bullets it refers to. Not `Clone`: one binding is spent
/// by one finalization.
#[derive(Debug)]
pub struct FaProjection {
    policy: FaProjectionPolicy,
    main_bullets: MainBulletAuthority,
    boundary_evidence: BoundaryEvidencePolicy,
}

impl FaProjection {
    /// Pair a projection policy with the authority bound at the parse.
    #[must_use]
    pub const fn new(policy: FaProjectionPolicy, main_bullets: MainBulletAuthority) -> Self {
        Self {
            policy,
            main_bullets,
            boundary_evidence: BoundaryEvidencePolicy::Retain,
        }
    }

    pub(crate) const fn with_boundary_evidence(mut self, policy: BoundaryEvidencePolicy) -> Self {
        self.boundary_evidence = policy;
        self
    }

    /// The bound bullets, for a pre-grouping pass that must label what it
    /// does to a kept bullet (narrow-bullet rescue).
    pub(crate) const fn main_bullets(&self) -> &MainBulletAuthority {
        &self.main_bullets
    }

    /// Split into the policy and the bullet authority, for `FaApplied`.
    pub(super) fn into_parts(
        self,
    ) -> (
        FaProjectionPolicy,
        MainBulletAuthority,
        BoundaryEvidencePolicy,
    ) {
        (self.policy, self.main_bullets, self.boundary_evidence)
    }
}
