//! Timing evidence follows the same word slots as numeric projection.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Serialize;
use talkbank_model::UtteranceIdx;
use talkbank_model::model::ChatFile;

use super::orchestrate::{
    KeptBulletYield, MonotonicityEffect, RewrittenWor, TrimmedWordTiming, WordTier,
};
use super::origin::Origin;
use super::word_slots::WorPositions;
use super::{TimeSpan, WordTiming};
use crate::types::traces::OriginTrace;

#[derive(Debug, Clone, Copy)]
pub(crate) enum BoundaryEvidencePolicy {
    Skip,
    Retain,
}

impl BoundaryEvidencePolicy {
    pub(crate) const fn for_debug(enabled: bool) -> Self {
        if enabled { Self::Retain } else { Self::Skip }
    }
}

#[derive(Serialize)]
pub(super) struct RetryWindowEvidence {
    pub(super) start_ms: u64,
    pub(super) end_ms: u64,
    pub(super) answer_source: String,
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum BoundaryStage {
    KeptBulletFit,
    BulletRepair,
    Ordering,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum BoundaryOrigin {
    Captured {
        #[serde(serialize_with = "serialize_origin")]
        origin: Origin,
    },
    Unrecorded,
    Adjusted {
        stage: BoundaryStage,
        original_ms: u64,
        was: Box<Self>,
    },
}

fn serialize_origin<S: serde::Serializer>(
    origin: &Origin,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    OriginTrace::from(origin).serialize(serializer)
}

impl BoundaryOrigin {
    fn adjust(&mut self, stage: BoundaryStage, original_ms: u64) {
        let was = std::mem::replace(self, Self::Unrecorded);
        *self = Self::Adjusted {
            stage,
            original_ms,
            was: Box::new(was),
        };
    }
}

#[derive(Serialize)]
pub(crate) struct BoundaryPair {
    #[serde(skip)]
    span: TimeSpan,
    start: BoundaryOrigin,
    end: BoundaryOrigin,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_retry"
    )]
    retry: Option<Arc<RetryWindowEvidence>>,
}

fn serialize_retry<S: serde::Serializer>(
    retry: &Option<Arc<RetryWindowEvidence>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    retry.as_deref().serialize(serializer)
}

pub(crate) type WordOrigins = BTreeMap<usize, BoundaryPair>;

#[derive(Default)]
struct UtteranceOrigins {
    main: WordOrigins,
    wor: WordOrigins,
}

impl UtteranceOrigins {
    fn tier(&mut self, tier: WordTier) -> &mut WordOrigins {
        match tier {
            WordTier::MainTier => &mut self.main,
            WordTier::Wor => &mut self.wor,
        }
    }
}

/// Evidence can be changed only while the CHAT words are still working slots.
pub(super) struct WorkingBoundaryOrigins(Option<BTreeMap<UtteranceIdx, UtteranceOrigins>>);

impl WorkingBoundaryOrigins {
    pub(super) fn new(policy: BoundaryEvidencePolicy) -> Self {
        Self(match policy {
            BoundaryEvidencePolicy::Skip => None,
            BoundaryEvidencePolicy::Retain => Some(BTreeMap::new()),
        })
    }

    pub(super) const fn is_retained(&self) -> bool {
        self.0.is_some()
    }

    pub(super) fn insert(
        &mut self,
        utterance: UtteranceIdx,
        ordinal: usize,
        timing: WordTiming,
        retry: Option<Arc<RetryWindowEvidence>>,
    ) {
        if let Some(evidence) = &mut self.0 {
            evidence.entry(utterance).or_default().main.insert(
                ordinal,
                BoundaryPair {
                    span: timing.span,
                    start: BoundaryOrigin::Captured {
                        origin: timing.start_origin,
                    },
                    end: BoundaryOrigin::Captured {
                        origin: timing.end_origin,
                    },
                    retry,
                },
            );
        }
    }

    pub(super) fn edits(
        &mut self,
        index: UtteranceIdx,
        stage: BoundaryStage,
        trimmed: &[TrimmedWordTiming],
        dropped: &[super::DroppedWordTiming],
    ) {
        let Some(evidence) = &mut self.0 else {
            return;
        };
        for trim in trimmed {
            let words = evidence.entry(index).or_default().tier(trim.tier);
            // Edits have their own occurrence coordinates. Check the preceding
            // extent as continuity evidence before retaining a previous origin.
            let old = words
                .remove(&trim.word_index)
                .filter(|old| old.span == trim.measured);
            let mut pair = old.unwrap_or(BoundaryPair {
                span: trim.measured,
                start: BoundaryOrigin::Unrecorded,
                end: BoundaryOrigin::Unrecorded,
                retry: None,
            });
            if trim.measured.start_ms != trim.kept.start_ms {
                pair.start.adjust(stage, trim.measured.start_ms);
            }
            if trim.measured.end_ms != trim.kept.end_ms {
                pair.end.adjust(stage, trim.measured.end_ms);
            }
            pair.span = trim.kept;
            words.insert(trim.word_index, pair);
        }
        if let Some(utterance) = evidence.get_mut(&index) {
            for drop in dropped {
                utterance.tier(drop.tier).remove(&drop.word_index);
            }
        }
    }

    pub(super) fn withdraw(&mut self, index: UtteranceIdx) {
        if let Some(evidence) = &mut self.0 {
            evidence.remove(&index);
        }
    }

    pub(super) fn apply_ordering(&mut self, effects: &[MonotonicityEffect]) {
        if self.0.is_none() {
            return;
        }
        for effect in effects {
            match effect {
                MonotonicityEffect::StartRegressionRaised {
                    utterance_idx,
                    words_trimmed,
                    words_dropped,
                    ..
                }
                | MonotonicityEffect::YieldedToKeptBullet {
                    utterance_idx,
                    outcome:
                        KeptBulletYield::StartMoved {
                            words_trimmed,
                            words_dropped,
                            ..
                        },
                    ..
                }
                | MonotonicityEffect::EndClampedInterleavedWords {
                    edge: super::OverlapEdge { utterance_idx, .. },
                    words_trimmed,
                    words_dropped,
                    ..
                } => {
                    self.edits(
                        *utterance_idx,
                        BoundaryStage::Ordering,
                        words_trimmed,
                        words_dropped,
                    );
                }
                MonotonicityEffect::StartRegressionStripped { utterance_idx, .. }
                | MonotonicityEffect::StartAheadStripped { utterance_idx, .. }
                | MonotonicityEffect::ZeroDurationClampStripped { utterance_idx, .. }
                | MonotonicityEffect::YieldedToKeptBullet {
                    utterance_idx,
                    outcome: KeptBulletYield::Stripped { .. },
                    ..
                } => self.withdraw(*utterance_idx),
                MonotonicityEffect::EndClampedCoverageOnly { .. }
                | MonotonicityEffect::EndClampedBoundaryFromWords { .. } => (),
            }
        }
    }

    /// A generated word tier takes its origin from the corresponding main
    /// word. An existing tier can only retain edits made to that tier itself.
    pub(super) fn bind_written(
        self,
        file: &ChatFile,
        rewritten: &RewrittenWor,
    ) -> WrittenBoundaryOrigins {
        let Some(mut evidence) = self.0 else {
            return WrittenBoundaryOrigins::default();
        };
        let mut written = BTreeMap::new();
        for (_, index, utterance) in super::utterances_indexed(file) {
            if evidence.is_empty() {
                break;
            }
            let Some(mut origins) = evidence.remove(&index) else {
                continue;
            };
            let slots = if rewritten.contains(index) {
                if origins.main.is_empty() {
                    continue;
                }
                let Some(positions) = WorPositions::of(utterance) else {
                    continue;
                };
                positions
                    .written_main_ordinals()
                    .filter_map(|(word, leaf)| origins.main.remove(&leaf).map(|pair| (word, pair)))
                    .collect()
            } else {
                origins.wor
            };
            if !slots.is_empty() {
                written.insert(index, slots);
            }
        }
        WrittenBoundaryOrigins(Some(written))
    }
}

/// The working coordinates cannot leave the writer. Only corroborated
/// output coordinates and their accompanying extent reach publication.
#[derive(Default)]
pub(crate) struct WrittenBoundaryOrigins(Option<BTreeMap<UtteranceIdx, WordOrigins>>);

impl WrittenBoundaryOrigins {
    pub(crate) const fn is_retained(&self) -> bool {
        self.0.is_some()
    }

    pub(crate) fn slots(&self, utterance: UtteranceIdx) -> Option<&WordOrigins> {
        self.0.as_ref()?.get(&utterance)
    }
}

impl BoundaryPair {
    pub(crate) fn matches_written(&self, start_ms: u64, end_ms: u64) -> bool {
        self.span == TimeSpan::new(start_ms, end_ms)
    }
}
