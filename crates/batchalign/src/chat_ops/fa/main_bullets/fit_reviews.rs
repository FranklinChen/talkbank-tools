//! Carry kept-bullet edits through source and final word-tier coordinates.

use std::collections::BTreeMap;

use serde::Serialize;
use talkbank_model::WordIdx;
use talkbank_model::model::Utterance;

use super::ClampedWordCounts;
use crate::chat_ops::fa::WordTier;
use crate::chat_ops::fa::word_slots::{MainLeaf, WorPositions, main_leaves};
use crate::types::traces::DroppedWordTimingTrace;

/// The fit owns the cuts and the classification of its own reviewed edits.
/// Classification cannot be reused with another population of cuts.
pub(super) struct KeptFitCuts {
    edits: ClampedWordCounts,
    reviewed: Vec<usize>,
}

impl KeptFitCuts {
    pub(super) fn classify(edits: ClampedWordCounts) -> Self {
        let reviewed = edits
            .trimmed
            .iter()
            .enumerate()
            .filter_map(|(index, edit)| {
                (edit.measured.start_ms < edit.kept.start_ms
                    && edit.kept.end_ms < edit.measured.end_ms)
                    .then_some(index)
            })
            .collect();
        Self { edits, reviewed }
    }

    pub(super) const fn edits(&self) -> &ClampedWordCounts {
        &self.edits
    }

    pub(super) fn review_count(&self) -> usize {
        self.reviewed.len()
    }

    pub(super) fn locate(self, utterance: &Utterance) -> LocatedKeptFit {
        let mut fit = LocatedKeptFit {
            edits: self.edits,
            reviews: Vec::new(),
            drops: Vec::new(),
        };
        if self.reviewed.is_empty() && fit.edits.dropped.is_empty() {
            return fit;
        }

        let leaves = main_leaves(utterance);
        let needs_wor = self
            .reviewed
            .iter()
            .any(|&index| fit.edits.trimmed[index].tier == WordTier::Wor)
            || fit
                .edits
                .dropped
                .iter()
                .any(|drop| drop.tier == WordTier::Wor);
        let wor = if needs_wor {
            WorPositions::for_leaves(utterance, &leaves)
        } else {
            None
        };
        let source_for = |tier, word_index: usize| match tier {
            WordTier::MainTier => leaves.get(word_index).map(|word| MainLeaf {
                ordinal: word_index,
                location: word.location,
            }),
            WordTier::Wor => wor.as_ref()?.main_at(word_index),
        };
        fit.reviews = self
            .reviewed
            .into_iter()
            .map(|index| {
                let edit = &fit.edits.trimmed[index];
                (index, source_for(edit.tier, edit.word_index))
            })
            .collect();
        fit.drops = fit
            .edits
            .dropped
            .iter()
            .enumerate()
            .filter_map(|(index, edit)| Some((index, source_for(edit.tier, edit.word_index)?)))
            .collect();
        fit
    }
}

/// Fit edits paired with the main leaves that actually supplied them.
/// Both reporting paths consume this same source correspondence.
pub(super) struct LocatedKeptFit {
    edits: ClampedWordCounts,
    reviews: Vec<(usize, Option<MainLeaf>)>,
    drops: Vec<(usize, MainLeaf)>,
}

#[derive(Serialize)]
pub(super) struct KeptFitReviewTrace {
    // Null means that the edit was observed but could not be linked to a
    // corroborated slot on the written tier.
    written_wor_word_index: Option<usize>,
}

impl LocatedKeptFit {
    pub(super) const fn edits(&self) -> &ClampedWordCounts {
        &self.edits
    }

    pub(super) fn unresolved_drops(
        &self,
        utterance: &Utterance,
        missing: &[WordIdx],
    ) -> Vec<DroppedWordTimingTrace> {
        if self.drops.is_empty() {
            return Vec::new();
        }
        let Some(positions) = WorPositions::of(utterance) else {
            return Vec::new();
        };
        let mut removed = BTreeMap::new();
        for &(index, source) in &self.drops {
            let Some(slot) = positions.required_at(source) else {
                continue;
            };
            if missing.binary_search(&slot).is_ok() {
                // Main-tier edits come first in the clamp ledger. If both
                // copies supplied a drop, prefer the recorded word-tier
                // interval and report this missing word once.
                removed.insert(slot, &self.edits.dropped[index]);
            }
        }
        removed.into_values().map(Into::into).collect()
    }

    pub(super) fn needs_output(&self) -> bool {
        self.reviews.iter().any(|(_, leaf)| leaf.is_some())
    }

    pub(super) fn written(
        &self,
        output: Option<&Utterance>,
    ) -> impl Iterator<Item = (usize, KeptFitReviewTrace)> + '_ {
        let positions = output.and_then(WorPositions::of);
        self.reviews.iter().map(move |&(index, source)| {
            (
                index,
                KeptFitReviewTrace {
                    written_wor_word_index: source
                        .and_then(|source| positions.as_ref()?.written_at(source)),
                },
            )
        })
    }
}
