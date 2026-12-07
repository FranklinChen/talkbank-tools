//! The source-to-word projection for fresh Whisper overlap reviews.

use std::collections::BTreeMap;

use batchalign_transform::asr_postprocess::{
    PreparedMonologueChunk, PreparedTokenAddress, PreparedTokenAncestry, ResponseTokenOrdinal,
    RetainedWindowObservation, SeamAmbiguity, WindowObservationAddress, WindowOrdinal,
};
use serde::Serialize;
use talkbank_model::model::NonEmptyVec;

use super::MainWordCoordinate;

/// The observed seams and the exact prepared descendants of their response
/// tokens. Owns the sparse links as the chunks go through speaker projection
/// and CHAT assembly.
pub(crate) struct PreparedWindowSeams {
    observations: Vec<SeamAmbiguity>,
    response_sources: BTreeMap<PreparedTokenAddress, Box<[ResponseTokenOrdinal]>>,
}

impl PreparedWindowSeams {
    /// Assign the same prepared addresses used by the donor's word ancestry,
    /// moving any transient response addresses into the seam evidence.
    pub(crate) fn assign_prepared_addresses(
        chunks: &mut [PreparedMonologueChunk],
        observations: Vec<SeamAmbiguity>,
    ) -> Option<Self> {
        let mut response_sources = BTreeMap::new();
        for (chunk, prepared) in chunks.iter_mut().enumerate() {
            for (word, token) in prepared.words.iter_mut().enumerate() {
                let address = PreparedTokenAddress::new(chunk, word);
                let earlier = std::mem::replace(
                    &mut token.ancestry,
                    PreparedTokenAncestry::original(address),
                );
                let response_tokens = earlier.into_response_tokens();
                if !response_tokens.is_empty() {
                    response_sources.insert(address, response_tokens);
                }
            }
        }
        (!observations.is_empty()).then_some(Self {
            observations,
            response_sources,
        })
    }

    pub(super) fn project(self) -> SeamProjection {
        SeamProjection {
            source: self,
            written: BTreeMap::new(),
        }
    }
}

/// Populated only by the final donor word traversal before the receipt is
/// bound to the render.
pub(super) struct SeamProjection {
    source: PreparedWindowSeams,
    written: BTreeMap<ResponseTokenOrdinal, NonEmptyVec<MainWordCoordinate>>,
}

impl SeamProjection {
    pub(super) fn observe(&mut self, sources: &[PreparedTokenAddress], slot: MainWordCoordinate) {
        for token in sources
            .iter()
            .filter_map(|source| self.source.response_sources.get(source))
            .flat_map(|tokens| tokens.iter().copied())
        {
            self.written
                .entry(token)
                .and_modify(|slots| {
                    if *slots.last() != slot {
                        slots.push(slot);
                    }
                })
                .or_insert_with(|| NonEmptyVec::new(slot, []));
        }
    }

    pub(super) fn finish(self) -> Vec<WrittenWindowSeam> {
        let Self { source, written } = self;
        let project = |observation: RetainedWindowObservation| WrittenObservation {
            observation,
            mapping: match written.get(&observation.response_token()) {
                Some(descendants) => ObservationMapping::WrittenMainWords {
                    descendants: descendants.clone(),
                },
                None => ObservationMapping::NoSurvivingMainWord,
            },
        };

        source
            .observations
            .iter()
            .map(|seam| WrittenWindowSeam {
                seam_ms: seam.seam_ms(),
                support: match seam.observation_support() {
                    Some(support) => WrittenSeamSupport::Tracked {
                        dropped: support.dropped(),
                        selected_anchor: project(support.selected_anchor()),
                        other_compatible: support
                            .other_compatible()
                            .iter()
                            .copied()
                            .map(project)
                            .collect(),
                    },
                    None => WrittenSeamSupport::Unlocalized {
                        dropped_from_window: seam.dropped_from(),
                    },
                },
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct WrittenWindowSeam {
    seam_ms: i64,
    #[serde(flatten)]
    support: WrittenSeamSupport,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "support", rename_all = "snake_case")]
enum WrittenSeamSupport {
    Tracked {
        dropped: WindowObservationAddress,
        selected_anchor: WrittenObservation,
        other_compatible: Vec<WrittenObservation>,
    },
    Unlocalized {
        dropped_from_window: WindowOrdinal,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct WrittenObservation {
    #[serde(flatten)]
    observation: RetainedWindowObservation,
    #[serde(flatten)]
    mapping: ObservationMapping,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "mapping", rename_all = "snake_case")]
enum ObservationMapping {
    WrittenMainWords {
        descendants: NonEmptyVec<MainWordCoordinate>,
    },
    NoSurvivingMainWord,
}
