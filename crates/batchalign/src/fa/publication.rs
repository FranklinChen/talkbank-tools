//! The final CHAT document and its run evidence have one publication owner.

use std::borrow::Cow;
use std::sync::Arc;

use batchalign_transform::AdmittedSourceChat;

use super::completion::{DurableFaTimingCensus, FaCompletion, FinalFaOutput};
use super::input::{ActiveInputSnapshots, RetainedUtrPass};
use crate::api::{LanguageCode3, ReleasedCommand};
use crate::chat_ops::fa::KeptWordCuts;
use crate::error::ServerError;
use crate::pipeline::post_validate::{
    AppliedAlignOutput, Exclusion, PostValidated, Shortfall, StampedAlignOutput,
};
use crate::provenance::{AlignTiming, align_provenance};
use crate::types::results::{FaExecutionEvidence, FaRunEvidence};
use crate::types::traces::FaTimelineTrace;

/// Construction and completion have been admitted, or the original source
/// is held with unchanged-byte authority. This phase cannot mint a receipt.
pub(crate) struct AdmittedFaResult(FinalFaOutput<AdmittedFaDocument>);

enum AdmittedFaDocument {
    Preserved(AdmittedSourceChat<'static>),
    Aligned {
        document: AppliedAlignOutput,
        inputs: ActiveInputSnapshots,
    },
}

impl AdmittedFaResult {
    pub(super) fn preserve(source: AdmittedSourceChat<'_>, evidence: FaRunEvidence) -> Self {
        Self(FinalFaOutput {
            output: AlignedOutput::unchanged(AdmittedFaDocument::Preserved(source.into_owned())),
            evidence,
        })
    }

    pub(super) fn applied(completion: FaCompletion, inputs: ActiveInputSnapshots) -> Self {
        // Keep the completed report, dropping its working account before the
        // result crosses into publication. Both routes share one evidence slot.
        let FinalFaOutput { output, evidence } = completion.into_output();
        Self(FinalFaOutput {
            output: output
                .map_document(|document| AdmittedFaDocument::Aligned { document, inputs }),
            evidence,
        })
    }

    /// Finalize the exact admitted result. Its execution and compared inputs
    /// determine the claims in the stamp, and the same observed recovery
    /// supplies the stamp and completion shortfalls. Pass-through uses its
    /// original admitted bytes without constructing a stamp.
    pub(crate) fn stamp(self, language: &LanguageCode3) -> Result<StampedFaResult, ServerError> {
        let FinalFaOutput {
            output:
                AlignedOutput {
                    document,
                    mut shortfalls,
                    exclusions,
                },
            evidence,
        } = self.0;
        let document = match document {
            AdmittedFaDocument::Preserved(source) => FinalFaDocument::Preserved(source),
            AdmittedFaDocument::Aligned { document, inputs } => {
                let timing = match &evidence.execution {
                    FaExecutionEvidence::TranscriptOnly => AlignTiming::RefreshedFromWor,
                    FaExecutionEvidence::WithRecording(recording) => {
                        let recovery = recording.recovery.contribution();
                        shortfalls.extend(recovery.shortfalls());
                        AlignTiming::WithRecording {
                            engine: &recording.cache_namespace,
                            utr: recovery,
                            incremental: inputs.compared_prior().is_some(),
                        }
                    }
                };
                let stamp = align_provenance(language, timing, inputs.main_bullet_policy());
                FinalFaDocument::Aligned {
                    document: document.stamp(&stamp)?,
                    inputs,
                }
            }
        };
        Ok(StampedFaResult(FinalFaOutput {
            output: AlignedOutput {
                document,
                shortfalls,
                exclusions,
            },
            evidence,
        }))
    }

    #[cfg(test)]
    fn into_unstamped(self) -> FinalFaOutput<PostValidated> {
        let FinalFaOutput { output, evidence } = self.0;
        FinalFaOutput {
            output: output.map_document(|document| match document {
                AdmittedFaDocument::Preserved(source) => {
                    PostValidated::pass_through(source, ReleasedCommand::Align)
                }
                AdmittedFaDocument::Aligned { document, .. } => document.into_writable(),
            }),
            evidence,
        }
    }

    #[cfg(test)]
    pub(crate) fn into_document(self) -> AlignedOutput {
        self.into_unstamped().output
    }

    #[cfg(test)]
    pub(crate) fn into_document_and_timeline(self) -> (AlignedOutput, FaTimelineTrace) {
        let (output, timeline, _) = self.into_document_timeline_and_recovery();
        (output, timeline)
    }

    #[cfg(test)]
    pub(crate) fn into_document_timeline_and_recovery(
        self,
    ) -> (AlignedOutput, FaTimelineTrace, Vec<Arc<RetainedUtrPass>>) {
        let FinalFaOutput {
            output,
            mut evidence,
        } = self.into_unstamped();
        let recovery = evidence.take_recovery();
        (output, evidence.into_timeline_trace(), recovery)
    }
}

/// Bytes and input snapshots from the same route. An applied document can
/// only supply its admitted timing census, even when debug output is enabled.
enum FinalFaDocument {
    Preserved(AdmittedSourceChat<'static>),
    Aligned {
        document: StampedAlignOutput,
        inputs: ActiveInputSnapshots,
    },
}

impl FinalFaDocument {
    fn as_str(&self) -> &str {
        match self {
            Self::Preserved(source) => source.source(),
            Self::Aligned { document, .. } => document.as_str(),
        }
    }

    fn into_writable(self) -> PostValidated {
        match self {
            Self::Preserved(source) => PostValidated::pass_through(source, ReleasedCommand::Align),
            Self::Aligned { document, .. } => document.into_writable(),
        }
    }
}

/// The admitted document with the two reporting channels that leave with it.
pub(crate) struct AlignedOutput<D = PostValidated> {
    pub(crate) document: D,
    pub(crate) shortfalls: Vec<Shortfall>,
    pub(crate) exclusions: Vec<Exclusion>,
}

impl<D> AlignedOutput<D> {
    fn unchanged(document: D) -> Self {
        Self {
            document,
            shortfalls: Vec::new(),
            exclusions: Vec::new(),
        }
    }

    fn map_document<E>(self, map: impl FnOnce(D) -> E) -> AlignedOutput<E> {
        AlignedOutput {
            document: map(self.document),
            shortfalls: self.shortfalls,
            exclusions: self.exclusions,
        }
    }
}

pub(crate) struct StampedFaResult(FinalFaOutput<FinalFaDocument>);

impl StampedFaResult {
    pub(crate) fn into_document(self) -> AlignedOutput {
        self.0.output.map_document(FinalFaDocument::into_writable)
    }

    pub(crate) fn retain_evidence(self) -> RetainedFaOutput {
        let FinalFaOutput {
            output,
            mut evidence,
        } = self.0;
        let recovery = evidence.take_recovery();
        let kept_word_cuts = std::mem::take(&mut evidence.kept_word_cuts);
        let boundary_origins = std::mem::take(&mut evidence.boundary_origins);
        RetainedFaOutput {
            output,
            timeline: evidence.into_timeline_trace(),
            recovery,
            kept_word_cuts,
            boundary_origins,
        }
    }
}

/// Both debug files are produced from this owner. Turning it into the
/// primary output carries forward any materialized CHAT bytes.
pub(crate) struct RetainedFaOutput {
    output: AlignedOutput<FinalFaDocument>,
    timeline: FaTimelineTrace,
    recovery: Vec<Arc<RetainedUtrPass>>,
    kept_word_cuts: KeptWordCuts,
    boundary_origins: crate::chat_ops::fa::WrittenBoundaryOrigins,
}

impl RetainedFaOutput {
    pub(crate) fn recovery(&self) -> &[Arc<RetainedUtrPass>] {
        &self.recovery
    }

    pub(crate) fn chat_text(&self) -> &str {
        self.output.document.as_str()
    }

    pub(crate) fn into_parts(self) -> (AlignedOutput, FaTimelineTrace, Vec<Arc<RetainedUtrPass>>) {
        (
            self.output.map_document(FinalFaDocument::into_writable),
            self.timeline,
            self.recovery,
        )
    }

    /// Only a debug artifact reads the final timing projection or hashes the
    /// serialized document. The dashboard continues to use the group timeline.
    pub(crate) fn written_evidence(&self) -> impl serde::Serialize + '_ {
        struct Artifact<'a>(&'a RetainedFaOutput);

        impl serde::Serialize for Artifact<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                #[derive(serde::Serialize)]
                struct DebugArtifact<'a, P, K, B> {
                    #[serde(flatten)]
                    timeline: &'a crate::types::traces::FaTimelineTrace,
                    written_timing: WrittenTiming<P>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    prior_wor_adoptions: Option<PriorAdoptions<'a>>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    kept_word_edits: Option<K>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    written_boundary_origins: Option<B>,
                }

                #[derive(serde::Serialize)]
                struct PriorAdoptions<'a> {
                    schema_version: u8,
                    utterances: AdoptedUtterances<'a>,
                }

                #[derive(serde::Serialize)]
                struct PriorAdoption {
                    prior_utterance: usize,
                    submitted_utterance: usize,
                }

                struct AdoptedUtterances<'a>(&'a super::incremental::ComparedPriorWor);

                impl serde::Serialize for AdoptedUtterances<'_> {
                    fn serialize<S: serde::Serializer>(
                        &self,
                        serializer: S,
                    ) -> Result<S::Ok, S::Error> {
                        serializer.collect_seq(self.0.adopted_utterances().map(
                            |(prior, submitted)| PriorAdoption {
                                prior_utterance: prior.raw(),
                                submitted_utterance: submitted.raw(),
                            },
                        ))
                    }
                }

                #[derive(serde::Serialize)]
                struct WrittenTiming<P> {
                    schema_version: u8,
                    chat_blake3: String,
                    input_chat_blake3: String,
                    compared_prior_chat_blake3: Option<String>,
                    writer_build: &'static str,
                    utterances: P,
                }

                let output_digest = blake3::hash(self.0.chat_text().as_bytes());
                let (census, output, input_digest, compared_prior) = match &self.0.output.document {
                    FinalFaDocument::Preserved(source) => (
                        Cow::Owned(DurableFaTimingCensus::of(source.document())),
                        None,
                        output_digest,
                        None,
                    ),
                    FinalFaDocument::Aligned { document, inputs } => (
                        Cow::Borrowed(document.timing_census()),
                        Some(document),
                        inputs.submitted(),
                        inputs.compared_prior(),
                    ),
                };
                DebugArtifact {
                    timeline: &self.0.timeline,
                    written_timing: WrittenTiming {
                        schema_version: 2,
                        chat_blake3: output_digest.to_hex().to_string(),
                        input_chat_blake3: input_digest.to_hex().to_string(),
                        compared_prior_chat_blake3: compared_prior
                            .map(|prior| prior.digest().to_hex().to_string()),
                        writer_build: crate::build_hash(),
                        utterances: census.written_word_timings(),
                    },
                    prior_wor_adoptions: compared_prior.map(|prior| PriorAdoptions {
                        schema_version: 1,
                        utterances: AdoptedUtterances(prior),
                    }),
                    kept_word_edits: self.0.kept_word_cuts.debug_evidence(output),
                    written_boundary_origins: census.boundary_origins(&self.0.boundary_origins),
                }
                .serialize(serializer)
            }
        }

        Artifact(self)
    }
}
