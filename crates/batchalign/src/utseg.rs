//! Server-side utterance segmentation orchestrator.
//!
//! Owns the full CHAT lifecycle for utseg jobs:
//! parse → collect payloads → infer → apply splits → serialize.
//!
//! Python workers receive only `(words, text) → assignments` via the infer protocol
//! pure Stanza constituency parsing with zero CHAT awareness.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::api::LanguageCode3;
use crate::chat_ops::ChatFile;
use crate::types::worker_v2::{
    UtsegAdjacencyPolicyRevisionV2, UtsegBoundaryModelEvidenceV2, UtsegItemResultV2,
    UtsegWordBoundaryEvidenceV2,
};
use crate::worker::artifacts_v2::PreparedArtifactRuntimeV2;
use crate::worker::execute_result_v2::ModelLocality;
use crate::worker::pool::WorkerPool;
use crate::worker::text_request_v2::{PreparedTextRequestIdsV2, build_utseg_request_v2};
use crate::worker::text_result_v2::parse_utseg_result_v2;
use batchalign_transform::utseg::{UtsegBatchItem, apply_utseg_results, collect_utseg_payloads};
use batchalign_transform::utseg_lexical::{GuardedSegmentation, LexicalGuard, RequestLexicalWords};
use batchalign_types::segmentation::UtteranceSegmentation;

/// Thin adapter matching the legacy `fn(&ChatFile) -> Vec<(usize, Item)>`
/// hook signature. The Wave 5 utseg collector returns the richer
/// [`UtsegPayloadCollection`](batchalign_transform::utseg::UtsegPayloadCollection)
/// struct; this wrapper discards the `not_applicable` outcomes so the
/// existing text-pipeline hooks keep compiling. Surfacing the outcomes
/// through the pipeline is future follow-up work; the data is already
/// typed and available to any caller that calls `collect_utseg_payloads`
/// directly.
pub(crate) fn collect_utseg_batch_items(chat_file: &ChatFile) -> Vec<(usize, UtsegBatchItem)> {
    collect_utseg_payloads(chat_file).batch_items
}
use batchalign_transform::utseg_compute;
use tracing::info;

use crate::error::ServerError;
use crate::infer_retry::{Cancellation, dispatch_execute_v2_with_retry};
use crate::pipeline::PipelineServices;
use crate::pipeline::text_infer::{TextBatchHooks, TextPipelineHooks, run_text_batch_pipeline};
use crate::text_batch::{EngineItemFailure, ItemFailure, TextBatchFileInput, TextBatchFileResults};
use crate::utseg_route::ServableUtsegRoute;

/// How admitted utterance-boundary decisions enter the local transform.
///
/// Production honors the worker-declared assignments. Controlled offline
/// experiments can instead rederive assignments from the same retained raw
/// boundary evidence under one closed policy revision.
///
/// A third variant, `ReapplyBoundaryModelPreservingExactRetraces`, suppressed
/// candidate splits inside an exact repetition and was the only route to
/// that guard. The pre-CHAT split now consumes a retrace-analyzed chunk
/// (`RetraceAnalyzedChunk`), which protects every repetition on every policy,
/// so the variant no longer named a behavior of its own and was removed on
/// 2026-11-03.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum UtsegDecisionPolicy {
    /// Apply the worker's admitted assignments unchanged.
    #[default]
    WorkerDeclared,
    /// Reapply a policy to boundary-model raw actions without model inference.
    ReapplyBoundaryModel(UtsegAdjacencyPolicyRevisionV2),
}

/// Which utterance-model passes exist in one transcribe execution.
///
/// A post-CHAT pass cannot exist without an explicit pre-CHAT policy. This
/// makes the historical double pass visible and makes `--no-utseg` genuinely
/// incapable of reaching either model boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TranscribeUtsegExecution {
    Disabled,
    PreChatOnly {
        pre_chat: UtsegDecisionPolicy,
    },
    PreAndPostChat {
        pre_chat: UtsegDecisionPolicy,
        post_chat: UtsegDecisionPolicy,
    },
}

impl TranscribeUtsegExecution {
    pub(crate) const fn production(enabled: bool) -> Self {
        if enabled {
            Self::PreAndPostChat {
                pre_chat: UtsegDecisionPolicy::WorkerDeclared,
                post_chat: UtsegDecisionPolicy::WorkerDeclared,
            }
        } else {
            Self::Disabled
        }
    }

    pub(crate) const fn pre_chat_policy(self) -> Option<UtsegDecisionPolicy> {
        match self {
            Self::Disabled => None,
            Self::PreChatOnly { pre_chat } | Self::PreAndPostChat { pre_chat, .. } => {
                Some(pre_chat)
            }
        }
    }

    pub(crate) const fn post_chat_policy(self) -> Option<UtsegDecisionPolicy> {
        match self {
            Self::Disabled | Self::PreChatOnly { .. } => None,
            Self::PreAndPostChat { post_chat, .. } => Some(post_chat),
        }
    }
}

/// Closed local post-inference policy recorded with every rederived decision.
///
/// Deserializable because a retained evidence artifact records it and the
/// replay reads it back (`crate::utseg_evidence::AdmittedUtsegEvidence`).
/// One variant since the exact-retrace revision moved into the pre-CHAT
/// split itself: the artifact still names the policy that produced its
/// receipt, and a future local policy is a variant here, not a new field.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum LocalUtsegDecisionPolicyRevision {
    AdjacencyOnlyV1,
}

/// Complete receipt for a locally rederived boundary-model decision.
///
/// A receipt claims that one closed local policy, applied to these worker
/// assignments, produced the applicable assignments it travels with. Because it
/// can also be read back from an artifact, that claim is checked wherever a
/// receipt joins a prediction: see [`Self::check_explains`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LocalUtsegDecisionReceipt {
    revision: LocalUtsegDecisionPolicyRevision,
    worker_adjacency_policy_revision: UtsegAdjacencyPolicyRevisionV2,
    local_adjacency_policy_revision: UtsegAdjacencyPolicyRevisionV2,
    worker_assignments: Vec<usize>,
}

impl LocalUtsegDecisionReceipt {
    /// Prove this receipt explains `evidence` and `response`.
    ///
    /// Recomputed, never trusted, and through the same owner that performed the
    /// original reapplication: the worker's declared policy must reproduce the
    /// worker assignments the receipt records, the evidence must declare the
    /// local policy the receipt names (reapplication stamps it there), and
    /// replaying that local policy must reproduce the applicable segmentation.
    /// A receipt describing some other decision therefore cannot travel with
    /// an admitted prediction.
    fn check_explains(
        &self,
        evidence: &UtsegBoundaryModelEvidenceV2,
        segmentation: &UtteranceSegmentation,
    ) -> Result<(), String> {
        if evidence.adjacency_policy_revision != self.local_adjacency_policy_revision {
            return Err(format!(
                "local utterance-boundary receipt names the {:?} adjacency policy, but its \
                 evidence declares {:?}",
                self.local_adjacency_policy_revision, evidence.adjacency_policy_revision
            ));
        }
        if self.worker_assignments.len() != evidence.word_evidence.len() {
            return Err(format!(
                "local utterance-boundary receipt records {} worker assignments for {} \
                 evidence words",
                self.worker_assignments.len(),
                evidence.word_evidence.len()
            ));
        }

        // Reapplication recomputes applied actions from the RAW actions, which
        // it never changes, so replaying the worker's own policy must give the
        // worker's own assignments back.
        let (_, worker_side) = evidence
            .reapply_adjacency_policy(self.worker_adjacency_policy_revision)
            .into_parts();
        if worker_side.assignments() != self.worker_assignments {
            return Err(
                "local utterance-boundary receipt records worker assignments that the worker's \
                 own declared policy does not produce"
                    .to_owned(),
            );
        }

        let (_, applicable) = evidence
            .reapply_adjacency_policy(self.local_adjacency_policy_revision)
            .into_parts();
        if applicable != *segmentation {
            return Err(
                "local utterance-boundary receipt does not reproduce the segmentation it \
                 accompanies"
                    .to_owned(),
            );
        }
        Ok(())
    }
}

/// Complete post-CHAT utseg request whose evidence destination is mandatory.
///
/// Keeping the sink and filename in the same request prevents callers from
/// invoking the observed path with only half of its retention capability.
///
/// `Document` is what is segmented: an admitted document
/// ([`crate::pipeline::post_validate::PostValidated`]), or a diagnosed one
/// whose findings are confined to some utterances
/// ([`crate::pipeline::post_validate::LocalizedDiagnosis`]), whose other
/// utterances are segmented and whose held-out ones are left as they are.
pub(crate) struct EvidenceRetainingUtsegRequest<'a, Document> {
    /// The document to segment.
    pub(crate) document: Document,
    /// The admitted route: the language and the one segmenter it runs.
    pub(crate) route: &'a ServableUtsegRoute,
    pub(crate) services: PipelineServices<'a>,
    pub(crate) decision_policy: UtsegDecisionPolicy,
    pub(crate) evidence_filename: &'a str,
    pub(crate) evidence_sink: &'a crate::utseg_evidence::UtsegEvidenceSink,
    /// The job's cancellation token, when this dispatch has one.
    pub(crate) cancellation: Cancellation<'a>,
}

// ---------------------------------------------------------------------------
// Per-file utseg processing
// ---------------------------------------------------------------------------
//
// The single-file entry point and the workflow trait implementation that
// reached it are gone: every utseg job runs through the batch path (the
// dispatcher hands the gateway one file per call for durability), and
// transcribe reaches the per-file pipeline directly through
// `process_utseg_with_evidence`, which is the only caller that needs it.

/// Process CHAT while durably retaining the exact post-CHAT segmentation
/// evidence requested for a transcribe experiment.
pub(crate) async fn process_utseg_with_evidence(
    request: EvidenceRetainingUtsegRequest<'_, crate::pipeline::post_validate::PostValidated>,
) -> Result<crate::pipeline::post_validate::PostValidated, ServerError> {
    let EvidenceRetainingUtsegRequest {
        document,
        route,
        services,
        decision_policy,
        evidence_filename,
        evidence_sink,
        cancellation,
    } = request;
    run_utseg_impl_observed(
        document,
        route,
        services,
        decision_policy,
        cancellation,
        post_chat_evidence_observer(route.language(), evidence_filename, evidence_sink),
    )
    .await
}

/// Segment every utterance of a diagnosed transcript except the ones its
/// findings are confined to, retaining the evidence exactly as for an
/// admitted one. The result is judged afresh by the producer transition.
pub(crate) async fn process_localized_utseg_with_evidence(
    request: EvidenceRetainingUtsegRequest<'_, crate::pipeline::post_validate::LocalizedDiagnosis>,
) -> Result<crate::pipeline::post_validate::ProducedOutput, ServerError> {
    let EvidenceRetainingUtsegRequest {
        document,
        route,
        services,
        decision_policy,
        evidence_filename,
        evidence_sink,
        cancellation,
    } = request;
    crate::pipeline::text_infer::run_localized_text_pipeline(
        document,
        route.language(),
        services,
        utseg_hooks(split_localized),
        async move |pool, items, _lang| {
            infer_applicable_batch_with_policy(pool, items, route, decision_policy, cancellation)
                .await
        },
        post_chat_evidence_observer(route.language(), evidence_filename, evidence_sink),
    )
    .await
}

/// Retain one file's post-CHAT segmentation evidence where the request said.
fn post_chat_evidence_observer<'a>(
    lang: &'a LanguageCode3,
    evidence_filename: &'a str,
    evidence_sink: &'a crate::utseg_evidence::UtsegEvidenceSink,
) -> impl FnOnce(&[(usize, UtsegBatchItem)], &[ApplicableUtsegPrediction]) -> Result<(), ServerError> + 'a
{
    move |requests, predictions| {
        let crate::utseg_evidence::UtsegEvidenceSink::Enabled(sink) = evidence_sink else {
            return Ok(());
        };
        let trace = crate::utseg_evidence::UtsegEvidenceTrace::from_predictions(
            crate::utseg_evidence::UtsegEvidencePhase::PostChat,
            lang,
            requests,
            predictions,
        )
        .map_err(|error| ServerError::Validation(error.to_string()))?;
        sink
            .write(evidence_filename, &trace)
            .map_err(|error| {
                ServerError::Persistence(format!(
                    "could not retain requested post-CHAT utseg evidence for {evidence_filename}: {error}"
                ))
            })?;
        Ok(())
    }
}

/// Infer once, then optionally rederive assignments from retained raw boundary
/// evidence under a closed local policy.
pub(crate) async fn infer_utseg_predictions_with_policy(
    pool: &WorkerPool,
    route: &ServableUtsegRoute,
    indexed_items: &[(usize, UtsegBatchItem)],
    decision_policy: UtsegDecisionPolicy,
    cancellation: Cancellation<'_>,
) -> Result<Vec<ApplicableUtsegPrediction>, ServerError> {
    let item_results = infer_applicable_batch_with_policy(
        pool,
        indexed_items,
        route,
        decision_policy,
        cancellation,
    )
    .await?;
    crate::text_batch::unwrap_per_item_results("utseg", item_results)
        .map_err(|err| ServerError::Validation(err.to_string()))
}

// ---------------------------------------------------------------------------
// Cross-file batch utseg processing
// ---------------------------------------------------------------------------

/// Process the exact CHAT file and route admitted for this submission.
pub(crate) async fn process_utseg_file(
    submission: crate::execution::text_io::UtsegSubmission<'_>,
    pool: &WorkerPool,
) -> TextBatchFileResults {
    let (file, route, cancellation) = submission.into_parts();
    run_utseg_batch_impl(std::slice::from_ref(&file), route, pool, cancellation).await
}

/// The single-file text-pipeline hooks for utterance segmentation, with the
/// split that suits the input's standing.
fn utseg_hooks<Input, Placement>(
    apply: crate::pipeline::text_infer::ApplyFn<Input, UtteranceSegmentation, Placement>,
) -> TextPipelineHooks<
    UtsegBatchItem,
    UtteranceSegmentation,
    ApplicableUtsegPrediction,
    Input,
    Placement,
> {
    TextPipelineHooks {
        command: crate::api::ReleasedCommand::Utseg,
        collect: collect_utseg_batch_items,
        integrate: integrate_applicable_segmentations,
        apply,
        provenance: crate::provenance::utseg_provenance,
    }
}

async fn run_utseg_impl_observed<Observe>(
    document: crate::pipeline::post_validate::PostValidated,
    route: &ServableUtsegRoute,
    services: PipelineServices<'_>,
    decision_policy: UtsegDecisionPolicy,
    cancellation: Cancellation<'_>,
    observe: Observe,
) -> Result<crate::pipeline::post_validate::PostValidated, ServerError>
where
    Observe:
        FnOnce(&[(usize, UtsegBatchItem)], &[ApplicableUtsegPrediction]) -> Result<(), ServerError>,
{
    crate::pipeline::text_infer::run_admitted_text_pipeline(
        document,
        route.language(),
        services,
        utseg_hooks(split_admitted),
        // The generic pipeline's `infer` signature doesn't carry
        // command-specific state, so capture the admitted route and the
        // cancellation here and bind them onto each `infer_batch` invocation.
        async move |pool, items, _lang| {
            infer_applicable_batch_with_policy(pool, items, route, decision_policy, cancellation)
                .await
        },
        observe,
    )
    .await
}

async fn run_utseg_batch_impl(
    files: &[TextBatchFileInput],
    route: &ServableUtsegRoute,
    pool: &WorkerPool,
    cancellation: Cancellation<'_>,
) -> TextBatchFileResults {
    run_text_batch_pipeline(
        files,
        route.language(),
        pool,
        TextBatchHooks {
            command: crate::api::ReleasedCommand::Utseg,
            collect: collect_utseg_batch_items,
            apply: crate::pipeline::text_infer::TextBatchApply::Split(apply_utseg_predictions),
            provenance: crate::provenance::utseg_provenance,
        },
        // The batch keeps the admitted predictions rather than projecting them
        // to bare responses: the evidence they carry is what names the
        // boundary model in this file's stamp.
        async move |pool, items, _lang| {
            infer_applicable_batch(pool, items, route, cancellation).await
        },
    )
    .await
}

/// Apply one file's applicable predictions.
///
/// `admit_worker_item` has already proved that each prediction is parallel
/// to its request words, and `guard_admitted_batch` has kept its cuts out of
/// lexical words. The source partition is judged separately during
/// application, which can retain an utterance with a refused separator cut.
fn apply_utseg_predictions(
    admitted: talkbank_model::validation::ValidChatFile,
    items: &[(usize, UtsegBatchItem)],
    predictions: &[ApplicableUtsegPrediction],
) -> Result<ChatFile, ServerError> {
    let mut segmentations: HashMap<usize, UtteranceSegmentation> = HashMap::new();
    integrate_applicable_segmentations(&mut segmentations, items, predictions);
    Ok(apply_utseg_document(admitted, &segmentations)?)
}

/// Structural input refusal and producer-header failure keep distinct owners.
#[derive(Debug, thiserror::Error)]
pub(crate) enum UtsegDocumentRefusal {
    #[error(transparent)]
    Partition(#[from] batchalign_transform::utseg::UtsegApplyRefusal),
    #[error("generated header was blank: {0}")]
    GeneratedHeader(#[from] talkbank_model::model::CommentTextError),
}

impl From<UtsegDocumentRefusal> for ServerError {
    fn from(error: UtsegDocumentRefusal) -> Self {
        match error {
            UtsegDocumentRefusal::Partition(error) => Self::UtterancePartition(error),
            UtsegDocumentRefusal::GeneratedHeader(error) => Self::GeneratedHeader(error),
        }
    }
}

/// Split an admitted document as `segmentations` say, consuming it, and
/// record retained cuts and dependent tiers the applied splits could not carry.
pub(crate) fn apply_utseg_document(
    admitted: talkbank_model::validation::ValidChatFile,
    segmentations: &HashMap<usize, UtteranceSegmentation>,
) -> Result<ChatFile, UtsegDocumentRefusal> {
    let (mut chat_file, applied) = apply_utseg_results(admitted, segmentations)?;
    record_partition_review(&mut chat_file, applied)?;
    Ok(chat_file)
}

/// The admitted single-file pipeline's split: the whole document is judged
/// afterwards, so nothing is placed beside it.
fn split_admitted(
    admitted: talkbank_model::validation::ValidChatFile,
    segmentations: &HashMap<usize, UtteranceSegmentation>,
) -> Result<(ChatFile, ()), ServerError> {
    Ok((apply_utseg_document(admitted, segmentations)?, ()))
}

/// The localized pipeline's split: every utterance outside the held-out ones,
/// with where the held-out ones went, which their judgement needs.
pub(crate) fn split_localized(
    localized: crate::pipeline::post_validate::LocalizedDiagnosis,
    segmentations: &HashMap<usize, UtteranceSegmentation>,
) -> Result<(ChatFile, crate::pipeline::post_validate::HeldOutInOutput), ServerError> {
    let (mut file, applied, held_out) = localized.split(segmentations)?;
    record_partition_review(&mut file, applied).map_err(ServerError::GeneratedHeader)?;
    Ok((file, held_out))
}

/// Write the review evidence from the same plan that rebuilt the document.
fn record_partition_review(
    chat_file: &mut ChatFile,
    applied: batchalign_transform::utseg::UtsegApplied,
) -> Result<(), talkbank_model::model::CommentTextError> {
    let batchalign_transform::utseg::UtsegApplied {
        invalidated: losses,
        retained_separator_cuts,
    } = applied;
    if !retained_separator_cuts.is_empty() {
        let descriptions = retained_separator_cuts
            .iter()
            .map(|cut| format!(
                "Utterance segmentation retained input utterance {}. The proposed split strands a separator at content item {} (zero-based).",
                cut.utterance_ordinal() + 1,
                cut.content_index(),
            ))
            .collect::<Vec<_>>();
        let content = talkbank_model::model::CommentContent::try_from_text(descriptions.join(" "))?;
        crate::provenance::CommentSlot::in_preamble(chat_file).insert(content);
    }
    if !losses.is_empty() {
        let descriptions: Vec<_> = losses
            .iter()
            .map(|loss| {
                format!(
                    "input utterance {} %{} ({})",
                    loss.utterance_ordinal() + 1,
                    loss.tier_kind(),
                    loss.reason(),
                )
            })
            .collect();
        let text = format!(
            "Utterance segmentation invalidated dependent tiers: {}. Regenerate analysis if required.",
            descriptions.join("; "),
        );
        let content = talkbank_model::model::CommentContent::try_from_text(text)?;
        crate::provenance::CommentSlot::in_preamble(chat_file).insert(content);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// A worker result whose mutually exclusive payload and parallel-vector
/// invariants have been checked against the exact dispatched request.
///
/// The variants keep evidence-bearing classifier output distinct from
/// unobserved legacy assignments and Stanza constituency output. Callers must
/// therefore make an explicit choice before discarding provenance.
#[derive(Debug, Clone)]
pub(crate) enum AdmittedUtsegPrediction {
    /// The worker's declared segmentation, accompanied by per-word
    /// boundary-model evidence that admission proved it follows from.
    BoundaryModelWorkerDeclared {
        /// The segmentation safe to apply to the request words, with the
        /// terminator the model predicted at each cut.
        segmentation: UtteranceSegmentation,
        /// Model identity and evidence parallel to the request words.
        evidence: UtsegBoundaryModelEvidenceV2,
    },
    /// Boundary-model evidence whose applicable segmentation was locally
    /// rederived under a fully recorded closed policy.
    BoundaryModelLocallyReapplied {
        segmentation: UtteranceSegmentation,
        evidence: UtsegBoundaryModelEvidenceV2,
        receipt: LocalUtsegDecisionReceipt,
    },
    /// Direct assignments from a worker that did not expose model evidence,
    /// so no cut states a terminator.
    UnobservedAssignments {
        /// The segmentation safe to apply to the request words.
        segmentation: UtteranceSegmentation,
    },
    /// Assignments derived from Stanza constituency trees, which state
    /// boundaries and no terminator.
    Constituency {
        /// The segmentation safe to apply to the request words.
        segmentation: UtteranceSegmentation,
    },
}

impl AdmittedUtsegPrediction {
    /// The segmentation the segmenter predicted, parallel to the dispatched
    /// words. Private to this module: what is applied anywhere else is the
    /// guarded segmentation of an [`ApplicableUtsegPrediction`].
    const fn predicted(&self) -> &UtteranceSegmentation {
        match self {
            Self::BoundaryModelWorkerDeclared {
                segmentation,
                evidence: _,
            }
            | Self::BoundaryModelLocallyReapplied {
                segmentation,
                evidence: _,
                receipt: _,
            }
            | Self::UnobservedAssignments { segmentation }
            | Self::Constituency { segmentation } => segmentation,
        }
    }

    /// The boundary model's evidence, for the two sources that carry it.
    pub(crate) const fn boundary_model_evidence(&self) -> Option<&UtsegBoundaryModelEvidenceV2> {
        match self {
            Self::BoundaryModelWorkerDeclared { evidence, .. }
            | Self::BoundaryModelLocallyReapplied { evidence, .. } => Some(evidence),
            Self::UnobservedAssignments { .. } | Self::Constituency { .. } => None,
        }
    }

    /// The boundary model's probability, in millionths, of a cut after
    /// `word`, when the model classified that word.
    fn boundary_probability_micros(&self, word: usize) -> Option<u32> {
        match self.boundary_model_evidence()?.word_evidence.get(word)? {
            UtsegWordBoundaryEvidenceV2::Classified {
                boundary_probability_micros,
                ..
            } => Some(u32::from(*boundary_probability_micros)),
            UtsegWordBoundaryEvidenceV2::NormalizationOmission
            | UtsegWordBoundaryEvidenceV2::ModelShortCircuit => None,
        }
    }

    /// Restate an admitted boundary-model prediction as one whose applicable
    /// assignments were rederived locally, from the receipt retained with it.
    ///
    /// Consumes the admitted value rather than taking its parts, so a receipt
    /// cannot be attached to assignments and evidence that were never admitted,
    /// and the receipt must first prove it explains them
    /// ([`LocalUtsegDecisionReceipt::check_explains`]). A receipt can be
    /// deserialized from an artifact, so this transition treats one as a claim
    /// to check rather than a label to copy.
    pub(crate) fn with_local_decision(
        self,
        receipt: LocalUtsegDecisionReceipt,
    ) -> Result<Self, String> {
        match self {
            Self::BoundaryModelWorkerDeclared {
                segmentation,
                evidence,
            } => {
                receipt.check_explains(&evidence, &segmentation)?;
                Ok(Self::BoundaryModelLocallyReapplied {
                    segmentation,
                    evidence,
                    receipt,
                })
            }
            Self::BoundaryModelLocallyReapplied { .. } => {
                Err("cannot record a second local utterance-boundary decision".to_owned())
            }
            Self::UnobservedAssignments { .. } | Self::Constituency { .. } => Err(
                "a local utterance-boundary decision requires boundary-model evidence".to_owned(),
            ),
        }
    }

    fn apply_decision_policy(self, policy: UtsegDecisionPolicy) -> Result<Self, String> {
        match policy {
            UtsegDecisionPolicy::WorkerDeclared => Ok(self),
            UtsegDecisionPolicy::ReapplyBoundaryModel(policy) => {
                self.locally_reapply_boundary_model(policy)
            }
        }
    }

    fn locally_reapply_boundary_model(
        self,
        policy: UtsegAdjacencyPolicyRevisionV2,
    ) -> Result<Self, String> {
        match self {
            Self::BoundaryModelWorkerDeclared {
                segmentation,
                evidence,
            } => {
                let worker_adjacency_policy_revision = evidence.adjacency_policy_revision;
                let worker_assignments = segmentation.into_assignments();
                let (evidence, segmentation) =
                    evidence.reapply_adjacency_policy(policy).into_parts();
                Ok(Self::BoundaryModelLocallyReapplied {
                    segmentation,
                    evidence,
                    receipt: LocalUtsegDecisionReceipt {
                        revision: LocalUtsegDecisionPolicyRevision::AdjacencyOnlyV1,
                        worker_adjacency_policy_revision,
                        local_adjacency_policy_revision: policy,
                        worker_assignments,
                    },
                })
            }
            Self::BoundaryModelLocallyReapplied { .. } => {
                Err("cannot apply a second local utterance-boundary policy".into())
            }
            Self::UnobservedAssignments { segmentation: _ } => {
                Err("cannot reapply an utterance-boundary policy to unobserved assignments".into())
            }
            Self::Constituency { segmentation: _ } => {
                Err("cannot reapply an utterance-boundary policy to constituency output".into())
            }
        }
    }
}

/// An admitted prediction made applicable: its segmentation with every cut
/// that fell inside a lexical word removed
/// ([`batchalign_transform::utseg_lexical`], BUG-031).
///
/// The only form in which a segmentation reaches a split, before CHAT
/// (`apply_prechat_segmentations`) or after it
/// ([`integrate_applicable_segmentations`]). The admitted prediction is kept
/// beside it unchanged, because it is what the segmenter said and what a
/// retained artifact records; the guarded segmentation is what is applied.
/// Made only by [`Self::guarded`] (the live batch, [`guard_admitted_batch`])
/// and, for a replay, [`Self::readmit`].
#[derive(Debug, Clone)]
pub(crate) struct ApplicableUtsegPrediction {
    admitted: AdmittedUtsegPrediction,
    guarded: GuardedSegmentation,
}

impl ApplicableUtsegPrediction {
    /// The segmentation to apply.
    pub(crate) const fn applicable(&self) -> &UtteranceSegmentation {
        self.guarded.segmentation()
    }

    /// What the segmenter said, as admitted.
    pub(crate) const fn admitted(&self) -> &AdmittedUtsegPrediction {
        &self.admitted
    }

    /// How the segmentation was kept out of lexical words.
    pub(crate) const fn lexical_guard(&self) -> &LexicalGuard {
        self.guarded.record()
    }

    /// Re-admit a retained prediction with its retained guard record, for a
    /// request with `words` in `language`: the record must be exactly what
    /// guarding the admitted segmentation with its recorded words decides.
    pub(crate) fn readmit(
        language: &LanguageCode3,
        words: &[String],
        admitted: AdmittedUtsegPrediction,
        record: LexicalGuard,
    ) -> Result<Self, String> {
        let guarded =
            GuardedSegmentation::readmit(language, words, admitted.predicted().clone(), record)
                .map_err(|refusal| format!("utseg lexical guard record {refusal}"))?;
        Ok(Self { admitted, guarded })
    }

    /// Guard an admitted prediction with its own request's lexical words.
    fn guarded(request: RequestLexicalWords, admitted: AdmittedUtsegPrediction) -> Self {
        Self {
            guarded: request.guard(admitted.predicted().clone()),
            admitted,
        }
    }
}

#[cfg(test)]
impl ApplicableUtsegPrediction {
    /// Make one admitted prediction applicable as the live batch does.
    pub(crate) fn guarded_in_process(
        language: &LanguageCode3,
        words: &[String],
        admitted: AdmittedUtsegPrediction,
    ) -> Self {
        let [request] = <[RequestLexicalWords; 1]>::try_from(
            RequestLexicalWords::for_batch(language, std::iter::once(words))
                .expect("the segmenter re-spells its runs"),
        )
        .expect("one value per request");
        Self::guarded(request, admitted)
    }
}

/// Make every admitted prediction of one batch applicable: segment the runs
/// of one-character Han words in its requests with the language's lexicon
/// and remove every cut that falls inside a word. A language without a
/// lexicon passes through as stated, and says so in each prediction's record.
///
/// A segmenter answer that does not re-spell its runs refuses the batch: it
/// is a contract failure of the segmenter, not a property of one item.
fn guard_admitted_batch(
    language: &LanguageCode3,
    items: &[(usize, UtsegBatchItem)],
    admitted: Vec<Result<AdmittedUtsegPrediction, EngineItemFailure>>,
) -> Result<Vec<Result<ApplicableUtsegPrediction, EngineItemFailure>>, ServerError> {
    let requests =
        RequestLexicalWords::for_batch(language, items.iter().map(|(_, item)| &item.words))
            .map_err(|refusal| {
                ServerError::Validation(format!("utseg lexical words refused: {refusal}"))
            })?;
    // `requests` has one value per item by construction, and the caller
    // admitted exactly one prediction per item before calling.
    Ok(items
        .iter()
        .zip(requests)
        .zip(admitted)
        .map(|(((utterance, item), request), prediction)| {
            prediction.map(|admitted| {
                let applicable = ApplicableUtsegPrediction::guarded(request, admitted);
                log_suppressed_cuts(*utterance, &item.words, &applicable);
                applicable
            })
        })
        .collect())
}

/// Report each cut the lexical guard removed, with the lexical word it fell
/// inside, the boundary model's probability for that cut (when the model
/// exposed it) and the words around it, so what the guard changed in a run
/// can be read from the log without an evidence directory.
fn log_suppressed_cuts(utterance: usize, words: &[String], prediction: &ApplicableUtsegPrediction) {
    let LexicalGuard::Checked {
        lexicon,
        suppressed,
        ..
    } = prediction.lexical_guard()
    else {
        return;
    };
    for removed in suppressed {
        let after_word = removed.cut.after_word;
        let before = after_word.saturating_sub(5);
        let after = (after_word + 7).min(words.len());
        info!(
            utterance,
            after_word,
            word = removed.word.as_str(),
            segmenter = lexicon.engine_name(),
            boundary_probability_micros =
                prediction.admitted().boundary_probability_micros(after_word),
            context = %format!(
                "{} | {}",
                words[before..=after_word].join(" "),
                words[after_word + 1..after].join(" ")
            ),
            "utseg lexical guard removed a cut inside a word"
        );
    }
}

/// What produced one set of assignments, before they have been admitted.
///
/// The single shape both routes into [`admit_prediction`] narrow to: a live
/// worker result (classified by [`admit_worker_item`]) and a retained evidence
/// artifact (classified by [`crate::utseg_evidence::AdmittedUtsegEvidence`]).
/// One shape means one copy of the parallel-vector and consistency checks, so
/// evidence read back from disk is admitted exactly as the worker's own answer
/// was rather than trusted because it is on disk.
pub(crate) enum UtsegPredictionOrigin<'a> {
    /// A boundary model, with its per-word evidence.
    BoundaryModel(&'a UtsegBoundaryModelEvidenceV2),
    /// A worker that returned assignments without naming their source.
    UnnamedWorker,
    /// Stanza constituency trees, already projected to assignments.
    Constituency,
}

/// Admit `assignments` as applicable to `request`, given what produced them.
///
/// The only constructor of an [`AdmittedUtsegPrediction`]. Everything the type
/// promises is established here: one group per request word, boundary evidence
/// parallel to those words, and applied actions and assignments that agree with
/// the policy the evidence declares. A caller cannot reach the type without
/// passing through this function, so there is no route that skips a check.
///
/// A boundary model's segmentation is the one its evidence states, so each
/// cut carries the terminator the model predicted there; the other origins
/// state cuts and no terminator.
pub(crate) fn admit_prediction(
    request: &UtsegBatchItem,
    assignments: Vec<usize>,
    origin: UtsegPredictionOrigin<'_>,
) -> Result<AdmittedUtsegPrediction, String> {
    if assignments.len() != request.words.len() {
        return Err(format!(
            "utseg V2 returned {} assignments for {} request words",
            assignments.len(),
            request.words.len()
        ));
    }

    match origin {
        UtsegPredictionOrigin::BoundaryModel(evidence) => {
            if evidence.model_id.is_empty() {
                return Err("utseg V2 boundary evidence has an empty model id".to_owned());
            }
            if evidence.word_evidence.len() != request.words.len() {
                return Err(format!(
                    "utseg V2 returned {} boundary evidence states for {} request words",
                    evidence.word_evidence.len(),
                    request.words.len()
                ));
            }
            let segmentation = evidence
                .validate_assignments(&assignments)
                .map_err(|error| format!("utseg V2 boundary evidence {error}"))?;
            Ok(AdmittedUtsegPrediction::BoundaryModelWorkerDeclared {
                segmentation,
                evidence: evidence.clone(),
            })
        }
        UtsegPredictionOrigin::UnnamedWorker => {
            Ok(AdmittedUtsegPrediction::UnobservedAssignments {
                segmentation: UtteranceSegmentation::unstated(assignments),
            })
        }
        UtsegPredictionOrigin::Constituency => Ok(AdmittedUtsegPrediction::Constituency {
            segmentation: UtteranceSegmentation::unstated(assignments),
        }),
    }
}

/// Validate one worker item before it can become an applicable response.
///
/// The item is one of the worker's real states, so each maps to one
/// [`UtsegPredictionOrigin`] (or its failure) and [`admit_prediction`] owns
/// every check that follows.
fn admit_worker_item(
    request: &UtsegBatchItem,
    result: &UtsegItemResultV2,
) -> Result<AdmittedUtsegPrediction, String> {
    match result {
        UtsegItemResultV2::Failed { error } => Err(error.clone()),
        UtsegItemResultV2::BoundaryModel {
            assignments,
            boundary_model_evidence,
        } => admit_prediction(
            request,
            assignments.clone(),
            UtsegPredictionOrigin::BoundaryModel(boundary_model_evidence),
        ),
        UtsegItemResultV2::Unattributed { assignments } => admit_prediction(
            request,
            assignments.clone(),
            UtsegPredictionOrigin::UnnamedWorker,
        ),
        // A parse with no tree, or a tree that does not read, is the item's
        // failure: segmenting by what is left would read as one utterance.
        UtsegItemResultV2::Constituency { trees } => admit_prediction(
            request,
            utseg_compute::ConstituencyParse::read(trees)
                .map_err(|error| format!("utseg constituency parse {error}"))?
                .assignments(request.words.len()),
            UtsegPredictionOrigin::Constituency,
        ),
    }
}

/// Dispatch and admit a batch without erasing its inference-source state.
///
/// The request names the route's segmenter, so the worker runs exactly the
/// one admitted here.
async fn infer_applicable_batch(
    pool: &WorkerPool,
    items: &[(usize, UtsegBatchItem)],
    route: &ServableUtsegRoute,
    cancellation: Cancellation<'_>,
) -> Result<Vec<Result<ApplicableUtsegPrediction, EngineItemFailure>>, ServerError> {
    infer_applicable_batch_with_policy(
        pool,
        items,
        route,
        UtsegDecisionPolicy::WorkerDeclared,
        cancellation,
    )
    .await
}

async fn infer_applicable_batch_with_policy(
    pool: &WorkerPool,
    items: &[(usize, UtsegBatchItem)],
    route: &ServableUtsegRoute,
    decision_policy: UtsegDecisionPolicy,
    cancellation: Cancellation<'_>,
) -> Result<Vec<Result<ApplicableUtsegPrediction, EngineItemFailure>>, ServerError> {
    let lang = route.language();
    let payload_items: Vec<_> = items.iter().map(|(_, item)| item.clone()).collect();
    let artifacts = PreparedArtifactRuntimeV2::new("utseg_v2").map_err(|error| {
        ServerError::Validation(format!(
            "failed to create utseg V2 artifact runtime: {error}"
        ))
    })?;
    let request_ids = PreparedTextRequestIdsV2::for_task("utseg");
    let request = build_utseg_request_v2(artifacts.store(), &request_ids, route, &payload_items)
        .map_err(|error| {
            ServerError::Validation(format!("failed to build utseg V2 worker request: {error}"))
        })?;

    info!(
        num_items = items.len(),
        lang = %lang,
        "Dispatching utseg execute_v2 batch"
    );

    let response = dispatch_execute_v2_with_retry(pool, lang, request, cancellation).await?;
    let result = parse_utseg_result_v2(&response)
        .map_err(|refusal| refusal.into_server_error(ModelLocality::Local))?;
    if result.items.len() != items.len() {
        return Err(ServerError::Validation(format!(
            "utseg V2 returned {} items for {} requests",
            result.items.len(),
            items.len()
        )));
    }

    let mut admitted = Vec::with_capacity(result.items.len());
    for (i, item_result) in result.items.iter().enumerate() {
        admitted.push(
            admit_worker_item(&items[i].1, item_result)
                .and_then(|prediction| prediction.apply_decision_policy(decision_policy))
                // Everything refused here is the worker's own answer about
                // this item: a refusal will repeat if the same result comes
                // back, which is what the terminal class means.
                .map_err(ItemFailure::EngineReported),
        );
    }

    guard_admitted_batch(lang, items, admitted)
}

pub(crate) fn integrate_applicable_segmentations(
    segmentations: &mut HashMap<usize, UtteranceSegmentation>,
    misses: &[(usize, UtsegBatchItem)],
    predictions: &[ApplicableUtsegPrediction],
) {
    for ((utt_ordinal, _item), prediction) in misses.iter().zip(predictions.iter()) {
        segmentations.insert(*utt_ordinal, prediction.applicable().clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::worker_v2::{
        BoundaryProbabilityMicrosV2, HubCommitV2, UtsegAdjacencyPolicyRevisionV2,
        UtsegBoundaryActionV2, UtsegBoundaryModelEvidenceV2, UtsegItemResultV2,
        UtsegNormalizationRevisionV2, UtsegWordBoundaryEvidenceV2,
    };

    /// A commit-shaped revision for fixtures; the type admits nothing else.
    fn test_commit() -> HubCommitV2 {
        HubCommitV2::try_from("0123456789abcdef0123456789abcdef01234567")
            .expect("valid fixture commit")
    }

    /// Guards: Disabled and pre-CHAT-only transcribe segmentation exposes only the configured model pass.
    /// Kind: policy
    /// Not a type: Production configuration and its pass projection still choose whether inference is reachable.
    /// State: Two real execution selections cover disabled and pre-CHAT-only policy.
    /// Concurrency: Pure configuration and capability observation.
    #[test]
    fn transcribe_utseg_admits_only_configured_model_passes() {
        for (execution, expected) in [
            (TranscribeUtsegExecution::production(false), None),
            (
                TranscribeUtsegExecution::PreChatOnly {
                    pre_chat: UtsegDecisionPolicy::WorkerDeclared,
                },
                Some(UtsegDecisionPolicy::WorkerDeclared),
            ),
        ] {
            assert_eq!(execution.pre_chat_policy(), expected);
            assert_eq!(execution.post_chat_policy(), None);
        }
    }

    fn two_word_request() -> UtsegBatchItem {
        UtsegBatchItem {
            words: vec!["one".to_owned(), "two".to_owned()],
            text: "one two".to_owned(),
        }
    }

    fn boundary_result(evidence_words: usize) -> UtsegItemResultV2 {
        UtsegItemResultV2::BoundaryModel {
            assignments: vec![0, 1],
            boundary_model_evidence: UtsegBoundaryModelEvidenceV2 {
                model_id: "talkbank/utterance-boundary".to_owned(),
                model_revision: test_commit(),
                normalization_revision: UtsegNormalizationRevisionV2::LowerStripAsciiPunctuationV1,
                adjacency_policy_revision:
                    UtsegAdjacencyPolicyRevisionV2::SuppressEarlierAdjacentNonordinaryV1,
                word_evidence: (0..evidence_words)
                    .map(|index| {
                        if index == 0 {
                            UtsegWordBoundaryEvidenceV2::Classified {
                                raw_action: UtsegBoundaryActionV2::PeriodBoundary,
                                applied_action: UtsegBoundaryActionV2::PeriodBoundary,
                                boundary_probability_micros: BoundaryProbabilityMicrosV2::try_from(
                                    900_000,
                                )
                                .expect("valid fixture probability"),
                            }
                        } else {
                            UtsegWordBoundaryEvidenceV2::Classified {
                                raw_action: UtsegBoundaryActionV2::Ordinary,
                                applied_action: UtsegBoundaryActionV2::Ordinary,
                                boundary_probability_micros: BoundaryProbabilityMicrosV2::try_from(
                                    10_000,
                                )
                                .expect("valid fixture probability"),
                            }
                        }
                    })
                    .collect(),
            },
        }
    }

    /// The assignments and evidence of a boundary-model fixture, for a test
    /// to change.
    fn boundary_parts(
        result: &mut UtsegItemResultV2,
    ) -> (&mut Vec<usize>, &mut UtsegBoundaryModelEvidenceV2) {
        match result {
            UtsegItemResultV2::BoundaryModel {
                assignments,
                boundary_model_evidence,
            } => (assignments, boundary_model_evidence),
            UtsegItemResultV2::Unattributed { .. }
            | UtsegItemResultV2::Constituency { .. }
            | UtsegItemResultV2::Failed { .. } => panic!("a boundary-model fixture"),
        }
    }

    /// Guards: A boundary prediction with parallel evidence and assignments admits both with its exact model key.
    /// Kind: wire
    /// Not a type: The worker can return valid vector lengths alongside content or provenance that is lost in projection.
    /// State: One two-word request and a matching external-shaped result use the actual boundary constructor.
    /// Concurrency: Only private request and response values are observed.
    #[test]
    fn admits_boundary_prediction_only_when_all_parallel_vectors_align() {
        let admitted = admit_worker_item(&two_word_request(), &boundary_result(2))
            .expect("aligned boundary result should be admitted");

        let AdmittedUtsegPrediction::BoundaryModelWorkerDeclared {
            segmentation,
            evidence,
        } = admitted
        else {
            panic!("direct classifier result should retain its boundary-model evidence");
        };
        assert_eq!(segmentation.assignments(), &[0, 1]);
        assert_eq!(evidence.word_evidence.len(), 2);
        assert_eq!(evidence.model_id, "talkbank/utterance-boundary");
    }

    /// Guards: A result with fewer boundary evidence states than input words is refused.
    /// Kind: wire
    /// Not a type: Worker evidence counts can differ from the validated request without violating the wire shape.
    /// State: One two-word request and a one-word boundary evidence response.
    /// Concurrency: Pure response admission without a model.
    #[test]
    fn refuses_boundary_evidence_that_is_not_parallel_to_request_words() {
        let error = admit_worker_item(&two_word_request(), &boundary_result(1))
            .expect_err("misaligned evidence must never become an applicable response");

        assert!(error.contains("boundary evidence"));
        assert!(error.contains("2 request words"));
        assert!(error.contains("1 boundary evidence states"));
    }

    /// A constituency item with no tree, or with a tree that does not read,
    /// is the item's failure: it used to segment into one utterance.
    /// Guards: Missing and unreadable worker constituency trees both refuse segmentation.
    /// Kind: wire
    /// Not a type: The worker may send no parse or text that does not decode into one despite valid JSON.
    /// State: Two explicit constituency result payloads are passed to the actual parser boundary.
    /// Concurrency: Pure bounded response decoding.
    #[test]
    fn refuses_a_constituency_parse_with_no_tree_or_an_unreadable_tree() {
        for trees in [vec![], vec!["not a tree".to_string()]] {
            let error = admit_worker_item(
                &two_word_request(),
                &UtsegItemResultV2::Constituency { trees },
            )
            .expect_err("no segmentation without a readable parse");
            assert!(error.contains("utseg constituency parse"), "{error}");
        }
    }

    /// Guards: Boundary evidence and applied assignments that describe different decisions are refused.
    /// Kind: wire
    /// Not a type: The worker can send same-length evidence and assignments that disagree semantically.
    /// State: One otherwise valid external-shaped result is changed to carry inconsistent assignments.
    /// Concurrency: Pure response admission without a model.
    #[test]
    fn refuses_assignments_that_disagree_with_applied_boundary_evidence() {
        let mut result = boundary_result(2);
        *boundary_parts(&mut result).0 = vec![0, 0];

        let error = admit_worker_item(&two_word_request(), &result)
            .expect_err("evidence and assignments must describe one decision");

        assert!(error.contains("assignments disagree"));
    }

    /// Guards: Segmentation refuses applied actions that disagree with the worker's declared policy.
    /// Kind: wire
    /// Not a type: Valid action enums can describe inconsistent decisions at the correct vector length.
    /// State: A two-word fixture returns contradictory applied action evidence.
    /// Concurrency: Pure admission over independent request and reply.
    #[test]
    fn refuses_applied_actions_that_disagree_with_declared_policy() {
        let mut result = boundary_result(2);
        let evidence = boundary_parts(&mut result).1;
        evidence.word_evidence[1] = UtsegWordBoundaryEvidenceV2::Classified {
            raw_action: UtsegBoundaryActionV2::CapitalizedOnset,
            applied_action: UtsegBoundaryActionV2::CapitalizedOnset,
            boundary_probability_micros: BoundaryProbabilityMicrosV2::try_from(10_000)
                .expect("valid fixture probability"),
        };

        let error = admit_worker_item(&two_word_request(), &result)
            .expect_err("declared policy must explain applied actions");

        assert!(error.contains("applied action disagrees"));
    }

    /// The check must accept exactly what the local policy itself produces, or
    /// the replay could not read back evidence this build wrote.
    /// Guards: Locally reapplied boundary evidence yields revised assignments and an admissible replay receipt.
    /// Kind: wire
    /// Not a type: Actual adjacent raw actions can change the split and reconstructed evidence must agree with the receipt.
    /// State: A two-word worker result supplies probabilities and raw actions for replay and reattachment.
    /// Concurrency: All decisions are made in memory.
    #[test]
    fn a_receipt_the_local_policy_produced_is_accepted() {
        let mut result = boundary_result(2);
        let evidence = boundary_parts(&mut result).1;
        evidence.word_evidence[0] = UtsegWordBoundaryEvidenceV2::Classified {
            raw_action: UtsegBoundaryActionV2::PeriodBoundary,
            applied_action: UtsegBoundaryActionV2::Ordinary,
            boundary_probability_micros: BoundaryProbabilityMicrosV2::try_from(900_000)
                .expect("probability"),
        };
        evidence.word_evidence[1] = UtsegWordBoundaryEvidenceV2::Classified {
            raw_action: UtsegBoundaryActionV2::CapitalizedOnset,
            applied_action: UtsegBoundaryActionV2::CapitalizedOnset,
            boundary_probability_micros: BoundaryProbabilityMicrosV2::try_from(800_000)
                .expect("probability"),
        };
        *boundary_parts(&mut result).0 = vec![0, 0];
        let request = two_word_request();
        let reapplied = admit_worker_item(&request, &result)
            .expect("baseline evidence")
            .apply_decision_policy(UtsegDecisionPolicy::ReapplyBoundaryModel(
                UtsegAdjacencyPolicyRevisionV2::SuppressEarlierAdjacentBoundariesV1,
            ))
            .expect("candidate replay");
        assert_eq!(reapplied.predicted().assignments(), &[0, 1]);
        let AdmittedUtsegPrediction::BoundaryModelLocallyReapplied {
            segmentation,
            evidence,
            receipt,
        } = reapplied
        else {
            panic!("the candidate policy produces a locally reapplied prediction")
        };

        // Exactly what the evidence reader reconstructs from a retained
        // artifact: the admitted parts, then the receipt reattached.
        let reconstructed = AdmittedUtsegPrediction::BoundaryModelWorkerDeclared {
            segmentation,
            evidence,
        }
        .with_local_decision(receipt)
        .expect("a receipt this policy produced must be accepted");
        assert!(matches!(
            reconstructed,
            AdmittedUtsegPrediction::BoundaryModelLocallyReapplied { .. }
        ));
    }

    /// RED FIRST (review item 4): a receipt is a claim, not a label, and it can
    /// arrive from an artifact where nothing checked it. One that does not
    /// explain the evidence it travels with must never become a prediction.
    /// Guards: Segmentation refuses a replay receipt whose policy does not explain its evidence.
    /// Kind: wire
    /// Not a type: The stored receipt can name a valid policy that differs from the actual evidence it accompanies.
    /// State: One admitted two-word prediction and a deliberately contradictory receipt.
    /// Concurrency: Pure validation with no model or static defaults.
    #[test]
    fn a_receipt_that_does_not_explain_its_evidence_is_refused() {
        let admitted =
            admit_worker_item(&two_word_request(), &boundary_result(2)).expect("baseline evidence");
        let error = admitted
            .with_local_decision(LocalUtsegDecisionReceipt {
                revision: LocalUtsegDecisionPolicyRevision::AdjacencyOnlyV1,
                worker_adjacency_policy_revision:
                    UtsegAdjacencyPolicyRevisionV2::SuppressEarlierAdjacentNonordinaryV1,
                // The fixture's evidence declares the nonordinary policy, so a
                // receipt naming a different local policy explains nothing.
                local_adjacency_policy_revision:
                    UtsegAdjacencyPolicyRevisionV2::SuppressEarlierAdjacentBoundariesV1,
                worker_assignments: vec![0, 1],
            })
            .expect_err("an unexplained receipt must be refused");

        assert!(error.contains("adjacency policy"), "{error}");
    }

    /// Guards: Local boundary replay refuses constituency output without raw action evidence.
    /// Kind: policy
    /// Not a type: An admitted constituency result does not necessarily supply the action sequence needed for replay.
    /// State: One synthetic constituency result and the actual local policy transition.
    /// Concurrency: Only local typed inputs participate.
    #[test]
    fn candidate_policy_refuses_constituency_output_without_raw_actions() {
        let prediction = AdmittedUtsegPrediction::Constituency {
            segmentation: UtteranceSegmentation::unstated(vec![0, 0]),
        };
        assert!(
            prediction
                .apply_decision_policy(UtsegDecisionPolicy::ReapplyBoundaryModel(
                    UtsegAdjacencyPolicyRevisionV2::SuppressEarlierAdjacentBoundariesV1,
                ))
                .is_err()
        );
    }

    /// Guards: A refused comma-only child leaves the exact source utterance
    /// in place with its timing and annotations. Its valid neighbor splits
    /// and the written CHAT records both the refusal and the neighbor's tier losses.
    /// Kind: transcript
    /// Not a type: The worker's slot-level cut may be legal for another source.
    /// Only partition admission against this CHAT can judge the separator.
    /// State: An authored retained row beside the analyzed source fixture
    /// and an unrelated diagnosed utterance travel through localized output
    /// admission. The admitted neighbor's split moves the held-out finding.
    /// Concurrency: The test owns its source utterances and output.
    #[test]
    fn a_separator_refusal_keeps_its_source_and_allows_the_next_partition() {
        use crate::pipeline::post_validate::{PostValidated, ProducedOutput};
        use talkbank_model::SemanticEq;
        use talkbank_model::model::{Line, TierContentItems, UtteranceContent, Word, WordText};
        use talkbank_parser_tests::test_error::ParseProductTestExt;

        let source = include_str!("../../../test-fixtures/eng_hello_world_with_mor_gra_act.cha")
            .replacen(
                "*CHI:",
                "@Media:\tsample, audio\n*CHI:\tWe agreed , ? \u{15}100_300\u{15}\n%com:\tKeep this observation.\n*CHI:",
                1,
            )
            .replace("hello world .", "hello world . \u{15}310_490\u{15}")
            .replace("@End", "*CHI:\tWe heard a word . \u{15}500_700\u{15}\n@End");
        let mut input = crate::chat_parser()
            .parse_chat_file(&source)
            .expect_error_free()
            .into_document();
        input.edit_lines(|mut lines| {
            let held_out = lines
                .iter_mut()
                .rev()
                .find_map(|line| match line {
                    Line::Utterance(utterance) => Some(utterance),
                    _ => None,
                })
                .expect("last source utterance");
            held_out.edit_tiers().main.content.content = TierContentItems::new(
                ["we", "heard", "b2"]
                    .into_iter()
                    .map(|text| {
                        UtteranceContent::Word(Box::new(Word::new(
                            talkbank_model::Location::Unlocated,
                            WordText::new(text).expect("authored word"),
                        )))
                    })
                    .collect(),
            );
            lines
        });
        let held_out = input.utterances().last().expect("held-out source").clone();
        let parent = input.utterances().next().expect("retained source").clone();
        let ProducedOutput::Diagnosed(input) =
            PostValidated::produced(input, crate::api::ReleasedCommand::Transcribe)
        else {
            panic!("the unrelated word must be diagnosed");
        };
        let findings = format!("{:?}", input.findings());
        let localized = input.localize().expect("diagnosis is confined to one row");
        assert_eq!(
            localized.held_out().ordinals().collect::<Vec<_>>(),
            [2],
            "{findings}"
        );
        let (chat, placement) = split_localized(
            localized,
            &HashMap::from([
                (
                    0,
                    UtteranceSegmentation::from_boundaries([
                        None,
                        Some(batchalign_types::segmentation::BoundaryTerminator::Period),
                        None,
                    ]),
                ),
                (1, UtteranceSegmentation::unstated(vec![0, 1])),
            ]),
        )
        .expect("keep the refused source and apply the admissible split");
        assert_eq!(chat.utterances().count(), 4);
        let retained = chat.utterances().next().expect("retained source");
        assert!(retained.semantic_eq(&parent));
        assert_eq!(retained.main.content.bullet, parent.main.content.bullet);
        assert!(
            chat.utterances()
                .last()
                .expect("held-out row")
                .semantic_eq(&held_out)
        );
        let text = chat.unvalidated_text().into_unvalidated_string();
        assert!(text.contains("segmentation retained input utterance 1"));
        assert!(text.contains("strands a separator at content item 2"));
        assert!(text.contains("input utterance 2 %mor"));
        assert!(text.contains("input utterance 2 %gra"));
        assert!(text.contains("smiles"));
        assert!(
            chat.utterances()
                .all(
                    |utterance| !utterance.dependent_tiers.iter().any(|tier| matches!(
                        tier.tier,
                        talkbank_model::model::DependentTier::Mor(_)
                            | talkbank_model::model::DependentTier::Gra(_)
                    ))
                )
        );
        let output =
            PostValidated::produced_outside(chat, &placement, crate::api::ReleasedCommand::Utseg)
                .expect("the retained and split rows must pass localized output admission");
        assert!(matches!(output, ProducedOutput::Diagnosed(_)));
    }
}
