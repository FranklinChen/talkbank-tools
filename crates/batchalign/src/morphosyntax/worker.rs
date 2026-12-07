//! Worker dispatch for morphosyntax inference.

use std::collections::HashMap;
use std::iter::Zip;
use std::vec::IntoIter;

use super::AnalysisUnavailable;
use super::batch::{PreparedSpan, PreparedSpanBatch};
use super::identity::{AdmittedMorphosyntaxResponse, LanguageBoundModel};
use crate::api::LanguageCode3;
use crate::chat_ops::morphosyntax_ops::{MorphosyntaxBatchItem, MwtDict, TokenizationMode};
use crate::error::ServerError;
use crate::execution::morphotag::progress::{BackendProgressPort, DeclaredGroupProgress};
use crate::infer_retry::{Cancellation, dispatch_execute_v2_with_retry_and_progress};
use crate::runner::util::batch_progress::BatchChunkIndex;
use crate::stanza_registry::{Admitted, Morphosyntax};
use crate::types::worker_v2::{
    ExecuteRequestV2, ExecuteResponseV2, MorphosyntaxItemResultV2, MorphosyntaxResultV2,
};
use crate::worker::artifacts_v2::PreparedArtifactRuntimeV2;
use crate::worker::execute_result_v2::ModelLocality;
use crate::worker::pool::{StandaloneWorker, WorkerPool};
use crate::worker::text_request_v2::{
    MorphosyntaxRequestItems, MorphosyntaxRequestMode, PreparedTextRequestIdsV2,
    build_morphosyntax_request_v2,
};
use crate::worker::text_result_v2::parse_morphosyntax_result_v2;
use batchalign_transform::morphosyntax::{
    WorkerSentenceRefusal, WorkerUdSentence, diagnose_parse_failure,
};
use talkbank_model::model::NonEmptyVec;
use tracing::{info, warn};

#[derive(Debug, Clone, PartialEq, Eq)]
struct LanguageBatchGroup {
    lang: LanguageCode3,
    indices: Vec<usize>,
}

/// One effective-language group, admitted: the proof names the language the
/// group is dispatched under.
struct AdmittedGroup {
    language: Admitted<Morphosyntax>,
    indices: Vec<usize>,
}

/// Owns the exact grouped payload view whose effective languages the runtime
/// admitted. All groups are checked before any worker can be dispatched.
struct DispatchPlan<'a, T> {
    pool: &'a WorkerPool,
    items: &'a [T],
    groups: Vec<AdmittedGroup>,
}

impl<'a, T: AsRef<MorphosyntaxBatchItem>> DispatchPlan<'a, T> {
    /// Admit every group's effective language from the file's own proof, by
    /// the registry that admitted the file: a refusal is a gap, never "no
    /// registry", and the pool's registry is not read again.
    fn admit(
        pool: &'a WorkerPool,
        items: &'a [T],
        file_language: &Admitted<Morphosyntax>,
    ) -> Result<Self, ServerError> {
        let groups = language_groups_for_items(items)?
            .into_iter()
            .map(|group| {
                AnalysisUnavailable::of_sibling(
                    file_language,
                    super::AnalysisLanguageRequirement::EffectiveUtterance,
                    &group.lang,
                )
                .map(|language| AdmittedGroup {
                    language,
                    indices: group.indices,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            pool,
            items,
            groups,
        })
    }
}

/// Group items by their own language, in first-appearance order. Every item
/// names its language (a `LanguageCode` is never empty: the payload builder
/// resolved the utterance's precode, else the file's first language), so
/// there is no "the file's language" stand-in to substitute.
fn language_groups_for_items<T: AsRef<MorphosyntaxBatchItem>>(
    items: &[T],
) -> Result<Vec<LanguageBatchGroup>, ServerError> {
    let mut groups: Vec<LanguageBatchGroup> = Vec::new();
    let mut positions: HashMap<String, usize> = HashMap::new();

    for (idx, item) in items.iter().enumerate() {
        let item = item.as_ref();
        let effective_lang = LanguageCode3::try_new(item.lang.as_ref()).map_err(|error| {
            ServerError::Validation(format!(
                "morphotag batch item has invalid language '{}': {error}",
                item.lang.as_ref()
            ))
        })?;

        let key = effective_lang.as_ref().to_string();
        if let Some(group_idx) = positions.get(&key).copied() {
            groups[group_idx].indices.push(idx);
        } else {
            positions.insert(key, groups.len());
            groups.push(LanguageBatchGroup {
                lang: effective_lang,
                indices: vec![idx],
            });
        }
    }

    Ok(groups)
}

/// Send batch items to workers for NLP inference via batched `execute_v2`.
///
/// When the batch is large enough and the pool allows multiple workers per
/// language key, the items are split into chunks and dispatched concurrently
/// to separate workers.  This is transparent to callers, the returned
/// responses are always parallel to the input `items` slice, each admitted
/// with the model that produced it.
pub async fn infer_batch<T: AsRef<MorphosyntaxBatchItem> + Sync>(
    pool: &WorkerPool,
    items: &[T],
    lang: &Admitted<Morphosyntax>,
    mwt: &MwtDict,
    tokenization: TokenizationMode,
    progress: Option<&BackendProgressPort>,
    cancellation: Cancellation<'_>,
) -> Result<Vec<AdmittedMorphosyntaxResponse>, ServerError> {
    // Every item is answered: an analysis, an explicit empty, or a failure
    // for that item alone, which declines its utterance. One bad utterance
    // never refuses the batch, and so never fails a file.
    DispatchPlan::admit(pool, items, lang)?
        .infer(mwt, tokenization, progress, cancellation)
        .await
}

/// Replies in dispatch order, paired with their exact, owned input items.
/// A consumer can take the pairs only once.
pub(super) struct BoundSecondaryReplies(
    Zip<IntoIter<PreparedSpan>, IntoIter<AdmittedMorphosyntaxResponse>>,
);

impl BoundSecondaryReplies {
    pub(super) fn into_pairs(
        self,
    ) -> impl Iterator<Item = (PreparedSpan, AdmittedMorphosyntaxResponse)> {
        self.0
    }
}

pub(super) enum RefusedSecondaryBatch {
    Cancelled,
    Worker {
        items: NonEmptyVec<PreparedSpan>,
        error: Box<ServerError>,
    },
}

/// Use the prepared group's language proof for homogeneous inference. Its
/// merge plans stay attached while the worker borrows the payloads.
pub(super) async fn infer_secondary_batch(
    pool: &WorkerPool,
    batch: PreparedSpanBatch,
    cancellation: Cancellation<'_>,
) -> Result<BoundSecondaryReplies, RefusedSecondaryBatch> {
    let (language, items) = batch.into_dispatch();
    let replies = infer_batch_homogeneous(
        pool,
        items.as_slice(),
        language.language(),
        &MwtDict::default(),
        TokenizationMode::Preserve,
        None,
        cancellation,
    )
    .await;
    bind_inferred_items(items, replies)
}

/// Called only with the result of inference or wire admission for these exact
/// items. Each successful chunk supplies one disposition per requested item,
/// and inference restores the original batch order.
fn bind_inferred_items(
    items: NonEmptyVec<PreparedSpan>,
    replies: Result<Vec<AdmittedMorphosyntaxResponse>, ServerError>,
) -> Result<BoundSecondaryReplies, RefusedSecondaryBatch> {
    match replies {
        Ok(replies) => Ok(BoundSecondaryReplies(items.into_iter().zip(replies))),
        Err(ServerError::Cancelled) => Err(RefusedSecondaryBatch::Cancelled),
        Err(error) => Err(RefusedSecondaryBatch::Worker {
            items,
            error: Box::new(error),
        }),
    }
}

#[cfg(test)]
pub(super) fn admit_authored_secondary_replies(
    batch: PreparedSpanBatch,
    reply: MorphosyntaxResultV2,
) -> Result<BoundSecondaryReplies, RefusedSecondaryBatch> {
    let (_, items) = batch.into_dispatch();
    let payloads = MorphosyntaxRequestItems::Borrowed(items.iter().map(AsRef::as_ref).collect());
    let replies = admit_ordered_result(reply, &payloads);
    drop(payloads);
    bind_inferred_items(items, replies)
}

impl<T: AsRef<MorphosyntaxBatchItem> + Sync> DispatchPlan<'_, T> {
    /// Dispatch is reachable only on an admitted plan, not a raw payload slice.
    async fn infer(
        self,
        mwt: &MwtDict,
        tokenization: TokenizationMode,
        progress: Option<&BackendProgressPort>,
        cancellation: Cancellation<'_>,
    ) -> Result<Vec<AdmittedMorphosyntaxResponse>, ServerError> {
        let Self {
            pool,
            items,
            groups,
        } = self;
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let progress = progress.and_then(|port| {
            port.declare_batch(groups.iter().map(|group| {
                (
                    group.language.language(),
                    crate::api::UtteranceCount(group.indices.len() as u64),
                )
            }))
        });
        if let [group] = groups.as_slice() {
            let lang = group.language.language();
            let group_progress = progress.as_ref().and_then(|batch| batch.for_group(lang));
            return infer_batch_homogeneous(
                pool,
                items,
                lang,
                mwt,
                tokenization,
                group_progress.as_ref(),
                cancellation,
            )
            .await;
        }

        info!(
            items = items.len(),
            dispatched_groups = groups.len(),
            "Dispatching admitted morphosyntax batch by effective utterance language"
        );

        let mut merged: Vec<Option<AdmittedMorphosyntaxResponse>> =
            (0..items.len()).map(|_| None).collect();

        for group in groups {
            let group_items: Vec<&T> = group.indices.iter().map(|&idx| &items[idx]).collect();
            let lang = group.language.language();
            let group_progress = progress.as_ref().and_then(|batch| batch.for_group(lang));
            let responses = infer_batch_homogeneous(
                pool,
                &group_items,
                lang,
                mwt,
                tokenization,
                group_progress.as_ref(),
                cancellation,
            )
            .await?;
            for (original_idx, response) in group.indices.into_iter().zip(responses) {
                merged[original_idx] = Some(response);
            }
        }

        merged
            .into_iter()
            .map(|response| {
                response.ok_or_else(|| ServerError::OutputAdmission {
                    command: crate::api::ReleasedCommand::Morphotag,
                    details: crate::error::OutputAdmissionRefusal::unestablished(
                        "mixed-language dispatch returned incomplete results",
                    ),
                })
            })
            .collect()
    }
}

async fn infer_batch_homogeneous<T: AsRef<MorphosyntaxBatchItem> + Sync>(
    pool: &WorkerPool,
    items: &[T],
    lang: &LanguageCode3,
    mwt: &MwtDict,
    tokenization: TokenizationMode,
    progress: Option<&DeclaredGroupProgress>,
    cancellation: Cancellation<'_>,
) -> Result<Vec<AdmittedMorphosyntaxResponse>, ServerError> {
    // The group is one language, so whether its analysis retokenizes is
    // decided once, by the same rule the injection applies per utterance.
    let analysis = MorphosyntaxRequestMode::for_language(lang, tokenization);
    // Progress reporting for this batch.
    //
    // The Python backend emits `progress_v2` events with a `units` measure
    // (`completed` / `total`) for the request it is working on, at most one
    // per second (see
    // `batchalign/worker/_text_v2.py`). It hard-codes `stage =
    // "stanza_processing"` on every one of them, so the wire event says nothing
    // about WHICH work it describes. Provenance therefore comes from here,
    // where the language and the chunk are known for certain, and is attached
    // as typed fields rather than by rewriting `stage` in flight (what the
    // 2026-04 code did, which is how a field named "stage" came to carry a
    // language code by an unenforced convention).
    //
    // One bridge PER CHUNK, not per batch. `MIN_CHUNK_SIZE` splits a language
    // group across workers whenever it holds 60 items or more, each chunk being
    // its own request with its own counts; aggregating those by language alone
    // is what displayed `453/274` (165%) before this feature was removed on
    // 2026-05-03. The chunk index is the stable key, because a retry reissues
    // the same chunk under a fresh request id. Full reasoning:
    // `crate::runner::util::batch_progress`.
    // The whole batch denominator has already been queued for a reporting group.

    let num_chunks = compute_chunk_count(
        items.len(),
        pool.max_workers_per_key_for(crate::worker::WorkerProfile::Stanza),
    );

    if num_chunks <= 1 {
        let bridge = ChunkProgressBridge::install(progress, BatchChunkIndex(0), items.len());
        let result =
            infer_batch_single(pool, items, analysis, mwt, bridge.sender(), cancellation).await;
        bridge.close().await;
        return result;
    }

    let chunk_size = items.len().div_ceil(num_chunks);
    let chunks: Vec<&[T]> = items.chunks(chunk_size).collect();
    info!(
        items = items.len(),
        chunks = chunks.len(),
        chunk_size,
        lang = %lang,
        "Splitting morphosyntax batch across workers"
    );
    let futures: Vec<_> = chunks
        .iter()
        .enumerate()
        .map(|(index, chunk)| async move {
            // Each chunk reports under its own index, so the ledger can sum
            // chunk totals instead of letting the last report win.
            let bridge = ChunkProgressBridge::install(
                progress,
                BatchChunkIndex(u32::try_from(index).unwrap_or(u32::MAX)),
                chunk.len(),
            );
            let result =
                infer_batch_single(pool, chunk, analysis, mwt, bridge.sender(), cancellation).await;
            bridge.close().await;
            result
        })
        .collect();
    let outcomes = futures::future::join_all(futures).await;
    let mut all = Vec::with_capacity(items.len());
    for outcome in outcomes {
        all.extend(outcome?);
    }
    Ok(all)
}

/// Bridges one chunk's wire progress events into typed domain reports.
///
/// Owns an inner mpsc channel plus the forwarder task that drains it. The
/// inner channel lives exactly as long as one chunk's dispatch; the outer
/// group grant binds the exact chunk index and item count before any worker
/// event can be forwarded. `close()` awaits the forwarder rather than dropping
/// reports still in flight.
///
/// Installs nothing when the caller passes no port, which is the case for
/// every non-job caller (the CLI's direct path, `compare`'s internal
/// morphotag, tests): no channel, no task, no cost.
pub(crate) enum ChunkProgressBridge {
    Disabled,
    Forwarding {
        inner_tx: tokio::sync::mpsc::Sender<crate::types::worker_v2::ProgressEventV2>,
        handle: tokio::task::JoinHandle<()>,
    },
}

impl ChunkProgressBridge {
    pub(crate) fn install(
        progress: Option<&DeclaredGroupProgress>,
        chunk: BatchChunkIndex,
        items: usize,
    ) -> Self {
        let Some(progress) = progress else {
            return Self::Disabled;
        };
        let port = progress.for_chunk(chunk, crate::api::UtteranceCount(items as u64));
        let (inner_tx, mut inner_rx) =
            tokio::sync::mpsc::channel::<crate::types::worker_v2::ProgressEventV2>(64);
        let handle = tokio::spawn(async move {
            while let Some(event) = inner_rx.recv().await {
                port.report(&event);
            }
        });
        Self::Forwarding { inner_tx, handle }
    }

    pub(crate) const fn sender(
        &self,
    ) -> Option<&tokio::sync::mpsc::Sender<crate::types::worker_v2::ProgressEventV2>> {
        match self {
            Self::Disabled => None,
            Self::Forwarding { inner_tx, .. } => Some(inner_tx),
        }
    }

    pub(crate) async fn close(self) {
        if let Self::Forwarding { inner_tx, handle } = self {
            drop(inner_tx);
            let _ = handle.await;
        }
    }
}

/// Dispatch a single chunk of batch items to one worker.
///
/// This is the original `infer_batch` body, extracted so it can be called
/// once (fast path) or N times concurrently (chunked path).
async fn infer_batch_single<T: AsRef<MorphosyntaxBatchItem> + Sync>(
    pool: &WorkerPool,
    items: &[T],
    analysis: MorphosyntaxRequestMode<'_>,
    mwt: &MwtDict,
    progress_tx: Option<&tokio::sync::mpsc::Sender<crate::types::worker_v2::ProgressEventV2>>,
    cancellation: Cancellation<'_>,
) -> Result<Vec<AdmittedMorphosyntaxResponse>, ServerError> {
    let batch = MorphosyntaxRequestItems::Borrowed(items.iter().map(AsRef::as_ref).collect());
    PreparedMorphosyntaxRequest::prepare(analysis, batch, mwt)?
        .dispatch(pool, progress_tx, cancellation)
        .await
}

/// A morphosyntax `execute_v2` request with the attachment directory its
/// payload is written into, so the file exists until the worker has read it.
///
/// The one place a morphotag request is encoded, shared by the job path and
/// `doctor`'s smoke check, so the check cannot drift from what a job sends.
pub(crate) struct PreparedMorphosyntaxRequest<'items> {
    language: LanguageCode3,
    request: ExecuteRequestV2,
    admission: MorphosyntaxReplyAdmission<'items>,
}

/// Owns the attachment and the exact input through transport and reply
/// admission. The batch can be borrowed by the pool or owned by the doctor.
struct MorphosyntaxReplyAdmission<'items> {
    items: MorphosyntaxRequestItems<'items>,
    artifacts: PreparedArtifactRuntimeV2,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum StandaloneMorphosyntaxError {
    #[error("The morphotag request failed: {0}")]
    Request(#[from] crate::worker::error::WorkerError),
    #[error("The worker's reply was refused: {0}")]
    Reply(#[source] ServerError),
}

impl<'items> PreparedMorphosyntaxRequest<'items> {
    /// Encode `items` using the language and mode bound by `analysis`.
    ///
    /// # Errors
    ///
    /// The attachment directory cannot be created or the payload written.
    pub(crate) fn prepare(
        analysis: MorphosyntaxRequestMode<'_>,
        items: MorphosyntaxRequestItems<'items>,
        mwt: &MwtDict,
    ) -> Result<Self, ServerError> {
        let artifacts = PreparedArtifactRuntimeV2::new("morphosyntax_v2").map_err(|error| {
            ServerError::Validation(format!(
                "failed to create morphosyntax V2 artifact runtime: {error}"
            ))
        })?;
        let request = build_morphosyntax_request_v2(
            artifacts.store(),
            &PreparedTextRequestIdsV2::for_task("morphosyntax"),
            analysis,
            &items,
            mwt,
        )
        .map_err(|error| {
            ServerError::Validation(format!(
                "failed to build morphosyntax V2 worker request: {error}"
            ))
        })?;
        Ok(Self {
            language: analysis.language().clone(),
            request,
            admission: MorphosyntaxReplyAdmission { items, artifacts },
        })
    }

    /// The request, while its attachment exists.
    pub(crate) const fn request(&self) -> &ExecuteRequestV2 {
        &self.request
    }

    /// The launch language of this request.
    pub(crate) fn worker_language(&self) -> crate::api::WorkerLanguage {
        crate::api::WorkerLanguage::from(&self.language)
    }

    /// Consume the request through the pool's transport and admit its reply.
    async fn dispatch(
        self,
        pool: &WorkerPool,
        progress: Option<&tokio::sync::mpsc::Sender<crate::types::worker_v2::ProgressEventV2>>,
        cancellation: Cancellation<'_>,
    ) -> Result<Vec<AdmittedMorphosyntaxResponse>, ServerError> {
        let Self {
            language,
            request,
            admission,
        } = self;
        info!(
            num_items = admission.items.len(),
            lang = %language,
            "Dispatching morphosyntax execute_v2 batch"
        );
        let reply = dispatch_execute_v2_with_retry_and_progress(
            pool,
            &language,
            request,
            progress,
            cancellation,
        )
        .await?;
        admission.admit(reply)
    }

    /// Consume the same request state through the doctor's standalone worker.
    pub(crate) async fn execute_on(
        self,
        worker: &mut StandaloneWorker,
    ) -> Result<Vec<AdmittedMorphosyntaxResponse>, StandaloneMorphosyntaxError> {
        let reply = worker.execute(&self.request).await?;
        self.admission
            .admit(reply)
            .map_err(StandaloneMorphosyntaxError::Reply)
    }
}

impl MorphosyntaxReplyAdmission<'_> {
    fn admit(
        self,
        reply: ExecuteResponseV2,
    ) -> Result<Vec<AdmittedMorphosyntaxResponse>, ServerError> {
        let Self { items, artifacts } = self;
        // The attachment has finished serving the request.
        drop(artifacts);
        let result = parse_morphosyntax_result_v2(reply)
            .map_err(|refusal| refusal.into_server_error(ModelLocality::Local))?;
        admit_ordered_result(result, &items)
    }
}

/// Pair the admitted request's in-order worker results with its items.
fn admit_ordered_result(
    result: MorphosyntaxResultV2,
    payload_items: &MorphosyntaxRequestItems<'_>,
) -> Result<Vec<AdmittedMorphosyntaxResponse>, ServerError> {
    if result.items.len() != payload_items.len() {
        return Err(ServerError::OutputAdmission {
            command: crate::api::ReleasedCommand::Morphotag,
            details: crate::error::OutputAdmissionRefusal::unestablished(format!(
                "morphosyntax V2 returned {} items for {} requests",
                result.items.len(),
                payload_items.len(),
            )),
        });
    }

    let mut ud_responses = Vec::with_capacity(result.items.len());
    for (i, (payload, item_result)) in payload_items.iter().zip(result.items).enumerate() {
        let (raw_sentences, model, repairs) = match item_result {
            MorphosyntaxItemResultV2::Failed { error } => {
                ud_responses.push(AdmittedMorphosyntaxResponse::worker_failed(error));
                continue;
            }
            MorphosyntaxItemResultV2::NoWords => {
                ud_responses.push(AdmittedMorphosyntaxResponse::no_words());
                continue;
            }
            MorphosyntaxItemResultV2::Analyzed {
                raw_sentences,
                model,
                repairs,
            } => (raw_sentences, model, repairs),
        };
        let model = match LanguageBoundModel::admit(model, &payload.lang) {
            Ok(model) => model,
            Err(error) => {
                ud_responses.push(AdmittedMorphosyntaxResponse::worker_failed(format!(
                    "worker item {i}: {error}"
                )));
                continue;
            }
        };
        match WorkerUdSentence::parse(&raw_sentences) {
            Ok(sentence) => {
                ud_responses.push(AdmittedMorphosyntaxResponse::from_worker(
                    sentence, model, repairs,
                ));
            }
            Err(WorkerSentenceRefusal::Parse(error)) => {
                // Log full diagnostics so the failure is debuggable
                // without a replay, then answer this item with its
                // failure: its utterance is declined with the reason and
                // the rest of the file is analysed.
                let words_sent: Vec<&str> = payload
                    .words()
                    .iter()
                    .map(|word| word.text().as_str())
                    .collect();
                let diagnostics = diagnose_parse_failure(&raw_sentences);
                let diag_str = if diagnostics.is_empty() {
                    "no structural issues detected by diagnostics".to_string()
                } else {
                    diagnostics
                        .iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join("; ")
                };
                let raw_json = serde_json::to_string(&raw_sentences)
                    .unwrap_or_else(|_| "<serialization failed>".into());
                warn!(
                    item = i,
                    words = ?words_sent,
                    diagnostics = %diag_str,
                    raw_stanza_output = %raw_json,
                    %error,
                    "Stanza output parse failure: full diagnostics logged"
                );
                ud_responses.push(AdmittedMorphosyntaxResponse::worker_failed(format!(
                    "Failed to parse raw Stanza output for item {i} \
                     (words: {words_sent:?}): {error}. Diagnostics: {diag_str}"
                )));
            }
            Err(error) => ud_responses.push(AdmittedMorphosyntaxResponse::worker_failed(format!(
                "worker item {i}: {error}"
            ))),
        }
    }

    Ok(ud_responses)
}

/// Minimum items per chunk.  Below this threshold, Stanza's per-batch
/// overhead (model forward-pass setup, tokenizer warmup) dominates and
/// splitting provides no throughput benefit.
const MIN_CHUNK_SIZE: usize = 30;

/// Compute how many worker chunks to split a language batch into.
///
/// Returns 1 (no split) when:
/// - Fewer than `MIN_CHUNK_SIZE` items (splitting not worthwhile).
/// - `max_workers` is 1 (only one worker slot available).
///
/// Otherwise returns `min(item_count / MIN_CHUNK_SIZE, max_workers)`.
fn compute_chunk_count(item_count: usize, max_workers: usize) -> usize {
    if item_count < MIN_CHUNK_SIZE || max_workers <= 1 {
        return 1;
    }
    (item_count / MIN_CHUNK_SIZE).clamp(1, max_workers)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use talkbank_model::Location;
    use talkbank_model::Terminator;

    fn batch_item(lang: &str) -> MorphosyntaxBatchItem {
        MorphosyntaxBatchItem::unmergeable(
            Vec::new(),
            Terminator::Period {
                location: Location::Unlocated,
            },
            talkbank_model::model::LanguageCode::new(lang).expect("valid test language code"),
        )
    }

    /// Guards: Morphology chunk count follows the admitted worker count and the population threshold.
    /// Kind: policy
    /// Not a type: A valid population and worker cap still require the chosen threshold and rounding policy.
    /// State: A table covers empty, below threshold, scaling, caps and the defensive zero value.
    /// Concurrency: Pure calculation with no worker processes.
    #[test]
    fn morphology_chunk_count_scales_with_population_and_worker_capacity() {
        for (items, workers, expected) in [
            (0, 4, 1),
            (1, 4, 1),
            (29, 4, 1),
            (30, 4, 1),
            (60, 4, 2),
            (90, 4, 3),
            (120, 4, 4),
            (2_000, 4, 4),
            (500, 2, 2),
            (500, 8, 8),
            (2_000, 1, 1),
            (60, 1, 1),
            (100, 0, 1),
        ] {
            assert_eq!(
                compute_chunk_count(items, workers),
                expected,
                "{items} items, {workers} workers"
            );
        }
    }

    /// Guards: The prepared attachment encodes a borrowed chunk in dispatch
    /// order. A successful reply covers every payload item exactly once.
    /// An analyzed item must match its language and supply one populated sentence.
    /// Kind: wire
    /// Not a type: The attachment and the producer's response are independent
    /// wire bytes, whose count, order, language, sentence shape and fields must be checked.
    /// State: Authored CHAT, a real temporary request attachment, and authored
    /// V2 responses pass through the production decoder and admission.
    /// Concurrency: The prepared request owns its isolated attachment.
    #[test]
    fn prepared_morphosyntax_attachment_admits_the_workers_exact_sentence() {
        use crate::chat_ops::morphosyntax_ops::{MultilingualPolicy, collect_payloads};
        use crate::types::worker_v2::ArtifactRefV2;
        use talkbank_model::model::LanguageCode;

        let source = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Child\n\
                      @ID:\teng|test|CHI|||||Child|||\n\
                      *CHI:\thello .\n*CHI:\tgo !\n@End\n";
        let chat = batchalign_transform::parse::parse_strict(&crate::chat_parser(), source)
            .expect("authored CHAT");
        let lang = LanguageCode::new("eng").unwrap();
        let items = collect_payloads(
            &chat,
            &lang,
            talkbank_model::DeclaredLanguagesRef::new(std::slice::from_ref(&lang)).unwrap(),
            MultilingualPolicy::ProcessAll,
        )
        .batch_items;
        let mwt = MwtDict::from([(
            "gonna".to_owned(),
            vec!["going".to_owned(), "to".to_owned()],
        )]);
        let language = LanguageCode3::eng();
        let analysis = MorphosyntaxRequestMode::for_language(&language, TokenizationMode::Preserve);
        let prepare = || {
            let view =
                MorphosyntaxRequestItems::Borrowed(vec![items[1].as_ref(), items[0].as_ref()]);
            PreparedMorphosyntaxRequest::prepare(analysis, view, &mwt).unwrap()
        };
        let prepared = prepare();
        let [ArtifactRefV2::PreparedText(attachment)] = prepared.request().attachments.as_slice()
        else {
            panic!("the worker must receive one prepared text attachment");
        };
        let payload: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&*attachment.path).unwrap()).unwrap();
        assert_eq!(
            payload,
            serde_json::json!({
                "items": [
                    {"words":["go"], "terminator":"!", "special_forms":[[null,null]], "runs":[1], "lang":"eng"},
                    {"words":["hello"], "terminator":".", "special_forms":[[null,null]], "runs":[1], "lang":"eng"}
                ],
                "mwt":{"gonna":["going","to"]}
            })
        );

        for count in [1, 3] {
            let wrong_count = prepare();
            let reply = serde_json::from_value(serde_json::json!({
                "request_id": wrong_count.request().request_id,
                "outcome": {"kind": "success"},
                "result": {
                    "kind": "morphosyntax_result",
                    "items": vec![MorphosyntaxItemResultV2::NoWords; count]
                },
                "elapsed_s": 0.1
            }))
            .expect("authored worker reply");
            let refusal = wrong_count.admission.admit(reply).unwrap_err();
            assert!(matches!(refusal, ServerError::OutputAdmission { .. }));
            assert!(
                refusal
                    .to_string()
                    .contains(&format!("returned {count} items for 2 requests")),
                "{refusal}"
            );
        }

        let sentence = |word| {
            serde_json::json!([{
                "id": [1], "text": word, "lemma": word, "upos": "INTJ", "head": 0, "deprel": "root"
            }])
        };
        let analyzed = |model_lang, sentences: Vec<serde_json::Value>| {
            serde_json::json!({
                "kind": "analyzed",
                "raw_sentences": sentences,
                "model": {"lang": model_lang, "stanza_version": "1.10.1", "pipeline": "standard"},
                "repairs": []
            })
        };
        let missing_lemma = serde_json::json!([{
            "id": 1, "text": "go", "upos": "INTJ", "head": 0, "deprel": "root"
        }]);
        let cases = [
            (
                prepared,
                analyzed("spa", vec![sentence("go")]),
                "model language spa for a request in eng",
            ),
            (
                prepare(),
                analyzed("eng", vec![serde_json::Value::Null, sentence("go")]),
                "received 2 sentences",
            ),
            (
                prepare(),
                analyzed("eng", Vec::new()),
                "received 0 sentences",
            ),
            (
                prepare(),
                analyzed("eng", vec![serde_json::json!([])]),
                "supplied an empty sentence",
            ),
            (
                prepare(),
                analyzed("eng", vec![missing_lemma]),
                "missing field `lemma`",
            ),
        ];
        for (prepared, bad_reply, reason) in cases {
            let reply: ExecuteResponseV2 = serde_json::from_value(serde_json::json!({
                "request_id": prepared.request().request_id,
                "outcome": {"kind": "success"},
                "result": {
                    "kind": "morphosyntax_result",
                    "items": [bad_reply, analyzed("eng", vec![sentence("hello")])]
                },
                "elapsed_s": 0.1
            }))
            .expect("authored worker response");
            let accepted = prepared.admission.admit(reply).unwrap();
            let [declined, sibling] = accepted.as_slice() else {
                panic!("every payload must have a disposition");
            };
            use batchalign_transform::morphosyntax::UdAnalysis;
            let UdAnalysis::WorkerFailed(detail) = declined.response().analysis() else {
                panic!("the offending reply must decline");
            };
            assert!(
                detail.contains("item 0") && detail.contains(reason),
                "{detail}"
            );
            let UdAnalysis::Sentence { sentence, .. } = sibling.response().analysis() else {
                panic!("the sibling must keep its admitted analysis");
            };
            assert_eq!(sentence.words[0].text.as_str(), "hello");
        }
    }

    /// Guards: The serialized worker request pairs the chosen language with
    /// its effective retokenize flag for ordinary and pre-divided languages.
    /// Kind: wire
    /// Not a type: The Python worker reads JSON. The language policy and the
    /// serialized flag must agree, including when Japanese analysis preserves
    /// the words supplied by the division step.
    /// State: Authored CHAT payloads go through the real attachment and envelope encoder.
    /// Concurrency: Each prepared request owns its temporary attachment and launches no worker.
    #[test]
    fn worker_wire_carries_the_language_bound_tokenization_mode() {
        use crate::chat_ops::morphosyntax_ops::{MultilingualPolicy, collect_payloads};
        use crate::types::worker_v2::TaskRequestV2;
        use talkbank_model::model::LanguageCode;

        for (code, utterance, requested, expected) in [
            ("eng", "hello", TokenizationMode::Preserve, false),
            ("eng", "hello", TokenizationMode::StanzaRetokenize, true),
            (
                "jpn",
                "ねこ が いる",
                TokenizationMode::StanzaRetokenize,
                false,
            ),
        ] {
            let source = format!(
                "@UTF8\n@Begin\n@Languages:\t{code}\n@Participants:\tCHI Child\n\
                 @ID:\t{code}|test|CHI|||||Child|||\n*CHI:\t{utterance} .\n@End\n"
            );
            let chat = batchalign_transform::parse::parse_strict(&crate::chat_parser(), &source)
                .expect("authored transcript parses");
            let language = LanguageCode::new(code).expect("fixture CHAT language");
            let items = collect_payloads(
                &chat,
                &language,
                talkbank_model::DeclaredLanguagesRef::new(std::slice::from_ref(&language))
                    .expect("fixture declaration"),
                MultilingualPolicy::ProcessAll,
            )
            .batch_items;
            let [item] = items.as_slice() else {
                panic!("the authored utterance must provide one worker item");
            };
            let language = LanguageCode3::try_new(code).expect("fixture worker language");
            let mode = MorphosyntaxRequestMode::for_language(&language, requested);
            let request = PreparedMorphosyntaxRequest::prepare(
                mode,
                MorphosyntaxRequestItems::Borrowed(vec![item.as_ref()]),
                &MwtDict::new(),
            )
            .expect("request encodes");
            let TaskRequestV2::Morphosyntax(body) = &request.request().payload else {
                panic!("expected a morphosyntax request");
            };
            let wire = serde_json::to_value(body).expect("worker JSON");
            assert_eq!(wire["lang"], code);
            assert_eq!(wire["retokenize"], expected, "{code} under {requested:?}");
        }
    }

    /// The file's proof from a registry double, not a model download or a
    /// timing-dependent test.
    fn english_file(langs: &[&str]) -> Admitted<Morphosyntax> {
        crate::stanza_registry::StanzaRegistry::admitting(langs)
            .shared()
            .admit(&LanguageCode3::eng())
            .expect("the double admits English")
    }

    /// Guards: A managed file announces the full multilingual total before
    ///   the first group can finish or abort.
    /// Kind: contract
    /// Not a type: The number of planned items by language becomes an
    ///   observable denominator only after publication through the reporter.
    /// State: Two admitted languages, a cancelled dispatch, the real
    ///   progress reporter and a recording sink. No inference is needed.
    /// Concurrency: Cancellation precedes the call. Reporter finish drains
    ///   its channel before the observation.
    #[tokio::test]
    async fn multilingual_progress_declares_later_groups_before_the_first_dispatch() {
        use std::sync::Arc;

        use crate::execution::morphotag::progress::BatchProgressReporter;
        use crate::runner::util::test_sink::RecordingSink;
        use tokio_util::sync::CancellationToken;

        let items = [batch_item("eng"), batch_item("cym"), batch_item("eng")];
        let pool = WorkerPool::new(crate::worker::pool::PoolConfig::for_tests());
        let sink = Arc::new(RecordingSink::default());
        let reporter = BatchProgressReporter::spawn(sink.clone());
        let port = reporter.port(crate::api::DisplayPath::from("mixed.cha"));
        let stop = CancellationToken::new();
        stop.cancel();
        let result = infer_batch(
            &pool,
            &items,
            &english_file(&["eng", "cym"]),
            &MwtDict::default(),
            TokenizationMode::Preserve,
            port.as_ref(),
            Cancellation::Token(&stop),
        )
        .await;
        assert!(matches!(result, Err(ServerError::Cancelled)));
        reporter.finish().await;
        let writes = sink.progress();
        let write = writes
            .last()
            .expect("the admitted batch announces its work");
        assert_eq!(write.current, Some(0));
        assert_eq!(write.total, Some(3));
    }

    /// Guards: A dispatch plan's admitted effective languages retain exact group membership and original payload association.
    /// Kind: contract
    /// Not a type: A mixed-language population can still be grouped or ordered incorrectly after the typed route has bound it.
    /// State: The actual dispatch planner borrows a three-item fixture, a lightweight pool and admitted registry double.
    /// Concurrency: No worker or remote registry executes.
    #[test]
    fn dispatch_plan_binds_supported_groups_to_their_exact_payloads() {
        let items = vec![batch_item("eng"), batch_item("cym"), batch_item("eng")];
        let pool = WorkerPool::new(crate::worker::pool::PoolConfig::for_tests());
        let plan = DispatchPlan::admit(&pool, &items, &english_file(&["eng", "cym"])).unwrap();
        assert!(std::ptr::eq(plan.pool, &pool));
        assert!(std::ptr::eq(plan.items, items.as_slice()));
        assert_eq!(
            plan.groups
                .iter()
                .map(|g| g.language.language().as_ref())
                .collect::<Vec<_>>(),
            vec!["eng", "cym"]
        );
        assert_eq!(plan.groups[0].indices, vec![0, 2]);
        assert_eq!(plan.groups[1].indices, vec![1]);
    }

    /// The groups are admitted by the registry that admitted the file, not
    /// by whatever the pool holds: this pool has no registry at all, which
    /// used to refuse every group with "no registry" although the file had
    /// been admitted.
    /// Guards: An unsupported effective language refuses the mixed plan before any group dispatch.
    /// Kind: policy
    /// Not a type: An admitted primary language can coexist with a request for a catalog entry that does not exist.
    /// State: Two payloads, an inert pool and a deliberately limited admitted registry.
    /// Concurrency: Pure plan construction before any dispatch.
    #[test]
    fn unsupported_effective_language_cannot_receive_a_dispatch_plan() {
        let items = vec![batch_item("eng"), batch_item("que")];
        let pool = WorkerPool::new(crate::worker::pool::PoolConfig::for_tests());
        let Err(ServerError::AnalysisUnavailable(error)) =
            DispatchPlan::admit(&pool, &items, &english_file(&["eng"]))
        else {
            panic!("a mixed plan must refuse before dispatching even its supported group");
        };
        assert_eq!(error.language().as_ref(), "que");
        let crate::stanza_registry::StanzaRefusal::Gap(gap) = error.reason() else {
            panic!("a sibling's refusal is a gap");
        };
        assert_eq!(gap.kind(), &crate::stanza_registry::GapKind::NotInCatalog);
    }
}
