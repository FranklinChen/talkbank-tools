//! Forced alignment dispatch and per-file FA pipeline.

use std::path::PathBuf;
use std::sync::Arc;

use crate::api::{DisplayPath, LanguageCode3, NumWorkers};
use crate::cache::UtteranceCache;
use crate::chat_ops::fa::{RecordingIdentity, RecordingIdentityView};
use crate::engine_reports::FaCacheNamespace;
use crate::fa::{AdmittedFaResult, AlignRoute, FaServices, ReadyAlignment, RealignmentRequest};
use crate::params::{AudioContext, FaParams};
use crate::pipeline::PipelineServices;
use crate::provenance::UtrRecoveryStop;
use crate::runner::DispatchHostContext;
use crate::runner::debug_dumper::DebugDumper;
use crate::scheduling::{FailureCategory, WorkUnitKind};
use crate::worker::pool::{GpuModelPlan, WorkerPool};
use async_trait::async_trait;
use tracing::{info, warn};

use crate::store::RunnerJobSnapshot;
use crate::types::request::{
    AdmittedFaParams, DeclaredLanguages, DocumentLanguageError, HeaderLanguageError,
    validate_fa_language_support, validate_utr_language_support,
};

use super::super::util::{
    FileRunTracker, FileStage, FileTaskOutcome, RunnerEventSink, drain_supervised_file_tasks,
    spawn_observed_progress_forwarder, spawn_supervised_file_task,
};
use super::audio_output::{ChatOutput, FileOutput};
use super::audio_task::{
    AudioFileTask, AudioTaskReporting, run_audio_file_once, run_audio_file_task,
};
use super::fa_admission::FaWorkerRefusal;
use super::transcript_input::{FileRefusal, PrepareWatcher};
use super::utr::{PreparedUtrPlan, UtrPassContext, UtrRecognition, UtrRecognizer};
use super::{FaDispatchPlan, FaWorkerAdmission};

/// Requested destinations for the structured FA timeline.
///
/// Durable debug artifacts and ephemeral dashboard traces are independent
/// options. Encoding all four combinations prevents one flag from
/// accidentally gating the other, which previously made `--debug-dir` lose
/// the evidence sidecar unless dashboard tracing was also enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FaEvidenceRetention {
    None,
    DurableOnly,
    TraceOnly,
    DurableAndTrace,
}

impl FaEvidenceRetention {
    const fn requested(durable: bool, trace: bool) -> Self {
        match (durable, trace) {
            (false, false) => Self::None,
            (true, false) => Self::DurableOnly,
            (false, true) => Self::TraceOnly,
            (true, true) => Self::DurableAndTrace,
        }
    }

    const fn requires_timeline(self) -> bool {
        !matches!(self, Self::None)
    }

    const fn stores_trace(self) -> bool {
        matches!(self, Self::TraceOnly | Self::DurableAndTrace)
    }
}

/// Shared runtime dependencies for top-level FA dispatch.
///
/// The runner always passes this set together when it hands an `align` job to
/// the server-owned FA pipeline, so the bundle is the real boundary rather
/// than eight separate parameters.
pub(crate) struct FaDispatchRuntime {
    /// Worker pool used for typed V2 FA requests and any worker-owned UTR work.
    pub pool: Arc<WorkerPool>,
    /// Cache used by FA group reuse and worker result persistence.
    pub cache: Arc<UtteranceCache>,
    /// Maximum number of file tasks to run concurrently for this job.
    pub num_workers: NumWorkers,
}

/// The job's route from a file's declared language to the FA services that
/// align it: the GPU model plan that routes FA requests and their fallbacks,
/// and the gate that admits the language and names the engine.
///
/// The two are used only together, at one step, so they are one value with
/// one transition: [`Self::admit`] takes the file's language and yields an
/// [`AdmittedFaEngine`], and only that can build [`FaServices`]. No stage of
/// the pipeline can therefore run under a cache namespace read off a worker
/// keyed by another language.
#[derive(Clone, Copy)]
struct FaEngineAdmission<'a> {
    gpu: &'a GpuModelPlan,
    gate: &'a FaWorkerAdmission,
}

/// A file language the gate admitted, carrying the namespace every FA cache
/// row and evidence envelope for this file is read and written under.
struct AdmittedFaEngine<'a> {
    gpu: &'a GpuModelPlan,
    cache_namespace: FaCacheNamespace,
}

impl<'a> FaEngineAdmission<'a> {
    /// Admit the file's language. Probed once per language per job by the
    /// gate; a refusal names the language and what the host could not supply.
    async fn admit(
        self,
        lang: &LanguageCode3,
    ) -> Result<AdmittedFaEngine<'a>, Arc<FaWorkerRefusal>> {
        let cache_namespace = self.gate.admit(lang).await?;
        Ok(AdmittedFaEngine {
            gpu: self.gpu,
            cache_namespace,
        })
    }
}

impl AdmittedFaEngine<'_> {
    /// The FA services for this file: the shared pool and cache, under the
    /// admitted namespace and the job's GPU plan, with the cache opened as
    /// the recording's identity permits.
    fn services<'s>(
        &'s self,
        pipeline: PipelineServices<'s>,
        attention_capture_dir: Option<&'s std::path::Path>,
        identity: &RecordingIdentity,
    ) -> FaServices<'s> {
        FaServices {
            pipeline,
            cache_namespace: &self.cache_namespace,
            gpu: self.gpu,
            attention_capture_dir,
            boundary_evidence: crate::chat_ops::fa::BoundaryEvidencePolicy::for_debug(
                attention_capture_dir.is_some(),
            ),
            recording_cache: crate::fa::RecordingCache::for_recording(pipeline.cache, identity),
        }
    }
}

/// Shared per-file FA dependencies.
///
/// Grouping the job snapshot, services, and per-dispatch options here keeps
/// `process_one_fa_file` focused on the file lifecycle rather than repeating a
/// long parameter list for every call site.
struct FaFileContext<'a> {
    /// Immutable runner snapshot for the current job.
    job: &'a RunnerJobSnapshot,
    /// Read-only host/runtime context for media resolution and config access.
    host: DispatchHostContext,
    /// File/job lifecycle sink for runner-side status updates.
    sink: Arc<dyn RunnerEventSink>,
    /// Worker pool and cache shared with every stage; UTR uses only these.
    pipeline: PipelineServices<'a>,
    /// The job's route from a file's declared language to the FA engine that
    /// will align it; the FA services exist only after it admits the file's
    /// language.
    engine: FaEngineAdmission<'a>,
    /// Typed FA parameter bundle.
    fa_params: FaParams,
    /// Optional before-file path for incremental align reruns.
    before_path: Option<&'a std::path::Path>,
    /// Everything timing recovery of an untimed file needs.
    utr: FaUtrSettings<'a>,
    /// Debug artifact writer for offline replay.
    dumper: DebugDumper,
    /// Custom media directory from `--media-dir`.
    media_dir: Option<&'a crate::options::AbsoluteMediaRoot>,
    /// What the file's task starts from: prepared by the paid-work pre-pass
    /// for a paid job, prepared by the task itself for a free one.
    start: super::paid_work::FileStart<AlignPrepared>,
}

/// The job's timing-recovery (UTR) settings, one concern of a file's
/// context: grouped so the per-file context names it once.
struct FaUtrSettings<'a> {
    /// Independently resolved policy for UTR ASR evidence.
    cache_policy: crate::params::UtrCachePolicies,
    /// The UTR engine `--main-bullets` admits for the pre-pass and fallback
    /// paths, or its refusal, which fails every file.
    engine: Result<Option<&'a crate::options::UtrEngine>, crate::chat_ops::fa::ExactRefusesUtr>,
    /// Overlap strategy for `+<` utterances during UTR.
    strategy: super::options::ResolvedUtrStrategy,
}

#[cfg(test)]
mod tests {
    use super::super::media_search::media_search_subdir;
    use super::FaEvidenceRetention;

    /// Guards: Media search composes mapped subdirs with the correct source-path components.
    /// Kind: policy
    /// Not a type: Independent relative path inputs can accidentally repeat or discard a mapped branch.
    /// State: Literal filenames and mapped subdirs exercising actual path selection.
    /// Concurrency: Pure path composition makes no filesystem changes.
    #[test]
    fn media_search_subdir_preserves_mapping_subdir() {
        assert_eq!(
            media_search_subdir("d01oma12a.cha", "French/Newcastle/Discussion/12"),
            "French/Newcastle/Discussion/12"
        );
        assert_eq!(
            media_search_subdir("Discussion/12/d01oma12a.cha", "French/Newcastle"),
            "French/Newcastle/Discussion/12"
        );
    }

    /// Guards: Durable alignment evidence demands its timeline even when dashboard traces are disabled.
    /// Kind: policy
    /// Not a type: The two independently valid evidence options must preserve the durable request's effect.
    /// State: An in-memory retention selection and its timeline capability.
    /// Concurrency: No runner or mutable options.
    #[test]
    fn durable_evidence_does_not_depend_on_dashboard_tracing() {
        let retention = FaEvidenceRetention::requested(true, false);

        assert_eq!(retention, FaEvidenceRetention::DurableOnly);
        assert!(retention.requires_timeline());
        assert!(!retention.stores_trace());
    }
}

/// The recording a file is aligned against, resolved and prepared once.
///
/// Built only by [`Self::resolve`], and held only by [`AlignAudioTask`]: the
/// route that reads audio. The two routes that do not
/// ([`AlignRoute::WithoutRecording`]) have no field of this type, so a
/// complete-`%wor` refresh or a declared no-op cannot be refused for a
/// recording nothing on its route would open. Media resolution used to run
/// for every file before the route was known.
pub(super) struct ResolvedMedia {
    /// The recording as found: the path the Rust-owned UTR engines read.
    original: PathBuf,
    /// The model-facing path and its completed duration result.
    prepared: crate::ensure_wav::MeasuredAudio,
    /// The prepared recording's cache identity, or why it has none.
    identity: RecordingIdentity,
}

/// Why a file's recording could not be made ready, naming the file.
#[derive(Debug, thiserror::Error)]
pub(super) enum MediaUnavailable {
    /// The six-rung search found no recording; its message names every place
    /// it looked.
    #[error("{}", .0.message)]
    Unresolved(super::media_search::UnresolvedMedia),
    /// The recording was found and could not be converted to WAV.
    #[error("Media conversion failed for {filename}: {error}")]
    Conversion {
        /// The transcript whose recording it is.
        filename: String,
        /// The conversion's own account.
        error: crate::ensure_wav::EnsureWavError,
    },
}

impl ResolvedMedia {
    /// Find, convert, identify and measure the recording for one transcript.
    pub(super) async fn resolve(
        job: &RunnerJobSnapshot,
        host: &DispatchHostContext,
        filename: &str,
        read_path: &std::path::Path,
        document: &crate::chat_ops::ChatFile,
        media_dir: Option<&crate::options::AbsoluteMediaRoot>,
    ) -> Result<Self, MediaUnavailable> {
        // The six-rung media search, shared with `speaker-identify` since
        // 2026-09-02. It lives in `media_search` because it states where a
        // corpus keeps its recordings, which is not an alignment fact.
        let original = super::media_search::resolve_transcript_media(
            job,
            host,
            filename,
            read_path,
            || crate::media::DeclaredMedia::from_document(document),
            media_dir,
        )
        .await
        .map_err(MediaUnavailable::Unresolved)?;

        // Convert non-WAV media (e.g. mp4) to WAV via ffmpeg if needed.
        // soundfile (Python) cannot read container formats like mp4 directly.
        let prepared = crate::ensure_wav::prepare_measured_audio(&original)
            .await
            .map_err(|error| MediaUnavailable::Conversion {
                filename: filename.to_owned(),
                error,
            })?;

        // The cache identity: a digest of the recording's content, plus
        // the path/mtime/size identity rows were keyed by before 2026-12-04,
        // so those are carried forward. A recording that cannot be read is
        // still aligned, with no cache read or write, rather than under a
        // path-only key that would replay an earlier version's results.
        let identity = RecordingIdentity::read(&prepared).await;
        if let RecordingIdentityView::Unidentified(why) = identity.view() {
            warn!(filename, %why, "Recording identity unreadable; aligning without the cache");
        }

        match prepared.duration() {
            Ok(duration) => tracing::debug!(audio = %prepared.path().display(),
                length_ms = duration.length().0, basis = ?duration.basis(), "Probed audio duration"),
            Err(error) => {
                warn!(audio = %prepared.path().display(), %error, "Could not determine audio duration")
            }
        }
        Ok(Self {
            original,
            prepared,
            identity,
        })
    }

    /// A recording a test has written itself, measured and identified as
    /// [`Self::resolve`] would, without the media search.
    #[cfg(test)]
    pub(super) async fn for_tests(original: PathBuf) -> Self {
        let prepared = crate::ensure_wav::MeasuredAudio::probe_fixture(original.clone()).await;
        let identity = RecordingIdentity::read(&prepared).await;
        Self {
            original,
            prepared,
            identity,
        }
    }

    /// The recording as FA and worker-hosted UTR engines read it.
    pub(super) const fn context(&self) -> AudioContext<'_> {
        AudioContext::new(&self.prepared, &self.identity)
    }

    /// The prepared recording's cache identity, or why it has none.
    pub(super) const fn identity(&self) -> &RecordingIdentity {
        &self.identity
    }

    /// The recording as found, for the UTR engines that upload it.
    pub(super) fn original_recording(&self) -> OriginalRecording<'_> {
        OriginalRecording(&self.original)
    }
}

/// The recording as found, before any conversion.
///
/// Rev.AI uploads it, and keys its paid evidence by the uploaded bytes, so
/// every UTR pass of a file must hand it the same file. A distinct type from
/// the prepared WAV inside [`AudioContext`], and minted only from a
/// [`ResolvedMedia`], so no pass can give Rev.AI the WAV instead: the fallback
/// pass once did, and a fallback on an mp3 then missed the evidence the first
/// pass had paid for.
#[derive(Clone, Copy)]
pub(super) struct OriginalRecording<'a>(&'a std::path::Path);

impl<'a> OriginalRecording<'a> {
    /// Where the recording is.
    pub(super) const fn path(self) -> &'a std::path::Path {
        self.0
    }

    /// A recording a test has written itself.
    #[cfg(test)]
    pub(super) const fn for_tests(path: &'a std::path::Path) -> Self {
        Self(path)
    }
}

/// The file task for the route that reads the recording: alignment in full,
/// in part, or incrementally against a declared prior.
struct AlignAudioTask<'a> {
    /// Where the output and its evidence go.
    destination: FaOutputDestination<'a>,
    services: FaServices<'a>,
    /// The run's FA parameters and the languages they were admitted against.
    ///
    /// One proof rather than a `FaParams` beside a `LanguageCode3`: the pair
    /// used to be two fields nothing tied together, and the language was read
    /// off the header BEFORE the engine was checked against it, so the task
    /// could be assembled from an engine and a language that had never been
    /// compared. The only way to obtain this value is to pass the check.
    admitted: AdmittedFaParams,
    utr_cache_policy: crate::params::UtrCachePolicies,
    /// The recording, resolved for this route alone.
    media: ResolvedMedia,
    /// The model FA runs on, with the anchors UTR observed on it and the
    /// prior it is aligned against when the run is incremental.
    execution: ReadyAlignExecution,
    utr_strategy: super::options::ResolvedUtrStrategy,
}

/// An initial recovery carries its planning outcome into the FA task. Only
/// this branch can take a fallback permit against that same plan.
enum ReadyAlignExecution {
    WithoutRecovery(ReadyAlignment),
    WithRecovery {
        model: ReadyAlignment,
        recovery: Box<PlannedAlignmentRecovery>,
    },
}

impl ReadyAlignExecution {
    fn model(&self) -> &ReadyAlignment {
        match self {
            Self::WithoutRecovery(model) | Self::WithRecovery { model, .. } => model,
        }
    }
}

#[async_trait]
impl AudioFileTask for AlignAudioTask<'_> {
    type AttemptOutput = AdmittedFaResult;

    async fn run_attempt(
        &mut self,
        progress_tx: crate::runner::util::ProgressSender,
    ) -> Result<Self::AttemptOutput, crate::error::ServerError> {
        let audio = self.media.context();

        // Both branches hand over the SAME document. The incremental one used
        // to serialize `chat_file` into a string that it then parsed back
        // twice, so this task paid a serialization and two parses to give the
        // callee a model it was already holding.
        let model = self.execution.model();
        let document = model.attempt();
        if let Some(before) = model.before() {
            crate::fa::process_fa_incremental(
                before,
                document,
                &audio,
                self.admitted.primary_language(),
                self.services,
                self.admitted.params(),
                Some(&progress_tx),
            )
            .await
        } else {
            crate::fa::run_fa_from_ast(
                document,
                &audio,
                self.admitted.primary_language(),
                self.services,
                self.admitted.params(),
                Some(&progress_tx),
            )
            .await
        }
    }

    async fn finalize_success(
        self,
        fa_result: Self::AttemptOutput,
    ) -> Result<FileOutput, crate::error::ServerError> {
        finalize_fa_output(
            &self.destination,
            fa_result,
            self.admitted.primary_language(),
        )
        .await
    }

    async fn on_retryable_worker_failure(
        &mut self,
        lifecycle: &FileRunTracker<'_>,
        _error: &crate::error::ServerError,
    ) -> Result<(), UtrRecoveryStop> {
        if let ReadyAlignExecution::WithRecovery { model, recovery } = &mut self.execution
            && let Some(pending) = model.fallback()
        {
            info!(
                filename = %self.destination.filename,
                "FA failed with untimed utterances; attempting fallback UTR"
            );
            lifecycle.stage(FileStage::RecoveringTimingFallback).await;

            let media = &self.media;
            pending
                .run(async |engine, file, prior| {
                    recovery
                        .run(
                            file,
                            UtrPassContext {
                                pass: crate::api::UtrPass::Fallback,
                                recognition: UtrRecognition {
                                    recognizer: UtrRecognizer::new(
                                        engine,
                                        media.original_recording(),
                                    ),
                                    lang: self.admitted.primary_language(),
                                    services: self.services.utr(),
                                    audio: media.context(),
                                    cache_policy: self.utr_cache_policy,
                                    filename: &self.destination.filename,
                                    dumper: self.destination.dumper,
                                },
                                aggregation_target: Some(
                                    self.admitted.params().aggregation_target(),
                                ),
                                strategy: &self.utr_strategy,
                            },
                            prior,
                            None,
                        )
                        .await
                })
                .await?;
        }
        Ok(())
    }
}

/// Where one file's aligned output and its evidence go, for the finalization
/// both align tasks share. Built once per file, held by whichever task the
/// route selects.
struct FaOutputDestination<'a> {
    host: DispatchHostContext,
    job_id: crate::api::JobId,
    file_index: usize,
    filename: String,
    dumper: &'a DebugDumper,
    debug_traces: bool,
}

/// Turn an admitted FA result into the file output the writer takes: retain
/// the evidence that was asked for, add the recovery's shortfalls, stamp the
/// provenance. One function for both align tasks, so the two cannot drift in
/// what they retain or how they stamp.
async fn finalize_fa_output(
    destination: &FaOutputDestination<'_>,
    fa_result: AdmittedFaResult,
    language: &LanguageCode3,
) -> Result<FileOutput, crate::error::ServerError> {
    let FaOutputDestination {
        host,
        job_id,
        file_index,
        filename,
        dumper,
        debug_traces,
    } = destination;
    let (file_index, debug_traces) = (*file_index, *debug_traces);
    let retention = FaEvidenceRetention::requested(dumper.is_enabled(), debug_traces);
    // The document leaves as the PROOF `FaAdmission` produced, never as a
    // fresh serialization of the model beside it: that second
    // serialization is what made the L2-gated bytes and the written bytes
    // two different things.
    // The shortfalls (untimed words make the file diagnosed) and the
    // exclusions (notes left out on purpose, which do not) leave with the
    // bytes, whichever way they leave.
    let stamped = fa_result.stamp(language)?;
    let aligned = if retention.requires_timeline() {
        let retained = stamped.retain_evidence();
        dumper
            .dump_retained_fa_evidence(filename, &retained)
            .map_err(|error| {
                crate::error::ServerError::Persistence(format!(
                    "could not retain requested forced-alignment evidence for {filename}: {error}"
                ))
            })?;
        dumper
            .dump_utr_evidence(filename, retained.recovery())
            .map_err(|error| {
                crate::error::ServerError::Persistence(format!(
                    "could not retain requested recovery evidence for {filename}: {error}"
                ))
            })?;
        let (aligned, timeline) = retained.into_parts();
        if retention.stores_trace() {
            let file_traces = crate::types::traces::FileTraces {
                filename: DisplayPath::from(filename.as_str()),
                dp_alignments: Vec::new(),
                asr_pipeline: None,
                fa_timeline: Some(timeline),
                retokenizations: Vec::new(),
            };
            host.trace_store()
                .upsert_file(job_id, file_index, file_traces)
                .await;
        }
        aligned
    } else {
        stamped.into_document()
    };
    let crate::fa::AlignedOutput {
        document,
        shortfalls,
        exclusions,
    } = aligned;

    Ok(FileOutput::Chat(ChatOutput {
        document: document.into(),
        shortfalls,
        exclusions,
    }))
}

/// Dispatch FA (forced alignment) via the server-side infer path.
///
/// Unlike morphosyntax/utseg/translate/coref, FA is per-file: each file has
/// its own audio, so there is no cross-file batching. Files are processed
/// concurrently up to `num_workers` at a time, bounded by a semaphore.
/// Within each file, utterances are grouped into time windows and batched
/// to the worker.
pub(crate) async fn dispatch_fa_infer(
    job: &RunnerJobSnapshot,
    host: &DispatchHostContext,
    runtime: FaDispatchRuntime,
    plan: FaDispatchPlan,
) {
    let job_id = &job.identity.job_id;
    let sink = host.sink().clone();
    // The job's GPU model plan, from the dispatch plan that owns its engines,
    // before the plan's fields are moved out; every file's FA and UTR
    // requests are routed by it.
    let gpu_models = Arc::new(plan.gpu_models());
    // Align has no job-level language: each file declares its own in
    // `@Languages:`, read inside `process_one_fa_file` after parsing, and the
    // FA worker a file reaches is keyed by it. This gate probes that worker
    // the first time the job reaches each language and hands every file of
    // the language the FA engine it reported.
    let admission = Arc::new(FaWorkerAdmission::new(
        runtime.pool.clone(),
        job.dispatch.options.clone(),
        gpu_models.clone(),
        runtime.num_workers,
    ));
    let fa_params = plan.options.fa_params;
    let utr_cache_policy = plan.utr_cache_policy;
    // `--main-bullets exact` keeps untimed utterances untimed; timing
    // recovery exists to time them. The engine the files use is the one the
    // policy admits, decided once for the job; a refusal fails every file.
    let utr_admission = fa_params
        .boundaries
        .main_bullets
        .admit_utr(plan.options.utr_engine);
    let utr_strategy = plan.options.utr_strategy;
    let media_dir = plan.media_dir;
    let file_parallelism = plan.kernel_plan.files_at_once(runtime.num_workers);

    // A job whose admitted timing-recovery engine is hosted prepares every
    // file before any starts, counts what it will send, and hands each file
    // its preparation: the transcript is parsed and the recording resolved
    // once, and no task can send work the count did not see. A refused or
    // absent engine sends nothing, so there is nothing to count.
    let starts = match &utr_admission {
        Ok(Some(engine)) => match crate::spend::HostedUtr::placement(engine) {
            crate::spend::Placement::Local => super::paid_work::FileStarts::Free,
            crate::spend::Placement::Hosted(service) => {
                super::paid_work::count_timing_recovery(
                    super::paid_work::UtrPrepass {
                        job,
                        sink: sink.as_ref(),
                        cache: &runtime.cache,
                        tencent: runtime.pool.tencent_engine(),
                        policies: utr_cache_policy,
                        engine,
                        service,
                    },
                    super::paid_work::AlignPrepass {
                        job,
                        host,
                        fa_params,
                        engine,
                        media_dir: media_dir.as_ref(),
                    },
                )
                .await
            }
        },
        Ok(None) | Err(_) => super::paid_work::FileStarts::Free,
    };

    // Process files concurrently, bounded by available workers.
    let file_sem = Arc::new(tokio::sync::Semaphore::new(file_parallelism));
    let mut tasks = Vec::new();

    for (file, start) in starts.with_files(&job.pending_files) {
        // Check cancellation before spawning
        if job.cancel_token.is_cancelled() {
            break;
        }

        let Ok(permit) = file_sem.clone().acquire_owned().await else {
            tracing::warn!("file semaphore closed during shutdown");
            break;
        };
        let host = host.clone();
        let sink = sink.clone();
        let pool = runtime.pool.clone();
        let cache = runtime.cache.clone();
        let job = job.clone();
        let media_dir = media_dir.clone();
        let admission = admission.clone();
        let gpu_models = gpu_models.clone();
        let file = file.clone();
        let before_path = file.before_path();
        let utr_admission = utr_admission.clone();
        let utr_strategy = utr_strategy.clone();
        let filename = file.filename().clone();

        tasks.push(spawn_supervised_file_task(
            filename,
            "align file task",
            async move {
                let _permit = permit;
                let dumper = DebugDumper::new(job.dispatch.options.common().debug_dir.as_deref());
                let context = FaFileContext {
                    job: &job,
                    host,
                    sink: sink.clone(),
                    pipeline: PipelineServices::new(&pool, &cache),
                    engine: FaEngineAdmission {
                        gpu: &gpu_models,
                        gate: &admission,
                    },
                    fa_params,
                    before_path: before_path.as_ref().map(|p| p.as_path()),
                    utr: FaUtrSettings {
                        cache_policy: utr_cache_policy,
                        engine: match &utr_admission {
                            Ok(engine) => Ok(engine.as_ref()),
                            Err(refused) => Err(*refused),
                        },
                        strategy: utr_strategy,
                    },
                    dumper,
                    media_dir: media_dir.as_ref(),
                    start,
                };
                process_one_fa_file(&file, context).await
            },
        ));
    }

    let abnormal_exits = drain_supervised_file_tasks(sink.as_ref(), &job.cancel_token, tasks).await;
    if abnormal_exits > 0 {
        warn!(
            job_id = %job_id,
            abnormal_exits,
            "Supervised align file tasks exited abnormally"
        );
    }
}

/// A transcript admitted for alignment: read, parsed once, its whole
/// `@Languages:` header read, and the aligner checked against every language
/// it declares.
///
/// Built only by [`admit_align_transcript`], which both the file task and
/// the paid-work pre-pass call, so the pre-pass counts exactly the files the
/// task would take past admission.
pub(super) struct AdmittedAlignTranscript {
    /// Where the transcript was read from; media search starts beside it.
    pub(super) read_path: batchalign_types::paths::ServerPath,
    /// The parsed transcript, before its route is decided.
    pub(super) model: crate::fa::FaWorkingDocument,
    /// The run's FA parameters, admitted against the file's languages.
    pub(super) admitted: AdmittedFaParams,
}

/// Read, parse and admit one transcript for alignment.
pub(super) async fn admit_align_transcript(
    job: &RunnerJobSnapshot,
    file: &crate::store::PendingJobFile,
    fa_params: FaParams,
) -> Result<AdmittedAlignTranscript, FileRefusal> {
    let filename = file.filename().as_ref();
    let read_path = file.input_path(&job.filesystem.staging_dir);
    let chat_text = tokio::fs::read_to_string(&read_path).await.map_err(|e| {
        FileRefusal::new(
            format!("Failed to read input: {e}"),
            FailureCategory::InputMissing,
        )
    })?;

    // Preserve one source parse and admit every reused prior tier before any
    // media preparation or timing-recovery inference. A declared no-op does
    // not consume the optional prior file.
    let model = crate::fa::read_fa_source_named(
        &chat_text,
        talkbank_model::model::TranscriptName::for_path(std::path::Path::new(filename)),
        fa_params.boundaries.main_bullets,
    )
    .map_err(|error| {
        FileRefusal::new(
            error.to_string(),
            crate::runner::util::classify_server_error(&error),
        )
    })?;
    // Read the WHOLE `@Languages:` header in one step. The reading lives on
    // `DeclaredLanguages` rather than here because doing it here is what made
    // header ORDER decide admission: the primary was resolved locally (falling
    // back to the job's then `--lang` for an unreadable first entry) and the
    // secondaries were then taken as `skip(1)`, so the unreadable entry
    // disappeared from the declaration that admission was checked against.
    // There is no fallback now: align has no `--lang`, so the file's header
    // is the only place its language can come from.
    //
    // The whole header, not `first()`: a secondary language reaches words
    // through `[- deu]` precodes and `word@s:deu` markers, and those words
    // travel to the aligner in the same groups as the primary language's.
    let declared_languages = match DeclaredLanguages::from_document(model.document()) {
        Ok(declared) => declared,
        Err(DocumentLanguageError::Unusable(error)) => {
            return Err(FileRefusal::new(
                format!(
                    "align: unusable @Languages declaration: {error}; fix the header before aligning"
                ),
                FailureCategory::Validation,
            ));
        }
        Err(DocumentLanguageError::Header(HeaderLanguageError::UnreadablePrimary { raw })) => {
            return Err(FileRefusal::new(
                format!(
                    "align: file '{filename}' declares `@Languages: {raw}`, which is not a \
                     parseable ISO 639-3 code. Align reads each file's language from its own \
                     header and has no `--lang` to stand in for it; fix the header and re-run."
                ),
                FailureCategory::Validation,
            ));
        }
        Err(DocumentLanguageError::Header(HeaderLanguageError::NoHeader)) => {
            return Err(FileRefusal::new(
                format!(
                    "align: file '{filename}' has no `@Languages:` header. Align reads each \
                     file's language from its own header and has no `--lang` to stand in for \
                     it; add the header (for example `@Languages:\teng`) so the aligner, the \
                     timing-recovery engine and the provenance stamp all name the language \
                     the file actually declares."
                ),
                FailureCategory::Validation,
            ));
        }
    };
    // The selected aligner has to be able to handle every language THIS file
    // declares, and this is the first moment both facts are known: the engine
    // came from the job's options, the languages from `@Languages:` just
    // above. Refusing here costs the operator a message; the alternative,
    // silently aligning with a language-general engine instead, costs them a
    // `%wor` tier produced by a model they did not choose and cannot tell
    // apart afterwards.
    //
    // Both values are MOVED into the check, and what comes back is the proof.
    // The engine that runs and the language this file is processed under are
    // read off it below, so neither can be the pre-check value: the language
    // used to be cloned off the header on the line ABOVE this call, which made
    // "was it validated" a question about statement order.
    let admitted = validate_fa_language_support(declared_languages, fa_params)
        .map_err(|error| FileRefusal::new(error.to_string(), FailureCategory::Validation))?;
    Ok(AdmittedAlignTranscript {
        read_path,
        model,
        admitted,
    })
}

/// Initial utterance recovery as admitted for this recording.
enum AlignTiming {
    AllTimed { timed: usize },
    Recover(Box<PlannedAlignmentRecovery>),
    WithoutEngine { untimed: usize },
}

pub(super) struct PlannedAlignmentRecovery {
    engine: crate::options::UtrEngine,
    plan: Result<PreparedUtrPlan, crate::error::RecordingDurationError>,
}

impl PlannedAlignmentRecovery {
    pub(super) const fn engine(&self) -> &crate::options::UtrEngine {
        &self.engine
    }

    pub(super) fn plan(&self) -> Option<&PreparedUtrPlan> {
        self.plan.as_ref().ok()
    }

    async fn run(
        &self,
        source: &crate::chat_ops::fa::SourceBoundUtrInput<'_>,
        context: UtrPassContext<'_>,
        prior: Option<&crate::provenance::RetainedUtrPass>,
        progress: Option<&crate::runner::util::ProgressSender>,
    ) -> Result<crate::runner::CompletedRecognition, crate::error::ServerError> {
        match &self.plan {
            Ok(plan) => plan.run(source, context, prior, progress).await,
            Err(refusal) => Err(crate::error::ServerError::RecordingDuration(
                refusal.clone(),
            )),
        }
    }
}

/// The file's resolved recording and the recovery plan prepared against it.
pub(super) struct AlignRecording {
    media: ResolvedMedia,
    alignment: crate::fa::ActiveAlignment,
    timing: AlignTiming,
}

impl AlignRecording {
    pub(super) fn prepare(
        media: ResolvedMedia,
        alignment: crate::fa::PendingAlignRecording,
        lang: &LanguageCode3,
        engine: Option<&crate::options::UtrEngine>,
    ) -> Result<Self, crate::types::request::ValidationError> {
        let alignment = alignment.bind_duration(media.context().measured_recording());
        let timing = match (alignment.recovery_input(), engine) {
            (None, _) => AlignTiming::AllTimed {
                timed: alignment.timing_counts().0,
            },
            (Some(source), None) => AlignTiming::WithoutEngine {
                untimed: source.timing_counts().1.get(),
            },
            (Some(source), Some(engine)) => {
                validate_utr_language_support(lang, engine)?;
                let plan = PreparedUtrPlan::prepare(
                    &source,
                    UtrRecognizer::new(engine, media.original_recording()),
                    media.context(),
                    lang,
                );
                AlignTiming::Recover(Box::new(PlannedAlignmentRecovery {
                    engine: engine.clone(),
                    plan,
                }))
            }
        };
        Ok(Self {
            media,
            alignment,
            timing,
        })
    }

    pub(super) fn recovery(&self) -> Option<(&ResolvedMedia, &PlannedAlignmentRecovery)> {
        match &self.timing {
            AlignTiming::Recover(recovery) => Some((&self.media, recovery)),
            AlignTiming::AllTimed { .. } | AlignTiming::WithoutEngine { .. } => None,
        }
    }
}

/// Why an align file's recording half stops it. Separate variants because
/// the paid-work count treats them differently: an unavailable or
/// unidentifiable recording would have been sent but cannot be, while a
/// language the engine does not recognize never reaches recovery.
pub(super) enum AlignRecordingRefusal {
    /// The recording could not be found, converted or measured.
    Media(MediaUnavailable),
    /// The cache is required, and this recording has no cache identity.
    Unidentified(String),
    /// The timing-recovery engine does not recognize the file's language.
    UtrLanguage(crate::types::request::ValidationError),
}

impl AlignRecordingRefusal {
    fn into_file_refusal(self) -> FileRefusal {
        match self {
            Self::Media(unavailable) => {
                FileRefusal::new(unavailable.to_string(), FailureCategory::Validation)
            }
            Self::Unidentified(why) => FileRefusal::new(
                format!("The cache is required, but this recording has no cache identity: {why}"),
                FailureCategory::Validation,
            ),
            Self::UtrLanguage(error) => {
                FileRefusal::new(error.to_string(), FailureCategory::Validation)
            }
        }
    }
}

/// An align file decided up to its forced alignment, by
/// [`prepare_align_file`].
pub(super) enum AlignPrepared {
    /// Not admitted: the file fails with this.
    Refused(FileRefusal),
    /// A route that reads no recording. The route is boxed: it holds the
    /// model, which dwarfs the other variants.
    WithoutRecording {
        admitted: AdmittedFaParams,
        route: Box<crate::fa::NoRecordingRoute>,
    },
    /// The recording route. Boxed: the model dwarfs the other variants.
    NeedsAudio(Box<AlignAudioStart>),
}

/// The recording route of an align file: its admitted parameters, its model,
/// and its recording resolved with its timing decided, or why not.
pub(super) struct AlignAudioStart {
    pub(super) admitted: AdmittedFaParams,
    pub(super) recording: Result<AlignRecording, AlignRecordingRefusal>,
}

/// Prepare one align file: admit its transcript, decide its route, and on
/// the recording route resolve its recording, check its identity against a
/// required cache, and decide its timing recovery, in that order. The one
/// preparation, run by the file's task and by the paid-work pre-pass alike,
/// so the count and the run decide what is sent in one place.
pub(super) async fn prepare_align_file(
    job: &RunnerJobSnapshot,
    host: &DispatchHostContext,
    file: &crate::store::PendingJobFile,
    fa_params: FaParams,
    utr_engine: Option<&crate::options::UtrEngine>,
    media_dir: Option<&crate::options::AbsoluteMediaRoot>,
    watcher: PrepareWatcher<'_>,
) -> AlignPrepared {
    let AdmittedAlignTranscript {
        read_path,
        model,
        admitted,
    } = match admit_align_transcript(job, file, fa_params).await {
        Ok(transcript) => transcript,
        Err(refusal) => return AlignPrepared::Refused(refusal),
    };
    // Decide once from the admitted document. Only the audio route resolves
    // a recording; the other routes use the transcript alone.
    let alignment =
        match AlignRoute::decide(model, RealignmentRequest::from(fa_params.cache_policy)) {
            AlignRoute::WithoutRecording(route) => {
                return AlignPrepared::WithoutRecording {
                    admitted,
                    route: Box::new(route),
                };
            }
            AlignRoute::NeedsAudio(alignment) => alignment,
        };
    watcher.stage(FileStage::ResolvingAudio).await;
    let recording = prepare_align_recording(
        job,
        host,
        file.filename().as_ref(),
        read_path.as_path(),
        alignment,
        media_dir,
        fa_params.cache_policy,
        admitted.primary_language(),
        utr_engine,
    )
    .await;
    AlignPrepared::NeedsAudio(Box::new(AlignAudioStart {
        admitted,
        recording,
    }))
}

/// The recording half of [`prepare_align_file`].
#[allow(clippy::too_many_arguments)] // The one call site passes each fact once.
async fn prepare_align_recording(
    job: &RunnerJobSnapshot,
    host: &DispatchHostContext,
    filename: &str,
    read_path: &std::path::Path,
    alignment: crate::fa::PendingAlignRecording,
    media_dir: Option<&crate::options::AbsoluteMediaRoot>,
    cache_policy: crate::params::CachePolicy,
    lang: &LanguageCode3,
    utr_engine: Option<&crate::options::UtrEngine>,
) -> Result<AlignRecording, AlignRecordingRefusal> {
    let media = ResolvedMedia::resolve(
        job,
        host,
        filename,
        read_path,
        alignment.document(),
        media_dir,
    )
    .await
    .map_err(AlignRecordingRefusal::Media)?;
    // A required cache cannot be met for a recording whose identity cannot
    // be read; say so, rather than report every request's evidence missing.
    match (media.identity.view(), cache_policy) {
        (RecordingIdentityView::Unidentified(why), crate::params::CachePolicy::RequireCache) => {
            return Err(AlignRecordingRefusal::Unidentified(why.to_string()));
        }
        (
            RecordingIdentityView::Unidentified(_) | RecordingIdentityView::Stable(_),
            crate::params::CachePolicy::UseCache
            | crate::params::CachePolicy::SkipCache
            | crate::params::CachePolicy::RequireCache,
        ) => {}
    }
    AlignRecording::prepare(media, alignment, lang, utr_engine)
        .map_err(AlignRecordingRefusal::UtrLanguage)
}

/// Process a single CHAT file through the server-side FA pipeline.
async fn process_one_fa_file(
    file: &crate::store::PendingJobFile,
    context: FaFileContext<'_>,
) -> FileTaskOutcome {
    let FaFileContext {
        job,
        host,
        sink,
        pipeline,
        engine,
        fa_params,
        before_path,
        utr:
            FaUtrSettings {
                cache_policy: utr_cache_policy,
                engine: utr,
                strategy: utr_strategy,
            },
        ref dumper,
        media_dir,
        start,
    } = context;
    let job_id = &job.identity.job_id;
    let file_index = file.file_index();
    let filename = file.filename().as_ref();
    let lifecycle = FileRunTracker::new(sink.as_ref(), filename);

    lifecycle
        .begin_first_attempt(WorkUnitKind::FileForcedAlignment, FileStage::Reading)
        .await;

    let utr_engine = match utr {
        Ok(admitted) => admitted,
        Err(refused) => {
            return lifecycle
                .fail(&refused.to_string(), FailureCategory::Validation)
                .await
                .into();
        }
    };

    // A paid job's file was prepared by the pre-pass that counted it; a free
    // job's is prepared here, by the same function.
    let prepared = match start {
        super::paid_work::FileStart::Unprepared => {
            prepare_align_file(
                job,
                &host,
                file,
                fa_params,
                utr_engine,
                media_dir,
                PrepareWatcher::Task(&lifecycle),
            )
            .await
        }
        super::paid_work::FileStart::Prepared(prepared) => prepared,
        super::paid_work::FileStart::Cancelled => {
            return lifecycle
                .fail(
                    "Cancelled before the file started",
                    FailureCategory::Cancelled,
                )
                .await
                .into();
        }
    };

    let destination = FaOutputDestination {
        host: host.clone(),
        job_id: job_id.clone(),
        file_index,
        filename: filename.to_string(),
        dumper,
        debug_traces: job.dispatch.debug_traces,
    };
    let reporting = AudioTaskReporting {
        work_unit_kind: WorkUnitKind::FileForcedAlignment,
        running_stage: FileStage::Aligning,
        command_label: "Alignment",
    };

    let AlignAudioStart {
        admitted,
        recording,
    } = match prepared {
        AlignPrepared::Refused(refusal) => return refusal.fail(&lifecycle).await,
        AlignPrepared::WithoutRecording { admitted, route } => {
            let params = admitted.params();
            let boundary_evidence =
                crate::chat_ops::fa::BoundaryEvidencePolicy::for_debug(dumper.is_enabled());
            return run_audio_file_once(
                job,
                sink.as_ref(),
                file,
                &lifecycle,
                reporting,
                move || (*route).run(params, boundary_evidence),
                |result| async {
                    finalize_fa_output(&destination, result, admitted.primary_language()).await
                },
            )
            .await;
        }
        AlignPrepared::NeedsAudio(start) => *start,
    };
    let file_lang: LanguageCode3 = admitted.primary_language().clone();

    // The worker this file's requests reach is keyed by its language, and the
    // FA engine that worker reports is the namespace its cache rows are read
    // and written under. Probed once per language per job; a refusal names the
    // language and the fact the host could not supply.
    let engine = match engine.admit(&file_lang).await {
        Ok(engine) => engine,
        Err(refusal) => {
            return lifecycle
                .fail(&refusal.to_string(), refusal.category())
                .await
                .into();
        }
    };

    // A declared `--before` prior is read here, on the one route that aligns
    // against it; the no-recording routes never parse one they would drop.
    let prior = if let Some(path) = before_path {
        let prior_text = match tokio::fs::read_to_string(path).await {
            Ok(text) => text,
            Err(error) => {
                return lifecycle
                    .fail(
                        &format!("Failed to read declared before-file: {error}"),
                        FailureCategory::InputMissing,
                    )
                    .await
                    .into();
            }
        };
        match crate::fa::RetainedFaPrior::admit(&prior_text) {
            Ok(prior) => Some(prior),
            Err(error) => {
                return lifecycle
                    .fail(
                        &error.to_string(),
                        crate::runner::util::classify_server_error(&error),
                    )
                    .await
                    .into();
            }
        }
    } else {
        None
    };

    let AlignRecording {
        media,
        alignment,
        timing,
    } = match recording {
        Ok(recording) => recording,
        Err(refusal) => return refusal.into_file_refusal().fail(&lifecycle).await,
    };
    let alignment = match prior {
        Some(prior) => alignment.with_prior(prior),
        None => alignment,
    };
    // The FA services exist only once the recording's identity is known: the
    // cache they open is the one that identity permits.
    let services = engine.services(
        pipeline,
        job.dispatch.options.common().debug_dir.as_deref(),
        &media.identity,
    );

    // UTR pre-pass: if untimed utterances exist and a UTR engine is configured,
    // run ASR to recover utterance-level timing before FA grouping. The model
    // and the anchors the pass observes on it travel together from here.
    let execution = match timing {
        AlignTiming::AllTimed { timed } => {
            info!(filename, timed, "All utterances timed, skipping UTR");
            ReadyAlignExecution::WithoutRecovery(alignment.without_initial_recovery())
        }
        AlignTiming::Recover(recovery) => {
            let utr_engine = recovery.engine();
            lifecycle.stage(FileStage::RecoveringUtteranceTiming).await;

            // Observed: the pre-pass runs before the audio-file shell, so
            // it installs its own observer, and the file shows "waiting
            // for a worker" while one of its checkouts waits.
            let (utr_progress, utr_waits, utr_forwarder) =
                spawn_observed_progress_forwarder(sink.clone(), filename.to_string());

            let recovered = alignment.recover_initial(utr_engine, async |file| {
                recovery
                    .run(
                        file,
                        UtrPassContext {
                            pass: crate::api::UtrPass::Initial,
                            recognition: UtrRecognition {
                                recognizer: UtrRecognizer::new(
                                    utr_engine,
                                    media.original_recording(),
                                ),
                                lang: &file_lang,
                                services: services.utr(),
                                audio: media.context(),
                                cache_policy: utr_cache_policy,
                                filename,
                                dumper,
                            },
                            aggregation_target: Some(admitted.params().aggregation_target()),
                            strategy: &utr_strategy,
                        },
                        None,
                        Some(&utr_progress),
                    )
                    .await
            });
            let recovered =
                crate::worker::pool::checkout_wait::observing_pool_waits(utr_waits, recovered)
                    .await;
            // Every update the pre-pass sent is published before the next
            // stage.
            drop(utr_progress);
            utr_forwarder.finished().await;
            match recovered {
                Ok(model) => ReadyAlignExecution::WithRecovery { model, recovery },
                Err(UtrRecoveryStop::Cancelled) => {
                    return lifecycle
                        .fail("Timing recovery cancelled", FailureCategory::Cancelled)
                        .await
                        .into();
                }
                Err(UtrRecoveryStop::Failed(failure)) => {
                    return lifecycle
                        .fail(&failure.to_string(), FailureCategory::System)
                        .await
                        .into();
                }
            }
        }
        AlignTiming::WithoutEngine { untimed } => {
            warn!(
                filename,
                untimed,
                "Untimed utterances detected but no UTR engine configured, using interpolation"
            );
            ReadyAlignExecution::WithoutRecovery(alignment.without_initial_recovery())
        }
    };

    let task = AlignAudioTask {
        destination,
        services,
        admitted,
        utr_cache_policy,
        media,
        execution,
        utr_strategy,
    };

    run_audio_file_task(job, sink.clone(), file, &lifecycle, reporting, task).await
}

#[cfg(test)]
mod auto_detect_tests {
    use super::super::media_search::{MediaSearch, SearchedPlace};
    use batchalign_types::paths::{ClientPath, MediaMappingKey, ServerPath};
    use std::collections::BTreeMap;

    /// Regression test: when `--server` is used with a top-level data
    /// directory (e.g. `/Volumes/data-drive/talkbank-data`) the filenames
    /// carry a repo-key prefix (`aphasia-data/English/...`).  The old code
    /// passed only `source_dir` to `infer_media_mapping`, which had no repo
    /// key in its path and always returned `None`, every file failed with
    /// "Cannot find audio file".
    ///
    /// The fix: join `source_dir + parent(filename)` before inference so the
    /// repo key is visible, then use `repo_subdir` directly (no double-join).
    /// Guards: Content-mode path with a repository prefix reaches the actual mapped media file.
    /// Kind: contract
    /// Not a type: An external client's filename can include a key with no local source-root component.
    /// State: Synthetic client/root mapping and a real nested temporary media entry.
    /// Concurrency: The map and directory are owned by the test.
    #[tokio::test]
    async fn auto_detect_media_mapping_content_mode_filename_has_repo_key_prefix() {
        let dir = tempfile::tempdir().unwrap();
        // Set up: /tmp/X/aphasia/English/Protocol/APROCSA/2256_T4.mp3
        let media_root = dir.path().join("aphasia");
        let nested = media_root.join("English/Protocol/APROCSA");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("2256_T4.mp3"), b"mp3").unwrap();

        let source_dir = ClientPath::new("/Volumes/data-drive/talkbank-data".to_string());
        let filename = "aphasia-data/English/Protocol/APROCSA/2256_T4.cha";
        let stem = "2256_T4";

        // Build mappings: aphasia-data → <tempdir>/aphasia
        let mut mappings: BTreeMap<MediaMappingKey, ServerPath> = BTreeMap::new();
        mappings.insert(
            MediaMappingKey::new("aphasia-data"),
            ServerPath::new(media_root.to_str().unwrap().to_string()),
        );

        let infer_client =
            match crate::runner::dispatch::media_search::filename_parent_dir(filename) {
                Some(parent) => source_dir.join(parent),
                None => source_dir.clone(),
            };

        let result = batchalign_types::paths::infer_media_mapping(&infer_client, &mappings);
        assert!(
            result.is_some(),
            "infer_media_mapping should find aphasia-data key in '{}'",
            infer_client.as_str()
        );
        let (_key, inferred_root, repo_subdir) = result.unwrap();

        // repo_subdir already contains the correct path within the volume;
        // do NOT also join mapped_subdir (that would double the path).
        let search_dir = repo_subdir.resolve_on_server(&inferred_root);
        let mut search = MediaSearch::for_stem(stem);
        let found = search
            .try_place(SearchedPlace::InferredMediaMapping {
                root: inferred_root.as_path().to_path_buf(),
                subdir: repo_subdir.as_str().to_owned(),
            })
            .await
            .unwrap();
        assert!(
            found.is_some(),
            "Should find 2256_T4.mp3 under {}",
            search_dir.as_path().display()
        );
    }

    /// An operator's scenario: `source_dir` contains "slabank-data" and
    /// `media_mappings` maps that repo to a media volume, so the auto-detect
    /// rung should find the audio under the inferred subdir.
    ///
    /// This test used to hand-rebuild `infer_media_mapping` with its own string
    /// splitting and then assert `"{repo_suffix}/{mapped_subdir}"`, which is
    /// exactly the double-count the production comment forbids ("Do NOT join
    /// `repo_subdir` with `mapped_subdir` afterwards ... Joining again would
    /// double-count it"). It passed, because it was checking its own
    /// reconstruction rather than the code. It now calls the real inference and
    /// the real search, which is possible only because the rung became a value
    /// something can call.
    /// Guards: Inferred source-path media finds the complete relative directory exactly once.
    /// Kind: contract
    /// Not a type: A mapped client path can produce a complete relative suffix that would be wrong if joined again.
    /// State: An explicit synthetic mapping and owned nested recording entry.
    /// Concurrency: One private filesystem search sees stable names.
    #[tokio::test]
    async fn auto_detect_media_mapping_from_source_path() {
        let dir = tempfile::tempdir().unwrap();
        let media_root = dir.path().join("slabank");
        let nested = media_root.join("French/Newcastle/Photos/13");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("p08aul13.mp3"), b"mp3").unwrap();

        let client_path =
            ClientPath::new("/Users/operator/chat-data/slabank-data/French/Newcastle/Photos/13");
        let mut mappings: BTreeMap<MediaMappingKey, ServerPath> = BTreeMap::new();
        mappings.insert(
            MediaMappingKey::new("slabank-data"),
            ServerPath::new(media_root.to_string_lossy().into_owned()),
        );

        let (key, root, repo_subdir) =
            batchalign_types::paths::infer_media_mapping(&client_path, &mappings)
                .expect("the repo key is a component of the client path");
        assert_eq!(key, MediaMappingKey::new("slabank-data"));
        assert_eq!(
            repo_subdir.to_string(),
            "French/Newcastle/Photos/13",
            "the inferred subdir is COMPLETE; production must not join the \
             mapped subdir onto it"
        );

        let mut search = MediaSearch::for_stem("p08aul13");
        let found = search
            .try_place(SearchedPlace::InferredMediaMapping {
                root: root.as_path().to_path_buf(),
                subdir: repo_subdir.as_str().to_owned(),
            })
            .await
            .unwrap();

        assert_eq!(found, Some(nested.join("p08aul13.mp3")));
    }
}
