//! Command dispatch routing: decides which dispatch family to invoke for a
//! given job, resolves the selected worker's admitted capabilities, and
//! delegates to the per-command dispatch wrappers.
//!
//! The central function is `dispatch_job_with_execution_context`, which is
//! called by `ExecutionEngine::dispatch_job` after all host-level concerns
//! (memory reservation, preflight, pre-scaling) have been handled.
//!
//! Whether a command can run at all is decided by
//! [`crate::capability::command_supported`], the same rule that decides what
//! `/health` advertises, so a command is never advertised and then refused
//! here for a reason advertisement did not check. Forced alignment is probed
//! per file language instead, inside its dispatch
//! ([`super::dispatch::FaWorkerAdmission`]): align is a per-file command, and
//! the worker a file reaches is keyed by the language that file declares, so
//! there is no job-level worker to read the FA engine (the cache namespace)
//! off. Every job-level refusal goes through [`refuse`] and returns to the
//! run scope, whose claim fails the run with that reason.

use std::sync::Arc;

use tracing::{info, warn};

use crate::api::{NumWorkers, ReleasedCommand};
use crate::command_model::{RunnerDispatchKind, command_runner_dispatch_kind};
use crate::dispatch_language::DispatchLanguage;
use crate::execution::{
    MorphotagRuntimeOptions, PooledWorkerGateway, dispatch_compare_job, dispatch_coref_job,
    dispatch_morphotag_job, dispatch_translate_job, dispatch_utseg_job,
};
use crate::store::RunnerJobSnapshot;
use crate::worker::pool::GpuModelPlan;

use super::context::{
    DispatchEnd, DispatchHostContext, JobDispatchRequest, JobRefusal, RunnerExecutionContext,
};
use super::dispatch::{
    BenchmarkDispatchPlan, BenchmarkDispatchRuntime, FaDispatchPlan, FaDispatchRuntime,
    JobLevelPaidWork, MediaAnalysisDispatchPlan, MediaAnalysisDispatchRuntime,
    MediaAnalysisRequest, PairingCheckPlan, PairingCheckRuntime, PlanRequest,
    TranscribeDispatchPlan, TranscribeDispatchRuntime, count_job_level_paid_work,
    dispatch_benchmark_infer, dispatch_fa_infer, dispatch_media_analysis_v2,
    dispatch_pairing_check, dispatch_transcribe_infer, pre_scale_workers, probe_command_worker,
};
use super::policy::command_requires_chat_infer;
use super::test_echo::dispatch_test_echo_files;

/// Core dispatch router: resolves the selected worker's admitted capabilities,
/// applies the availability rule, selects the dispatch family (batched text,
/// FA, transcribe, benchmark, media-analysis, speaker identity, or test-echo),
/// and delegates.
pub(super) async fn dispatch_job_with_execution_context(
    request: JobDispatchRequest,
    execution: &RunnerExecutionContext,
) -> Result<DispatchEnd, crate::error::ServerError> {
    let JobDispatchRequest {
        preflight,
        num_workers,
    } = request;
    let inputs = preflight.into_inputs();
    let job = inputs.job();
    let host = inputs.host();
    let file_list = inputs.files();
    let command = job.dispatch.command;
    let pool = &execution.pool;
    let cache = &execution.cache;
    let all_chat = inputs.all_chat();

    // Native work shares the managed runner's admission and supervision, but
    // cannot pass through test echo or probing an invented worker task.
    if command_runner_dispatch_kind(command) == RunnerDispatchKind::NativeAudioExport {
        return Ok(crate::execution::native_media::dispatch_audio_export(
            job,
            host,
            file_list,
            num_workers,
        )
        .await);
    }

    if command_requires_chat_infer(command) && !all_chat {
        return Ok(DispatchEnd::Refused(refuse(
            job,
            format!("'{command}' needs CHAT input for every file, and at least one file has none"),
        )));
    }

    // Test-echo workers answer every task and are never probed per command.
    if execution.test_echo_mode {
        dispatch_test_echo_files(job, host.sink().as_ref(), file_list, pool.test_delay_ms()).await;
        return Ok(DispatchEnd::Dispatched);
    }

    // The job's family plan is built BEFORE any worker is probed. It owns the
    // engines the job will run, and the probe must spawn the worker those
    // engines select: probing on the command's main task alone used to give an
    // align job an FA-only worker beside the one its UTR requests needed. A
    // refused plan also fails the job before a model is loaded for it.
    let runner_dispatch_kind = command_runner_dispatch_kind(command);
    let family =
        match FamilyPlan::build(job, host, runner_dispatch_kind, pool.tencent_engine()).await {
            Ok(family) => family,
            // Each file already recorded its own refusal; the run finishes them.
            Err(PlanStop::FilesRefused) => return Ok(DispatchEnd::Dispatched),
            Err(PlanStop::JobRefused(refusal)) => return Ok(DispatchEnd::Refused(refusal)),
        };

    info!(
        job_id = %job.identity.job_id,
        correlation_id = %job.identity.correlation_id,
        command = %command,
        dispatch_kind = ?runner_dispatch_kind,
        "Dispatching job"
    );

    let family = match family {
        // Align probes per file language inside its dispatch: each file's
        // worker is keyed by the language that file declares, and the FA
        // engine that worker reports namespaces that file's cache rows. The
        // job itself carries no language to probe on.
        FamilyPlan::PerFileAudio(plan) => {
            dispatch_fa_infer(
                job,
                host,
                FaDispatchRuntime {
                    pool: pool.clone(),
                    cache: cache.clone(),
                    num_workers,
                },
                plan,
            )
            .await;
            return Ok(DispatchEnd::Dispatched);
        }
        // Each file is recognized in the language it declares, as align's
        // timing recovery recognizes it; no job-level worker exists to probe.
        FamilyPlan::PerFilePairing(plan) => {
            dispatch_pairing_check(
                job,
                host,
                PairingCheckRuntime {
                    pool: pool.clone(),
                    cache: cache.clone(),
                    num_workers,
                },
                plan,
            )
            .await;
            return Ok(DispatchEnd::Dispatched);
        }
        FamilyPlan::JobLevel(family) => family,
    };

    // Probe the exact worker key this command selects, bootstrapping that
    // worker if the pool has not probed it yet, and apply the availability
    // rule to its post-load report. A pool-wide first-worker report can
    // advertise task availability, but it cannot identify the model behind
    // another engine-specific key and must never namespace that key's cache
    // evidence.
    //
    // Capability discovery is language-agnostic: the worker reports its
    // resources.json, which lists every supported language regardless of which
    // lang the worker boots with. The job-level `LanguageSpec` is mapped to its
    // `WorkerLanguage` counterpart (a code-switched pair to its primary
    // language) and forwarded; a per-file text command forwards the `per-file`
    // sentinel, which the Python bootstrap recognises, with `auto`, as a
    // non-ISO value and skips eager Stanza model load for, see
    // `batchalign/worker/_model_loading/bootstrap.py::record_load`. A
    // command that owns its language (coref) is probed in that language
    // (`dispatch_language::probe_language`), because its requests are keyed
    // by it: the probe's `ensure_task` then prepares the worker they reach.
    let gpu_models = family.gpu_models();
    match probe_command_worker(
        pool,
        command,
        crate::dispatch_language::probe_language(command, &job.dispatch.lang),
        &job.dispatch.options,
        &gpu_models,
        crate::infer_retry::Cancellation::Token(&job.cancel_token),
    )
    .await
    {
        Ok(_) => {}
        // The run scope owns cancellation and records the job's end; there
        // is nothing to refuse.
        Err(crate::runner::dispatch::WorkerProbeRefusal::Cancelled) => {
            return Ok(DispatchEnd::Dispatched);
        }
        Err(refusal) => {
            return Ok(DispatchEnd::Refused(refuse(
                job,
                format!("cannot run '{command}': {refusal}"),
            )));
        }
    }
    // The worker is ready and no file has started: count what the job will
    // send to paid services, so the notice precedes every file's work. What
    // is paid is read from the plan the job runs, never its raw options.
    let paid = match &family {
        JobLevelFamily::Transcribe(plan) => {
            JobLevelPaidWork::of_transcription(plan.recordings.job_wide())
        }
        JobLevelFamily::Benchmark(plan) => JobLevelPaidWork::of_transcription(
            crate::runner::dispatch::JobWideTranscribe::of_options(&plan.base_options),
        ),
        JobLevelFamily::MediaAnalysis(MediaAnalysisDispatchPlan::Diarize {
            backend,
            cache_policy,
            ..
        }) => JobLevelPaidWork::of_diarization(*backend, *cache_policy),
        JobLevelFamily::MediaAnalysis(
            MediaAnalysisDispatchPlan::Opensmile { .. } | MediaAnalysisDispatchPlan::Avqi { .. },
        )
        // Speaker identity matches voices on this server.
        | JobLevelFamily::SpeakerIdentity
        | JobLevelFamily::BatchedText(
            BatchedTextCommand::Morphotag
            | BatchedTextCommand::Utseg
            | BatchedTextCommand::Coref
            | BatchedTextCommand::Compare,
        ) => JobLevelPaidWork::Nothing,
        JobLevelFamily::BatchedText(BatchedTextCommand::Translate) => {
            JobLevelPaidWork::of_translation(job)
        }
    };
    count_job_level_paid_work(job, host.sink().as_ref(), paid, pool.tencent_engine()).await;

    // Skipped for per-file text commands (morphotag, translate, coref): they
    // have no job-level language, and pre-scaling against a placeholder would
    // spawn a worker no file is dispatched to; their pipelines spawn
    // per-language workers as they walk the files.
    if !job.dispatch.lang.is_per_file() {
        pre_scale_workers(
            pool,
            command,
            job.dispatch.lang.to_worker_language(),
            num_workers,
            &job.dispatch.options,
            &gpu_models,
        )
        .await;
    }

    match family {
        // Audio-first commands: they take audio input, not CHAT.
        JobLevelFamily::Transcribe(plan) => {
            dispatch_transcribe_infer(
                job,
                host,
                TranscribeDispatchRuntime {
                    pool: pool.clone(),
                    cache: cache.clone(),
                    num_workers,
                },
                plan,
            )
            .await;
        }
        JobLevelFamily::Benchmark(plan) => {
            dispatch_benchmark_infer(
                job,
                host,
                BenchmarkDispatchRuntime {
                    pool: pool.clone(),
                    cache: cache.clone(),
                    num_workers,
                },
                plan,
            )
            .await;
        }
        JobLevelFamily::MediaAnalysis(plan) => {
            dispatch_media_analysis_v2(
                job,
                host,
                MediaAnalysisDispatchRuntime {
                    pool: pool.clone(),
                    cache: cache.clone(),
                    num_workers,
                },
                plan,
            )
            .await;
        }
        JobLevelFamily::SpeakerIdentity => {
            return Ok(
                crate::runner::dispatch::speaker_identity_pipeline::dispatch_speaker_identity(
                    job,
                    host,
                    pool.clone(),
                )
                .await,
            );
        }
        JobLevelFamily::BatchedText(text) => {
            return dispatch_batched_text_command(inputs, execution, num_workers, text).await;
        }
    }

    Ok(DispatchEnd::Dispatched)
}

/// Refuse a whole job with `message`, logged with the job's identity.
///
/// The one route every job-level refusal in this router takes. It records
/// nothing: the refusal travels back to the run scope, whose claim fails the
/// run with this reason on the job and on every file left unfinished.
pub fn refuse(job: &RunnerJobSnapshot, message: String) -> JobRefusal {
    warn!(
        job_id = %job.identity.job_id,
        correlation_id = %job.identity.correlation_id,
        command = %job.dispatch.command,
        "{message}"
    );
    JobRefusal::new(message)
}

/// Run one batched-text command on the recipe-owned execution path.
///
/// Matched on [`BatchedTextCommand`], with no catch-all: every command this
/// path runs has its arm, and the plan cannot name a command it lacks. Each arm
/// demands the language shape its pipeline takes; a shape that disagrees is a
/// programming error in `dispatch_language::language_source`, and the job is
/// refused with both halves named rather than dispatched.
async fn dispatch_batched_text_command(
    inputs: super::preflight::DispatchInputs,
    execution: &RunnerExecutionContext,
    num_workers: NumWorkers,
    text: BatchedTextCommand,
) -> Result<DispatchEnd, crate::error::ServerError> {
    let job = inputs.job();
    let host = inputs.host();
    let command = job.dispatch.command;
    let gateway = PooledWorkerGateway::new(execution.pool.clone(), execution.cache.clone());

    // Where this command's language comes from, resolved ONCE from the command
    // itself. Each dispatcher used to ask its own version of this question of
    // the job's `LanguageSpec`, and the copies disagreed: coref is a per-file
    // command, so submission requires it to arrive as `PerFile`, while its
    // dispatch demanded a resolved code and therefore refused every coref job
    // ever submitted. A per-file command's dispatcher now takes no language at
    // all, and a job-level one takes a `JobLanguage` that exists only because
    // this resolution produced it.
    let dispatch_language = match DispatchLanguage::resolve(command, &job.dispatch.lang) {
        Ok(language) => language,
        Err(refusal) => {
            return Ok(DispatchEnd::Refused(refuse(
                job,
                format!("cannot run '{command}': {refusal}"),
            )));
        }
    };
    // The refusal for an arm whose language shape disagrees with
    // `language_source`. It REFUSES the job: the run fails with this reason.
    let shape_refusal = |language: &DispatchLanguage| {
        let shape = match language {
            DispatchLanguage::PerFile => "per-file",
            DispatchLanguage::Fixed(_) => "fixed",
            DispatchLanguage::Job(_) => "job-level",
        };
        Ok(DispatchEnd::Refused(refuse(
            job,
            format!(
                "'{command}' resolved a {shape} language shape, which its batched-text \
                 pipeline does not take: dispatch_language::language_source disagrees \
                 with runner::routing."
            ),
        )))
    };

    let dispatched = match text {
        BatchedTextCommand::Morphotag => {
            let DispatchLanguage::PerFile = dispatch_language else {
                return shape_refusal(&dispatch_language);
            };
            dispatch_morphotag_job(
                crate::execution::text_io::PreparedTextJob::<MorphotagRuntimeOptions>::prepare(
                    inputs.into_chat()?,
                    num_workers,
                )?,
                Arc::new(gateway),
            )
            .await
        }
        // Compare takes no language either: its internal morphotag of each
        // main transcript reads that file's `@Languages:` header.
        BatchedTextCommand::Compare => {
            let DispatchLanguage::PerFile = dispatch_language else {
                return shape_refusal(&dispatch_language);
            };
            dispatch_compare_job(job, host, &gateway, &job.dispatch.options.common().mwt).await
        }
        BatchedTextCommand::Utseg => {
            let DispatchLanguage::Job(job_language) = &dispatch_language else {
                return shape_refusal(&dispatch_language);
            };
            // Refuse a language with no segmenter before dispatching, for the
            // same reason the transcribe plan does: whether utterance
            // segmentation can run is a property of the language and the
            // fallback policy, and both are known here. The standalone command
            // used to discover it at the worker, which named the wire format
            // rather than the missing model.
            let fallback = job.dispatch.options.utseg_fallback_policy();
            let route = match crate::utseg_route::UtsegRoute::resolve(job_language.code(), fallback)
            {
                Ok(route) => route,
                Err(unavailable) => {
                    return Ok(DispatchEnd::Refused(refuse(job, unavailable.to_string())));
                }
            };
            // The Stanza route reads constituency trees, so a language whose
            // installed catalog entry has no constituency parser is refused
            // here, before any file is read, instead of failing every
            // multi-word item at the worker. The capability probe above has
            // reported the catalog this reads.
            let route = match route.admit(&execution.pool.stanza_registry()) {
                Ok(route) => route,
                Err(unservable) => {
                    return Ok(DispatchEnd::Refused(refuse(job, unservable.to_string())));
                }
            };
            dispatch_utseg_job(
                crate::execution::text_io::PreparedTextJob::prepare(
                    inputs.into_chat()?,
                    num_workers,
                )?,
                Arc::new(gateway),
                &route,
            )
            .await
        }
        // Translation and coreference name their engines on every result
        // they apply, so nothing about the worker's report travels with them.
        // Neither takes a language: translate resolves one per file from that
        // file's `@Languages:` header, and coref is English-only.
        BatchedTextCommand::Translate => {
            let DispatchLanguage::PerFile = dispatch_language else {
                return shape_refusal(&dispatch_language);
            };
            dispatch_translate_job(
                crate::execution::text_io::PreparedTextJob::prepare(
                    inputs.into_chat()?,
                    num_workers,
                )?,
                &gateway,
            )
            .await
        }
        // Its English requests reach the English worker the probe prepared
        // (`dispatch_language::probe_language`).
        BatchedTextCommand::Coref => {
            let DispatchLanguage::Fixed(_) = dispatch_language else {
                return shape_refusal(&dispatch_language);
            };
            dispatch_coref_job(
                crate::execution::text_io::PreparedTextJob::prepare(
                    inputs.into_chat()?,
                    num_workers,
                )?,
                &gateway,
            )
            .await
        }
    };
    dispatched.map(|()| DispatchEnd::Dispatched)
}

/// Fail every pending file of a job whose plan was refused.
///
/// A `warn!` and a bare `return` used to be the whole response, so a job
/// naming an unimplemented engine vanished: no file failed, no error was
/// recorded, and the only trace was one log line nobody was reading. The
/// refusal is a property of the request, so its files fail with
/// `FailureCategory::Validation` and carry the refusal's own message.
pub(super) async fn fail_files_for_refused_plan(
    job: &RunnerJobSnapshot,
    host: &DispatchHostContext,
    refusal: &super::dispatch::DispatchPlanRefusal,
) {
    let message = refusal.to_string();
    warn!(
        job_id = %job.identity.job_id,
        correlation_id = %job.identity.correlation_id,
        command = %job.dispatch.command,
        refusal = %message,
        "Command plan refused; failing this job's files"
    );
    for file in &job.pending_files {
        record_plan_refusal_for_file(host.sink().as_ref(), file.filename().as_ref(), &message)
            .await;
    }
}

/// Record one file's plan refusal against a sink.
///
/// Split out from the loop above so the behaviour can be observed with a
/// recording sink: the whole point of this function is WHICH store writes it
/// makes, and a job snapshot plus a host context is not needed to check that.
///
/// It uses `record_setup_failure`, not a bare `fail`. This is a preflight
/// rejection, so no attempt has been opened for the file, and `fail` alone
/// records a terminal state with no attempt behind it: the operator gets an
/// error with no attempt history. `record_setup_failure` documents itself as
/// the route for exactly this case, and it opens a `FileSetup` attempt without
/// advertising the file as actively processing.
async fn record_plan_refusal_for_file(
    sink: &dyn super::util::RunnerEventSink,
    filename: &str,
    message: &str,
) {
    super::util::FileRunTracker::new(sink, filename)
        .record_setup_failure(message, crate::scheduling::FailureCategory::Validation)
        .await;
}

/// Build one command's dispatch plan, or fail this job's files and answer
/// [`PlanStop::FilesRefused`].
///
/// The four audio dispatchers below each repeated the same six lines: match the
/// plan constructor, and on a refusal call `fail_files_for_refused_plan` and
/// return. One of them getting that wrong is a job that vanishes with nothing
/// recorded, which is the exact failure `DispatchPlanRefusal` was introduced to
/// stop, so the response lives in one place and the call sites state only which
/// plan they want.
async fn plan_or_fail_files<Plan>(
    job: &RunnerJobSnapshot,
    host: &DispatchHostContext,
    from_job: impl FnOnce(
        &RunnerJobSnapshot,
        &crate::host_policy::HostExecutionPolicy,
    ) -> Result<Plan, super::dispatch::DispatchPlanRefusal>,
) -> Result<Plan, PlanStop> {
    match from_job(job, &host.host_policy()) {
        Ok(plan) => Ok(plan),
        Err(refusal) => {
            fail_files_for_refused_plan(job, host, &refusal).await;
            Err(PlanStop::FilesRefused)
        }
    }
}

/// Why no dispatch plan was built. Two different outcomes, so not an
/// `Option`: refused files are already terminal and the run finishes them
/// normally, while a refused job fails the run with its reason.
enum PlanStop {
    /// Every file recorded its own plan refusal.
    FilesRefused,
    /// The job itself cannot run.
    JobRefused(JobRefusal),
}

/// One job's dispatch plan, built from its persisted snapshot before any
/// worker is probed.
///
/// The first level is WHERE the job's worker is probed, so the router cannot
/// probe a job-level worker for a command that has no job-level language: the
/// per-file arm carries no `LoadedCapabilities` and the job-level arm cannot
/// be reached without one.
enum FamilyPlan {
    /// Align: audio-bound and per-file in its language too. Each file's worker
    /// is probed by the language that file declares, inside its dispatch
    /// ([`super::dispatch::FaWorkerAdmission`]).
    PerFileAudio(FaDispatchPlan),
    /// The pairing check: per-file in its language as align is, and its
    /// recognition requests are routed by the plan's UTR backend alone.
    PerFilePairing(PairingCheckPlan),
    /// Every other family: one worker probed before any file is dispatched,
    /// keyed by the job's language, or by the `per-file` sentinel for the
    /// batched text commands that resolve their language per file (their
    /// pipelines spawn per-language workers as they walk the files; the probe
    /// establishes task support).
    JobLevel(JobLevelFamily),
}

/// The dispatch families probed once per job.
///
/// The variant is the dispatch family; the payload is that family's typed
/// plan, which owns the engines the job runs and therefore its GPU models.
enum JobLevelFamily {
    Transcribe(TranscribeDispatchPlan),
    Benchmark(BenchmarkDispatchPlan),
    MediaAnalysis(MediaAnalysisDispatchPlan),
    SpeakerIdentity,
    BatchedText(BatchedTextCommand),
}

/// The commands the batched-text path runs, and nothing else.
///
/// The router matches on this, not on `ReleasedCommand`, so every arm it
/// needs is one the compiler checks: the catch-all over commands it used to
/// carry is gone. The one place a released command becomes one of these is
/// [`BatchedTextCommand::of`], called when the job's plan is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchedTextCommand {
    Morphotag,
    Utseg,
    Translate,
    Coref,
    Compare,
}

impl BatchedTextCommand {
    /// The batched-text command `command` is, if it is one.
    ///
    /// Matched with no catch-all, so a new released command cannot compile
    /// without saying whether the batched-text path runs it.
    const fn of(command: ReleasedCommand) -> Option<Self> {
        match command {
            ReleasedCommand::Morphotag => Some(Self::Morphotag),
            ReleasedCommand::Utseg => Some(Self::Utseg),
            ReleasedCommand::Translate => Some(Self::Translate),
            ReleasedCommand::Coref => Some(Self::Coref),
            ReleasedCommand::Compare => Some(Self::Compare),
            ReleasedCommand::Transcribe
            | ReleasedCommand::TranscribeS
            | ReleasedCommand::Benchmark
            | ReleasedCommand::Opensmile
            | ReleasedCommand::Avqi
            | ReleasedCommand::Diarize
            | ReleasedCommand::SpeakerIdentify
            | ReleasedCommand::Align
            | ReleasedCommand::Convert
            | ReleasedCommand::CheckPairing => None,
        }
    }
}

impl FamilyPlan {
    /// Build the plan for `kind`, or say why not. Every refusal is decided
    /// here, before any worker is probed, so a job that cannot run never has
    /// a model loaded for it.
    async fn build(
        job: &RunnerJobSnapshot,
        host: &DispatchHostContext,
        kind: RunnerDispatchKind,
        tencent: &crate::model_manifest::TencentEngineSetting,
    ) -> Result<Self, PlanStop> {
        Ok(match kind {
            RunnerDispatchKind::NativeAudioExport => {
                // Unreachable through `dispatch_job_with_execution_context`,
                // which runs native commands before planning; refused rather
                // than probed if a future caller gets here.
                return Err(PlanStop::JobRefused(refuse(
                    job,
                    "native command reached worker-backed dispatch".into(),
                )));
            }
            RunnerDispatchKind::TranscribeAudioInfer => Self::JobLevel(JobLevelFamily::Transcribe(
                plan_or_fail_files(job, host, |job, policy| {
                    let request =
                        PlanRequest::from_dispatch(&job.dispatch, job.pending_files.len())?;
                    TranscribeDispatchPlan::from_request(request, policy, tencent)
                })
                .await?,
            )),
            RunnerDispatchKind::BenchmarkAudioInfer => Self::JobLevel(JobLevelFamily::Benchmark(
                plan_or_fail_files(job, host, |job, policy| {
                    let request =
                        PlanRequest::from_dispatch(&job.dispatch, job.pending_files.len())?;
                    BenchmarkDispatchPlan::from_request(request, policy, tencent)
                })
                .await?,
            )),
            RunnerDispatchKind::MediaAnalysisV2 => Self::JobLevel(JobLevelFamily::MediaAnalysis(
                plan_or_fail_files(job, host, |job, policy| {
                    let request = MediaAnalysisRequest::from_dispatch(
                        &job.dispatch,
                        job.pending_files.len(),
                    )?;
                    MediaAnalysisDispatchPlan::from_request(request, policy)
                })
                .await?,
            )),
            // Every input is a transcript: `command_requires_chat_infer`
            // refused the job before planning otherwise.
            RunnerDispatchKind::SpeakerIdentity => Self::JobLevel(JobLevelFamily::SpeakerIdentity),
            RunnerDispatchKind::PairingCheck => Self::PerFilePairing(
                plan_or_fail_files(job, host, |job, policy| {
                    let request =
                        PlanRequest::from_dispatch(&job.dispatch, job.pending_files.len())?;
                    PairingCheckPlan::from_request(request, policy)
                })
                .await?,
            ),
            RunnerDispatchKind::ForcedAlignment => Self::PerFileAudio(
                plan_or_fail_files(job, host, |job, policy| {
                    let request =
                        PlanRequest::from_dispatch(&job.dispatch, job.pending_files.len())?;
                    FaDispatchPlan::from_request(request, policy)
                })
                .await?,
            ),
            // The catalog's declared kind and the router's own list are two
            // facts; a command declared batched-text with no pipeline here is
            // refused before any worker is probed.
            RunnerDispatchKind::BatchedTextInfer => {
                match BatchedTextCommand::of(job.dispatch.command) {
                    Some(text) => Self::JobLevel(JobLevelFamily::BatchedText(text)),
                    None => {
                        return Err(PlanStop::JobRefused(refuse(
                            job,
                            format!(
                                "'{}' is declared BatchedTextInfer in the command catalog, but the \
                             batched-text path has no pipeline for it.",
                                job.dispatch.command
                            ),
                        )));
                    }
                }
            }
        })
    }
}

impl JobLevelFamily {
    /// The GPU-profile engines the job's requests name, which key the one
    /// worker the router probes and pre-scales. The per-file family derives
    /// its own from its plan inside `dispatch_fa_infer`.
    fn gpu_models(&self) -> GpuModelPlan {
        match self {
            Self::Transcribe(plan) => plan.gpu_models(),
            Self::Benchmark(plan) => plan.gpu_models(),
            Self::MediaAnalysis(plan) => plan.gpu_models(),
            Self::SpeakerIdentity => GpuModelPlan::speaker_identity(),
            Self::BatchedText(_) => GpuModelPlan::without_engines(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BatchedTextCommand, record_plan_refusal_for_file};
    use crate::ReleasedCommand;
    use crate::command_model::{RunnerDispatchKind, command_runner_dispatch_kind};
    use crate::runner::util::test_sink::RecordingSink;
    use crate::scheduling::{FailureCategory, WorkUnitKind};

    /// RED FIRST (review item 3): a refused plan used to call `fail` with no
    /// `start_file_attempt` before it, so the file went terminal with no
    /// attempt history at all. `record_setup_failure` is the documented route
    /// for a preflight rejection that still wants one.
    #[tokio::test]
    async fn a_refused_plan_records_a_setup_attempt_before_failing_the_file() {
        let sink = RecordingSink::default();
        record_plan_refusal_for_file(
            &sink,
            "sample.cha",
            "command plan could not be built from job options",
        )
        .await;

        let attempts = sink.attempts();
        assert_eq!(
            attempts.len(),
            1,
            "a refused file must still get an attempt: {attempts:?}"
        );
        assert_eq!(attempts[0].filename, "sample.cha");
        assert_eq!(attempts[0].work_unit_kind, WorkUnitKind::FileSetup);

        let errors = sink.errors();
        assert_eq!(errors.len(), 1, "the file must also fail: {errors:?}");
        assert_eq!(errors[0].category, FailureCategory::Validation);
        assert!(
            errors[0].error.contains("could not be built"),
            "the failure must carry the refusal's own message, got: {}",
            errors[0].error
        );
    }

    /// Guards: Every command the catalog declares `BatchedTextInfer` is one
    /// `BatchedTextCommand::of` admits, so no such job is refused at planning.
    /// Kind: policy
    /// Not a type: The dispatch kind is a value in the const command catalog;
    /// the compiler cannot relate a table entry to the `of` match, and folding
    /// the catalog's kinds into typed families is recorded as owed.
    /// State: Pure reads of the static catalog and the conversion.
    /// Concurrency: No shared state; one synchronous loop.
    #[test]
    fn every_batched_text_command_has_a_named_arm() {
        for command in ReleasedCommand::ALL {
            if command_runner_dispatch_kind(command) == RunnerDispatchKind::BatchedTextInfer {
                assert!(
                    BatchedTextCommand::of(command).is_some(),
                    "{command} declares BatchedTextInfer but the batched-text path has no \
                     pipeline for it, so every job for it would be refused. Add it to \
                     BatchedTextCommand."
                );
            }
        }
    }
}
