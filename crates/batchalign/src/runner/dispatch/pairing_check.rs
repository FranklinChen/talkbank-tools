//! Dispatch for `check-pairing`: does each transcript belong to its recording?
//!
//! The command is `align`'s shape with a verdict for output. A CHAT transcript
//! comes in, its recording is resolved by align's six-rung media search, and
//! the recording is recognized by align's whole-recording timing-recovery
//! request ([`super::utr::recognize_whole_recording`]): the same engine, cache
//! key and normalization, so checking a folder and then aligning it pays for
//! recognition once. The two sides are cut into one projection
//! ([`TranscriptSide`], [`RecognitionSide`]) and scored by
//! `batchalign_transform::pairing`.
//!
//! # Why a file waits for the job
//!
//! A verdict is relative to the job. "Unsupported" means the transcript's
//! phrases are absent although the job's own supported pairs say a correct
//! pairing would have shown them, and phrases count as distinctive only when
//! few of the job's recordings contain them. So no file can be judged until
//! every file has been recognized or has failed.
//!
//! ```mermaid
//! sequenceDiagram
//!     participant T as file task (one per transcript)
//!     participant C as job assessment
//!     T->>T: take a permit; read, admit, cut the transcript side, resolve media
//!     T->>T: recognize, cut the recognition side (retried by the audio shell)
//!     T->>C: Recognized { pairing, reply }, giving up permit and sender
//!     C->>C: all reports in (every task reported or ended)
//!     C->>C: group by projection, PairingJob::assess
//!     C-->>T: verdict document
//!     T->>T: write `<stem>_pairing.json`, complete the file
//! ```
//!
//! Every file task is spawned at once, because each must outlive its own
//! recognition to receive its verdict. A permit bounds the work a task does
//! before it reports (reading, media conversion, recognition), sized by the
//! job's resource plan as align sizes its files; a task gives the permit up
//! when it reports, so waiting files never keep another from being
//! recognized. A waiting task holds only its two sides' units and its
//! document's facts: the parsed transcript is dropped once its side is cut,
//! and the tokens once theirs is.
//!
//! "Every task reported or ended" is the channel closing: each task owns one
//! sender and moves it into its report ([`AudioFileTask::finalize_success`]
//! consumes the task, so a file reports at most once), and a task that fails
//! or is cancelled drops it. So the assessment cannot wait for a file that
//! will never report.

use std::sync::Arc;

use serde::Serialize;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
use tracing::{info, warn};

use batchalign_transform::pairing::{
    Calibration, JobAssessment, OrderEvidence, PairMeasurement, PairingJob, PairingOutcome,
    Shortfall, Spread, Uncalibrated,
};

use crate::api::{DisplayPath, LanguageCode3, NumWorkers};
use crate::cache::UtteranceCache;
use crate::chat_ops::fa::RecordingId;
use crate::chat_ops::fa::utr::{
    ProjectedPairing, RecognitionSide, TranscriptSide, UtrLexicalUnits,
};
use crate::error::ServerError;
use crate::options::UtrEngine;
use crate::pipeline::PipelineServices;
use crate::runner::DispatchHostContext;
use crate::runner::debug_dumper::DebugDumper;
use crate::scheduling::{FailureCategory, WorkUnitKind};
use crate::store::{PendingJobFile, RunnerJobSnapshot};
use crate::types::request::{DeclaredLanguages, validate_utr_language_support};
use crate::worker::pool::{GpuModelPlan, WorkerPool};

use super::super::util::{
    FileRunTracker, FileStage, FileTaskOutcome, drain_supervised_file_tasks,
    spawn_supervised_file_task,
};
use super::audio_output::FileOutput;
use super::audio_task::{AudioFileTask, AudioTaskReporting, run_audio_file_task};
use super::fa_pipeline::{MediaUnavailable, ResolvedMedia};
use super::plan::PairingCheckPlan;
use super::transcript_input::{
    FileRefusal, PrepareWatcher, StagedTranscript, read_staged_transcript,
};
use super::utr::{UtrRecognition, UtrRecognizer, recognize_whole_recording};
use talkbank_model::validation::ValidChatFile;

// ---------------------------------------------------------------------------
// The job's assessment
// ---------------------------------------------------------------------------

/// One file's pairing, reported to the job's assessment.
///
/// Recordings are keyed by the cache identity the recognition was requested
/// under ([`RecordingId`]): two transcripts of one recording count it once
/// among the recordings that contain a phrase.
struct Recognized {
    pending: Pending,
    pairing: ProjectedPairing<RecordingId>,
}

/// What a file is answered with: its facts and the channel its document goes
/// back on. The scorer carries it as the file key, so each file's answer
/// travels with its own pair rather than being matched to it by position.
struct Pending {
    facts: FileFacts,
    reply: oneshot::Sender<PairingDocument>,
}

/// What a file's document says about the file itself, fixed before scoring.
#[derive(Debug, Serialize)]
struct FileFacts {
    /// The transcript, as the job names it.
    transcript: DisplayPath,
    /// The recording it was resolved to, written with `/`.
    recording: DisplayPath,
    /// The language it was recognized in (its `@Languages:` primary).
    language: LanguageCode3,
    /// The engine that recognized it, by its wire name.
    engine: UtrEngine,
}

/// Collect every report, then score the job and answer each file.
///
/// Returns when the last sender is gone, which is when every file task has
/// either reported or ended without reporting.
async fn assess_job(mut reports: mpsc::UnboundedReceiver<Recognized>) -> JobSummary {
    let mut words = Vec::new();
    let mut characters = Vec::new();
    while let Some(report) = reports.recv().await {
        // Exhaustive, so a third projection must say how it is scored.
        match report.pairing.projection() {
            UtrLexicalUnits::SpaceDelimitedWords => words.push(report),
            UtrLexicalUnits::HanCharacters => characters.push(report),
        }
    }
    JobSummary {
        words: answer(UtrLexicalUnits::SpaceDelimitedWords, words),
        characters: answer(UtrLexicalUnits::HanCharacters, characters),
    }
}

/// Score one projection's files as one job and send each its document.
fn answer(projection: UtrLexicalUnits, reports: Vec<Recognized>) -> GroupSummary {
    let assessment = PairingJob::new(
        reports
            .into_iter()
            .map(|report| (report.pending, report.pairing.into_evidence())),
    )
    .assess();
    let batch = BatchDocument::of(&assessment);
    let produced_by = format!("batchalign3 {}", crate::build_hash());
    let mut summary = GroupSummary::default();
    for pair in assessment.into_pairs() {
        let verdict = VerdictDocument::of(pair.outcome());
        summary.count(&verdict);
        let measurement = MeasurementDocument::of(pair.measurement());
        let Pending { facts, reply } = pair.into_file();
        // A task that was cancelled while waiting has dropped its receiver;
        // its file is already finished by cancellation.
        let _ = reply.send(PairingDocument {
            facts,
            units: projection,
            verdict,
            measurement,
            batch: batch.clone(),
            produced_by: produced_by.clone(),
        });
    }
    summary
}

/// Outcome counts for the job's log line.
#[derive(Debug, Default)]
struct JobSummary {
    words: GroupSummary,
    characters: GroupSummary,
}

#[derive(Debug, Default, Clone, Copy)]
struct GroupSummary {
    supported: usize,
    unsupported: usize,
    too_little: usize,
}

impl GroupSummary {
    fn count(&mut self, verdict: &VerdictDocument) {
        match verdict {
            VerdictDocument::Supported { .. } => self.supported += 1,
            VerdictDocument::Unsupported { .. } => self.unsupported += 1,
            VerdictDocument::TooLittle { .. } => self.too_little += 1,
        }
    }
}

// ---------------------------------------------------------------------------
// The document written per file
// ---------------------------------------------------------------------------

/// `<stem>_pairing.json`: one file's verdict, its measurement and the job
/// it was judged against.
#[derive(Debug, Serialize)]
struct PairingDocument {
    #[serde(flatten)]
    facts: FileFacts,
    /// The units both sides were cut into.
    units: UtrLexicalUnits,
    verdict: VerdictDocument,
    measurement: MeasurementDocument,
    batch: BatchDocument,
    produced_by: String,
}

/// The verdict, with the numbers that decided it.
#[derive(Debug, Serialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
enum VerdictDocument {
    /// The transcript's distinctive phrases occur in the recognition, in
    /// order, far beyond chance.
    Supported {
        /// Order-test z of the anchor chain.
        z: f64,
        /// `broad` or `partial` (the chain covers few tenths of the
        /// transcript: an excerpt, or recognition heard only part).
        spread: SpreadDocument,
        /// Tenths of the transcript the chain starts in.
        deciles: usize,
    },
    /// They do not, although the job's supported pairs say a correct
    /// pairing would have shown ample evidence: the transcript may not
    /// match its recording.
    Unsupported {
        /// Ordered anchors a correct pairing would have shown (raw exposure).
        expected_raw: f64,
        /// The same from repeat-discounted exposure.
        expected_discounted: f64,
    },
    /// Neither can be said.
    TooLittle {
        /// Why.
        reason: ShortfallDocument,
    },
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum SpreadDocument {
    Broad,
    Partial,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ShortfallDocument {
    /// The job has too few supported pairs to say what a correct pairing
    /// shows.
    Uncalibrated,
    /// A correct pairing would have shown too few ordered anchors to tell.
    BelowExpectation {
        expected_raw: f64,
        expected_discounted: f64,
    },
}

impl VerdictDocument {
    fn of(outcome: PairingOutcome) -> Self {
        match outcome {
            PairingOutcome::Supported(support) => {
                let (spread, deciles) = match support.spread() {
                    Spread::Broad(deciles) => (SpreadDocument::Broad, deciles),
                    Spread::Partial(deciles) => (SpreadDocument::Partial, deciles),
                };
                Self::Supported {
                    z: support.score().z().get(),
                    spread,
                    deciles: deciles.get(),
                }
            }
            PairingOutcome::Unsupported(sufficient) => {
                let expected = sufficient.expectations();
                Self::Unsupported {
                    expected_raw: expected.raw().get(),
                    expected_discounted: expected.discounted().get(),
                }
            }
            PairingOutcome::TooLittle(Shortfall::Uncalibrated) => Self::TooLittle {
                reason: ShortfallDocument::Uncalibrated,
            },
            PairingOutcome::TooLittle(Shortfall::BelowExpectation(expected)) => Self::TooLittle {
                reason: ShortfallDocument::BelowExpectation {
                    expected_raw: expected.raw().get(),
                    expected_discounted: expected.discounted().get(),
                },
            },
        }
    }
}

/// The pair's measurement, every count the verdict was decided from.
#[derive(Debug, Serialize)]
struct MeasurementDocument {
    transcript_units: usize,
    testable_phrases: usize,
    shared_anchors: usize,
    ordered_anchors: usize,
    deciles: usize,
    /// `null` when fewer than two anchors are shared (order says nothing).
    order_z: Option<f64>,
    raw_exposure: usize,
    distinctive_exposure: usize,
    discounted_exposure: usize,
}

impl MeasurementDocument {
    fn of(measurement: &PairMeasurement) -> Self {
        let exposure = measurement.exposure();
        Self {
            transcript_units: measurement.transcript_units().get(),
            testable_phrases: measurement.testable().get(),
            shared_anchors: measurement.shared().get(),
            ordered_anchors: measurement.ordered().get(),
            deciles: measurement.deciles().get(),
            order_z: match measurement.order() {
                OrderEvidence::Scored(score) => Some(score.z().get()),
                OrderEvidence::NoSpread => None,
            },
            raw_exposure: exposure.raw().get(),
            distinctive_exposure: exposure.distinctive().get(),
            discounted_exposure: exposure.discounted().get(),
        }
    }
}

/// The job a file was judged against: how many files shared its projection,
/// and what a correct pairing showed among them.
#[derive(Debug, Clone, Serialize)]
struct BatchDocument {
    files: usize,
    calibration: CalibrationDocument,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum CalibrationDocument {
    /// Medians over the job's supported pairs.
    Calibrated {
        supported: usize,
        anchors_per_testable_phrase: f64,
        anchors_per_raw_unit: f64,
        anchors_per_discounted_unit: f64,
    },
    /// Fewer supported pairs than the rule requires.
    TooFewSupported { supported: usize },
    /// No supported pair has repeat-discounted exposure.
    NoDiscountedExposure,
}

impl BatchDocument {
    fn of<F, R>(assessment: &JobAssessment<F, R>) -> Self {
        Self {
            files: assessment.pairs().len(),
            calibration: match assessment.calibration() {
                Calibration::Calibrated(rate) => CalibrationDocument::Calibrated {
                    supported: rate.supported().get(),
                    anchors_per_testable_phrase: rate.per_testable().get(),
                    anchors_per_raw_unit: rate.per_raw().get(),
                    anchors_per_discounted_unit: rate.per_discounted().get(),
                },
                Calibration::Uncalibrated(Uncalibrated::TooFewSupported { found }) => {
                    CalibrationDocument::TooFewSupported {
                        supported: found.get(),
                    }
                }
                Calibration::Uncalibrated(Uncalibrated::NoDiscountedExposure) => {
                    CalibrationDocument::NoDiscountedExposure
                }
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Per-file task
// ---------------------------------------------------------------------------

/// What every file task of one check shares, built once per job.
struct CheckShared {
    job: RunnerJobSnapshot,
    host: DispatchHostContext,
    plan: PairingCheckPlan,
    pool: Arc<WorkerPool>,
    cache: Arc<UtteranceCache>,
    gpu: GpuModelPlan,
    /// Bounds the files between taking a permit and reporting.
    permits: Arc<Semaphore>,
    dumper: DebugDumper,
}

/// One transcript, admitted and cut, with its recording resolved: everything
/// an attempt needs, and nothing a waiting file need not hold.
struct PairingCheckTask {
    shared: Arc<CheckShared>,
    facts: FileFacts,
    media: ResolvedMedia,
    transcript: TranscriptSide<RecordingId>,
    /// Held from before the file is read until it reports.
    permit: OwnedSemaphorePermit,
    /// Moved into the file's report; dropped with the task if it never
    /// reports, which is how the assessment knows to stop waiting for it.
    reports: mpsc::UnboundedSender<Recognized>,
}

#[async_trait::async_trait]
impl AudioFileTask for PairingCheckTask {
    type AttemptOutput = RecognitionSide<RecordingId>;

    async fn run_attempt(
        &mut self,
        _progress_tx: crate::runner::util::ProgressSender,
    ) -> Result<Self::AttemptOutput, ServerError> {
        let shared = &*self.shared;
        let recognition = UtrRecognition {
            recognizer: UtrRecognizer::new(&shared.plan.engine, self.media.original_recording()),
            lang: &self.facts.language,
            services: crate::fa::UtrServices::for_recording(
                PipelineServices::new(&shared.pool, &shared.cache),
                &shared.gpu,
                self.media.identity(),
            ),
            audio: self.media.context(),
            cache_policy: shared.plan.cache_policy,
            filename: self.facts.transcript.as_ref(),
            dumper: &shared.dumper,
        };
        let tokens = recognize_whole_recording(recognition).await?;
        self.transcript
            .recognized(&tokens, self.media.identity().recording_id())
            .map_err(|mismatch| ServerError::Persistence(mismatch.to_string()))
    }

    async fn finalize_success(
        self,
        recognition: Self::AttemptOutput,
    ) -> Result<FileOutput, ServerError> {
        let Self {
            facts,
            transcript,
            permit,
            reports,
            ..
        } = self;
        // A file waiting for the job's verdict holds no permit.
        drop(permit);
        let pairing = transcript
            .join(recognition)
            .map_err(|different| ServerError::Persistence(different.to_string()))?;
        let name = facts.transcript.clone();
        let (reply, verdict) = oneshot::channel();
        report(
            reports,
            Recognized {
                pending: Pending { facts, reply },
                pairing,
            },
        )?;
        let document = verdict.await.map_err(|_| {
            ServerError::Persistence("the job's assessment ended without a verdict".to_owned())
        })?;
        FileOutput::evidence_json(&document, "the pairing verdict", name.as_ref())
    }
}

/// Send a file's report, giving up its sender: the assessment closes once
/// every file's sender is gone.
fn report(
    reports: mpsc::UnboundedSender<Recognized>,
    recognized: Recognized,
) -> Result<(), ServerError> {
    reports
        .send(recognized)
        .map_err(|_| ServerError::Persistence("the job's assessment has ended".to_owned()))
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// Shared runtime the router hands the check.
pub(crate) struct PairingCheckRuntime {
    pub pool: Arc<WorkerPool>,
    pub cache: Arc<UtteranceCache>,
    /// Workers the pool may run, one bound on files at once.
    pub num_workers: NumWorkers,
}

/// Dispatch `check-pairing` over every pending file.
pub(crate) async fn dispatch_pairing_check(
    job: &RunnerJobSnapshot,
    host: &DispatchHostContext,
    runtime: PairingCheckRuntime,
    plan: PairingCheckPlan,
) {
    let sink = host.sink().clone();
    let files_at_once = plan.kernel_plan.files_at_once(runtime.num_workers);
    // A hosted recognizer is paid: prepare every file before any starts,
    // count what the check will send, and hand each file its preparation.
    let starts = match crate::spend::HostedUtr::placement(&plan.engine) {
        crate::spend::Placement::Local => super::paid_work::FileStarts::Free,
        crate::spend::Placement::Hosted(utr) => {
            super::paid_work::count_timing_recovery(
                super::paid_work::UtrPrepass {
                    job,
                    sink: sink.as_ref(),
                    cache: &runtime.cache,
                    tencent: runtime.pool.tencent_engine(),
                    policies: plan.cache_policy,
                    engine: &plan.engine,
                    service: utr,
                },
                super::paid_work::PairingPrepass {
                    job,
                    host,
                    engine: &plan.engine,
                    media_dir: plan.media_dir.as_ref(),
                },
            )
            .await
        }
    };
    let (reports, received) = mpsc::unbounded_channel();
    let assessment = tokio::spawn(assess_job(received));
    let shared = Arc::new(CheckShared {
        job: job.clone(),
        host: host.clone(),
        gpu: plan.gpu_models(),
        permits: Arc::new(Semaphore::new(files_at_once)),
        plan,
        pool: runtime.pool,
        cache: runtime.cache,
        dumper: DebugDumper::new(job.dispatch.options.common().debug_dir.as_deref()),
    });

    let mut tasks = Vec::new();
    for (file, start) in starts.with_files(&job.pending_files) {
        if job.cancel_token.is_cancelled() {
            break;
        }
        let file = file.clone();
        let shared = shared.clone();
        let reports = reports.clone();
        tasks.push(spawn_supervised_file_task(
            file.filename().clone(),
            "check-pairing file task",
            async move { process_one_file(&file, shared, reports, start).await },
        ));
    }
    // Only the file tasks hold senders now.
    drop(reports);

    let abnormal_exits = drain_supervised_file_tasks(sink.as_ref(), &job.cancel_token, tasks).await;
    if abnormal_exits > 0 {
        warn!(
            job_id = %job.identity.job_id,
            abnormal_exits,
            "Supervised check-pairing file tasks exited abnormally"
        );
    }
    match assessment.await {
        Ok(JobSummary { words, characters }) => info!(
            job_id = %job.identity.job_id,
            words_supported = words.supported,
            words_unsupported = words.unsupported,
            words_too_little = words.too_little,
            characters_supported = characters.supported,
            characters_unsupported = characters.unsupported,
            characters_too_little = characters.too_little,
            "Pairing check assessed"
        ),
        Err(error) => warn!(
            job_id = %job.identity.job_id,
            %error,
            "Pairing check assessment task failed"
        ),
    }
}

/// A pairing-check file ready for recognition: its admitted transcript, the
/// language it is recognized in, and its recording.
pub(super) struct PairingFile {
    transcript: ValidChatFile,
    pub(super) language: LanguageCode3,
    pub(super) media: ResolvedMedia,
}

/// Why a pairing-check file stops before recognition. Two variants, because
/// the paid-work count treats them differently: a refused transcript never
/// reaches recognition, an unavailable recording would have but cannot.
pub(super) enum PairingRefusal {
    /// The transcript could not be read or admitted, or its language is one
    /// the engine does not recognize.
    Transcript(FileRefusal),
    /// The recording could not be found, converted or identified.
    Media(MediaUnavailable),
}

impl PairingRefusal {
    fn into_file_refusal(self) -> FileRefusal {
        match self {
            Self::Transcript(refusal) => refusal,
            Self::Media(unavailable) => {
                FileRefusal::new(unavailable.to_string(), FailureCategory::Validation)
            }
        }
    }
}

/// Prepare one file for recognition: read and admit its transcript, read its
/// declared language and check the engine recognizes it, then resolve its
/// recording. The one preparation, run by the file's task and by the
/// paid-work pre-pass alike.
pub(super) async fn prepare_pairing_file(
    job: &RunnerJobSnapshot,
    host: &DispatchHostContext,
    file: &PendingJobFile,
    engine: &crate::options::UtrEngine,
    media_dir: Option<&crate::options::AbsoluteMediaRoot>,
    watcher: PrepareWatcher<'_>,
) -> Result<PairingFile, PairingRefusal> {
    let filename = file.filename().as_ref();
    let StagedTranscript {
        transcript,
        read_path,
    } = read_staged_transcript(job, file, watcher)
        .await
        .map_err(PairingRefusal::Transcript)?;
    let language = DeclaredLanguages::from_document(transcript.document())
        .map_err(|error| {
            PairingRefusal::Transcript(FileRefusal::new(
                format!("check-pairing: file '{filename}': {error}"),
                FailureCategory::Validation,
            ))
        })?
        .primary()
        .clone();
    validate_utr_language_support(&language, engine).map_err(|refusal| {
        PairingRefusal::Transcript(FileRefusal::new(
            refusal.to_string(),
            FailureCategory::Validation,
        ))
    })?;
    watcher.stage(FileStage::ResolvingAudio).await;
    let media = ResolvedMedia::resolve(
        job,
        host,
        filename,
        read_path.as_path(),
        transcript.document(),
        media_dir,
    )
    .await
    .map_err(PairingRefusal::Media)?;
    Ok(PairingFile {
        transcript,
        language,
        media,
    })
}

async fn process_one_file(
    file: &PendingJobFile,
    shared: Arc<CheckShared>,
    reports: mpsc::UnboundedSender<Recognized>,
    start: super::paid_work::FileStart<Result<PairingFile, PairingRefusal>>,
) -> FileTaskOutcome {
    let filename = file.filename().as_ref();
    let sink = shared.host.sink().clone();
    let lifecycle = FileRunTracker::new(sink.as_ref(), filename);
    // Taken before the file is read, so reading, media conversion and
    // recognition are bounded as align bounds them.
    let Ok(permit) = shared.permits.clone().acquire_owned().await else {
        return lifecycle
            .fail(
                "check-pairing: the job's permits closed",
                FailureCategory::System,
            )
            .await
            .into();
    };
    lifecycle
        .begin_first_attempt(WorkUnitKind::FileInfer, FileStage::Reading)
        .await;

    // A paid job's file was prepared by the pre-pass that counted it; a free
    // job's is prepared here, by the same function.
    let prepared = match start {
        super::paid_work::FileStart::Unprepared => {
            prepare_pairing_file(
                &shared.job,
                &shared.host,
                file,
                &shared.plan.engine,
                shared.plan.media_dir.as_ref(),
                PrepareWatcher::Task(&lifecycle),
            )
            .await
        }
        super::paid_work::FileStart::Prepared(prepared) => prepared,
        super::paid_work::FileStart::Cancelled => {
            return lifecycle
                .fail(
                    "check-pairing: cancelled before the file started",
                    FailureCategory::Cancelled,
                )
                .await
                .into();
        }
    };
    let PairingFile {
        transcript,
        language,
        media,
    } = match prepared {
        Ok(ready) => ready,
        Err(refusal) => return refusal.into_file_refusal().fail(&lifecycle).await,
    };
    // The parsed transcript lives only until its side is cut: nothing reads
    // it again.
    let side = TranscriptSide::cut(
        transcript.document(),
        &language,
        media.identity().recording_id(),
    );
    drop(transcript);
    let facts = FileFacts {
        transcript: file.filename().clone(),
        recording: DisplayPath::from(media.original_recording().path().display().to_string()),
        language,
        engine: shared.plan.engine.clone(),
    };
    let transcript = side;

    let task = PairingCheckTask {
        shared: shared.clone(),
        facts,
        media,
        transcript,
        permit,
        reports,
    };
    run_audio_file_task(
        &shared.job,
        sink.clone(),
        file,
        &lifecycle,
        AudioTaskReporting {
            work_unit_kind: WorkUnitKind::FileInfer,
            running_stage: FileStage::Transcribing,
            command_label: "Pairing check",
        },
        task,
    )
    .await
}
