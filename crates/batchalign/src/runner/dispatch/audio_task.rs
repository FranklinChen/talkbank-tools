//! Shared outer task shell for audio-backed commands that produce one file.
//!
//! This is intentionally narrower than a full shared audio pipeline. `align`,
//! `transcribe` and `speaker-identify` still own different input preparation
//! and inner execution semantics, but they share the runner-side
//! retry/lifecycle/progress and final writeback shell.
//!
//! # Why the shell is not CHAT-specific
//!
//! It was, until 2026-09-02: `finalize_success` returned a `String` that the
//! shell wrote as CHAT. A command producing a JSON evidence file had nowhere
//! to go, and the honest options were a third copy of this shell or a flag
//! the CHAT path ignored. Returning [`FileOutput`] instead unifies the
//! writeback for all three commands.

use std::sync::Arc;

use async_trait::async_trait;
use tracing::warn;

use crate::error::ServerError;
use crate::recipe_runner::runtime::SourceOutputs;
use crate::runner::util::{
    AfterFailure, FileAttempts, FileRunTracker, FileStage, FileTaskOutcome, RunnerEventSink,
    TerminalRecorded, classify_server_error, spawn_observed_progress_forwarder, user_facing_error,
};
use crate::scheduling::{FailureCategory, WorkUnitKind};
use crate::store::{PendingJobFile, RunnerJobSnapshot};

use super::audio_output::{FileOutput, write_primary_output_artifact};

/// Command-owned inner task for one audio-backed file.
#[async_trait]
pub trait AudioFileTask {
    type AttemptOutput: Send;

    /// Run one inner attempt with a fresh per-attempt progress channel.
    async fn run_attempt(
        &mut self,
        progress_tx: crate::runner::util::ProgressSender,
    ) -> Result<Self::AttemptOutput, ServerError>;

    /// Convert one successful attempt result into the document to persist.
    ///
    /// The task states the KIND of document, because it is the only thing that
    /// knows. The shell then has one writeback path and no flag to get wrong.
    ///
    /// Consumes the task: a file finishes once, so whatever the task gives
    /// up on finishing (a report it sends, a permit it holds) is moved out,
    /// never guarded against a second call.
    async fn finalize_success(self, output: Self::AttemptOutput)
    -> Result<FileOutput, ServerError>;

    /// Optional command-owned recovery step before the shell records a retry.
    /// Unavailable analysis is an output shortfall. Cancellation or a typed
    /// internal recovery fault stops the file; provider errors do not.
    async fn on_retryable_worker_failure(
        &mut self,
        _lifecycle: &FileRunTracker<'_>,
        _error: &ServerError,
    ) -> Result<(), crate::provenance::UtrRecoveryStop> {
        Ok(())
    }
}

/// How one command names itself while the shell reports its progress.
///
/// The three travel together because they are one fact in three fields: what
/// this command is called, which work unit it books, and which stage a user
/// sees while it runs. They were three positional arguments of an eight-argument
/// function, where `WorkUnitKind::FileInfer` and `FileStage::Transcribing`
/// could be swapped between two commands without the compiler noticing.
#[derive(Debug, Clone, Copy)]
pub struct AudioTaskReporting {
    /// The work unit this file books.
    pub work_unit_kind: WorkUnitKind,
    /// The stage a user sees while the attempt runs.
    pub running_stage: FileStage,
    /// The command's name in operator-facing messages.
    pub command_label: &'static str,
}

/// Shared runner-owned shell for one audio-backed file task.
pub async fn run_audio_file_task<Task>(
    job: &RunnerJobSnapshot,
    sink: Arc<dyn RunnerEventSink>,
    file: &PendingJobFile,
    lifecycle: &FileRunTracker<'_>,
    reporting: AudioTaskReporting,
    mut task: Task,
) -> FileTaskOutcome
where
    Task: AudioFileTask + Send,
{
    let writeback = match FileWriteback::plan(job, sink.as_ref(), file, lifecycle, reporting).await
    {
        Ok(writeback) => writeback,
        Err(recorded) => return recorded.into(),
    };
    let mut attempts =
        FileAttempts::begin(lifecycle, reporting.work_unit_kind, reporting.running_stage).await;
    loop {
        // The observer records each checkout of this attempt that waits on a
        // saturated pool (without a deadline); the file shows "waiting for a
        // worker" while one does.
        let (progress_tx, wait_observer, forwarder) =
            spawn_observed_progress_forwarder(sink.clone(), writeback.filename.to_owned());

        let attempt = crate::worker::pool::checkout_wait::observing_pool_waits(
            wait_observer,
            task.run_attempt(progress_tx),
        )
        .await;
        // Every update the attempt sent is published before its next stage.
        forwarder.finished().await;
        match attempt {
            Ok(output) => return writeback.finish(task.finalize_success(output).await).await,
            Err(error) => {
                let AttemptFailure { category, message } = writeback.report_attempt_failure(&error);
                attempts = match attempts.after_error(&error, category, message).await {
                    AfterFailure::Retry(grant) => {
                        // Timing recovery runs while the retry is granted and
                        // not yet spent, so a cancelled recovery ends the file.
                        match task.on_retryable_worker_failure(lifecycle, &error).await {
                            Ok(()) => {}
                            Err(crate::provenance::UtrRecoveryStop::Cancelled) => {
                                return grant
                                    .abandon(
                                        "Timing recovery cancelled",
                                        FailureCategory::Cancelled,
                                    )
                                    .await
                                    .into();
                            }
                            Err(crate::provenance::UtrRecoveryStop::Failed(failure)) => {
                                return grant
                                    .abandon(&failure.to_string(), FailureCategory::System)
                                    .await
                                    .into();
                            }
                        }
                        grant.wait().await
                    }
                    AfterFailure::Recorded(recorded) => return recorded.into(),
                };
            }
        }
    }
}

/// Run a file task that consumes its prepared input and can finish only once.
/// This route has no retry grant or worker progress channel.
pub(super) async fn run_audio_file_once<T, Finalized>(
    job: &RunnerJobSnapshot,
    sink: &dyn RunnerEventSink,
    file: &PendingJobFile,
    lifecycle: &FileRunTracker<'_>,
    reporting: AudioTaskReporting,
    run: impl FnOnce() -> Result<T, ServerError>,
    finalize: impl FnOnce(T) -> Finalized,
) -> FileTaskOutcome
where
    Finalized: std::future::Future<Output = Result<FileOutput, ServerError>>,
{
    let writeback = match FileWriteback::plan(job, sink, file, lifecycle, reporting).await {
        Ok(writeback) => writeback,
        Err(recorded) => return recorded.into(),
    };
    lifecycle.stage(reporting.running_stage).await;
    match run() {
        Ok(output) => writeback.finish(finalize(output).await).await,
        Err(error) => {
            let AttemptFailure { category, message } = writeback.report_attempt_failure(&error);
            lifecycle.fail(&message, category).await.into()
        }
    }
}

/// One file's planned output and the lifecycle that receives its result.
/// Both execution modes consume this same writeback transition.
struct FileWriteback<'a> {
    outputs: SourceOutputs<'a>,
    job: &'a RunnerJobSnapshot,
    sink: &'a dyn RunnerEventSink,
    lifecycle: &'a FileRunTracker<'a>,
    filename: &'a str,
    command_label: &'static str,
}

struct AttemptFailure {
    category: FailureCategory,
    message: String,
}

impl<'a> FileWriteback<'a> {
    async fn plan(
        job: &'a RunnerJobSnapshot,
        sink: &'a dyn RunnerEventSink,
        file: &'a PendingJobFile,
        lifecycle: &'a FileRunTracker<'a>,
        reporting: AudioTaskReporting,
    ) -> Result<Self, TerminalRecorded> {
        let outputs = match SourceOutputs::plan(
            &job.filesystem,
            file,
            job.dispatch.command,
            &job.dispatch.options,
        ) {
            Ok(outputs) => outputs,
            Err(error) => {
                return Err(lifecycle
                    .fail(&error.to_string(), FailureCategory::System)
                    .await);
            }
        };
        Ok(Self {
            outputs,
            job,
            sink,
            lifecycle,
            filename: file.filename().as_ref(),
            command_label: reporting.command_label,
        })
    }

    fn report_attempt_failure(&self, error: &ServerError) -> AttemptFailure {
        let Self {
            job,
            filename,
            command_label,
            ..
        } = self;
        let category = classify_server_error(error);
        let raw_msg = format!("{command_label} failed: {error}");
        warn!(
            job_id = %job.identity.job_id,
            correlation_id = %job.identity.correlation_id,
            filename,
            category = %category,
            raw_error = %raw_msg,
            "Audio command error (raw)"
        );
        AttemptFailure {
            category,
            message: user_facing_error(category, command_label, filename, &raw_msg),
        }
    }

    async fn finish(self, output: Result<FileOutput, ServerError>) -> FileTaskOutcome {
        let Self {
            outputs,
            job,
            sink,
            lifecycle,
            filename,
            command_label,
        } = self;
        let file_output = match output {
            Ok(file_output) => file_output,
            Err(error) => {
                warn!(
                    job_id = %job.identity.job_id,
                    correlation_id = %job.identity.correlation_id,
                    filename,
                    error = %error,
                    "Audio command finalization failed"
                );
                return lifecycle
                    .fail(
                        &format!("Failed to finalize {command_label} output: {error}"),
                        FailureCategory::System,
                    )
                    .await
                    .into();
            }
        };
        lifecycle.stage(FileStage::Writing).await;
        match write_primary_output_artifact(outputs, file_output).await {
            // Both completed and diagnosed output are final.
            Ok(written) => written.record(sink).await.into(),
            Err(error) => {
                warn!(
                    job_id = %job.identity.job_id,
                    correlation_id = %job.identity.correlation_id,
                    filename,
                    error = %error,
                    "Failed to write audio command output"
                );
                lifecycle
                    .fail(&error.operator_message(command_label), error.category())
                    .await
                    .into()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    mod utr_tests;
    use std::collections::BTreeMap;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::api::{
        CorrelationId, JobId, LanguageCode3, LanguageSpec, NumSpeakers, ReleasedCommand,
    };
    use crate::options::{
        AsrEngineName, CommandOptions, CommonOptions, TranscribeOptions, WorTierPolicy,
    };
    use crate::runner::dispatch::audio_output::ChatOutput;
    use crate::scheduling::AttemptOutcome;
    use crate::store::{RunnerDispatchConfig, RunnerFilesystemConfig, RunnerJobIdentity};
    use crate::worker::error::WorkerError;
    use batchalign_types::paths::{ClientPath, ServerPath};

    use crate::runner::util::test_sink::RecordingSink;

    struct FakeAudioTask {
        attempts: Arc<AtomicUsize>,
        recoveries: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl AudioFileTask for FakeAudioTask {
        type AttemptOutput = crate::pipeline::post_validate::PostValidated;

        async fn run_attempt(
            &mut self,
            _progress_tx: crate::runner::util::ProgressSender,
        ) -> Result<Self::AttemptOutput, ServerError> {
            let attempt = self.attempts.fetch_add(1, Ordering::SeqCst);
            if attempt == 0 {
                Err(ServerError::Worker(WorkerError::Stalled {
                    waited_for: crate::worker::LoadingWait::Ready,
                    stall: crate::worker::LoadingStall::new(
                        crate::api::PositiveSeconds::literal::<1>(),
                    ),
                }))
            } else {
                Ok(crate::pipeline::post_validate::PostValidated::for_test(
                    "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n@ID:\teng|test|PAR|||||Participant|||\n*PAR:\thello .\n@End\n",
                    ReleasedCommand::Transcribe,
                ))
            }
        }

        async fn finalize_success(
            self,
            output: Self::AttemptOutput,
        ) -> Result<FileOutput, ServerError> {
            Ok(FileOutput::Chat(ChatOutput {
                document: output.into(),
                shortfalls: Vec::new(),
                exclusions: Vec::new(),
            }))
        }

        async fn on_retryable_worker_failure(
            &mut self,
            _lifecycle: &FileRunTracker<'_>,
            _error: &ServerError,
        ) -> Result<(), crate::provenance::UtrRecoveryStop> {
            self.recoveries.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    enum FileTaskFixture {
        Transcription,
        Alignment,
    }

    /// The selected family, admitted file set and staging owner stay together.
    struct PreparedFileTaskFixture {
        options: CommandOptions,
        filesystem: RunnerFilesystemConfig,
    }

    impl FileTaskFixture {
        fn prepare(self, tmp: &tempfile::TempDir) -> PreparedFileTaskFixture {
            let options = match &self {
                Self::Transcription => CommandOptions::Transcribe(TranscribeOptions {
                    auto_speakers: false,
                    speaker_roster: None,
                    common: CommonOptions::default(),
                    asr_engine: AsrEngineName::Whisper,
                    diarize: false,
                    wor: WorTierPolicy::Omit,
                    merge_abbrev: false.into(),
                    utseg_fallback: false.into(),
                    batch_size: 8,
                }),
                Self::Alignment => CommandOptions::Align(Default::default()),
            };
            let output = crate::store::test_support::admitted(
                tmp.path().join("requested/test.cha").to_str().unwrap(),
            );
            let input = match self {
                Self::Transcription => crate::store::PathsInput {
                    display: "nested/test.mp3".into(),
                    kind: crate::store::InputKind::Media,
                    source: crate::store::test_support::admitted("/input/test.mp3"),
                    output,
                    before: None,
                },
                Self::Alignment => crate::store::PathsInput {
                    display: "nested/test.cha".into(),
                    kind: crate::store::InputKind::Chat,
                    source: crate::store::test_support::admitted("/input/test.cha"),
                    output,
                    before: None,
                },
            };
            PreparedFileTaskFixture {
                options,
                filesystem: RunnerFilesystemConfig {
                    inputs: crate::store::test_support::paths_inputs(vec![input]),
                    staging_dir: ServerPath::new(tmp.path().join("staging")),
                    media_mapping: Default::default(),
                    media_subdir: Default::default(),
                    source_dir: ClientPath::new("/input"),
                },
            }
        }
    }

    impl PreparedFileTaskFixture {
        fn into_snapshot(self) -> RunnerJobSnapshot {
            crate::store::test_support::with_pending(RunnerJobSnapshot {
                identity: RunnerJobIdentity {
                    job_id: JobId::from("audio-shell"),
                    correlation_id: CorrelationId::from("corr-audio-shell"),
                },
                dispatch: RunnerDispatchConfig {
                    command: self.options.command(),
                    lang: LanguageSpec::Resolved(LanguageCode3::eng()),
                    num_speakers: NumSpeakers(1),
                    options: self.options,
                    runtime_state: BTreeMap::new(),
                    debug_traces: false,
                },
                filesystem: self.filesystem,
                cancel_token: CancellationToken::new(),
                pending_files: Vec::new(),
            })
        }
    }

    /// Guards: One retryable attempt recovers once and writes one successful terminal output.
    /// Kind: contract
    /// Not a type: Owned input paths cannot determine how external attempt failures drive retry policy or actual output publication.
    /// State: The real output gate diagnoses a generated CHAT model. The requested and staged artifacts use test-owned paths. The recording sink observes the terminal status.
    /// Concurrency: The attempt and recovery counters are atomics shared only with the one fake task, which the shell runs one attempt at a time; they are read after the awaited run returns, and the temporary directory outlives the write.
    #[tokio::test]
    async fn audio_shell_retries_retryable_worker_failures_then_writes_output() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let job = FileTaskFixture::Transcription.prepare(&tmp).into_snapshot();
        let file = job.pending_files[0].clone();
        let sink_impl = Arc::new(RecordingSink::default());
        let lifecycle = FileRunTracker::new(sink_impl.as_ref(), file.filename().as_ref());
        lifecycle
            .begin_first_attempt(WorkUnitKind::FileInfer, FileStage::ResolvingAudio)
            .await;

        let attempts = Arc::new(AtomicUsize::new(0));
        let recoveries = Arc::new(AtomicUsize::new(0));
        let task = FakeAudioTask {
            attempts: attempts.clone(),
            recoveries: recoveries.clone(),
        };
        let outcome = run_audio_file_task(
            &job,
            sink_impl.clone(),
            &file,
            &lifecycle,
            AudioTaskReporting {
                work_unit_kind: WorkUnitKind::FileInfer,
                running_stage: FileStage::Transcribing,
                command_label: "Transcription",
            },
            task,
        )
        .await;

        assert!(matches!(outcome, FileTaskOutcome::TerminalStateRecorded(_)));
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        assert_eq!(recoveries.load(Ordering::SeqCst), 1);
        assert_eq!(sink_impl.retries().len(), 1);
        assert_eq!(sink_impl.done_files().len(), 1);
        assert!(sink_impl.errors().is_empty());
        assert!(
            std::fs::read_to_string(tmp.path().join("requested/test.cha"))
                .expect("written output")
                .contains("*PAR:\thello .")
        );
    }

    /// Construct a result that reaches the real output gate with E220.
    fn diagnosed_transcript() -> crate::pipeline::post_validate::ProducedOutput {
        use talkbank_model::model::{Line, TierContentItems, UtteranceContent, Word};

        let chat = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n@ID:\teng|test|PAR|||||Participant|||\n*PAR:\thello .\n@End\n";
        let mut file = talkbank_parser_tests::test_error::strict_parse(
            crate::chat_parser().parse_chat_file(chat),
        )
        .expect("fixture parses without errors")
        .into_document();
        for line in file.lines_mut() {
            if let Line::Utterance(utt) = line {
                utt.edit_tiers().main.content.content = TierContentItems::new(vec![
                    UtteranceContent::Word(Box::new(Word::new(
                        talkbank_model::Location::Unlocated,
                        talkbank_model::WordText::new("hello").expect("nonempty fixture word"),
                    ))),
                    UtteranceContent::Word(Box::new(Word::new(
                        talkbank_model::Location::Unlocated,
                        talkbank_model::WordText::new("b2").expect("nonempty fixture word"),
                    ))),
                ]);
            }
        }
        crate::pipeline::post_validate::PostValidated::produced(file, ReleasedCommand::Transcribe)
    }

    /// RED FIRST (2026-10-06): the runner shell writes a diagnosed transcript
    /// and records the file as diagnosed with its findings: not done, not an
    /// error, and not retried.
    /// Guards: The one-shot shell writes diagnosed CHAT and publishes the finding on the terminal attempt.
    /// Kind: contract
    /// Not a type: Consuming the operation ensures it runs once. Admission still depends on real CHAT content, and completion depends on writing that document and recording the diagnostic.
    /// State: Validate the authored `b2` utterance at writeback. The temporary output tree confirms the file is written despite E220, and the recording sink captures the finding on the completed attempt.
    /// Concurrency: This future finishes publishing both output locations and the terminal event before reading its own files. No worker or other test operates on them.
    #[tokio::test]
    async fn one_shot_audio_shell_writes_and_records_a_diagnosed_transcript() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let job = FileTaskFixture::Transcription.prepare(&tmp).into_snapshot();
        let file = job.pending_files[0].clone();
        let sink_impl = Arc::new(RecordingSink::default());
        let lifecycle = FileRunTracker::new(sink_impl.as_ref(), file.filename().as_ref());
        lifecycle
            .begin_first_attempt(WorkUnitKind::FileInfer, FileStage::ResolvingAudio)
            .await;
        let outcome = run_audio_file_once(
            &job,
            sink_impl.as_ref(),
            &file,
            &lifecycle,
            AudioTaskReporting {
                work_unit_kind: WorkUnitKind::FileInfer,
                running_stage: FileStage::Transcribing,
                command_label: "Transcription",
            },
            || Ok(diagnosed_transcript()),
            |document| async {
                Ok(FileOutput::Chat(ChatOutput {
                    document,
                    shortfalls: Vec::new(),
                    exclusions: Vec::new(),
                }))
            },
        )
        .await;

        assert!(matches!(outcome, FileTaskOutcome::TerminalStateRecorded(_)));
        assert!(sink_impl.done_files().is_empty());
        assert!(sink_impl.errors().is_empty());
        assert!(sink_impl.retries().is_empty());
        let diagnosed = sink_impl.diagnosed();
        assert_eq!(diagnosed.len(), 1);
        assert!(
            diagnosed[0]
                .first_findings()
                .iter()
                .any(|finding| finding.code.as_deref() == Some("E220")),
            "{:?}",
            diagnosed[0]
        );
        assert_eq!(
            sink_impl.finished_attempts(),
            vec![AttemptOutcome::Succeeded],
            "the attempt produced and wrote its output"
        );
        let written = std::fs::read_to_string(tmp.path().join("requested/test.cha"))
            .expect("the diagnosed transcript is on disk");
        assert!(written.contains("*PAR:\thello b2 ."), "{written}");
    }
}
