//! Reading one staged transcript for a command that reads, never rewrites, it.
//!
//! `speaker-identify` and `check-pairing` both take a CHAT transcript in and
//! write evidence beside it. Each used to carry its own copy of the read,
//! admit and fail steps; this module is the one copy, so a change to how such
//! a transcript is admitted reaches both commands.

use std::path::Path;

use batchalign_types::paths::ServerPath;

use talkbank_model::model::TranscriptName;
use talkbank_model::validation::ValidChatFile;

use crate::error::ServerError;
use crate::scheduling::FailureCategory;
use crate::store::{PendingJobFile, RunnerJobSnapshot};

use super::super::util::{FileRunTracker, FileStage, FileTaskOutcome, classify_server_error};

/// Admit `source`, read from `path`, as complete, named CHAT with its
/// retained tiers.
///
/// Retained transcript content has no generated-tier exemption: the producer
/// admits the named source once, and attempts only borrow its immutable proof.
pub(super) fn admit_retained_transcript(
    source: &str,
    path: &Path,
) -> Result<ValidChatFile, ServerError> {
    crate::pipeline::text_infer::admit_retained_text(
        &crate::chat_parser(),
        source,
        TranscriptName::for_path(path),
    )
    .map(|source| source.into_valid_file())
}

/// A file's staged transcript, admitted, and the path it was read from.
pub(super) struct StagedTranscript {
    /// The admitted transcript.
    pub transcript: ValidChatFile,
    /// Where it was read: the anchor of the file's media search.
    pub read_path: ServerPath,
}

/// Why a file stops before its work: the message its error carries and how
/// it is classified. Built by the shared preparation steps, which the file's
/// task and the paid-work pre-pass both run, so the task fails with exactly
/// what the pre-pass saw.
pub(super) struct FileRefusal {
    message: String,
    category: FailureCategory,
}

impl FileRefusal {
    /// A refusal with this message and category.
    pub(super) fn new(message: impl Into<String>, category: FailureCategory) -> Self {
        Self {
            message: message.into(),
            category,
        }
    }

    /// Fail the file's task with this refusal.
    pub(super) async fn fail(self, lifecycle: &FileRunTracker<'_>) -> FileTaskOutcome {
        lifecycle.fail(&self.message, self.category).await.into()
    }
}

/// Who watches a file being prepared.
#[derive(Clone, Copy)]
pub(super) enum PrepareWatcher<'a> {
    /// The file's own task, which shows each stage as it is reached.
    Task(&'a FileRunTracker<'a>),
    /// The paid-work pre-pass, which shows its own count instead: no file
    /// has started, so no file's stage moves.
    Prepass,
}

impl PrepareWatcher<'_> {
    /// The file reached `stage`.
    pub(super) async fn stage(self, stage: FileStage) {
        match self {
            Self::Task(lifecycle) => lifecycle.stage(stage).await,
            Self::Prepass => {}
        }
    }
}

/// Read `file`'s staged transcript and admit it. The source text is dropped
/// here, once admitted; nothing after admission reads it.
pub(super) async fn read_staged_transcript(
    job: &RunnerJobSnapshot,
    file: &PendingJobFile,
    watcher: PrepareWatcher<'_>,
) -> Result<StagedTranscript, FileRefusal> {
    let read_path = file.input_path(&job.filesystem.staging_dir);
    let source = tokio::fs::read_to_string(&read_path)
        .await
        .map_err(|error| {
            FileRefusal::new(
                format!("Failed to read input: {error}"),
                FailureCategory::InputMissing,
            )
        })?;
    watcher.stage(FileStage::Parsing).await;
    match admit_retained_transcript(&source, read_path.as_path()) {
        Ok(transcript) => Ok(StagedTranscript {
            transcript,
            read_path,
        }),
        Err(error) => Err(FileRefusal::new(
            error.to_string(),
            classify_server_error(&error),
        )),
    }
}

/// [`read_staged_transcript`] for a task, moving `lifecycle` through its
/// stages; a refusal fails the file and is returned as its outcome.
pub(super) async fn read_retained_transcript(
    job: &RunnerJobSnapshot,
    file: &PendingJobFile,
    lifecycle: &FileRunTracker<'_>,
) -> Result<StagedTranscript, FileTaskOutcome> {
    match read_staged_transcript(job, file, PrepareWatcher::Task(lifecycle)).await {
        Ok(staged) => Ok(staged),
        Err(refusal) => Err(refusal.fail(lifecycle).await),
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    use crate::chat_ops::speaker_identity::{TierSelection, read_utterances};

    const SOURCE: &str = "@UTF8\n@Begin\n@Languages:\teng\n\
        @Participants:\tPAR Participant\n@ID:\teng|test|PAR|||||Participant|||\n\
        @Media:\tsample, audio\n*PAR:\thello . \u{15}0_1000\u{15}\n@End\n";

    /// Guards: Valid speaker input keeps named recording information and timed utterances in one admitted owner.
    /// Kind: transcript
    /// Not a type: CHAT content can parse but still lose fields during named complete admission.
    /// State: One valid named source goes through the actual speaker input adapter.
    /// Concurrency: The transcript remains immutable throughout observation.
    #[test]
    fn complete_named_source_is_the_task_input() {
        let admitted = admit_retained_transcript(SOURCE, std::path::Path::new("sample.cha"))
            .expect("complete source");
        let utterances = read_utterances(admitted.document(), &TierSelection::AllTiers);
        assert_eq!(utterances.len(), 1);
        assert!(matches!(
            utterances[0].timing,
            crate::chat_ops::speaker_identity::UtteranceTiming::Window(_)
        ));
        assert!(matches!(
            crate::media::DeclaredMedia::from_document(admitted.document()),
            crate::media::DeclaredMedia::Expected
        ));
    }

    /// Guards: Complete speaker admission rejects missing headers, corrupt
    /// retained tiers, mismatched filenames and inverted main timing.
    /// Kind: transcript
    /// Not a type: The raw transcript and the filename supply independent bytes
    /// until the named complete CHAT boundary accepts them.
    /// State: One source recipe makes four distinct invalid inputs in memory.
    /// Concurrency: Each input owns its mutated bytes.
    #[test]
    fn filename_and_main_interval_are_part_of_complete_admission() {
        for (source, path) in [
            (SOURCE.to_owned(), "other.cha"),
            (SOURCE.replace("0_1000", "1000_0"), "sample.cha"),
            (SOURCE.replace("@Languages:\teng\n", ""), "sample.cha"),
            (
                SOURCE.replace("@End\n", "%wor:\thello \u{15}invalid\u{15} .\n@End\n"),
                "sample.cha",
            ),
        ] {
            let error = admit_retained_transcript(&source, std::path::Path::new(path))
                .expect_err("named structure must be valid before resolving media");
            assert!(matches!(error, ServerError::ChatAdmission(_)));
            assert_eq!(classify_server_error(&error), FailureCategory::Validation);
        }
    }
}
