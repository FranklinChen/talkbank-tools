//! Shared output-finalization for audio-backed commands.
//!
//! `align` and `transcribe` both produce one primary CHAT artifact per file.
//! `speaker-identify` is audio-backed in exactly the same way and produces a
//! JSON evidence document instead. Keeping the persistence policy in one place makes the
//! per-file orchestrators easier to test and stops the three drifting.
//!
//! # Why the document and its kind travel together
//!
//! [`FileOutput`] is a sum, not a `String` beside a flag. The task that
//! produced the document is the only thing that knows what kind it is, and
//! pairing "here is some text" with "and by the way write it as CHAT" at a
//! separate call site is a relationship maintained by convention, where the
//! wrong combination type-checks.

#[cfg(test)]
use crate::api::{DisplayPath, ReleasedCommand};
use crate::pipeline::post_validate::{
    Exclusion, OutputReport, PostValidationFailure, ProducedOutput, Shortfall,
};
use crate::recipe_runner::materialize::PlannedMaterializedFile;
use crate::recipe_runner::runtime::{
    OutputSourceIdentity, SourceOutputs, write_chat_output_artifact_with_provenance_gate,
    write_text_output_artifact,
};
use crate::scheduling::FailureCategory;
#[cfg(test)]
use crate::store::RunnerFilesystemConfig;

/// A judged CHAT document with what the writer must report beside it.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatOutput {
    /// The judged CHAT document.
    pub(crate) document: ProducedOutput,
    /// Requested work the document does not carry, reported with the
    /// file's outcome whatever the document's standing.
    pub(crate) shortfalls: Vec<Shortfall>,
    /// Parts of the input the producer left out on purpose, reported with
    /// the file's outcome as information; they never diagnose it.
    pub(crate) exclusions: Vec<Exclusion>,
}

/// What one per-file attempt produced, and therefore how it is persisted.
///
/// `Eq` is deliberately absent: a `PostValidated` now carries the `ChatFile`
/// its bytes were serialized from, and `ChatFile` is `PartialEq` only (it holds
/// spans and floats). Nothing compares two of these for equality outside tests,
/// and a total equality on a document is not a thing this type needs to claim.
#[derive(Debug)]
pub enum FileOutput {
    /// A CHAT document, written through the provenance gate so a re-run that
    /// changes only the `[fc-ba3 ...]` timestamp does not touch the file.
    ///
    /// It carries the judged PROOF, not a bare `String`: an admitted
    /// [`PostValidated`], or a generating producer's [`ProducedOutput`] that
    /// may be diagnosed. The producing task establishes the judgement before
    /// this seam; the writer cannot select a weaker validity level or
    /// manufacture a proof from serialized CHAT.
    Chat(ChatOutput),
    /// Transcription with source-bound evidence for the primary writer.
    TranscribeDonor(crate::pipeline::transcribe::TranscribeDonorOutput),
    /// A non-CHAT evidence document, written verbatim.
    ///
    /// Carries no content type of its own: the catalog's `output_policy`
    /// already declares one per command, and a second copy here would be a
    /// value the two could disagree about.
    Evidence {
        /// The serialized document body.
        body: String,
    },
}

impl FileOutput {
    /// A JSON evidence document, as every JSON evidence command writes one:
    /// pretty-printed and newline-terminated. `what` and `transcript` name
    /// the document in the error, should it not serialize.
    pub fn evidence_json(
        document: &impl serde::Serialize,
        what: &str,
        transcript: &str,
    ) -> Result<Self, crate::error::ServerError> {
        let mut body = serde_json::to_string_pretty(document).map_err(|error| {
            crate::error::ServerError::Persistence(format!(
                "could not serialize {what} for {transcript}: {error}"
            ))
        })?;
        body.push('\n');
        Ok(Self::Evidence { body })
    }
}

/// Why a command's primary output could not be persisted.
///
/// Two different facts, and they call for two different operator actions: a
/// refusal means the bytes are wrong, an I/O error means the disk is. The
/// control plane classifies both as system failures, not bad client input.
#[derive(Debug, thiserror::Error)]
pub enum OutputWriteFailure {
    /// A producer could not bind the output to the submitted command.
    #[error(transparent)]
    Planning(#[from] crate::recipe_runner::planner::PlanningError),
    /// A document proof is not permission to write a binary recording.
    #[error("document writer cannot publish planned {0} content")]
    ContentKind(crate::api::ContentType),
    /// The finished bytes failed the post-validation gate. Nothing was
    /// written.
    #[error("{0}")]
    Refused(#[from] PostValidationFailure),
    /// The filesystem refused the write.
    #[error("{0}")]
    Io(#[from] std::io::Error),
    /// CHAT was published but requested evidence could not be retained.
    #[error("could not publish transcribe donor receipt: {0}")]
    DonorReceipt(std::io::Error),
}

impl OutputWriteFailure {
    /// Classify this failure for the control plane.
    pub(crate) const fn category(&self) -> FailureCategory {
        match self {
            Self::Refused(_)
            | Self::Io(_)
            | Self::DonorReceipt(_)
            | Self::Planning(_)
            | Self::ContentKind(_) => FailureCategory::System,
        }
    }

    /// Render the operator-facing line for this failure.
    ///
    /// The single call site said "Failed to write {command} output" for both
    /// arms, which is a false statement of fact on the `Refused` arm: the gate
    /// refuses BEFORE the writer runs, so nothing was written and no operator
    /// looking at the disk would find a half-file. The sentence comes off the
    /// typed failure now, so a new arm has to say what it means.
    pub(crate) fn operator_message(&self, command_label: &str) -> String {
        match self {
            Self::Refused(failure) => {
                format!("Refused to write {command_label} output; nothing was written: {failure}")
            }
            Self::Io(error) => format!("Failed to write {command_label} output: {error}"),
            Self::DonorReceipt(error) => {
                format!(
                    "{command_label} CHAT was written but its donor receipt could not be published: {error}"
                )
            }
            Self::Planning(error) => format!("Failed to plan {command_label} output: {error}"),
            Self::ContentKind(kind) => {
                format!("Refused document write for {command_label}: planned {kind} content")
            }
        }
    }
}

/// Writer-owned completion receipt, constructed only after persistence succeeds.
///
/// The private outcome retains clean or diagnosed standing and exclusions.
/// The borrowed input identity determines which source receives completion.
/// Only the successful writer constructs this consuming receipt.
#[derive(Debug)]
pub struct WrittenOutput<'a> {
    source: OutputSourceIdentity<'a>,
    outcome: WrittenOutcome,
}

#[derive(Debug)]
enum WrittenOutcome {
    /// Admitted CHAT with nothing requested missing, or a document kind with
    /// no admission (evidence JSON).
    Clean {
        /// The written artifact.
        artifact: PlannedMaterializedFile,
        /// What the producer left out on purpose.
        exclusions: Vec<Exclusion>,
    },
    /// A generating producer's CHAT, written with what its admission found.
    Diagnosed {
        /// The written artifact.
        artifact: PlannedMaterializedFile,
        /// Every finding, and every stage skipped because of them.
        diagnostics: crate::api::FileOutputDiagnostics,
        /// What the producer left out on purpose.
        exclusions: Vec<Exclusion>,
    },
}

impl WrittenOutput<'_> {
    /// Record the file's terminal phase for what was written: `Done` for a
    /// clean output, `Diagnosed` (never an error, never retried) otherwise.
    pub(crate) async fn record(
        self,
        sink: &dyn crate::runner::util::RunnerEventSink,
    ) -> crate::runner::util::TerminalRecorded {
        let lifecycle =
            crate::runner::util::FileRunTracker::new(sink, self.source.filename().as_ref());
        match self.outcome {
            WrittenOutcome::Clean {
                artifact,
                exclusions,
            } => {
                lifecycle
                    .complete_clean(artifact.display_path, artifact.content_type, exclusions)
                    .await
            }
            WrittenOutcome::Diagnosed {
                artifact,
                diagnostics,
                exclusions,
            } => {
                lifecycle
                    .complete_diagnosed(
                        artifact.display_path,
                        artifact.content_type,
                        diagnostics,
                        exclusions,
                    )
                    .await
            }
        }
    }
}

/// Persist the command's primary CHAT output and return its planned artifact.
///
/// The CHAT half of [`write_primary_output_artifact`], kept as its own function
/// because the provenance gate is a CHAT-specific policy with its own reasons,
/// and because the naming and staging behaviour it pins is what `align` and
/// `transcribe` have always done.
pub async fn write_primary_chat_output_artifact<'a>(
    outputs: SourceOutputs<'a>,
    output: ChatOutput,
) -> Result<WrittenOutput<'a>, OutputWriteFailure> {
    write_primary_chat(outputs, output, None).await
}

async fn write_primary_chat<'a>(
    outputs: SourceOutputs<'a>,
    output: ChatOutput,
    donor: Option<crate::transcribe::donor::PendingDonorReceipt>,
) -> Result<WrittenOutput<'a>, OutputWriteFailure> {
    // The proof is written as judged: nothing between the judgement and the
    // write touches the bytes.
    let ChatOutput {
        document: proof,
        shortfalls,
        exclusions,
    } = output;
    let source = outputs.source_identity();
    let primary_output = outputs.primary();
    if primary_output.content_type() != crate::api::ContentType::Chat {
        return Err(OutputWriteFailure::ContentKind(
            primary_output.content_type(),
        ));
    }
    let target = outputs.primary_target()?;
    match donor {
        None => write_chat_output_artifact_with_provenance_gate(target, &proof).await?,
        Some(donor) => {
            let written =
                crate::recipe_runner::runtime::write_chat_with_fingerprints(target, &proof).await?;
            let verified = donor
                .verify_written(written)
                .map_err(OutputWriteFailure::DonorReceipt)?;
            let filename = source.filename().to_string();
            crate::blocking::spawn_in_span(move || verified.publish(&filename))
                .await
                .map_err(std::io::Error::other)
                .and_then(|result| result)
                .map_err(OutputWriteFailure::DonorReceipt)?;
        }
    }
    // Read from the proof that was WRITTEN, so the reported
    // findings describe the bytes on disk, with every shortfall of the run.
    // Exclusions are not asked: they never decide the standing.
    Ok(WrittenOutput {
        source,
        outcome: match OutputReport::of(&proof, &shortfalls) {
            OutputReport::Clean => WrittenOutcome::Clean {
                artifact: outputs.into_primary(),
                exclusions,
            },
            OutputReport::Diagnosed(draft) => {
                // A finding list too long for the record is written once, in
                // full, beside the job's staged outputs, never into the user's
                // output tree.
                let sidecar = outputs.diagnostics_path();
                WrittenOutcome::Diagnosed {
                    diagnostics: draft.record(&sidecar).await,
                    artifact: outputs.into_primary(),
                    exclusions,
                }
            }
        },
    })
}

/// Persist whatever one per-file attempt produced, and return its planned
/// artifact.
///
/// The single writeback seam for every audio-backed command. Both arms derive
/// the output path from the catalog's own `output_policy`, so a command's
/// artifact name is stated once, in the catalog, whichever kind it writes.
pub async fn write_primary_output_artifact<'a>(
    outputs: SourceOutputs<'a>,
    output: FileOutput,
) -> Result<WrittenOutput<'a>, OutputWriteFailure> {
    match output {
        FileOutput::Chat(chat) => write_primary_chat_output_artifact(outputs, chat).await,
        FileOutput::TranscribeDonor(output) => {
            let (document, shortfalls, receipt) = output.into_writer_parts();
            let chat = ChatOutput {
                document,
                shortfalls,
                exclusions: Vec::new(),
            };
            write_primary_chat(outputs, chat, Some(receipt)).await
        }
        FileOutput::Evidence { body } => {
            let source = outputs.source_identity();
            let primary_output = outputs.primary();
            if primary_output.content_type().is_binary()
                || primary_output.content_type() == crate::api::ContentType::Chat
            {
                return Err(OutputWriteFailure::ContentKind(
                    primary_output.content_type(),
                ));
            }
            let target = outputs.primary_target()?;
            // No provenance gate. That gate exists because re-running a CHAT
            // command rewrites a `[fc-ba3 ...]` timestamp line and produces
            // semantically empty corpus diffs. An evidence document IS a
            // record of one run, so a fresh one differing from the last is
            // the information, not noise.
            write_text_output_artifact(target, &body).await?;
            Ok(WrittenOutput {
                source,
                outcome: WrittenOutcome::Clean {
                    artifact: outputs.into_primary(),
                    exclusions: Vec::new(),
                },
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::ContentType;
    use crate::pipeline::post_validate::PostValidated;
    use batchalign_types::paths::{ClientPath, ServerPath};

    /// Guards: A text evidence body refuses the native audio artifact contract before any output exists.
    /// Kind: contract
    /// Not a type: Typed input records cannot establish the semantic refusal when external command output kind and body kind disagree.
    /// State: A temporary output root supports the no-output assertion and a declared media input supplies source membership. No file write, codec, model or registry runs.
    /// Concurrency: The test owns its root and observations. Refusal finishes before root cleanup.
    #[tokio::test]
    async fn document_output_cannot_publish_a_native_binary_destination() {
        let root = tempfile::tempdir().unwrap();
        let filesystem = output_filesystem(
            ServerPath::new(root.path()),
            crate::store::JobInputs::Content(vec![crate::store::ContentInput {
                display: "source.wav".into(),
                kind: crate::store::InputKind::Media,
            }]),
        );
        let options = crate::options::CommandOptions::Convert(crate::options::ConvertOptions {
            common: crate::options::CommonOptions::default(),
            format: crate::media::export::AudioExportFormat::Wav,
        });
        let file = crate::store::test_support::only_file(&filesystem.inputs);
        let outputs = SourceOutputs::plan(&filesystem, &file, ReleasedCommand::Convert, &options)
            .expect("source-bound output plan");
        let failure = write_primary_output_artifact(
            outputs,
            FileOutput::Evidence {
                body: "not audio".into(),
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(
            failure,
            OutputWriteFailure::ContentKind(ContentType::Wav)
        ));
        assert_eq!(failure.category(), FailureCategory::System);
        assert!(!root.path().join("output").exists());
    }

    fn output_filesystem(
        staging_dir: ServerPath,
        inputs: crate::store::JobInputs,
    ) -> RunnerFilesystemConfig {
        RunnerFilesystemConfig {
            inputs,
            staging_dir,
            media_mapping: Default::default(),
            media_subdir: Default::default(),
            source_dir: ClientPath::new("/input"),
        }
    }

    /// RED FIRST (review item 5): the bytes written must be bytes a gate
    /// judged. This seam returned a bare `String`, so output that fails the
    /// gate reached `write_chat_output_artifact_with_provenance_gate`
    /// unexamined.
    /// Guards: A generated CHAT document missing its utterance terminator is refused before write admission and retains the system failure category.
    /// Kind: boundary
    /// Not a type: Post-validation proof constructors must judge the actual generated CHAT terminator bytes and map their refusal into the writer's error policy.
    /// State: None
    /// Concurrency: None
    #[test]
    fn gating_a_built_output_refuses_a_document_that_lost_its_terminator() {
        let chat = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n@ID:\teng|test|PAR|||||Participant|||\n*PAR:\tF B I do it\n@End\n";
        let failure = PostValidated::gate_owned(
            talkbank_parser_tests::test_error::strict_parse(
                crate::chat_parser().parse_chat_file(chat),
            )
            .expect("fixture parses without errors")
            .into_document(),
            ReleasedCommand::Transcribe,
        )
        .expect_err("output with no terminator must be refused, not written");
        assert!(
            failure.to_string().contains("E305"),
            "the refusal must name what broke, got: {failure}"
        );
        let write_failure = OutputWriteFailure::from(failure);
        assert_eq!(
            write_failure.category(),
            crate::scheduling::FailureCategory::System,
            "invalid produced output is a tool failure, not invalid client input"
        );
        // Review item 8: nothing is written when the gate refuses, so the
        // operator line must not claim a failed write.
        let message = write_failure.operator_message("align");
        assert!(
            message.contains("nothing was written"),
            "a gate refusal must not be reported as a failed write, got: {message}"
        );
    }

    /// A valid `NoAlign` source retains exact bytes through the real writer.
    /// Guards: A valid `NoAlign` pass-through keeps its exact source bytes through publication.
    /// Kind: contract
    /// Not a type: The admitted unchanged-source proof cannot establish actual primary and staged file bytes after the writer adapter.
    /// State: An isolated root supplies actual requested and staged CHAT writes and byte reads. Native source admission supplies the unchanged-document proof. No input audio, model or registry runs.
    /// Concurrency: The test owns both destinations and awaits publication before reading or dropping its root.
    #[tokio::test]
    async fn a_declared_pass_through_is_written_unchanged_not_refused() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let filesystem = output_filesystem(
            ServerPath::new(tmp.path().join("staging")),
            crate::store::test_support::paths_inputs(vec![crate::store::PathsInput {
                display: "nested/dummy.cha".into(),
                kind: crate::store::InputKind::Chat,
                source: crate::store::test_support::admitted("/input/dummy.cha"),
                output: crate::store::test_support::admitted(
                    tmp.path().join("requested/dummy.cha").to_str().unwrap(),
                ),
                before: None,
            }]),
        );
        let dummy = "@UTF8\n@Begin\n@Languages:\teng\n\
@Participants:\tCHI Child\n@Options:\tNoAlign\n\
@ID:\teng|test|CHI|||||Child|||\n*CHI:\tF B I hello .\n@End\n";
        let unchanged = crate::fa::read_fa_source(dummy)
            .expect("the NoAlign source is valid")
            .unchanged()
            .expect("NoAlign carries source admission")
            .clone();

        let file = crate::store::test_support::only_file(&filesystem.inputs);
        let outputs = SourceOutputs::plan(
            &filesystem,
            &file,
            ReleasedCommand::Align,
            &crate::recipe_runner::runtime::test_options(ReleasedCommand::Align),
        )
        .expect("source-bound output plan");
        let artifact = write_primary_chat_output_artifact(
            outputs,
            ChatOutput {
                document: PostValidated::pass_through(unchanged, ReleasedCommand::Align).into(),
                shortfalls: Vec::new(),
                exclusions: Vec::new(),
            },
        )
        .await
        .expect("a declared pass-through must be written, not refused");
        let WrittenOutcome::Clean { artifact, .. } = artifact.outcome else {
            panic!("an unchanged admitted source is written clean");
        };

        assert_eq!(artifact.content_type, ContentType::Chat);
        let written = std::fs::read_to_string(tmp.path().join("requested/dummy.cha"))
            .expect("read written output");
        assert_eq!(
            written, dummy,
            "a document the command did not modify must reach disk byte-identical"
        );
    }

    /// Guards: Declaring `NoAlign` still refuses invalid retained morphology in the source document.
    /// Kind: boundary
    /// Not a type: A source declaration cannot establish whether actual retained mor/gra tiers satisfy CHAT admission before an unchanged-source proof exists.
    /// State: None
    /// Concurrency: None
    #[test]
    fn no_align_cannot_exempt_corrupt_retained_morphology() {
        let valid = "@UTF8\n@Begin\n@Languages:\teng\n\
@Participants:\tCHI Child\n@Options:\tNoAlign\n\
@ID:\teng|test|CHI|||||Child|||\n*CHI:\thello world .\n@End\n";
        let admitted = crate::fa::read_fa_source(valid).expect("valid control");
        assert!(admitted.unchanged().is_some());
        let corrupt = valid.replace("@End", "%mor:\tnoun|hello\n@End");
        assert_ne!(corrupt, valid);
        let error = crate::fa::read_fa_source(&corrupt)
            .err()
            .expect("NoAlign retains every tier, so corrupt morphology must refuse");
        assert!(matches!(
            error,
            crate::error::ServerError::ChatReplacementAdmission(_)
        ));
        assert_eq!(
            crate::runner::util::classify_server_error(&error),
            FailureCategory::Validation
        );
    }

    /// Guards: An admitted transcript with exclusions stays clean, publishes both destinations and records completion against its input media name.
    /// Kind: contract
    /// Not a type: Source-bound targets constrain identity and destinations, while exact written CHAT bytes and emitted clean completion carrying exclusions remain filesystem and event-adapter observations.
    /// State: An isolated root supplies both CHAT outputs. The shared recording sink observes source-name completion and exclusions without registry state. No audio decoder or model runs.
    /// Concurrency: The test owns every destination and its recording sink. Publication completes before completion is recorded and the root is dropped.
    #[tokio::test]
    async fn admitted_transcript_with_exclusions_publishes_both_destinations_cleanly() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let filesystem = output_filesystem(
            ServerPath::new(tmp.path().join("staging")),
            crate::store::test_support::paths_inputs(vec![crate::store::PathsInput {
                display: "nested/test.mp3".into(),
                kind: crate::store::InputKind::Media,
                source: crate::store::test_support::admitted("/input/test.mp3"),
                output: crate::store::test_support::admitted(
                    tmp.path().join("requested/test.cha").to_str().unwrap(),
                ),
                before: None,
            }]),
        );
        let chat = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n@ID:\teng|test|PAR|||||Participant|||\n*PAR:\thello .\n@End\n";

        let file = crate::store::test_support::only_file(&filesystem.inputs);
        let outputs = SourceOutputs::plan(
            &filesystem,
            &file,
            ReleasedCommand::Transcribe,
            &crate::recipe_runner::runtime::test_options(ReleasedCommand::Transcribe),
        )
        .expect("source-bound output plan");
        let written_output = write_primary_chat_output_artifact(
            outputs,
            ChatOutput {
                document: PostValidated::gate_owned(
                    talkbank_parser_tests::test_error::strict_parse(
                        crate::chat_parser().parse_chat_file(chat),
                    )
                    .expect("fixture parses without errors")
                    .into_document(),
                    ReleasedCommand::Transcribe,
                )
                .expect("valid CHAT")
                .into(),
                shortfalls: Vec::new(),
                exclusions: vec![excluded_note()],
            },
        )
        .await
        .expect("write artifact");
        // Clean despite the exclusion, which the writer carries through.
        let WrittenOutcome::Clean {
            artifact,
            exclusions,
        } = &written_output.outcome
        else {
            panic!("an admitted document with only an exclusion is written clean");
        };
        assert_eq!(exclusions.as_slice(), [excluded_note()]);

        assert_eq!(artifact.content_type, ContentType::Chat);
        assert_eq!(artifact.display_path, DisplayPath::from("nested/test.cha"));
        let written = std::fs::read_to_string(tmp.path().join("requested/test.cha"))
            .expect("read written output");
        assert!(written.contains("*PAR:\thello ."));
        assert_eq!(
            std::fs::read_to_string(tmp.path().join("staging/output/nested/test.cha"))
                .expect("staged CHAT"),
            written
        );
        let sink = crate::runner::util::test_sink::RecordingSink::default();
        written_output.record(&sink).await;
        assert_eq!(sink.completed_files(), ["nested/test.mp3"]);
    }

    /// One utterance left out of alignment, as align reports it.
    fn excluded_note() -> crate::api::OutputExclusionRecord {
        crate::api::OutputExclusionRecord::NotInRecording {
            excluded_utterances: 1,
            excluded_words: 3,
            first_excluded: vec![crate::api::ExcludedUtteranceRecord {
                location: crate::api::UtteranceLocator::for_test(
                    2,
                    "*PAR:\tdiary note . [+ diary]",
                )
                .into(),
                words: 3,
                postcode: crate::api::OffRecordPostcode::Diary,
            }],
        }
    }

    /// RED FIRST (2026-10-06): a generating producer's diagnosed output
    /// reaches disk through the real writer, and the writer reports the
    /// diagnosis instead of a clean write or a refusal.
    /// Guards: A diagnosed producer output is written and retains its exact findings in the outcome.
    /// Kind: contract
    /// Not a type: Closed diagnosed-output variants cannot establish actual written text or diagnostic projection across the output adapter.
    /// State: An isolated root supplies requested and staged CHAT writes. Native admission of the generated model supplies real findings observed in the returned receipt. No registry, recording sink, codec or model runs.
    /// Concurrency: The test owns both destinations and awaits publication before inspecting the receipt and file bytes.
    #[tokio::test]
    async fn a_diagnosed_transcript_is_written_and_reported_diagnosed() {
        use talkbank_model::model::{Line, TierContentItems, UtteranceContent, Word};

        let tmp = tempfile::tempdir().expect("tempdir");
        let filesystem = output_filesystem(
            ServerPath::new(tmp.path().join("staging")),
            crate::store::test_support::paths_inputs(vec![crate::store::PathsInput {
                display: "nested/test.mp3".into(),
                kind: crate::store::InputKind::Media,
                source: crate::store::test_support::admitted("/input/test.mp3"),
                output: crate::store::test_support::admitted(
                    tmp.path().join("requested/test.cha").to_str().unwrap(),
                ),
                before: None,
            }]),
        );
        let chat = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n@ID:\teng|test|PAR|||||Participant|||\n*PAR:\thello .\n@End\n";
        let mut generated = talkbank_parser_tests::test_error::strict_parse(
            crate::chat_parser().parse_chat_file(chat),
        )
        .expect("fixture parses without errors")
        .into_document();
        for line in generated.lines_mut() {
            if let Line::Utterance(utt) = line {
                utt.edit_tiers().main.content.content = TierContentItems::new(
                    ["FBI", "said", "b2"]
                        .into_iter()
                        .map(|word| {
                            UtteranceContent::Word(Box::new(Word::new(
                                talkbank_model::Location::Unlocated,
                                talkbank_model::WordText::new(word).expect("nonempty fixture word"),
                            )))
                        })
                        .collect(),
                );
            }
        }

        let file = crate::store::test_support::only_file(&filesystem.inputs);
        let outputs = SourceOutputs::plan(
            &filesystem,
            &file,
            ReleasedCommand::Transcribe,
            &crate::recipe_runner::runtime::test_options(ReleasedCommand::Transcribe),
        )
        .expect("source-bound output plan");
        let written = write_primary_chat_output_artifact(
            outputs,
            ChatOutput {
                document: PostValidated::produced(generated, ReleasedCommand::Transcribe),
                shortfalls: Vec::new(),
                exclusions: Vec::new(),
            },
        )
        .await
        .expect("a diagnosed transcript is written, not refused");

        let WrittenOutcome::Diagnosed {
            artifact,
            diagnostics,
            ..
        } = written.outcome
        else {
            panic!("the writer must report the diagnosis");
        };
        assert_eq!(artifact.display_path, DisplayPath::from("nested/test.cha"));
        assert!(
            diagnostics
                .first_findings()
                .iter()
                .any(|finding| finding.code.as_deref() == Some("E220")),
            "{diagnostics:?}"
        );
        let on_disk = std::fs::read_to_string(tmp.path().join("requested/test.cha"))
            .expect("the diagnosed output is on disk");
        assert!(on_disk.contains("*PAR:\tFBI said b2 ."), "{on_disk}");
    }
}
