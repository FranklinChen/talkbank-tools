//! REST API request/response types, mirrors `batchalign/serve/models.py`.
//!
//! Field names use `snake_case` in Rust and serialize to `snake_case` JSON,
//! matching the Pydantic models exactly.
//!
//! This module re-exports types from focused sub-modules so that existing
//! `use crate::api::*` imports continue to work unchanged.

// Re-export everything from the sub-modules so the public API surface is
// identical to what it was before the split.

pub use super::cancellation::*;
pub use super::domain::*;
pub use super::output_access::*;
pub use super::paid_work::*;
pub use super::request::*;
pub use super::response::*;
pub use super::status::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_status_roundtrip() {
        for status in [
            JobStatus::Queued,
            JobStatus::Running,
            JobStatus::Completed,
            JobStatus::Failed,
            JobStatus::Cancelled,
            JobStatus::Interrupted,
        ] {
            let json = serde_json::to_string(&status).unwrap();
            let back: JobStatus = serde_json::from_str(&json).unwrap();
            assert_eq!(status, back);
        }
    }

    #[test]
    fn job_status_serializes_lowercase() {
        assert_eq!(
            serde_json::to_string(&JobStatus::Queued).unwrap(),
            "\"queued\""
        );
        assert_eq!(
            serde_json::to_string(&JobStatus::Running).unwrap(),
            "\"running\""
        );
        assert_eq!(
            serde_json::to_string(&JobStatus::Completed).unwrap(),
            "\"completed\""
        );
    }

    #[test]
    fn job_submission_roundtrip() {
        // `lang` is required on the wire (no serde default since 2026-11-03;
        // `types::request::tests::a_submission_without_a_language_is_refused_by_name`
        // pins the refusal). This roundtrip exercises the serde shape only,
        // not submission validation.
        let json =
            r#"{"command": "morphotag", "lang": "per-file", "options": {"command": "morphotag"}}"#;
        let sub: JobSubmission = serde_json::from_str(json).unwrap();
        assert_eq!(sub.command, "morphotag");
        assert_eq!(sub.lang, LanguageSpec::PerFile);
        assert_eq!(sub.num_speakers, 1);
        assert!(sub.files.is_empty());
        assert!(!sub.paths_mode);
        assert_eq!(sub.options.command_name(), "morphotag");
    }

    #[test]
    fn job_submission_paths_mode_validation() {
        use crate::options::{CommandOptions, CommonOptions, MorphotagOptions};

        let morphotag_opts = CommandOptions::Morphotag(MorphotagOptions {
            common: CommonOptions::default(),

            ..Default::default()
        });

        let mut sub = JobSubmission {
            command: ReleasedCommand::Morphotag,
            // Morphotag takes no `--lang` and resolves per-file; this is the
            // only legal lang shape for a morphotag submission. The paired
            // `validate_lang_command_pairing()` check rejects anything else.
            lang: LanguageSpec::PerFile,
            num_speakers: NumSpeakers(1),
            files: vec![],
            media_files: vec![],
            media_mapping: Default::default(),
            media_subdir: Default::default(),
            source_dir: Default::default(),
            options: morphotag_opts,
            paths_mode: true,
            source_paths: vec![],
            output_paths: vec![],
            display_names: vec![],
            debug_traces: false,
            before_paths: vec![],
        };

        // paths_mode with empty paths should fail
        assert!(sub.validate().is_err());

        // Mismatched lengths should fail
        sub.source_paths = vec!["/a".into()];
        sub.output_paths = vec!["/b".into(), "/c".into()];
        assert!(sub.validate().is_err());

        // Valid paths_mode
        sub.output_paths = vec!["/b".into()];
        assert!(sub.validate().is_ok());

        // before_paths with mismatched length should fail
        sub.before_paths = vec![Some("/before_a".into()), Some("/before_b".into())];
        assert!(sub.validate().is_err());

        // before_paths matching source_paths length should pass
        sub.before_paths = vec![Some("/before_a".into())];
        assert!(sub.validate().is_ok());

        // Complete lists retain their existing string-array wire format.
        let complete = serde_json::to_value(&sub).unwrap();
        assert_eq!(complete["before_paths"], serde_json::json!(["/before_a"]));
        assert_eq!(
            serde_json::from_value::<JobSubmission>(complete).unwrap(),
            sub
        );

        sub.source_paths.push("/second".into());
        sub.output_paths.push("/out_second".into());
        sub.before_paths = vec![None, Some("/before_second".into())];
        assert!(sub.validate().is_ok());
        let partial = serde_json::to_value(&sub).unwrap();
        insta::assert_json_snapshot!(partial["before_paths"], @r#"
        [
          null,
          "/before_second"
        ]
        "#);
        assert_eq!(
            serde_json::from_value::<JobSubmission>(partial).unwrap(),
            sub
        );
        sub.before_paths.pop();
        assert!(
            sub.validate().is_err(),
            "null entries do not relax cardinality"
        );

        // empty before_paths always valid (no incremental)
        sub.before_paths = vec![];
        assert!(sub.validate().is_ok());

        // paths_mode with files should fail
        sub.files = vec![FilePayload {
            filename: "test.cha".into(),
            content: "content".into(),
        }];
        assert!(sub.validate().is_err());
    }

    #[test]
    fn file_status_kind_roundtrip() {
        for kind in [
            FileStatusKind::Queued,
            FileStatusKind::Processing,
            FileStatusKind::Done,
            FileStatusKind::Diagnosed,
            FileStatusKind::Error,
            FileStatusKind::Interrupted,
        ] {
            let json = serde_json::to_string(&kind).unwrap();
            let back: FileStatusKind = serde_json::from_str(&json).unwrap();
            assert_eq!(kind, back);
        }
    }

    #[test]
    fn file_progress_stage_roundtrip() {
        for stage in [
            FileProgressStage::Processing,
            FileProgressStage::Aligning,
            FileProgressStage::BuildingChat,
            FileProgressStage::RetryScheduled,
        ] {
            let json = serde_json::to_string(&stage).unwrap();
            let back: FileProgressStage = serde_json::from_str(&json).unwrap();
            assert_eq!(stage, back);
        }
    }

    #[test]
    fn file_status_kind_display_and_parse() {
        for kind in [
            FileStatusKind::Queued,
            FileStatusKind::Processing,
            FileStatusKind::Done,
            FileStatusKind::Diagnosed,
            FileStatusKind::Error,
            FileStatusKind::Interrupted,
        ] {
            let s = kind.to_string();
            let parsed: FileStatusKind = s.parse().unwrap();
            assert_eq!(kind, parsed);
        }
    }

    #[test]
    fn job_status_display_and_parse() {
        for status in [
            JobStatus::Queued,
            JobStatus::Running,
            JobStatus::Completed,
            JobStatus::Failed,
            JobStatus::Cancelled,
            JobStatus::Interrupted,
        ] {
            let s = status.to_string();
            let parsed: JobStatus = s.parse().unwrap();
            assert_eq!(status, parsed);
        }
    }

    #[test]
    fn job_status_predicates() {
        assert!(!JobStatus::Queued.is_terminal());
        assert!(!JobStatus::Running.is_terminal());
        assert!(JobStatus::Completed.is_terminal());
        assert!(JobStatus::Failed.is_terminal());
        assert!(JobStatus::Cancelled.is_terminal());
        assert!(JobStatus::Interrupted.is_terminal());

        assert!(JobStatus::Queued.is_active());
        assert!(JobStatus::Running.is_active());
        assert!(!JobStatus::Completed.is_active());

        assert!(JobStatus::Queued.can_cancel());
        assert!(JobStatus::Running.can_cancel());
        assert!(!JobStatus::Completed.can_cancel());
    }

    #[test]
    fn file_status_kind_predicates() {
        assert!(!FileStatusKind::Queued.is_terminal());
        assert!(!FileStatusKind::Processing.is_terminal());
        assert!(FileStatusKind::Done.is_terminal());
        assert!(FileStatusKind::Diagnosed.is_terminal());
        assert!(FileStatusKind::Error.is_terminal());
        assert!(!FileStatusKind::Interrupted.is_terminal());

        assert!(FileStatusKind::Queued.is_resumable());
        assert!(FileStatusKind::Processing.is_resumable());
        assert!(!FileStatusKind::Done.is_resumable());
        assert!(!FileStatusKind::Diagnosed.is_resumable());
        assert!(!FileStatusKind::Error.is_resumable());
        assert!(FileStatusKind::Interrupted.is_resumable());

        // Written output, clean or diagnosed, is never redone; an error is.
        assert!(FileStatusKind::Done.wrote_output());
        assert!(FileStatusKind::Diagnosed.wrote_output());
        assert!(!FileStatusKind::Error.wrote_output());
    }

    /// The wire spelling downstream clients branch on.
    #[test]
    fn diagnosed_file_status_wire_value() {
        assert_eq!(
            serde_json::to_string(&FileStatusKind::Diagnosed).unwrap(),
            "\"diagnosed\""
        );
        assert_eq!(
            serde_json::from_str::<FileStatusKind>("\"diagnosed\"").unwrap(),
            FileStatusKind::Diagnosed
        );
    }

    #[test]
    fn file_status_entry_roundtrip() {
        let entry = FileStatusEntry {
            filename: "test.cha".into(),
            status: FileStatusKind::Processing,
            error: None,
            error_category: None,
            exclusions: Vec::new(),
            diagnostics: None,
            stamp: crate::api::FileStampOutcome::Unrecorded,
            started_at: Some(crate::unix_time(1700000000.0)),
            finished_at: None,
            duration_s: None,
            next_eligible_at: None,
            progress_current: Some(3),
            progress_total: Some(10),
            progress_stage: Some(FileProgressStage::AnalyzingMorphosyntax),
            progress_label: Some("Analyzing morphosyntax".into()),
            review: crate::api::FileReview::default(),
        };
        let json = serde_json::to_string(&entry).unwrap();
        let back: FileStatusEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(entry, back);
        assert!(
            !json.contains("diagnostics"),
            "a file without diagnostics does not mention them on the wire: {json}"
        );
        assert!(
            !json.contains("exclusions"),
            "a file without exclusions does not mention them: the field is additive: {json}"
        );

        // A clean file with an exclusion: `done`, no diagnostics, and the
        // exclusion in its own field. A client that predates the field reads
        // the rest of the entry unchanged.
        let clean = FileStatusEntry {
            filename: "noted.cha".into(),
            status: FileStatusKind::Done,
            exclusions: vec![OutputExclusionRecord::NotInRecording {
                excluded_utterances: 1,
                excluded_words: 4,
                first_excluded: vec![ExcludedUtteranceRecord {
                    location: crate::api::UtteranceLocator::for_test(
                        2,
                        "*PAR:\tdiary note . [+ diary]",
                    )
                    .into(),
                    words: 4,
                    postcode: OffRecordPostcode::Diary,
                }],
            }],
            ..entry.clone()
        };
        let json = serde_json::to_value(&clean).unwrap();
        assert_eq!(json["status"], "done");
        assert!(json.get("diagnostics").is_none(), "{json}");
        assert_eq!(
            json["exclusions"],
            serde_json::json!([{
                "kind": "not_in_recording",
                "excluded_utterances": 1,
                "excluded_words": 4,
                "first_excluded": [{
                    "utterance": 2,
                    "main_tier": "*PAR:\tdiary note . [+ diary]",
                    "words": 4,
                    "postcode": "diary",
                }],
            }])
        );
        let back: FileStatusEntry = serde_json::from_value(json).unwrap();
        assert_eq!(clean, back);

        // A diagnosed file: the status and its findings travel together, and
        // the wire shape is the one downstream clients read.
        let diagnosed = FileStatusEntry {
            status: FileStatusKind::Diagnosed,
            exclusions: Vec::new(),
            diagnostics: Some(FileOutputDiagnostics::of_findings(
                vec![FileOutputDiagnostics::coded_finding(
                    "E220",
                    "digits inside a word",
                )],
                vec![OutputShortfallRecord::StageSkipped {
                    stage: OptionalStage::Morphosyntax,
                }],
            )),
            progress_current: None,
            progress_total: None,
            progress_stage: None,
            progress_label: None,
            review: crate::api::FileReview::default(),
            ..entry
        };
        let json = serde_json::to_value(&diagnosed).unwrap();
        assert_eq!(json["status"], "diagnosed");
        assert_eq!(
            json["diagnostics"],
            serde_json::json!({
                "findings": {
                    "bar": "construction",
                    "finding_count": 1,
                    "findings_by_code": [{"code": "E220", "count": 1}],
                    "first_findings": [{
                        "code": "E220",
                        "level": "structurally_complete",
                        "message": "digits inside a word"
                    }],
                    "full_findings": {"kind": "inline"},
                },
                "shortfalls": [{"kind": "stage_skipped", "stage": "morphosyntax"}],
            })
        );
        let back: FileStatusEntry = serde_json::from_value(json).unwrap();
        assert_eq!(diagnosed, back);

        // A record stored before the bar was recorded (flat, as build
        // 95b74761 wrote it) still reads, as the construction judgement it
        // was; a flat record with no findings reads as shortfalls only.
        let flat = serde_json::json!({
            "finding_count": 1,
            "findings_by_code": [{"code": "E220", "count": 1}],
            "first_findings": [{
                "code": "E220",
                "level": "structurally_complete",
                "message": "digits inside a word"
            }],
            "full_findings": {"kind": "inline"},
            "shortfalls": [{"kind": "stage_skipped", "stage": "morphosyntax"}],
        });
        let read: FileOutputDiagnostics = serde_json::from_value(flat).unwrap();
        assert_eq!(Some(read), diagnosed.diagnostics);
        let shortfalls_only: FileOutputDiagnostics = serde_json::from_value(serde_json::json!({
            "finding_count": 0,
            "full_findings": {"kind": "inline"},
            "shortfalls": [{"kind": "stage_skipped", "stage": "morphosyntax"}],
        }))
        .unwrap();
        assert_eq!(shortfalls_only.findings, None);
        assert_eq!(shortfalls_only.shortfalls.len(), 1);
        // A record that reports nothing, or has a field neither shape has,
        // is refused rather than read as an emptier record.
        for refused in [
            serde_json::json!({}),
            serde_json::json!({"shortfall": [{"kind": "stage_skipped", "stage": "morphosyntax"}]}),
            serde_json::json!({"finding_count": 0, "full_findings": {"kind": "inline"}}),
        ] {
            assert!(
                serde_json::from_value::<FileOutputDiagnostics>(refused.clone()).is_err(),
                "{refused}"
            );
        }
    }

    /// A body must IDENTIFY as a health response; the rest may default.
    ///
    /// This test previously asserted that `"{}"` deserialized into a healthy
    /// `HealthResponse`, which is the behaviour later found to be a defect
    /// (the account is on [`HealthResponse::status`]). The old assertion was
    /// not wrong about the code; it was wrong about the policy, and it kept
    /// the code that way.
    ///
    /// The policy now: `status` and `version` identify the response and are
    /// REQUIRED, so parsing is the identification. Every OTHER field stays
    /// optional, so a server predating a field still parses. Both halves are
    /// asserted here, because dropping the second to get the first would
    /// break forward compatibility with older servers.
    #[test]
    fn health_response_requires_identifying_fields_and_defaults_the_rest() {
        for not_a_health_response in [
            "{}",
            r#"{"error":{"message":"unknown endpoint","type":"invalid_request_error"}}"#,
            r#"{"version":"0.2.0"}"#,
        ] {
            assert!(
                serde_json::from_str::<HealthResponse>(not_a_health_response).is_err(),
                "{not_a_health_response} is not a Batchalign health response and must \
                 not parse as one; accepting it is how a foreign process on the port \
                 gets treated as a server"
            );
        }

        // A minimal GENUINE response: identified, everything else defaulted.
        let health: HealthResponse = serde_json::from_str(r#"{"status":"ok","version":"0.2.0"}"#)
            .expect("an identified response with no optional fields must parse");
        assert_eq!(health.status, HealthStatus::Ok);
        assert_eq!(health.version, "0.2.0");
        assert_eq!(health.cache_backend, "sqlite");
        assert!(!health.free_threaded);
        assert_eq!(health.workers_available, 0);
        assert_eq!(health.job_slots_available, 0);
        assert_eq!(health.live_workers, 0);
        assert!(health.live_worker_keys.is_empty());
    }

    /// Guards: every field the server sends in a job's status, including a
    /// counted paid-work notice with an audio and a text stage and a
    /// control-plane record, reads back as the same value, so the CLI and
    /// dashboard see what the server wrote.
    /// Kind: wire
    /// Not a type: serialization and deserialization are separate derived
    /// and hand-written paths (the notice's never-empty stage list is read
    /// through `TryFrom`), and nothing in the type system makes one the
    /// inverse of the other.
    /// State: one in-memory `JobInfo` built by the test.
    /// Concurrency: none; one synchronous serialize and parse.
    #[test]
    fn job_info_full_roundtrip() {
        let info = JobInfo {
            job_id: "abc-123".into(),
            status: JobStatus::Running,
            command: ReleasedCommand::Morphotag,
            options: crate::options::CommandOptions::Morphotag(crate::options::MorphotagOptions {
                common: crate::options::CommonOptions::default(),

                ..Default::default()
            }),
            // Morphotag JobInfo always carries `LanguageSpec::PerFile`
            // the dashboard and JSON API surface this as `"per-file"`.
            // Previously a job-level `eng` placeholder leaked here; that
            // is the bug this test now guards against.
            lang: LanguageSpec::PerFile,
            source_dir: "/data/corpus".into(),
            total_files: 10,
            completed_files: 3,
            current_file: Some("04DM.cha".into()),
            error: None,
            paid_work: Some(PaidWorkNotice::Counted {
                stages: PaidStageNotes::new(
                    PaidStageNote::Audio {
                        service: AudioService::RevAi,
                        recordings: RecordingsNote {
                            billing: RecordingBilling::Checked {
                                whole: 3,
                                in_part: 1,
                                saved: 2,
                                sent_audio: AudioLength {
                                    measured_ms: DurationMs(5_400_000),
                                    unmeasured: 1,
                                },
                            },
                            unavailable: 1,
                        },
                    },
                    [PaidStageNote::Text {
                        service: TranslationService::Google,
                        text: TextNote {
                            files: 4,
                            characters: 12_345,
                            unreadable: 0,
                        },
                    }],
                ),
            }),
            file_statuses: vec![FileStatusEntry {
                filename: "04DM.cha".into(),
                status: FileStatusKind::Processing,
                error: None,
                error_category: None,
                exclusions: Vec::new(),
                diagnostics: None,
                stamp: crate::api::FileStampOutcome::Unrecorded,
                started_at: Some(crate::unix_time(1700000000.0)),
                finished_at: None,
                duration_s: None,
                next_eligible_at: None,
                progress_current: None,
                progress_total: None,
                progress_stage: None,
                progress_label: None,
                review: crate::api::FileReview::default(),
            }],
            submitted_at: "2026-01-15T10:00:00Z".parse().unwrap(),
            submitted_by: Some("192.168.1.1".into()),
            submitted_by_name: Some("Lab-Mac-1".into()),
            completed_at: None,
            duration_s: None,
            next_eligible_at: None,
            num_workers: Some(4),
            active_lease: Some(
                crate::scheduling::LeaseRecord::new(
                    "node-123".into(),
                    crate::unix_time(1700000001.0),
                    crate::unix_time(1700000301.0),
                )
                .expect("an ordered fixture lease"),
            ),
            control_plane: Some(JobControlPlaneInfo::local()),
            execution_plan: None,
            last_cancelled_at: None,
            last_cancelled_source: None,
            last_cancelled_host: None,
            last_cancelled_reason: None,
        };
        let json = serde_json::to_string_pretty(&info).unwrap();
        let back: JobInfo = serde_json::from_str(&json).unwrap();
        assert_eq!(info, back);
    }
}
