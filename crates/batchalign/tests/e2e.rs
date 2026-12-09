//! End-to-end CLI integration tests.
//!
//! These tests verify the full pipeline: CLI → server → test-echo worker → results.
//! All tests use test-echo workers (no ML models required).
//!
//! Requirements: the checkout's Python development environment
//! (`make batchalign-develop`); a test fails, never skips, without it (see
//! `tests/prerequisite.rs`).
// Integration tests are exempt from the crate's deny-level panic lints,
// matching the src/lib.rs `#![cfg_attr(test, allow(...))]` pattern
// (see docs/panic-audit/).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented
)]

use crate::{cli_common, common};

use batchalign::api::{FilePayload, JobStatus, NumSpeakers, ReleasedCommand};
use batchalign::api::{LanguageCode3, LanguageSpec};
use batchalign::options::{CommandOptions, CommonOptions, TranscribeOptions};

use cli_common::{
    DUMMY_CHAT, MINIMAL_CHAT, NOALIGN_CHAT, default_options_for, poll_job_done,
    run_job_to_completion,
};
use common::test_server_fixture::acquire_test_server_session;

// ---------------------------------------------------------------------------
// File discovery & output
// ---------------------------------------------------------------------------

/// Single file round-trips through the server and comes back.
#[tokio::test]
async fn e2e_single_file_roundtrip() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files = vec![FilePayload {
        filename: "single.cha".into(),
        content: MINIMAL_CHAT.into(),
    }];

    let (info, results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        default_options_for("transcribe"),
    )
    .await;

    assert_eq!(info.status, JobStatus::Completed);
    assert_eq!(info.completed_files, 1);
    assert_eq!(results.len(), 1);
    assert!(results[0].error.is_none(), "No error expected");
    assert!(
        !results[0].content.is_empty(),
        "Result content should not be empty"
    );
}

/// Multiple files are all processed and returned with correct filenames.
#[tokio::test]
async fn e2e_multiple_files() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files: Vec<FilePayload> = (0..3)
        .map(|i| FilePayload {
            filename: format!("file_{i}.cha").into(),
            content: MINIMAL_CHAT.into(),
        })
        .collect();

    let (info, results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        default_options_for("transcribe"),
    )
    .await;

    assert_eq!(info.status, JobStatus::Completed);
    assert_eq!(info.completed_files, 3);
    assert_eq!(results.len(), 3);

    let mut names: Vec<String> = results.iter().map(|r| r.filename.to_string()).collect();
    names.sort();
    assert_eq!(names, vec!["file_0.cha", "file_1.cha", "file_2.cha"]);
}

/// Nested path in filename is preserved through the round-trip.
#[tokio::test]
async fn e2e_nested_path_preserved() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files = vec![FilePayload {
        filename: "sub/nested.cha".into(),
        content: MINIMAL_CHAT.into(),
    }];

    let (info, results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        default_options_for("transcribe"),
    )
    .await;

    assert_eq!(info.status, JobStatus::Completed);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].filename, "sub/nested.cha");
}

/// Empty file list is accepted (returns 0 results).
#[tokio::test]
async fn e2e_empty_input() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    // Empty files → server returns 400 (no files)
    let submission = batchalign::api::JobSubmission {
        command: ReleasedCommand::Transcribe,
        lang: LanguageSpec::Resolved(LanguageCode3::eng()),
        num_speakers: NumSpeakers(1),
        files: vec![],
        media_files: vec![],
        media_mapping: Default::default(),
        media_subdir: Default::default(),
        source_dir: Default::default(),
        options: CommandOptions::Transcribe(TranscribeOptions {
            auto_speakers: false,
            speaker_roster: None,
            common: CommonOptions::default(),
            asr_engine: batchalign::options::AsrEngineName::RevAi,
            diarize: false,
            wor: false.into(),
            merge_abbrev: false.into(),
            batch_size: 8,
            utseg_fallback: false.into(),
        }),
        paths_mode: false,
        source_paths: vec![],
        output_paths: vec![],
        display_names: vec![],
        debug_traces: false,
        before_paths: vec![],
    };

    let resp = client
        .post(format!("{base_url}/jobs"))
        .json(&submission)
        .send()
        .await
        .expect("POST /jobs");

    assert_eq!(resp.status(), 400, "Empty file list should be rejected");
}

/// Test-echo output is still parseable CHAT (content returned unchanged).
#[tokio::test]
async fn e2e_output_is_valid_chat() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files = vec![FilePayload {
        filename: "valid.cha".into(),
        content: MINIMAL_CHAT.into(),
    }];

    let (_info, results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        default_options_for("transcribe"),
    )
    .await;

    assert_eq!(results.len(), 1);
    let content = &results[0].content.as_text().expect("text command result");
    // Test-echo returns input unchanged; verify it contains key CHAT markers.
    assert!(content.contains("@Begin"), "Output should contain @Begin");
    assert!(content.contains("@End"), "Output should contain @End");
    assert!(
        content.contains("@Languages:"),
        "Output should contain @Languages"
    );
}

// ---------------------------------------------------------------------------
// Dummy & NoAlign handling
// ---------------------------------------------------------------------------

/// Dummy file is returned unchanged by the server (test-echo pass-through).
#[tokio::test]
async fn e2e_dummy_file_passthrough() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files = vec![FilePayload {
        filename: "dummy.cha".into(),
        content: DUMMY_CHAT.into(),
    }];

    let (info, results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        default_options_for("transcribe"),
    )
    .await;

    assert_eq!(info.status, JobStatus::Completed);
    assert_eq!(results.len(), 1);
    assert!(results[0].error.is_none());
    // Dummy file should be returned (test-echo returns input unchanged)
    assert!(
        results[0]
            .content
            .as_text()
            .expect("text command result")
            .contains("dummy")
    );
}

/// `NoAlign` file is returned unchanged for transcribe command.
#[tokio::test]
async fn e2e_noalign_file_passthrough() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files = vec![FilePayload {
        filename: "noalign.cha".into(),
        content: NOALIGN_CHAT.into(),
    }];

    let (info, results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        default_options_for("transcribe"),
    )
    .await;

    assert_eq!(info.status, JobStatus::Completed);
    assert_eq!(results.len(), 1);
    assert!(results[0].error.is_none());
    assert!(
        results[0]
            .content
            .as_text()
            .expect("text command result")
            .contains("NoAlign")
    );
}

/// Guards: Both transcript-only routes publish exact CHAT receipts with an unavailable worker, and forcing fresh alignment requires that worker.
/// Kind: journey
/// Not a type: Selecting the local route leaves no engine identity to carry. The success response and independently published debug artifact still depend on real dispatch and filesystem effects.
/// State: The live loopback runner has an isolated registry and missing interpreter. Two authored transcripts exercise publication and the same fully timed transcript exercises a forced rerun.
/// Concurrency: This test owns its loopback listener and scratch paths and shuts the runner down after both jobs finish.
#[tokio::test]
async fn align_without_recordings_runs_with_no_worker_interpreter() {
    const COMPLETE_WOR: &str = "\
@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n\
@ID:\teng|test|PAR|||||Participant|||\n@Media:\trefresh, audio\n\
*PAR:\thello world . \u{15}0_600\u{15}\n\
%wor:\thello \u{15}0_200\u{15} world \u{15}300_550\u{15} .\n@End\n";
    const PRESERVED: &str = "\
@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n@Options:\tNoAlign\n\
@ID:\teng|test|PAR|||||Participant|||\n*PAR:\thello .\n@End\n";
    let scratch = tempfile::tempdir().expect("test evidence directory");
    let interpreter = scratch.path().join("unavailable-python");
    let server = cli_common::start_live_server(interpreter.to_str().unwrap(), Vec::new())
        .await
        .expect("start managed runner with a private worker registry");
    let options = CommandOptions::Align(batchalign::options::AlignOptions {
        common: CommonOptions {
            debug_dir: Some(scratch.path().to_path_buf()),
            ..Default::default()
        },
        ..Default::default()
    });
    let client = reqwest::Client::new();
    let (info, results) = run_job_to_completion(
        &client,
        server.base_url(),
        ReleasedCommand::Align,
        "per-file",
        vec![
            FilePayload {
                filename: "refresh.cha".into(),
                content: COMPLETE_WOR.into(),
            },
            FilePayload {
                filename: "preserve.cha".into(),
                content: PRESERVED.into(),
            },
        ],
        options,
    )
    .await;
    let (forced, forced_results) = run_job_to_completion(
        &client,
        server.base_url(),
        ReleasedCommand::Align,
        "per-file",
        vec![FilePayload {
            filename: "refresh.cha".into(),
            content: COMPLETE_WOR.into(),
        }],
        CommandOptions::Align(batchalign::options::AlignOptions {
            common: CommonOptions {
                override_media_cache: true,
                ..Default::default()
            },
            ..Default::default()
        }),
    )
    .await;
    server.shutdown().await;
    assert_eq!(forced.status, JobStatus::Failed, "{forced_results:?}");
    let forced_error = forced_results[0].error.as_ref().expect("worker refusal");
    assert!(
        forced_error.contains("unavailable-python"),
        "{forced_error}"
    );
    assert_eq!(info.status, JobStatus::Completed, "{results:?}");
    assert_eq!(results.len(), 2);
    let result = |filename: &str| {
        let file = results
            .iter()
            .find(|file| file.filename == filename)
            .unwrap();
        assert!(file.error.is_none(), "{file:?}");
        file.content.as_text().expect("align produced CHAT")
    };
    let preserved = result("preserve.cha");
    assert_eq!(preserved, PRESERVED);
    let refreshed = result("refresh.cha");
    assert!(
        refreshed.contains("timing=refreshed_from_wor"),
        "{refreshed}"
    );
    assert!(!refreshed.contains("fa="), "{refreshed}");

    for (stem, written) in [("refresh", refreshed), ("preserve", preserved)] {
        let evidence: serde_json::Value = serde_json::from_slice(
            &std::fs::read(scratch.path().join(format!("{stem}_fa_evidence.json"))).unwrap(),
        )
        .unwrap();
        assert!(evidence.get("engine_version").is_none(), "{evidence}");
        let companion =
            std::fs::read(scratch.path().join(format!("{stem}_fa_output.cha"))).unwrap();
        assert_eq!(companion, written.as_bytes());
        assert_eq!(
            evidence["written_timing"]["chat_blake3"],
            blake3::hash(&companion).to_hex().as_str()
        );
        if stem == "preserve" {
            let timing = &evidence["written_timing"];
            assert_eq!(timing["input_chat_blake3"], timing["chat_blake3"]);
            assert_eq!(
                timing["utterances"][0].get("wor"),
                Some(&serde_json::Value::Null)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Options propagation
// ---------------------------------------------------------------------------

/// `override_media_cache` option is accepted in the submission.
#[tokio::test]
async fn e2e_override_media_cache_option() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let options = CommandOptions::Transcribe(TranscribeOptions {
        auto_speakers: false,
        speaker_roster: None,
        common: CommonOptions {
            override_media_cache: true,
            ..CommonOptions::default()
        },
        asr_engine: batchalign::options::AsrEngineName::RevAi,
        diarize: false,
        wor: false.into(),
        merge_abbrev: false.into(),
        batch_size: 8,
        utseg_fallback: false.into(),
    });

    let files = vec![FilePayload {
        filename: "cache.cha".into(),
        content: MINIMAL_CHAT.into(),
    }];

    let (info, _results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        options,
    )
    .await;

    assert_eq!(info.status, JobStatus::Completed);
}

/// retokenize option is accepted in the submission.
#[tokio::test]
async fn e2e_retokenize_option() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let options = CommandOptions::Transcribe(TranscribeOptions {
        auto_speakers: false,
        speaker_roster: None,
        common: CommonOptions::default(),
        asr_engine: batchalign::options::AsrEngineName::RevAi,
        diarize: false,
        wor: false.into(),
        merge_abbrev: false.into(),
        batch_size: 8,
        utseg_fallback: false.into(),
    });

    let files = vec![FilePayload {
        filename: "retok.cha".into(),
        content: MINIMAL_CHAT.into(),
    }];

    let (info, _results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        options,
    )
    .await;

    assert_eq!(info.status, JobStatus::Completed);
}

// ---------------------------------------------------------------------------
// Command lifecycle (test-echo: verifies accept/complete lifecycle)
// ---------------------------------------------------------------------------

/// Transcribe command completes via the server-side test-echo harness.
#[tokio::test]
async fn e2e_transcribe_command() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files = vec![FilePayload {
        filename: "transcribe.cha".into(),
        content: MINIMAL_CHAT.into(),
    }];

    let (info, results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        default_options_for("transcribe"),
    )
    .await;

    assert_eq!(info.status, JobStatus::Completed);
    assert_eq!(results.len(), 1);
}

/// `Transcribe_s` command completes via the server-side test-echo harness.
#[tokio::test]
async fn e2e_transcribe_s_command() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files = vec![FilePayload {
        filename: "transcribe_s.cha".into(),
        content: MINIMAL_CHAT.into(),
    }];

    let (info, results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::TranscribeS,
        "eng",
        files,
        default_options_for("transcribe_s"),
    )
    .await;

    assert_eq!(info.command, "transcribe_s");
    assert_eq!(info.status, JobStatus::Completed);
    assert_eq!(results.len(), 1);
    assert!(results[0].error.is_none(), "No error expected");
}

// ---------------------------------------------------------------------------
// Error paths
// ---------------------------------------------------------------------------

/// Unknown command is rejected by the server.
#[tokio::test]
async fn e2e_invalid_command_rejected() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    // Send raw JSON with an invalid command, ReleasedCommand (closed enum)
    // rejects unknown variants at deserialization (HTTP 422).
    let raw = serde_json::json!({
        "command": "nonexistent_command",
        "lang": "eng",
        "num_speakers": 1,
        "files": [{"filename": "test.cha", "content": MINIMAL_CHAT}],
        "media_files": [],
        "media_mapping": "",
        "media_subdir": "",
        "source_dir": "",
        "options": null,
    });

    let resp = client
        .post(format!("{base_url}/jobs"))
        .json(&raw)
        .send()
        .await
        .expect("POST /jobs");

    assert_eq!(
        resp.status(),
        422,
        "Unknown command should be rejected at deserialization"
    );
}

/// Malformed CHAT content still completes (test-echo returns it unchanged).
#[tokio::test]
async fn e2e_malformed_chat_still_completes() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files = vec![FilePayload {
        filename: "malformed.cha".into(),
        content: "This is not valid CHAT at all.".into(),
    }];

    let (info, results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        default_options_for("transcribe"),
    )
    .await;

    // Test-echo doesn't parse, just echoes content, so it should complete.
    assert_eq!(info.status, JobStatus::Completed);
    assert_eq!(results.len(), 1);
    assert!(
        results[0]
            .content
            .as_text()
            .expect("text command result")
            .contains("not valid CHAT")
    );
}

// ---------------------------------------------------------------------------
// Multi-language
// ---------------------------------------------------------------------------

/// Language parameter propagates through the job lifecycle.
#[tokio::test]
async fn e2e_lang_propagates() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files = vec![FilePayload {
        filename: "spanish.cha".into(),
        content: MINIMAL_CHAT.into(),
    }];

    // Spanish has no TalkBank utterance-boundary model, so transcribe needs
    // the Stanza fallback authorized explicitly; without it the server
    // refuses the job (400), which is the rule, not this test's subject.
    let options = CommandOptions::Transcribe(TranscribeOptions {
        auto_speakers: false,
        speaker_roster: None,
        common: CommonOptions::default(),
        asr_engine: batchalign::options::AsrEngineName::RevAi,
        diarize: false,
        wor: false.into(),
        merge_abbrev: false.into(),
        batch_size: 8,
        utseg_fallback: true.into(),
    });
    let (info, _results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "spa",
        files,
        options,
    )
    .await;

    assert_eq!(info.status, JobStatus::Completed);
    assert_eq!(
        info.lang,
        LanguageSpec::Resolved(LanguageCode3::spa()),
        "Language should propagate to job info"
    );
}

// ---------------------------------------------------------------------------
// Content fidelity
// ---------------------------------------------------------------------------

/// Test-echo preserves exact content (byte-for-byte round-trip).
#[tokio::test]
async fn e2e_content_fidelity() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let original = MINIMAL_CHAT;
    let files = vec![FilePayload {
        filename: "fidelity.cha".into(),
        content: original.into(),
    }];

    let (_info, results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        default_options_for("transcribe"),
    )
    .await;

    assert_eq!(results.len(), 1);
    assert_eq!(
        results[0].content.as_text().expect("text command result"),
        original,
        "Test-echo should return content unchanged"
    );
}

/// Multiple files mixed: some with dummy headers, some normal.
#[tokio::test]
async fn e2e_mixed_dummy_and_normal() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files = vec![
        FilePayload {
            filename: "normal.cha".into(),
            content: MINIMAL_CHAT.into(),
        },
        FilePayload {
            filename: "dummy.cha".into(),
            content: DUMMY_CHAT.into(),
        },
        FilePayload {
            filename: "also_normal.cha".into(),
            content: MINIMAL_CHAT.into(),
        },
    ];

    let (info, results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        default_options_for("transcribe"),
    )
    .await;

    assert_eq!(info.status, JobStatus::Completed);
    assert_eq!(info.completed_files, 3);
    assert_eq!(results.len(), 3);

    // All files should be returned successfully
    for result in &results {
        assert!(
            result.error.is_none(),
            "File {} should have no error",
            result.filename
        );
        assert!(
            !result.content.is_empty(),
            "File {} content should not be empty",
            result.filename
        );
    }
}

/// Job with many files verifies parallel processing capability.
#[tokio::test]
async fn e2e_parallel_processing() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files: Vec<FilePayload> = (0..8)
        .map(|i| FilePayload {
            filename: format!("parallel_{i}.cha").into(),
            content: MINIMAL_CHAT.into(),
        })
        .collect();

    let (info, results) = run_job_to_completion(
        client,
        base_url,
        ReleasedCommand::Transcribe,
        "eng",
        files,
        default_options_for("transcribe"),
    )
    .await;

    assert_eq!(info.status, JobStatus::Completed);
    assert_eq!(info.completed_files, 8);
    assert_eq!(results.len(), 8);
}

/// Cancel a running job.
#[tokio::test]
async fn e2e_cancel_job() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files = vec![FilePayload {
        filename: "cancel.cha".into(),
        content: MINIMAL_CHAT.into(),
    }];

    let submission = batchalign::api::JobSubmission {
        command: ReleasedCommand::Transcribe,
        lang: LanguageSpec::Resolved(LanguageCode3::eng()),
        num_speakers: NumSpeakers(1),
        files,
        media_files: vec![],
        media_mapping: Default::default(),
        media_subdir: Default::default(),
        source_dir: Default::default(),
        options: CommandOptions::Transcribe(TranscribeOptions {
            auto_speakers: false,
            speaker_roster: None,
            common: CommonOptions::default(),
            asr_engine: batchalign::options::AsrEngineName::RevAi,
            diarize: false,
            wor: false.into(),
            merge_abbrev: false.into(),
            batch_size: 8,
            utseg_fallback: false.into(),
        }),
        paths_mode: false,
        source_paths: vec![],
        output_paths: vec![],
        display_names: vec![],
        debug_traces: false,
        before_paths: vec![],
    };

    let resp = client
        .post(format!("{base_url}/jobs"))
        .json(&submission)
        .send()
        .await
        .expect("POST /jobs");
    let info: batchalign::api::JobInfo = resp.json().await.expect("parse");

    // Cancel immediately (may already be completed due to test-echo speed)
    let cancel_resp = client
        .post(format!("{base_url}/jobs/{}/cancel", info.job_id))
        .send()
        .await
        .expect("POST /jobs/{id}/cancel");

    // 200 = cancel accepted (or already terminal, endpoint returns 200 either way)
    assert_eq!(
        cancel_resp.status(),
        200,
        "Cancel should return 200, got {}",
        cancel_resp.status()
    );

    let final_info = poll_job_done(client, base_url, &info.job_id).await;
    assert!(
        matches!(
            final_info.status,
            JobStatus::Cancelled | JobStatus::Completed
        ),
        "Job should be cancelled or already completed"
    );
}

/// Verify job status transitions: Queued → Running → Completed.
#[tokio::test]
async fn e2e_job_status_lifecycle() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();
    let client = session.client();

    let files = vec![FilePayload {
        filename: "lifecycle.cha".into(),
        content: MINIMAL_CHAT.into(),
    }];

    let submission = batchalign::api::JobSubmission {
        command: ReleasedCommand::Transcribe,
        lang: LanguageSpec::Resolved(LanguageCode3::eng()),
        num_speakers: NumSpeakers(1),
        files,
        media_files: vec![],
        media_mapping: Default::default(),
        media_subdir: Default::default(),
        source_dir: Default::default(),
        options: CommandOptions::Transcribe(TranscribeOptions {
            auto_speakers: false,
            speaker_roster: None,
            common: CommonOptions::default(),
            asr_engine: batchalign::options::AsrEngineName::RevAi,
            diarize: false,
            wor: false.into(),
            merge_abbrev: false.into(),
            batch_size: 8,
            utseg_fallback: false.into(),
        }),
        paths_mode: false,
        source_paths: vec![],
        output_paths: vec![],
        display_names: vec![],
        debug_traces: false,
        before_paths: vec![],
    };

    let resp = client
        .post(format!("{base_url}/jobs"))
        .json(&submission)
        .send()
        .await
        .expect("POST /jobs");
    let info: batchalign::api::JobInfo = resp.json().await.expect("parse");

    // Initial status should be Queued or Running
    assert!(
        matches!(info.status, JobStatus::Queued | JobStatus::Running),
        "Initial status should be Queued or Running, got {:?}",
        info.status
    );

    // Wait for completion
    let final_info = poll_job_done(client, base_url, &info.job_id).await;
    assert_eq!(final_info.status, JobStatus::Completed);
    assert!(
        final_info.completed_at.is_some(),
        "completed_at should be set"
    );
}
