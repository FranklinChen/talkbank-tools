// Integration test target: Cargo compiles this as a separate crate,
// so the lib's `cfg_attr(test, ...)` allow does not apply. Test code
// uses `unwrap`/`expect` by convention.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable
)]

//! JSON compatibility tests: verify Rust serde output matches Python Pydantic.
//!
//! These tests use insta snapshots so that if the JSON format changes, we get
//! a clear diff. The snapshots represent the canonical wire format that both
//! Rust and Python must agree on.

use batchalign::api::*;
use batchalign::api::{LanguageCode3, LanguageSpec, WorkerLanguage};
use batchalign::config::ServerConfig;
use batchalign::options::{AlignOptions, CommandOptions, CommonOptions, MorphotagOptions};
use batchalign::types::response::HostMemoryPressureLevel;
use std::collections::BTreeMap;

use batchalign::worker::{
    BatchInferRequest, BatchInferResponse, InferRequest, InferResponse, InferTask,
    WorkerCapabilities, WorkerHealthResponse, WorkerHealthStatus, WorkerPid,
};

// ---------------------------------------------------------------------------
// API types
// ---------------------------------------------------------------------------

#[test]
fn snapshot_job_submission_minimal() {
    let sub = JobSubmission {
        command: ReleasedCommand::Morphotag,
        lang: LanguageSpec::Resolved(LanguageCode3::eng()),
        num_speakers: NumSpeakers(1),
        files: vec![],
        media_files: vec![],
        media_mapping: Default::default(),
        media_subdir: Default::default(),
        source_dir: Default::default(),
        options: CommandOptions::Morphotag(MorphotagOptions {
            common: CommonOptions::default(),

            ..Default::default()
        }),
        paths_mode: false,
        source_paths: vec![],
        output_paths: vec![],
        display_names: vec![],
        debug_traces: false,
        before_paths: vec![],
    };
    insta::assert_json_snapshot!("job_submission_minimal", sub);
}

#[test]
fn snapshot_job_submission_with_files() {
    let sub = JobSubmission {
        command: ReleasedCommand::Align,
        lang: LanguageSpec::Resolved(LanguageCode3::spa()),
        num_speakers: NumSpeakers(2),
        files: vec![FilePayload {
            filename: "01DM_18.cha".into(),
            content: "@UTF8\n@Begin\n*CHI:\thello .\n@End".into(),
        }],
        media_files: vec![],
        media_mapping: "childes-data".into(),
        media_subdir: batchalign_types::paths::RepoRelativePath::new("Eng-NA/MacWhinney").unwrap(),
        source_dir: "/data/corpus".into(),
        options: CommandOptions::Align(AlignOptions {
            common: CommonOptions::default(),
            fa_engine: batchalign::options::FaEngineName::Wave2Vec,
            utr: Default::default(),
            boundaries: Default::default(),
            pauses: true,
            wor: true.into(),
            bullet_repair: false,
            review_level: Default::default(),
            media_dir: None,
        }),
        paths_mode: false,
        source_paths: vec![],
        output_paths: vec![],
        display_names: vec![],
        debug_traces: false,
        before_paths: vec![],
    };
    insta::assert_json_snapshot!("job_submission_with_files", sub);
}

#[test]
fn snapshot_job_submission_paths_mode() {
    let sub = JobSubmission {
        command: ReleasedCommand::Morphotag,
        lang: LanguageSpec::Resolved(LanguageCode3::eng()),
        num_speakers: NumSpeakers(1),
        files: vec![],
        media_files: vec![],
        media_mapping: Default::default(),
        media_subdir: Default::default(),
        source_dir: "/input".into(),
        options: CommandOptions::Morphotag(MorphotagOptions {
            common: CommonOptions::default(),

            ..Default::default()
        }),
        paths_mode: true,
        source_paths: vec!["/input/a.cha".into(), "/input/b.cha".into()],
        output_paths: vec!["/output/a.cha".into(), "/output/b.cha".into()],
        display_names: vec!["a.cha".into(), "b.cha".into()],
        debug_traces: false,
        before_paths: vec![],
    };
    insta::assert_json_snapshot!("job_submission_paths_mode", sub);
}

#[test]
fn snapshot_job_status_all_variants() {
    let statuses = vec![
        JobStatus::Queued,
        JobStatus::Running,
        JobStatus::Completed,
        JobStatus::Failed,
        JobStatus::Cancelled,
        JobStatus::Interrupted,
    ];
    insta::assert_json_snapshot!("job_status_all_variants", statuses);
}

/// Guards: the JSON a job's status is sent as, the shape the dashboard's
/// generated decoders and older CLIs read, including a counted paid-work
/// notice (state, stage kind, service, billing method and counts).
/// Kind: wire
/// Not a type: field names, tags and their nesting are what serde writes,
/// which the Rust types do not fix; the snapshot is the record a reader on
/// the other side of the wire is built against.
/// State: one in-memory `JobInfo` built by the test and its stored snapshot.
/// Concurrency: none; one synchronous serialization.
#[test]
fn snapshot_job_info() {
    let info = JobInfo {
        job_id: "550e8400-e29b-41d4-a716-446655440000".into(),
        status: JobStatus::Running,
        command: ReleasedCommand::Morphotag,
        options: batchalign::options::CommandOptions::Morphotag(
            batchalign::options::MorphotagOptions {
                common: batchalign::options::CommonOptions::default(),

                ..Default::default()
            },
        ),
        lang: LanguageSpec::Resolved(LanguageCode3::eng()),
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
        file_statuses: vec![
            FileStatusEntry {
                filename: "01DM.cha".into(),
                status: FileStatusKind::Done,
                error: None,
                error_category: None,
                exclusions: Vec::new(),
                diagnostics: None,
                stamp: batchalign::api::FileStampOutcome::Unrecorded,
                started_at: Some(MachineTime::from_unix_seconds(1700000000.0).unwrap()),
                finished_at: Some(MachineTime::from_unix_seconds(1700000005.0).unwrap()),
                duration_s: None,
                next_eligible_at: None,
                progress_current: None,
                progress_total: None,
                progress_stage: None,
                progress_label: None,
                review: batchalign::api::FileReview::default(),
            },
            FileStatusEntry {
                filename: "04DM.cha".into(),
                status: FileStatusKind::Processing,
                error: None,
                error_category: None,
                exclusions: Vec::new(),
                diagnostics: None,
                stamp: batchalign::api::FileStampOutcome::Unrecorded,
                started_at: Some(MachineTime::from_unix_seconds(1700000005.0).unwrap()),
                finished_at: None,
                duration_s: None,
                next_eligible_at: None,
                progress_current: Some(2),
                progress_total: Some(5),
                progress_stage: Some(FileProgressStage::AnalyzingMorphosyntax),
                progress_label: Some("Analyzing morphosyntax".into()),
                review: batchalign::api::FileReview::default(),
            },
        ],
        submitted_at: "2026-01-15T10:00:00Z".parse().unwrap(),
        submitted_by: Some("192.168.1.1".into()),
        submitted_by_name: Some("Lab-Mac-1".into()),
        completed_at: None,
        duration_s: None,
        next_eligible_at: None,
        num_workers: Some(4),
        active_lease: None,
        control_plane: None,
        execution_plan: None,
        last_cancelled_at: None,
        last_cancelled_source: None,
        last_cancelled_host: None,
        last_cancelled_reason: None,
    };
    insta::assert_json_snapshot!("job_info", info);
}

#[test]
fn snapshot_job_result_response() {
    let resp = JobResultResponse {
        job_id: "abc-123".into(),
        status: JobStatus::Completed,
        files: vec![
            FileResult {
                filename: "01DM.cha".into(),
                content: "@UTF8\n@Begin\n*CHI:\thello .\n@End".into(),
                content_type: ContentType::Chat,
                error: None,
                provenance: FileProvenance::Parsed {
                    entries: Vec::new(),
                },
            },
            FileResult {
                filename: "02DM.cha".into(),
                content: String::new().into(),
                content_type: ContentType::Chat,
                error: Some("Pipeline error: unknown language".into()),
                provenance: FileProvenance::NotRead,
            },
        ],
    };
    insta::assert_json_snapshot!("job_result_response", resp);
}

#[test]
fn snapshot_job_list_item() {
    let item = JobListItem {
        job_id: "abc-123".into(),
        status: JobStatus::Completed,
        command: ReleasedCommand::Morphotag,
        lang: LanguageSpec::Resolved(LanguageCode3::eng()),
        source_dir: "/data/corpus".into(),
        total_files: 10,
        completed_files: 10,
        error_files: 1,
        diagnosed_files: 2,
        error: None,
        submitted_at: "2026-01-15T10:00:00Z".parse().unwrap(),
        submitted_by: Some("192.168.1.1".into()),
        submitted_by_name: Some("Lab-Mac-1".into()),
        completed_at: "2026-01-15T10:05:00Z".parse().ok(),
        duration_s: Some(batchalign::api::NonNegativeSeconds::try_from(300.0).unwrap()),
        next_eligible_at: None,
        num_workers: Some(4),
        active_lease: None,
        control_plane: None,
    };
    insta::assert_json_snapshot!("job_list_item", item);
}

/// Guards: the JSON `/health` is sent as, the shape the dashboard's generated
/// decoders, the CLI's build check and older clients read, including the
/// request body limit a content client splits its submission to.
/// Kind: wire
/// Not a type: field names, optional keys and their omission are what serde
/// writes, which the Rust types do not fix; the snapshot is the record a
/// reader on the other side of the wire is built against.
/// State: a `HealthResponse` literal with every field set, compared with
/// the committed `health_response` snapshot file.
/// Concurrency: none; one synchronous serialization, no server running.
#[test]
fn snapshot_health_response() {
    let health = HealthResponse {
        status: HealthStatus::Ok,
        version: "0.10.0".into(),
        free_threaded: true,
        capabilities: vec!["align".into(), "morphotag".into(), "transcribe".into()],
        loaded_pipelines: vec!["morphotag:eng:1".into()],
        worker_runtime_identities: vec![],
        worker_capability_admissions: vec![WorkerCapabilityAdmission {
            worker_key: "profile:gpu:eng".into(),
            outcome: CapabilityAdmissionOutcome::Refused {
                reason:
                    batchalign::engine_reports::EngineReportAdmissionError::MissingEngineReport {
                        task: InferTask::Fa,
                    },
            },
        }],
        refused_registry_workers: vec![RefusedRegistryWorker {
            worker_key: "profile:stanza:eng".into(),
            pid: 4242,
            reason: RegistryWorkerRefusal::ForeignBuild {
                reported_build: "0.8.4".into(),
                server_build: "0.8.5".into(),
            },
        }],
        media_roots: vec!["/data/media".into()],
        media_mapping_keys: vec!["childes-data".into()],
        workers_available: 3,
        job_slots_available: 3,
        live_workers: 1,
        live_worker_keys: vec!["morphotag:eng".into()],
        active_jobs: 1,
        cache_backend: "sqlite".into(),
        worker_crashes: 0,
        attempts_started: 0,
        attempts_retried: 0,
        deferred_work_units: 0,
        forced_terminal_errors: 0,
        memory_gate_aborts: 0,
        build_hash: "0.10.0-abc1234-1700000000".into(),
        max_request_body_mb: Some(RequestBodyLimitMb::literal::<512>()),
        node_id: NodeId::default(),
        system_memory: Some(batchalign::api::SystemMemoryReading {
            total_mb: MemoryMb(65536),
            available_mb: MemoryMb(32768),
            used_mb: MemoryMb(32768),
        }),
        memory_gate_threshold_mb: MemoryMb(8192),
        host_memory_pressure: HostMemoryPressureLevel::Guarded,
        host_memory_reserved_mb: MemoryMb(12000),
        host_memory_startup_leases: 1,
        host_memory_job_leases: 1,
        host_memory_ml_test_locks: 0,
        host_memory_active_leases: vec![
            "WorkerStartup:worker-startup:profile:gpu:eng:{}:16000MB".into(),
            "JobExecution:job-execution:job-1:align:eng:12000MB".into(),
        ],
        host_memory_error: None,
    };
    insta::assert_json_snapshot!("health_response", health);
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

#[test]
fn snapshot_server_config_default() {
    let cfg = ServerConfig::default();
    insta::assert_json_snapshot!("server_config_default", cfg);
}

#[test]
fn snapshot_server_config_full() {
    use batchalign_types::paths::{MediaMappingKey, ServerPath};
    let mut mappings = std::collections::BTreeMap::new();
    mappings.insert(
        MediaMappingKey::new("childes-data"),
        ServerPath::new("/nfs/childes"),
    );
    mappings.insert(
        MediaMappingKey::new("aphasia-data"),
        ServerPath::new("/nfs/aphasia"),
    );

    let cfg = ServerConfig {
        media_roots: vec![
            ServerPath::new("/data/media"),
            ServerPath::new("/data/media2"),
        ],
        media_mappings: mappings,
        default_lang: LanguageCode3::spa(),
        max_concurrent_jobs: Some(4),
        port: batchalign::config::PortRequest::from_u16(9000),
        host: "0.0.0.0".into(),
        max_workers_per_job: Some(2),
        job_ttl_days: batchalign::config::JobTtlDays::literal::<14>(),
        auto_daemon: true,
        memory_gate_mb: Some(MemoryMb(2048)),
        worker_health_interval_s: batchalign::api::PositiveSeconds::literal::<15>(),
        allow_mps: Some(true),
        paths_mode_roots: vec!["/data/corpora".into(), "/data/results".into()],
        ..Default::default()
    };
    insta::assert_json_snapshot!("server_config_full", cfg);
}

// ---------------------------------------------------------------------------
// Worker IPC
// ---------------------------------------------------------------------------

#[test]
fn snapshot_worker_health() {
    let health = WorkerHealthResponse {
        status: WorkerHealthStatus::Ok,
        command: "infer:morphosyntax".into(),
        lang: WorkerLanguage::from(LanguageCode3::eng()),
        pid: WorkerPid(12345),
        uptime_s: NonNegativeSeconds::try_from(120.5).expect("fixture uptime"),
    };
    insta::assert_json_snapshot!("worker_health", health);
}

#[test]
fn snapshot_worker_capabilities() {
    let caps = WorkerCapabilities {
        commands: vec!["align".into(), "morphotag".into(), "transcribe".into()],
        free_threaded: true,
        infer_tasks: vec![InferTask::Morphosyntax, InferTask::Fa],
        // Only forced alignment's entry names an engine; every other task's
        // entry is null.
        engine_versions: std::collections::BTreeMap::from([
            (InferTask::Morphosyntax, None),
            (
                InferTask::Fa,
                Some(batchalign::api::ReportedEngineName::try_from("wave2vec-fa-v1").unwrap()),
            ),
        ]),
        stanza_catalog: batchalign::stanza_registry::StanzaCatalogReport::NotInstalled {
            import_error: batchalign::stanza_registry::StanzaReportReason::try_from(
                "No module named 'stanza'".to_owned(),
            )
            .unwrap(),
        },
    };
    // Snapshot the JSON serde_json writes, which is the wire: task-keyed maps
    // are written with string keys there, while insta's own serializer
    // refuses non-string map keys. Serialized directly (not through a
    // `Value`) so field order is the struct's, as on the wire.
    insta::assert_snapshot!(
        "worker_capabilities",
        serde_json::to_string_pretty(&caps).expect("capabilities serialize to JSON")
    );
}

// ---------------------------------------------------------------------------
// Cross-language deserialization: verify Rust can parse Python-style JSON
// ---------------------------------------------------------------------------

/// Simulate what Python `JobSubmission.model_dump_json()` produces.
#[test]
fn deserialize_python_job_submission() {
    let python_json = r#"{
        "command": "morphotag",
        "lang": "eng",
        "num_speakers": 1,
        "files": [
            {"filename": "test.cha", "content": "@UTF8\n@Begin\n@End"}
        ],
        "media_files": [],
        "media_mapping": "",
        "media_subdir": "",
        "source_dir": "",
        "options": {"command": "morphotag", "retokenize": false},
        "paths_mode": false,
        "source_paths": [],
        "output_paths": [],
        "display_names": []
    }"#;

    let sub: JobSubmission = serde_json::from_str(python_json).unwrap();
    assert_eq!(sub.command, ReleasedCommand::Morphotag);
    assert_eq!(sub.files.len(), 1);
    assert_eq!(sub.files[0].filename, "test.cha");
    assert!(!sub.paths_mode);
}

/// Simulate Python `HealthResponse.model_dump_json()` with all fields.
#[test]
fn deserialize_python_health_response() {
    let python_json = r#"{
        "status": "ok",
        "version": "0.10.0",
        "free_threaded": true,
        "capabilities": ["align", "morphotag"],
        "loaded_pipelines": ["morphotag:eng:1"],
        "media_roots": ["/data/media"],
        "media_mapping_keys": ["childes-data"],
        "workers_available": 3,
        "job_slots_available": 3,
        "live_workers": 1,
        "live_worker_keys": ["morphotag:eng"],
        "active_jobs": 1,
        "cache_backend": "sqlite",
        "worker_crashes": 0,
        "forced_terminal_errors": 0,
        "memory_gate_aborts": 0
    }"#;

    let health: HealthResponse = serde_json::from_str(python_json).unwrap();
    assert_eq!(health.status, HealthStatus::Ok);
    assert!(health.free_threaded);
    assert_eq!(health.capabilities, vec!["align", "morphotag"]);
}

/// Verify `ServerConfig` deserializes from YAML that Python `OmegaConf` produces.
#[test]
fn deserialize_python_server_config_yaml() {
    let yaml = r#"
media_roots:
  - /Volumes/Media/talkbank
media_mappings:
  childes-data: /Volumes/Media/childes
  aphasia-data: /Volumes/Media/aphasia
default_lang: eng
max_concurrent_jobs: 0
port: 8000
host: "0.0.0.0"
max_workers_per_job: 0
job_ttl_days: 7
auto_daemon: false
"#;

    use batchalign_types::paths::{MediaMappingKey, ServerPath};
    let cfg: ServerConfig = yaml_serde::from_str(yaml).unwrap();
    assert_eq!(
        cfg.media_roots,
        vec![ServerPath::new("/Volumes/Media/talkbank")]
    );
    assert_eq!(
        cfg.media_mappings[&MediaMappingKey::new("childes-data")],
        ServerPath::new("/Volumes/Media/childes")
    );
    assert_eq!(cfg.port, batchalign::config::PortRequest::from_u16(8000));
}

/// Verify InferRequest/InferResponse roundtrip matches Python worker.py.
#[test]
fn infer_ipc_roundtrip() {
    // Simulate what Rust sends to a Python worker
    let req = InferRequest {
        task: InferTask::Morphosyntax,
        lang: LanguageCode3::eng(),
        payload: serde_json::json!({
            "words": ["the", "dog", "runs"],
            "terminator": ".",
            "special_forms": []
        }),
    };

    let req_json = serde_json::to_string(&req).unwrap();
    let req_back: InferRequest = serde_json::from_str(&req_json).unwrap();
    assert_eq!(req.task, req_back.task);
    assert_eq!(req.lang, req_back.lang);
    assert_eq!(req.payload, req_back.payload);

    // Simulate what Python worker responds with
    let resp_json = r#"{
        "outcome": {
            "kind": "produced",
            "result": {"mor": "det|the n|dog v|run-3S", "gra": "1|2|DET 2|3|SUBJ 3|0|ROOT"}
        },
        "elapsed_s": 0.123
    }"#;

    let resp: InferResponse = serde_json::from_str(resp_json).unwrap();
    assert!(resp.outcome.result().is_some());
    assert!(resp.outcome.error().is_none());
    match resp.elapsed_s {
        batchalign::types::worker::ItemElapsed::Measured(seconds) => {
            assert_eq!(seconds.get(), 0.123)
        }
        batchalign::types::worker::ItemElapsed::NotExecuted => {
            panic!("a timed item must read as measured")
        }
    }
}

/// Verify BatchInferRequest/BatchInferResponse roundtrip.
#[test]
fn batch_infer_ipc_roundtrip() {
    let req = BatchInferRequest {
        task: InferTask::Morphosyntax,
        lang: LanguageCode3::eng(),
        items: vec![
            serde_json::json!({"words": ["hello"], "terminator": "."}),
            serde_json::json!({"words": ["world"], "terminator": "."}),
        ],
        mwt: BTreeMap::new(),
    };

    let req_json = serde_json::to_string(&req).unwrap();
    let req_back: BatchInferRequest = serde_json::from_str(&req_json).unwrap();
    assert_eq!(req.task, req_back.task);
    assert_eq!(req.items.len(), 2);

    // Simulate Python response
    let resp_json = r#"{
        "results": [
            {"outcome": {"kind": "produced", "result": {"mor": "n|hello"}}, "elapsed_s": 0.05},
            {"outcome": {"kind": "failed", "error": "failed for testing"}, "elapsed_s": null}
        ]
    }"#;

    let resp: BatchInferResponse = serde_json::from_str(resp_json).unwrap();
    assert_eq!(resp.results.len(), 2);
    assert!(resp.results[0].outcome.result().is_some());
    assert!(resp.results[0].outcome.error().is_none());
    assert!(resp.results[1].outcome.result().is_none());
    assert_eq!(resp.results[1].outcome.error(), Some("failed for testing"));

    // A response holding both, or neither, is malformed: the old shape with
    // two optional fields admitted both and made every reader decide.
    for malformed in [
        r#"{"result": {"mor": "n|x"}, "error": "also failed", "elapsed_s": null}"#,
        r#"{"elapsed_s": null}"#,
    ] {
        assert!(
            serde_json::from_str::<InferResponse>(malformed).is_err(),
            "{malformed}"
        );
    }
}

/// Verify Python `CapabilitiesResponse` with infer fields parses in Rust.
#[test]
fn deserialize_python_capabilities_with_infer() {
    let python_json = r#"{
        "commands": ["morphotag", "align"],
        "free_threaded": false,
        "infer_tasks": ["morphosyntax", "fa"],
        "engine_versions": {"morphosyntax": null, "fa": "wave2vec-fa-v1"},
        "stanza_catalog": {"kind": "catalog", "languages": {"eng": ["tokenize", "pos", "lemma", "depparse", "mwt"]}}
    }"#;

    let caps: WorkerCapabilities = serde_json::from_str(python_json).unwrap();
    assert_eq!(
        caps.infer_tasks,
        vec![InferTask::Morphosyntax, InferTask::Fa]
    );
    assert_eq!(
        caps.engine_versions[&InferTask::Fa]
            .as_ref()
            .map(|name| name.as_str()),
        Some("wave2vec-fa-v1")
    );
    // Every task but FA is reported as null, never a guessed name.
    assert_eq!(caps.engine_versions[&InferTask::Morphosyntax], None);
}

/// Missing infer capability fields should fail deserialization.
#[test]
fn deserialize_python_capabilities_without_infer_is_rejected() {
    let python_json = r#"{
        "commands": ["morphotag"],
        "free_threaded": false
    }"#;

    let err = serde_json::from_str::<WorkerCapabilities>(python_json).unwrap_err();
    assert!(err.to_string().contains("infer_tasks"));
}
