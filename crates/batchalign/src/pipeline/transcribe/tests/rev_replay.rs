use super::*;

use crate::api::ReleasedCommand;
use crate::recipe_runner::runtime::{SourceOutputs, test_options};
use crate::runner::{FileOutput, write_primary_output_artifact};
use crate::store::test_support::{PathsFixture, only_file, paths_inputs};
use crate::transcribe::donor::{SuppliedRecording, test_support::FixtureSpeakerInference};
use crate::transcribe::{
    SpeakerEvidenceModelRevision, SpeakerEvidenceRequest, SpeakerProjectionRevision,
    resolve_speaker_evidence,
};

const FBI_REV: &str = include_str!("fixtures/fbi_rev.json");

/// Guards: Cold and replayed Rev evidence reach the primary writer with the same producer identity and distinct lookup outcomes. The FBI slot retains both competing tracks, all three clipped segment intersections and the separate nearest-segment observation, final speaker codes bind to their source coordinates independently of their suffixes, and an older retained CHAT is ineligible.
/// Kind: journey
/// Not a type: Provider bytes, lexical joins, acoustic interval geometry, render bytes and retention are runtime observations.
/// State: An authored provider response, an owned PCM WAV, dedicated interval fixtures, a reopened SQLite cache and two real output destinations exercise the production projection and writer. No provider or model process runs.
/// Concurrency: The test owns each temporary root and waits for both writes before reading their artifacts.
#[tokio::test]
async fn rev_cold_and_replayed_transcribe_bind_the_fbi_donor_receipt() {
    let fixture = PathsFixture::create();
    let audio_path = fixture.path().join("sample.wav");
    crate::media::probe::fixtures::write_pcm_wav_deciseconds(&audio_path, 0, 8);
    let other_media = fixture.path().join("other.wav");
    crate::media::probe::fixtures::write_pcm_wav_deciseconds(&other_media, 1, 8);
    let cache_dir = fixture.path().join("cache");
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let inference = CountingRevInference {
        calls: AtomicUsize::new(0),
        transcript: FBI_REV,
    };
    let mut opts = test_transcribe_options(None);
    opts.merge_abbrev = crate::params::MergeAbbrevPolicy::Merge;

    let inputs = paths_inputs(vec![
        fixture.input("sample.wav", crate::store::InputKind::Media),
    ]);
    let file = only_file(&inputs);
    let command = ReleasedCommand::Transcribe;
    let writer_options = test_options(command);
    let filesystem = crate::store::RunnerFilesystemConfig {
        inputs,
        staging_dir: batchalign_types::paths::ServerPath::new(fixture.path().join("stage")),
        media_mapping: Default::default(),
        media_subdir: Default::default(),
        source_dir: Default::default(),
    };

    let speaker = |start, end, track: &str| SpeakerSegmentV2 {
        interval: batchalign_types::interval::AdmittedInterval::admit_millis(start, end)
            .expect("ordered fixture segment"),
        speaker: track.into(),
    };
    let backend = SpeakerBackendV2::Pyannote;
    opts.speakers = crate::transcribe::SpeakerPlan::for_test(2, Some(backend));
    // Normalization orders the projection input by time. Start with a
    // different worker order so the fixture distinguishes the two.
    let speaker_inference = FixtureSpeakerInference::new(vec![
        speaker(110, 170, "Z"),
        speaker(80, 150, "A"),
        speaker(140, 180, "A"),
        speaker(360, 440, "A"),
        speaker(590, 680, "Z"),
    ]);
    let export = std::env::var_os("BA3_DONOR_FIXTURE_DIR").map(std::path::PathBuf::from);
    if let Some(export) = &export {
        std::fs::copy(&audio_path, export.join("sample.wav")).expect("export supplied fixture");
        std::fs::copy(&other_media, export.join("other.wav")).expect("export wrong-media control");
    }
    let mut results = Vec::new();
    for run in ["cold", "replay"] {
        let debug_dir = fixture.path().join(run);
        let recording = SuppliedRecording::capture(audio_path.clone())
            .await
            .expect("capture WAV");
        let cache = UtteranceCache::sqlite(Some(cache_dir.clone()))
            .await
            .expect("open cache");
        let services = PipelineServices::new(&pool, &cache);
        let execution = TranscribeUtsegExecution::production(opts.plan.with_utseg());
        let (tail, progress) = prepare_tail(&services, &opts, execution, None);
        let ctx = TranscribePipelineContext::new(
            recording.path(),
            services,
            &opts,
            DebugDumper::new(Some(&debug_dir)),
            UtsegEvidenceSink::Disabled,
            execution,
            PendingAsr,
        );
        let mut ctx = stage_asr_infer(ctx, &inference)
            .await
            .expect("admit Rev response");
        let speaker_request = SpeakerEvidenceRequest::from_audio(
            recording.path(),
            backend,
            opts.expected_speakers(),
            &SpeakerEvidenceModelRevision::for_backend(backend),
        )
        .await
        .expect("admit exact speaker source");
        let speakers = resolve_speaker_evidence(
            &speaker_request,
            &cache,
            opts.cache_policies.speaker,
            &speaker_inference,
        )
        .await
        .expect("resolve speaker producer");
        if let Some(export) = &export {
            let segments = serde_json::to_vec_pretty(speakers.segments())
                .expect("exact ordered projection input");
            std::fs::write(export.join(format!("{run}-segments.json")), segments)
                .expect("export projection segment ordinals");
        }
        ctx.evidence.speaker = Some(speakers.trace(SpeakerProjectionRevision::SegmentsV1));
        ctx.speaker_segments = Some(speakers.into_segments());
        let output = finish_with_speaker_observation(
            ctx,
            tail,
            progress,
            SpeakerNaming::Explicit(vec!["PAR7".into(), "PAR3".into()]),
        )
        .await
        .expect("assemble transcribe");
        let outputs = SourceOutputs::plan(&filesystem, &file, command, &writer_options)
            .expect("admit writer target");
        let target = outputs.primary_target().expect("planned CHAT");
        let primary = target.primary_path().to_owned();
        let staged = target.staged_path().to_owned();
        let current_chat = output.document.as_str().to_owned();
        assert!(
            current_chat
                .lines()
                .any(|line| line.starts_with("*PAR7:") && line.contains("FBI")),
            "{current_chat}"
        );
        assert!(current_chat.contains("Speaker projection requires review"));
        assert!(!current_chat.contains("%wor:"));
        assert!(!current_chat.contains("ba3-transcribe:"));
        if run == "replay" {
            let mut older = current_chat.clone();
            let stamp_start = older.find("[fc-ba3 transcribe").expect("transcribe stamp");
            let pos = older[stamp_start..].find(" | 20").expect("stamp time") + stamp_start + 3;
            older.replace_range(pos..pos + 4, "2001");
            assert_ne!(older, current_chat);
            assert!(crate::provenance::is_provenance_only_difference(
                &older,
                &current_chat,
                command
            ));
            std::fs::write(&primary, older).expect("older output");
            std::fs::write(&staged, &current_chat).expect("byte-equal staged output");
        }
        let donor = output
            .retain_donor(recording, &debug_dir)
            .expect("source-bound output");
        write_primary_output_artifact(outputs, FileOutput::TranscribeDonor(donor))
            .await
            .expect("write transcript and donor receipt");
        let receipt_path = only_debug_artifact(&debug_dir, "_transcribe_donor.json");
        let receipt: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&receipt_path).expect("receipt bytes"))
                .expect("receipt JSON");
        if let Some(export) = &export {
            std::fs::copy(receipt_path, export.join(format!("{run}.json")))
                .expect("export receipt");
            std::fs::copy(&staged, export.join(format!("{run}.cha"))).expect("export CHAT");
            if run == "replay" {
                std::fs::copy(&primary, export.join("retained-different.cha"))
                    .expect("export wrong-CHAT control");
            }
        }
        let exact_digest = |path: &Path| {
            blake3::hash(&std::fs::read(path).expect("artifact"))
                .to_hex()
                .to_string()
        };
        assert_eq!(
            receipt["supplied_recording_blake3"],
            exact_digest(&audio_path)
        );
        assert_ne!(
            receipt["supplied_recording_blake3"],
            exact_digest(&other_media)
        );
        assert_eq!(
            receipt["output"]["current_chat_blake3"],
            exact_digest(&staged)
        );
        if run == "cold" {
            assert_eq!(receipt["output"]["primary"], "written_current");
            assert_eq!(
                receipt["output"]["current_chat_blake3"],
                exact_digest(&primary)
            );
        } else {
            assert_eq!(receipt["output"]["staged"], "retained_exact");
            assert_eq!(receipt["output"]["primary"], "retained_different");
            assert_ne!(
                receipt["output"]["current_chat_blake3"],
                exact_digest(&primary)
            );
        }
        results.push((receipt, current_chat));
    }
    assert_eq!(inference.calls.load(Ordering::SeqCst), 1);
    assert_eq!(speaker_inference.calls(), 1);
    let [(cold, cold_chat), (replayed, replayed_chat)] = results.try_into().expect("two runs");
    assert_same_transcribe_semantics(&cold_chat, &replayed_chat);
    assert_eq!(cold["asr_audio"]["kind"], "hosted_decode_unobserved");
    assert_eq!(cold["rev"]["cache_outcome"], "inferred_not_found");
    assert_eq!(replayed["rev"]["cache_outcome"], "replayed");
    let provider_digest = blake3::hash(FBI_REV.as_bytes()).to_hex().to_string();
    assert_eq!(cold["rev"]["provider_transcript_blake3"], provider_digest);
    assert_eq!(
        replayed["rev"]["provider_transcript_blake3"],
        provider_digest
    );
    assert_eq!(
        cold["speaker_producer"]["cache_outcome"],
        "inferred_not_found"
    );
    assert_eq!(
        replayed["speaker_producer"]["cache_outcome"],
        "replayed_derived"
    );
    let producer = &cold["speaker_producer"]["producer"];
    assert_eq!(*producer, replayed["speaker_producer"]["producer"]);
    let pcm = &producer["invocation"]["prepared_pcm"];
    assert_eq!(pcm["sample_rate_hz"], 16_000);
    assert_eq!(pcm["frame_count"], 12_800);
    assert_eq!(pcm["byte_len"], 51_200);
    assert_eq!(pcm["pcm_blake3"].as_str().expect("PCM BLAKE3").len(), 64);
    assert_eq!(cold["schema_version"], 3);
    assert_eq!(replayed["schema_version"], 3);
    assert_eq!(cold["utterance_speakers"], replayed["utterance_speakers"]);
    for (receipt, chat) in [(&cold, &cold_chat), (&replayed, &replayed_chat)] {
        let codes: Vec<_> = chat
            .lines()
            .filter_map(|line| {
                line.strip_prefix('*')?
                    .split_once(':')
                    .map(|(code, _)| code)
            })
            .collect();
        let speakers = receipt["utterance_speakers"]
            .as_array()
            .expect("final speaker rows");
        assert_eq!(speakers.len(), codes.len());
        for (utterance, (row, code)) in speakers.iter().zip(codes).enumerate() {
            let index = match code {
                "PAR7" => 0,
                "PAR3" => 1,
                other => panic!("unexpected written code {other}"),
            };
            assert_eq!(
                *row,
                serde_json::json!({
                    "utterance": utterance,
                    "speaker_code": code,
                    "source": {"kind": "observed", "coordinate": {"space": "diarization", "index": index}},
                })
            );
        }
    }
    assert_eq!(cold["slots"], replayed["slots"]);
    assert_eq!(cold["speaker_projection"], replayed["speaker_projection"]);
    assert_eq!(cold["speaker_projection"]["schema_version"], 2);

    let addresses = serde_json::json!([
        {"chunk": 0, "word": 0}, {"chunk": 0, "word": 1}, {"chunk": 0, "word": 2},
    ]);
    assert_eq!(
        cold["slots"][0],
        serde_json::json!({
            "utterance": 0, "word": 0, "correspondence": "many_to_one", "sources": addresses,
        })
    );
    let observations = cold["speaker_projection"]["evidence"]["assignments"]
        .as_array()
        .expect("speaker observations");
    let (f, b, i) = (&observations[0], &observations[1], &observations[2]);
    for (index, observation) in [f, b, i].into_iter().enumerate() {
        assert_eq!(observation["source"], cold["slots"][0]["sources"][index]);
        assert_eq!(observation["coordinate"], f["coordinate"]);
    }
    assert_eq!(
        f["timing"],
        serde_json::json!({
            "kind": "overlap", "speakers": 2, "tied_winners": 1, "winning_overlap_ms": 90,
            "labels": [
                {"diarization_index": 0, "total_overlap_ms": 90, "segments": [
                    {"segment": 0, "start_ms": 100, "overlap_ms": 50},
                    {"segment": 2, "start_ms": 140, "overlap_ms": 40}
                ]},
                {"diarization_index": 1, "total_overlap_ms": 60, "segments": [
                    {"segment": 1, "start_ms": 110, "overlap_ms": 60}
                ]}
            ],
        })
    );
    assert_eq!(
        b["timing"],
        serde_json::json!({"kind": "gap", "segment": 3, "distance_ms": 40})
    );
    assert_eq!(b["basis"]["kind"], "nearest_segment");
    assert_eq!(
        i["timing"],
        serde_json::json!({
            "kind": "overlap", "speakers": 1, "tied_winners": 1, "winning_overlap_ms": 80,
            "labels": [{"diarization_index": 0, "total_overlap_ms": 80, "segments": [
                {"segment": 3, "start_ms": 360, "overlap_ms": 80}
            ]}],
        })
    );
    assert_eq!(i["basis"]["kind"], "direct_overlap");
    assert_eq!(
        cold["slots"][1],
        serde_json::json!({
            "utterance": 0, "word": 1, "correspondence": "one_to_one",
            "source": observations[3]["source"],
        })
    );
    assert_eq!(observations[3]["basis"]["kind"], "previous_word");
    assert_eq!(observations[3]["basis"]["witness"], i["source"]);
    assert_eq!(cold["slots"][2]["utterance"], 1);
    assert_ne!(observations[4]["coordinate"], f["coordinate"]);
}

/// Rev.AI evidence for a code-switched English/Spanish request.
/// The bilingual replay fixture: one Spanish word, one English word, an
/// unresolved bare numeral and a terminator.
fn bilingual_replay_tokens() -> Vec<AsrToken> {
    vec![
        AsrToken {
            text: "quiero".into(),
            start_s: at(0.1),
            end_s: at(0.4),
            speaker: Some("ASR_0".into()),
            confidence: Some(0.9),
        },
        AsrToken {
            text: "water".into(),
            start_s: at(0.5),
            end_s: at(0.9),
            speaker: Some("ASR_0".into()),
            confidence: Some(0.8),
        },
        AsrToken {
            text: "25".into(),
            start_s: at(0.9),
            end_s: at(1.2),
            speaker: Some("ASR_0".into()),
            confidence: Some(0.8),
        },
        AsrToken {
            text: ".".into(),
            start_s: None,
            end_s: None,
            speaker: Some("ASR_0".into()),
            confidence: None,
        },
    ]
}

/// Run the offline legacy replay through the whole transcribe pipeline.
async fn replay(tokens: Vec<AsrToken>) -> Result<String, ServerError> {
    replay_output(tokens)
        .await
        .map(|output| output.document.into_text())
}

/// [`replay`], keeping the proof so a test can read its standing.
async fn replay_output(tokens: Vec<AsrToken>) -> Result<TranscribeOutput, ServerError> {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let media = tempdir.path().join("sample.wav");
    let asr = tempdir.path().join("sample_asr_response.json");
    let manifest = tempdir.path().join("sample.replay.json");
    std::fs::write(&media, b"fingerprinted media").expect("media");
    std::fs::write(
        &asr,
        serde_json::to_vec_pretty(&AsrResponse {
            seam_ambiguities: Vec::new(),
            tokens,
            lang: LanguageCode3::eng(),
            model: None,
            whisper_onsets: Vec::new(),
            source_monologues: None,
        })
        .expect("ASR JSON"),
    )
    .expect("ASR artifact");
    write_legacy_replay_manifest(
        LegacyReplayManifestRequest {
            recording_id: "sample",
            media_path: &media,
            asr_response_path: &asr,
            speaker_turns_path: None,
            producer: LegacyProjectedAsrProducer::RevAi,
        },
        &manifest,
    )
    .expect("manifest");
    let replay = admit_legacy_replay_manifest(&manifest).expect("admitted replay");

    let cache = UtteranceCache::sqlite(Some(tempdir.path().join("cache")))
        .await
        .expect("cache");
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let live = test_transcribe_options(None);
    let pair = crate::api::LanguageSpec::try_from("eng,spa").expect("a pair");
    let opts = TranscribeOptions {
        plan: crate::transcribe::types::AdmittedTranscribePlan::admit(
            ReplayAsrPlan::for_legacy_replay(&pair).unwrap(),
            false,
            UtsegFallbackPolicy::Refuse,
        )
        .unwrap(),
        speakers: crate::transcribe::SpeakerPlan::for_test(2, None),
        with_morphosyntax: live.with_morphosyntax,
        cache_policies: live.cache_policies,
        write_wor: live.write_wor,
        merge_abbrev: live.merge_abbrev,
        media_name: live.media_name,
        engine_extras: live.engine_extras,
    };
    run_transcribe_pipeline_with_legacy_replay(
        replay,
        TranscribeUtsegExecution::production(opts.plan.with_utseg()),
        PipelineServices::new(&pool, &cache),
        &opts,
        None,
        None,
    )
    .await
}

/// The whole transcribe pipeline runs on a worker stack a quarter of
/// production's. On 2026-10-06 a production tokio worker (2 MiB stack)
/// overflowed during transcription: stage futures were passed by value
/// through generic observers, so the pipeline's ~140 KB state machine was
/// copied onto the stack at five poll layers (measured 280-557 KB each).
/// This polls the real pipeline, not a pointer size; if a stage is ever
/// passed inline again, this thread overflows and the test fails.
/// Guards: Polling the legacy replay pipeline completes on a 512 KiB worker stack after the production stack overflow.
/// Kind: measurement
/// Not a type: Boxed stage futures bound retained state but do not prove stack use during nested polling and construction.
/// State: A replay manifest and local SQLite cache drive real file inference stages from authored ASR; no network or model worker runs.
/// Concurrency: A dedicated runtime thread owns the bounded stack and is joined before asserting the output.
#[test]
fn the_transcribe_pipeline_runs_within_a_quarter_of_a_worker_stack() {
    let mut lexical_control = bilingual_replay_tokens();
    lexical_control.retain(|token| token.text.as_str() != "25");
    let outcome = std::thread::Builder::new()
        .name("small-stack-transcribe".into())
        .stack_size(512 * 1024)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime")
                .block_on(replay(lexical_control))
        })
        .expect("thread")
        .join()
        .expect("the pipeline completed on a 512 KiB stack");
    assert!(
        outcome
            .expect("valid bilingual replay")
            .contains("@Languages:\teng, spa")
    );
}

/// A code-switched pair declares both of its languages: `@Languages` in
/// the pair's order, and one `lang=` provenance field naming the pair.
/// Live transcription withholds a pair (`LanguagePairSupport::Withheld`),
/// so the one route that still produces a pair transcript is replay of
/// evidence recorded under a pair, which is what this exercises: the
/// plan's pair is the transcript language whatever single code the
/// recorded response carries.
#[tokio::test]
async fn a_language_pair_is_declared_in_languages_and_provenance() {
    let tokens = bilingual_replay_tokens();
    let mut lexical_control = tokens.clone();
    lexical_control.retain(|token| token.text.as_str() != "25");
    let chat = replay(lexical_control)
        .await
        .expect("valid bilingual replay");
    assert!(
        chat.lines().any(|line| line == "@Languages:\teng, spa"),
        "{chat}"
    );
    let stamp = chat
        .lines()
        .find(|line| line.contains("fc-ba3 transcribe"))
        .expect("provenance stamp");
    assert!(stamp.contains("lang=eng,spa"), "{stamp}");

    // The unresolved bare numeral is kept verbatim for human review, so the
    // generated transcript does not pass admission. It is still written,
    // diagnosed with the finding, instead of vanishing behind a file error.
    let diagnosed = replay_output(tokens)
        .await
        .expect("a generated transcript with a refused token is written, not refused");
    let OutputReport::Diagnosed(report) =
        OutputReport::of(&diagnosed.document, &diagnosed.shortfalls)
    else {
        panic!("an unresolved bare numeral must diagnose the transcript");
    };
    assert!(
        report
            .findings()
            .any(|finding| finding.code.as_deref() == Some("E220")),
        "{report:?}"
    );
    let diagnosed = diagnosed.document;
    assert!(diagnosed.as_str().contains("25"), "{}", diagnosed.as_str());
    assert!(
        diagnosed.as_str().contains("@Languages:\teng, spa"),
        "the rest of the transcript is intact: {}",
        diagnosed.as_str()
    );
}

/// A projected-evidence replay enters the current word-level speaker
/// projection and CHAT builder without possessing a live provider
/// capability. This is the end-to-end guard for the research replay path,
/// not merely a manifest-parser test.
/// Guards: Captured recognition and speaker turns enter the current writer
/// through the checked replay manifest and preserve separate speaker labels.
/// Kind: journey
/// Not a type: Turn assignment depends on the captured intervals and words.
/// State: Authored media identity and serialized response, turns and manifest.
/// Concurrency: The replay owns the temporary input and output directory.
#[tokio::test]
async fn legacy_replay_runs_current_speaker_projection_without_live_inference() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let media = tempdir.path().join("sample.wav");
    let asr = tempdir.path().join("sample_asr_response.json");
    let turns = tempdir.path().join("sample.turns.json");
    let manifest = tempdir.path().join("sample.replay.json");
    std::fs::write(&media, b"fingerprinted media").expect("media");
    std::fs::write(
        &asr,
        serde_json::to_vec_pretty(&AsrResponse {
            seam_ambiguities: Vec::new(),
            tokens: vec![
                AsrToken {
                    text: "bonjour".into(),
                    start_s: at(0.0),
                    end_s: at(0.5),
                    speaker: Some("ASR_0".into()),
                    confidence: Some(0.9),
                },
                AsrToken {
                    text: "oui".into(),
                    start_s: at(0.5),
                    end_s: at(1.0),
                    speaker: Some("ASR_0".into()),
                    confidence: Some(0.8),
                },
                AsrToken {
                    text: ".".into(),
                    start_s: None,
                    end_s: None,
                    speaker: Some("ASR_0".into()),
                    confidence: None,
                },
            ],
            lang: LanguageCode3::fra(),
            model: None,
            whisper_onsets: Vec::new(),
            source_monologues: None,
        })
        .expect("ASR JSON"),
    )
    .expect("ASR artifact");
    std::fs::write(
        &turns,
        br#"{"source":"batchalign3:pyannote_ai:precision-2","turns":[{"track":"PAR0","start_ms":0,"end_ms":500},{"track":"PAR1","start_ms":500,"end_ms":1000}]}"#,
    )
    .expect("turns");
    write_legacy_replay_manifest(
        LegacyReplayManifestRequest {
            recording_id: "sample",
            media_path: &media,
            asr_response_path: &asr,
            speaker_turns_path: Some(&turns),
            producer: LegacyProjectedAsrProducer::RevAi,
        },
        &manifest,
    )
    .expect("manifest");
    let replay = admit_legacy_replay_manifest(&manifest).expect("admitted replay");

    let cache = UtteranceCache::sqlite(Some(tempdir.path().join("cache")))
        .await
        .expect("cache");
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let opts = test_transcribe_options_in(
        Some(SpeakerBackendV2::PyannoteAi),
        LanguageCode3::fra().into(),
    );
    let opts = TranscribeOptions {
        plan: crate::transcribe::types::AdmittedTranscribePlan::admit(
            ReplayAsrPlan::for_legacy_replay(&LanguageCode3::fra().into()).unwrap(),
            false,
            UtsegFallbackPolicy::Refuse,
        )
        .unwrap(),
        speakers: opts.speakers,
        with_morphosyntax: opts.with_morphosyntax,
        cache_policies: opts.cache_policies,
        write_wor: opts.write_wor,
        merge_abbrev: opts.merge_abbrev,
        media_name: opts.media_name,
        engine_extras: opts.engine_extras,
    };
    let chat = run_transcribe_pipeline_with_legacy_replay(
        replay,
        TranscribeUtsegExecution::production(opts.plan.with_utseg()),
        PipelineServices::new(&pool, &cache),
        &opts,
        None,
        Some(tempdir.path()),
    )
    .await
    .expect("offline replay")
    .document
    .into_text();

    assert!(chat.contains("*PAR0:\tbonjour ."), "{chat}");
    assert!(chat.contains("*PAR1:\toui ."), "{chat}");
    assert!(chat.contains("asr=rev"), "{chat}");
    assert!(
        chat.contains("Speaker projection requires review"),
        "{chat}"
    );
    let report: serde_json::Value = serde_json::from_slice(
        &std::fs::read(only_debug_artifact(
            tempdir.path(),
            "_speaker_projection.json",
        ))
        .expect("projection artifact"),
    )
    .expect("projection wire");
    assert_eq!(report["summary"]["directly_supported"], 2);
    assert_eq!(report["summary"]["inferred"], 1);
    assert_eq!(
        report["evidence"]["assignments"][2]["basis"]["kind"],
        "previous_word"
    );
}
