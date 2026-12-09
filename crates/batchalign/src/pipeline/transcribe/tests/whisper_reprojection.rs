use super::*;
use crate::transcribe::donor::{
    AsrAudioObservation, PreparedPcmEvidence, SuppliedRecording,
    test_support::FixtureSpeakerInference,
};
use crate::transcribe::whisper_reprojection::{
    ReplayFiles, ReplaySpeakerMode, SpeakerReplayPolicy, WhisperReplayCandidate,
};
use crate::transcribe::{
    SpeakerCount, SpeakerEvidenceModelRevision, SpeakerEvidenceRequest, SpeakerProjectionRevision,
    resolve_speaker_evidence,
};
use crate::types::worker_v2::{AsrModelIdentityV2, WorkerArtifactIdV2};
use std::path::Path;

fn segment(start: i64, end: i64, speaker: &str) -> SpeakerSegmentV2 {
    SpeakerSegmentV2 {
        interval: batchalign_types::interval::AdmittedInterval::admit_millis(start, end)
            .expect("fixture interval"),
        speaker: speaker.into(),
    }
}

pub(super) async fn publish_fixture(
    output: TranscribeDonorOutput,
    directory: &Path,
) -> (String, serde_json::Value) {
    let (document, _, receipt) = output.into_writer_parts();
    let path = directory.join("sample.cha");
    let written = crate::recipe_runner::runtime::write_fingerprinted_chat(&path, &path, &document)
        .await
        .expect("the transcribe writer");
    receipt
        .verify_written(written)
        .expect("bind output")
        .publish("sample.cha")
        .expect("publish writer receipt");
    let chat = std::fs::read_to_string(&path).expect("written CHAT");
    let receipt = serde_json::from_slice(
        &std::fs::read(directory.join("sample_transcribe_donor.json")).expect("writer receipt"),
    )
    .expect("receipt JSON");
    (chat, receipt)
}

fn authored_whisper_response() -> AsrResponse {
    let revision = "06f233fe06e710322aca913c1bc4249a0d71fce1";
    let model: AsrModelIdentityV2 = serde_json::from_value(serde_json::json!({
        "engine":"whisper",
        "asr":{"id":"openai/whisper-large-v3",
               "requested":{"kind":"commit","commit":revision},
               "observed":{"kind":"commit","commit":revision}}
    }))
    .expect("an observed stock model");
    AsrResponse {
        lang: LanguageCode3::eng(),
        model: Some(model),
        tokens: [("hello.", 0.1, 0.3), ("goodbye.", 0.5, 0.7)]
            .into_iter()
            .map(|(text, start, end)| AsrToken {
                text: text.into(),
                start_s: at(start),
                end_s: at(end),
                speaker: None,
                confidence: None,
            })
            .collect(),
        seam_ambiguities: Vec::new(),
        whisper_onsets: Vec::new(),
        source_monologues: None,
    }
}

async fn write_whisper_donor(
    media: &Path,
    inference_path: &Path,
    original: &Path,
    response: &AsrResponse,
    pool: &WorkerPool,
    cache: &UtteranceCache,
) -> (String, serde_json::Value) {
    let recording = SuppliedRecording::capture(media.to_owned())
        .await
        .expect("capture input");
    let mut opts = test_transcribe_options(Some(SpeakerBackendV2::Pyannote));
    opts.wor = crate::params::WorTierPolicy::Include;
    opts.plan = crate::transcribe::types::AdmittedTranscribePlan::admit(
        crate::transcribe::TranscribeAsrPlan::from_request(
            AsrBackend::Worker(crate::transcribe::AsrWorkerMode::LocalWhisperV2),
            &Default::default(),
            &LanguageCode3::eng().into(),
        )
        .expect("stock plan"),
        false,
        UtsegFallbackPolicy::Refuse,
    )
    .expect("local source plan");
    let identity = opts
        .plan
        .asr()
        .identity()
        .with_loaded_models(response.model.clone().expect("observed stock model"));
    let recognized = Recognized::admit(
        response.clone(),
        TranscriptLanguage::One(LanguageCode3::eng()),
        identity,
        &opts.plan,
    )
    .expect("source recognition");
    let services = PipelineServices::new(pool, cache);
    let execution = TranscribeUtsegExecution::production(false);
    let (tail, progress) = prepare_tail(&services, &opts, execution, None);
    let mut ctx = TranscribePipelineContext::new(
        recording.path(),
        services,
        &opts,
        DebugDumper::new(Some(original)),
        UtsegEvidenceSink::Disabled,
        execution,
        recognized,
    );
    let artifacts = crate::worker::artifacts_v2::PreparedArtifactRuntimeV2::new("fixture_clock")
        .expect("artifact runtime");
    let pcm = artifacts
        .store()
        .prepare_audio_file_f32le(&WorkerArtifactIdV2::from("original-pcm"), inference_path)
        .await
        .expect("actual prepared PCM");
    ctx.evidence.asr_audio = AsrAudioObservation::PreparedPcm {
        audio: PreparedPcmEvidence::observe(&pcm).expect("record source clock"),
    };
    ctx.speaker_segments = Some(vec![segment(0, 800, "local")]);
    let first = Box::pin(finish_with_speaker_observation(
        ctx,
        tail,
        progress,
        SpeakerNaming::Numbered,
    ))
    .await
    .expect("original projection")
    .retain_donor(recording, original)
    .expect("donor");
    publish_fixture(first, original).await
}

/// Guards: A saved Whisper candidate reuses the exact prepared words and PCM
/// clock while retained Precision-2 evidence changes a written speaker.
/// Kind: journey
/// Not a type: The old receipt, WAV, ASR dump and cached acoustic evidence
/// are independent bytes. The real projector and writer determine their
/// correspondence, timings, speaker codes and output digest.
/// State: A private PCM WAV and authored worker replies drive the production
/// projection and writer. SQLite is owned by the test. No model or provider loads.
/// Concurrency: The test owns all paths and closes cache writes before replay.
#[tokio::test]
async fn prepared_whisper_reprojection_writes_changed_speaker_and_bound_receipt() {
    let root = tempfile::tempdir().expect("isolated replay test");
    let original = root.path().join("original");
    let output = root.path().join("output");
    std::fs::create_dir(&original).expect("original dir");
    std::fs::create_dir(&output).expect("output dir");
    let media = root.path().join("sample.wav");
    let other_media = root.path().join("other.wav");
    crate::media::probe::fixtures::write_pcm_wav_deciseconds(&media, 0, 8);
    crate::media::probe::fixtures::write_pcm_wav_deciseconds(&other_media, 1, 8);
    let mut response = authored_whisper_response();
    response.tokens[0].text = "hello…".into();
    let response_path = root.path().join("asr.json");
    std::fs::write(
        &response_path,
        serde_json::to_vec(&response).expect("serialized response"),
    )
    .expect("write response");

    let pool = WorkerPool::new(PoolConfig::for_tests());
    let cache_path = root.path().join("cache");
    let cache = UtteranceCache::sqlite(Some(cache_path.clone()))
        .await
        .expect("fixture cache");
    let (before, before_receipt) =
        write_whisper_donor(&media, &media, &original, &response, &pool, &cache).await;
    assert!(
        before
            .lines()
            .any(|line| line.starts_with("*PAR0:") && line.to_lowercase().contains("goodbye")),
        "{before}"
    );

    let count = SpeakerCount::admit(false, crate::api::NumSpeakers(2)).expect("speaker count");
    let speaker_request = SpeakerEvidenceRequest::from_audio(
        &media,
        SpeakerBackendV2::PyannoteAiPrecision2,
        count.for_diarizer(),
        &SpeakerEvidenceModelRevision::for_backend(SpeakerBackendV2::PyannoteAiPrecision2),
    )
    .await
    .expect("exact speaker cache key");
    let fake = FixtureSpeakerInference::new(vec![segment(0, 400, "one"), segment(400, 800, "two")]);
    let seeded = resolve_speaker_evidence(
        &speaker_request,
        &cache,
        crate::params::CachePolicy::UseCache,
        &fake,
    )
    .await
    .expect("retain authored Precision-2 evidence");
    let seeded_trace = serde_json::to_value(seeded.trace(SpeakerProjectionRevision::SegmentsV1))
        .expect("seeded trace");
    let speaker_witness_path = root.path().join("precision2_speaker_trace.json");
    let speaker_witness_bytes = serde_json::to_vec(&seeded_trace).expect("speaker witness");
    std::fs::write(&speaker_witness_path, &speaker_witness_bytes).expect("write speaker witness");

    let altered_cache = UtteranceCache::sqlite(Some(root.path().join("altered-cache")))
        .await
        .expect("alternate fixture cache");
    let changed_turns =
        FixtureSpeakerInference::new(vec![segment(0, 450, "one"), segment(450, 800, "two")]);
    resolve_speaker_evidence(
        &speaker_request,
        &altered_cache,
        crate::params::CachePolicy::UseCache,
        &changed_turns,
    )
    .await
    .expect("same request with different valid turns");
    drop(cache);

    let cache = UtteranceCache::from_backend(Box::new(
        crate::cache::SqliteBackend::open_read_only(cache_path.join("cache.db"))
            .await
            .expect("read-only cache"),
    ));
    let chat_path = original.join("sample.cha");
    let receipt_path = original.join("sample_transcribe_donor.json");
    let files = |media| ReplayFiles {
        media,
        retained_wav: None,
        chat: &chat_path,
        receipt: &receipt_path,
        response: &response_path,
        correction_authority: None,
    };
    assert!(
        WhisperReplayCandidate::admit(files(other_media))
            .await
            .err()
            .is_some_and(|e| e
                .to_string()
                .contains("differs from the original recording"))
    );
    let altered_turns = WhisperReplayCandidate::admit(files(media.clone()))
        .await
        .expect("unchanged Whisper artifacts");
    assert!(
        altered_turns
            .with_retained_speakers(
                &altered_cache,
                &speaker_witness_path,
                count,
                ReplaySpeakerMode::admit(SpeakerReplayPolicy::ProducerWitnessed, None)
                    .expect("witnessed mode"),
            )
            .await
            .err()
            .is_some_and(|e| e.to_string().contains("turns or producer differ"))
    );
    let candidate = WhisperReplayCandidate::admit(files(media.clone()))
        .await
        .expect("Whisper artifacts");
    let replay = candidate
        .with_retained_speakers(
            &cache,
            &speaker_witness_path,
            count,
            ReplaySpeakerMode::admit(SpeakerReplayPolicy::ProducerWitnessed, None)
                .expect("unmodified clock mode"),
        )
        .await
        .expect("cache-only replay");
    let result = run_whisper_reprojection(replay, PipelineServices::new(&pool, &cache), &output)
        .await
        .expect("reproject");
    let (chat, receipt) = publish_fixture(result, &output).await;
    assert!(
        chat.lines()
            .any(|line| line.starts_with("*PAR1:") && line.to_lowercase().contains("goodbye")),
        "{chat}"
    );
    let timed_words = |text: &str| {
        text.lines()
            .filter(|line| line.starts_with("%wor:"))
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    assert_eq!(timed_words(&before), timed_words(&chat));
    assert_eq!(
        receipt["whisper_replay"]["speaker_witness"],
        serde_json::json!({
            "kind": "retained_trace",
            "blake3": blake3::hash(&speaker_witness_bytes).to_hex().to_string(),
        })
    );
    assert_eq!(receipt["asr"], before_receipt["asr"]);
    assert_eq!(receipt["asr_audio"], before_receipt["asr_audio"]);
    assert_eq!(
        receipt["speaker_producer"]["producer"],
        seeded_trace["producer"]
    );
    assert_eq!(
        receipt["speaker_producer"]["projected_segments_blake3"],
        seeded_trace["projected_segments_blake3"]
    );
    assert_eq!(
        receipt["speaker_producer"]["cache_outcome"],
        "replayed_derived"
    );
    assert_eq!(
        receipt["whisper_replay"]["qualification"],
        "verified_prepared_words"
    );
    assert_eq!(
        receipt["whisper_replay"]["original_worker_invocation"],
        "unrecorded"
    );
    assert_eq!(
        receipt["output"]["current_chat_blake3"],
        blake3::hash(chat.as_bytes()).to_hex().to_string()
    );
    assert_eq!(
        fake.calls(),
        1,
        "only the authored cache seeding may invoke the fixture"
    );

    // A receipt of the old shape takes the old scanner. A matching model,
    // recording and cache cannot turn the revised token stream into the
    // original prepared-word identity.
    let write_source = |value: &serde_json::Value| {
        std::fs::write(
            &receipt_path,
            serde_json::to_vec(value).expect("source receipt"),
        )
        .expect("write receipt");
    };
    let mut missing_revision = before_receipt.clone();
    missing_revision["speaker_projection"]["evidence"]
        .as_object_mut()
        .expect("speaker projection")
        .remove("preparation_revision");
    write_source(&missing_revision);
    let historical = WhisperReplayCandidate::admit(files(media.clone()))
        .await
        .expect("same PCM, source CHAT and ASR model")
        .with_retained_speakers(
            &cache,
            &speaker_witness_path,
            count,
            ReplaySpeakerMode::admit(SpeakerReplayPolicy::ProducerWitnessed, None)
                .expect("unmodified clock mode"),
        )
        .await
        .expect("same speaker evidence");
    assert!(
        run_whisper_reprojection(historical, PipelineServices::new(&pool, &cache), &output)
            .await
            .err()
            .is_some_and(|error| error
                .to_string()
                .contains("differ from the original speaker input"))
    );
    write_source(&before_receipt);

    let mut changed = response;
    changed.tokens[0].start_s = at(0.14);
    std::fs::write(
        &response_path,
        serde_json::to_vec(&changed).expect("altered reply"),
    )
    .expect("save altered reply");
    let altered = WhisperReplayCandidate::admit(files(media.clone()))
        .await
        .expect("same producer metadata")
        .with_retained_speakers(
            &cache,
            &speaker_witness_path,
            count,
            ReplaySpeakerMode::admit(SpeakerReplayPolicy::ProducerWitnessed, None)
                .expect("unmodified clock mode"),
        )
        .await
        .expect("same speaker evidence");
    assert!(
        run_whisper_reprojection(altered, PipelineServices::new(&pool, &cache), &output)
            .await
            .err()
            .is_some_and(|e| e
                .to_string()
                .contains("differ from the original speaker input"))
    );

    let mut bad_clock = before_receipt;
    bad_clock["asr_audio"]["audio"]["pcm_blake3"] = serde_json::json!("1".repeat(64));
    std::fs::write(
        &receipt_path,
        serde_json::to_vec(&bad_clock).expect("altered receipt"),
    )
    .expect("save altered receipt");
    assert!(
        WhisperReplayCandidate::admit(files(media))
            .await
            .err()
            .is_some_and(|e| e.to_string().contains("PCM clock does not match"))
    );
}

/// Guards: A comparison-only receipt binds original encoded media, prepared
/// PCM and independently corroborated legacy turns, clipping only the
/// explicitly named terminal overrun for the comparison.
/// Kind: journey
/// Not a type: FFmpeg can produce equivalent PCM from different files, and
/// the raw and derived SQLite rows and archived turns can disagree with the clock.
/// State: Authored MP3 and MP4, a retained WAV with different metadata, mock
/// producer replies, real preparation, SQLite and the CHAT writer.
/// Concurrency: Each encoding uses a separate directory and SQLite file.
#[tokio::test]
async fn encoded_legacy_reprojection_requires_both_rows_and_both_audio_identities() {
    let parent = tempfile::tempdir().expect("private fixture parent");
    let source_wav = parent.path().join("source.wav");
    crate::media::probe::fixtures::write_pcm_wav_frames(&source_wav, 0, 12_811, 16_000);
    let response = authored_whisper_response();
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let count = SpeakerCount::admit(false, crate::api::NumSpeakers(2)).expect("count");

    for (extension, codec) in [("mp3", "libmp3lame"), ("mp4", "alac")] {
        let root = parent.path().join(extension);
        let output = root.join("output");
        std::fs::create_dir_all(&output).expect("output directory");
        let media = root.join(format!("sample.{extension}"));
        let encoded = crate::media::tools::MediaTool::Ffmpeg
            .async_command()
            .arg("-i")
            .arg(&source_wav)
            .args(["-c:a", codec])
            .arg(&media)
            .output()
            .await
            .expect("encode fixture");
        assert!(
            encoded.status.success(),
            "{}",
            String::from_utf8_lossy(&encoded.stderr)
        );

        let inference_path =
            crate::ensure_wav::ensure_wav(&media, Some(&root.join("production-media")))
                .await
                .expect("production admission");
        // The historical WAV has a different RIFF layout from what the
        // current converter emits. Its decoded PCM is unchanged.
        let retained_wav = if extension == "mp4" {
            let path = root.join("retained.wav");
            let mut wav = std::fs::read(&inference_path).expect("production WAV");
            wav.extend_from_slice(b"JUNK\x04\x00\x00\x00test");
            let riff_size = u32::try_from(wav.len() - 8).expect("small WAV");
            wav[4..8].copy_from_slice(&riff_size.to_le_bytes());
            std::fs::write(&path, wav).expect("persist historical WAV bytes");
            Some(path)
        } else {
            None
        };
        let historical_input = retained_wav.as_deref().unwrap_or(&inference_path);
        let cache_dir = root.join("cache");
        let cache = UtteranceCache::sqlite(Some(cache_dir.clone()))
            .await
            .expect("private cache");
        let (before, mut source_receipt) =
            write_whisper_donor(&media, historical_input, &root, &response, &pool, &cache).await;
        source_receipt["speaker_projection"]["evidence"]
            .as_object_mut()
            .expect("projection evidence")
            .remove("preparation_revision");
        let receipt_path = root.join("sample_transcribe_donor.json");
        std::fs::write(
            &receipt_path,
            serde_json::to_vec(&source_receipt).expect("receipt JSON"),
        )
        .expect("preserve old receipt shape");
        let response_path = root.join("asr.json");
        std::fs::write(
            &response_path,
            serde_json::to_vec(&response).expect("ASR JSON"),
        )
        .expect("write ASR");
        let chat_path = root.join("sample.cha");
        let files = |media| ReplayFiles {
            media,
            retained_wav: retained_wav.as_deref(),
            chat: &chat_path,
            receipt: &receipt_path,
            response: &response_path,
            correction_authority: None,
        };

        let request = SpeakerEvidenceRequest::from_audio(
            historical_input,
            SpeakerBackendV2::PyannoteAiPrecision2,
            count.for_diarizer(),
            &SpeakerEvidenceModelRevision::for_backend(SpeakerBackendV2::PyannoteAiPrecision2),
        )
        .await
        .expect("exact speaker key");
        let end_ms = if extension == "mp4" { 806 } else { 800 };
        let fake =
            FixtureSpeakerInference::new(vec![segment(0, 400, "one"), segment(400, end_ms, "two")]);
        resolve_speaker_evidence(
            &request,
            &cache,
            crate::params::CachePolicy::UseCache,
            &fake,
        )
        .await
        .expect("seed speaker rows");
        let (trace, raw) = request.keep_legacy_fixture(&cache).await;
        let witness = serde_json::to_value(trace).expect("record speaker trace");
        let witness_path = root.join("speaker.json");
        let write_witness = |trace: &serde_json::Value| {
            std::fs::write(
                &witness_path,
                serde_json::to_vec(trace).expect("witness JSON"),
            )
            .expect("write witness");
        };
        write_witness(&witness);

        let read_only = UtteranceCache::from_backend(Box::new(
            crate::cache::SqliteBackend::open_read_only(cache_dir.join("cache.db"))
                .await
                .expect("read-only replay cache"),
        ));
        let mode = |ordinal: Option<&str>| {
            ReplaySpeakerMode::admit(
                SpeakerReplayPolicy::LegacyComparison,
                ordinal.map(|ordinal| ordinal.parse().expect("fixture turn ordinal")),
            )
            .expect("legacy comparison")
        };
        if extension == "mp4" {
            for (ordinal, expected_error) in [
                (None, "outside the prepared audio clock"),
                (Some("0"), "only the named terminal overrun"),
            ] {
                let candidate = WhisperReplayCandidate::admit(files(media.clone()))
                    .await
                    .expect("same encoded input");
                assert!(
                    candidate
                        .with_retained_speakers(&read_only, &witness_path, count, mode(ordinal))
                        .await
                        .err()
                        .is_some_and(|error| error.to_string().contains(expected_error)),
                    "expected {expected_error}"
                );
            }
        }
        let candidate = WhisperReplayCandidate::admit(files(media.clone()))
            .await
            .expect("exact encoded input");
        let clip = (extension == "mp4").then_some("1");
        let replay = candidate
            .with_retained_speakers(&read_only, &witness_path, count, mode(clip))
            .await
            .expect("admit legacy geometry");
        let result =
            run_whisper_reprojection(replay, PipelineServices::new(&pool, &read_only), &output)
                .await
                .expect("original prepared words");
        let (chat, receipt) = publish_fixture(result, &output).await;
        let comparison = &receipt["whisper_replay"];
        assert_eq!(
            comparison["speaker_qualification"],
            "verified_legacy_turns_comparison_only"
        );
        assert_eq!(
            comparison["original_preparation_revision"],
            "before_unicode_ellipsis"
        );
        assert_eq!(
            receipt["speaker_producer"]["producer"]["kind"],
            "unrecorded"
        );
        assert_eq!(receipt["asr_audio"], source_receipt["asr_audio"]);
        assert_eq!(
            receipt["supplied_recording_blake3"],
            source_receipt["supplied_recording_blake3"]
        );
        assert!(chat.contains("*PAR1:"), "{chat}");
        assert_eq!(
            before
                .lines()
                .filter(|line| line.starts_with("%wor:"))
                .collect::<Vec<_>>(),
            chat.lines()
                .filter(|line| line.starts_with("%wor:"))
                .collect::<Vec<_>>(),
        );

        if extension == "mp4" {
            assert_eq!(source_receipt["asr_audio"]["audio"]["frame_count"], 12811);
            let clock_clip = &comparison["terminal_speaker_turn_clip"];
            assert_eq!(clock_clip["ordinal"], 1);
            assert_eq!(
                clock_clip["original"],
                serde_json::json!({"start_ms": 400, "end_ms": 806})
            );
            assert_eq!(
                clock_clip["projected"],
                serde_json::json!({"start_ms": 400, "end_ms": 800})
            );
            assert_eq!(
                clock_clip["archived_segments_blake3"],
                witness["projected_segments_blake3"]
            );
            assert_eq!(
                receipt["speaker_producer"]["projected_segments_blake3"],
                witness["projected_segments_blake3"]
            );
            assert_ne!(
                clock_clip["projected_segments_blake3"],
                clock_clip["archived_segments_blake3"]
            );
            assert_eq!(
                comparison["speaker_input"],
                serde_json::json!({
                    "kind": "converted_wav",
                    "origin": "retained",
                    "blake3": witness["source_media_blake3"],
                })
            );
            // The same PCM supplied via another container does not satisfy
            // the original encoded recording identity.
            assert!(
                WhisperReplayCandidate::admit(files(inference_path.clone()))
                    .await
                    .err()
                    .is_some_and(|error| error
                        .to_string()
                        .contains("differs from the original recording"))
            );
            for substitute in [None, Some(inference_path.as_path())] {
                let candidate = WhisperReplayCandidate::admit(ReplayFiles {
                    retained_wav: substitute,
                    ..files(media.clone())
                })
                .await
                .expect("equivalent audio passes the PCM check");
                assert!(
                    candidate
                        .with_retained_speakers(
                            &read_only,
                            &witness_path,
                            count,
                            ReplaySpeakerMode::admit(SpeakerReplayPolicy::LegacyComparison, None)
                                .expect("unmodified clock mode"),
                        )
                        .await
                        .err()
                        .is_some_and(|error| error
                            .to_string()
                            .contains("prepared input or request key"))
                );
            }
            // This second retained request matches its own witness, but
            // its last turn starts outside the exact audio clock.
            let wholly_outside = SpeakerEvidenceRequest::from_audio(
                historical_input,
                SpeakerBackendV2::PyannoteAiPrecision2,
                SpeakerCount::Auto.for_diarizer(),
                &SpeakerEvidenceModelRevision::for_backend(SpeakerBackendV2::PyannoteAiPrecision2),
            )
            .await
            .expect("alternate exact request");
            let alternate = FixtureSpeakerInference::new(vec![
                segment(0, 400, "one"),
                segment(801, 806, "two"),
            ]);
            resolve_speaker_evidence(
                &wholly_outside,
                &cache,
                crate::params::CachePolicy::UseCache,
                &alternate,
            )
            .await
            .expect("retain a provider clock overrun");
            let (outside_trace, _) = wholly_outside.keep_legacy_fixture(&cache).await;
            write_witness(
                &serde_json::to_value(outside_trace).expect("exact outside-turn witness"),
            );
            let candidate = WhisperReplayCandidate::admit(files(media.clone()))
                .await
                .expect("exact input");
            assert!(
                candidate
                    .with_retained_speakers(
                        &read_only,
                        &witness_path,
                        SpeakerCount::Auto,
                        mode(Some("1"))
                    )
                    .await
                    .err()
                    .is_some_and(|error| error.to_string().contains("positive in-bounds interval"))
            );
        } else {
            assert_eq!(comparison["speaker_input"]["kind"], "supplied_recording");
            assert!(comparison.get("terminal_speaker_turn_clip").is_none());
            assert!(
                WhisperReplayCandidate::admit(ReplayFiles {
                    retained_wav: Some(&source_wav),
                    ..files(media.clone())
                })
                .await
                .err()
                .is_some_and(|error| error
                    .to_string()
                    .contains("source media routed through conversion"))
            );
            let candidate = WhisperReplayCandidate::admit(files(media.clone()))
                .await
                .expect("same MP3");
            assert!(
                candidate
                    .with_retained_speakers(
                        &read_only,
                        &witness_path,
                        SpeakerCount::Auto,
                        ReplaySpeakerMode::admit(SpeakerReplayPolicy::LegacyComparison, None)
                            .expect("unmodified clock mode"),
                    )
                    .await
                    .err()
                    .is_some_and(|error| error.to_string().contains("request key"))
            );
            let candidate = WhisperReplayCandidate::admit(files(media.clone()))
                .await
                .expect("same encoded input");
            assert!(
                candidate
                    .with_retained_speakers(
                        &read_only,
                        &witness_path,
                        count,
                        ReplaySpeakerMode::admit(SpeakerReplayPolicy::ProducerWitnessed, None)
                            .expect("witnessed mode"),
                    )
                    .await
                    .err()
                    .is_some_and(|error| error.to_string().contains("turns or producer differ"))
            );
            let mut alternate_raw = raw;
            alternate_raw["evidence"]["output"]["exclusiveDiarization"][0]["end"] =
                serde_json::json!(0.3);
            request
                .store_unchecked_raw_for_test(&cache, alternate_raw)
                .await
                .expect("changed raw row under same key");
            let candidate = WhisperReplayCandidate::admit(files(media.clone()))
                .await
                .expect("same encoded audio");
            assert!(
                candidate
                    .with_retained_speakers(
                        &read_only,
                        &witness_path,
                        count,
                        ReplaySpeakerMode::admit(SpeakerReplayPolicy::LegacyComparison, None)
                            .expect("unmodified clock mode"),
                    )
                    .await
                    .err()
                    .is_some_and(|error| error.to_string().contains("raw normalization differs"))
            );
        }

        source_receipt["asr_audio"]["audio"]["pcm_blake3"] = serde_json::json!("a".repeat(64));
        std::fs::write(
            &receipt_path,
            serde_json::to_vec(&source_receipt).expect("wrong PCM receipt"),
        )
        .expect("write wrong clock");
        assert!(
            WhisperReplayCandidate::admit(files(media))
                .await
                .err()
                .is_some_and(|error| error.to_string().contains("PCM clock does not match"))
        );
    }
}

/// Guards: The approved capture can yield corrected lexical pieces only after
/// the historical words verify. A response with the same historical digest
/// but a different fragment start cannot use the approval.
/// Kind: journey
/// Not a type: The capture bytes and writer receipt are external, and the
/// historical lexical merge erased a start that the new preparation recovers.
/// State: Authored PCM, synthesized recognition, an isolated speaker cache,
/// and a separately rendered historical CHAT feed the model-free writer.
/// Concurrency: Every file and cache belongs to this fixture.
#[tokio::test]
async fn captured_whisper_correction_keeps_history_and_refuses_a_same_digest_substitution() {
    use batchalign_transform::asr_postprocess::{
        AsrPreparationRevision, CapturedWhisperPreparation, LexicalReplayRevision,
        RecognitionReviews, finalize_utterances, utterances_from_prepared_chunks,
    };
    use sha2::{Digest, Sha256};

    let root = tempfile::tempdir().expect("private fixture root");
    let media = root.path().join("sample.wav");
    crate::media::probe::fixtures::write_pcm_wav_deciseconds(&media, 0, 8);
    let mut response = authored_whisper_response();
    response.tokens = [
        ("now", 0.05, 0.18),
        (".", 0.18, 0.18),
        ("-again.", 0.2, 0.30),
        ("later…then.", 0.40, 0.65),
        ("now.", 0.65, 0.79),
    ]
    .into_iter()
    .map(|(text, start, end)| AsrToken {
        text: text.into(),
        start_s: at(start),
        end_s: at(end),
        speaker: None,
        confidence: None,
    })
    .collect();
    let historic_revision = AsrPreparationRevision::BeforeUnicodeEllipsis;
    let historic_chunks = |response: &AsrResponse| {
        CapturedWhisperPreparation::new(&crate::transcribe::convert_asr_response(response))
            .expect("shared English preparation")
            .prepare(LexicalReplayRevision::BeforeUnicodeEllipsis)
    };
    let historical = historic_chunks(&response);
    let historical_digest = *PreparedSpeakerInput::with_revision(
        historical.clone(),
        historic_revision,
        &RecognitionReviews::empty(),
    )
    .digest();
    let mut utterances = utterances_from_prepared_chunks(historical);
    finalize_utterances(&mut utterances, "eng");
    let historic_model = batchalign_transform::build_chat::transcript_from_asr_utterances(
        &talkbank_model::model::NonEmptyVec::try_from(utterances).expect("utterances"),
        &["PAR0".to_owned()],
        &["eng".to_owned()],
        Some(talkbank_model::model::MediaFilename::parse("sample").expect("media name")),
    )
    .expect("historical syntax can render");
    assert!(!historic_model.language_invalid.is_empty());
    let historic_chat = batchalign_transform::build_chat::build_chat(historic_model.description)
        .expect("historical writer")
        .into_file()
        .unvalidated_text()
        .into_unvalidated_string();
    let artifacts =
        crate::worker::artifacts_v2::PreparedArtifactRuntimeV2::new("capture_test_clock")
            .expect("artifact runtime");
    let pcm = artifacts
        .store()
        .prepare_audio_file_f32le(&WorkerArtifactIdV2::from("before-pcm"), &media)
        .await
        .expect("real PCM");
    let recording_digest = crate::ensure_wav::hash_file(&media).expect("exact WAV");
    let original_receipt = serde_json::to_vec(&serde_json::json!({
        "schema_version": 3,
        "ba3_build": "authored-archived-whisper",
        "supplied_recording_blake3": recording_digest.to_hex().to_string(),
        "position_units": "milliseconds",
        "asr": { "engine": "whisper", "model": response.model },
        "asr_audio": AsrAudioObservation::PreparedPcm { audio: PreparedPcmEvidence::observe(&pcm).expect("PCM proof") },
        "output": {
            "current_chat_blake3": blake3::hash(historic_chat.as_bytes()).to_hex().to_string(),
            "primary": "written_current", "staged": "written_current",
        },
        "speaker_projection": {
            "schema_version": 2,
            "evidence": { "input_chunks_blake3": historical_digest.to_hex().to_string() }
        },
    })).expect("authored historical receipt");
    let response_bytes = serde_json::to_vec(&response).expect("captured response bytes");
    let digest = |data: &[u8]| hex::encode(Sha256::digest(data));
    let approved = serde_json::json!({"correction_authority":{"sources":[{
        "historical_chat_sha256": digest(historic_chat.as_bytes()),
        "original_writer_receipt_sha256": digest(&original_receipt),
        "retained_asr_response_sha256": digest(&response_bytes),
        "historical_prepared_words_blake3": historical_digest.to_hex().to_string(),
    }]}});
    let chat_path = root.path().join("historical.cha");
    let receipt_path = root.path().join("historical.json");
    let response_path = root.path().join("response.json");
    let authority_path = root.path().join("authority.json");
    std::fs::write(&chat_path, &historic_chat).expect("write historical CHAT");
    std::fs::write(&receipt_path, &original_receipt).expect("write historical receipt");
    std::fs::write(&response_path, &response_bytes).expect("write capture");
    std::fs::write(
        &authority_path,
        serde_json::to_vec(&approved).expect("approval JSON"),
    )
    .expect("write authority");
    let files = || ReplayFiles {
        media: media.clone(),
        retained_wav: None,
        chat: &chat_path,
        receipt: &receipt_path,
        response: &response_path,
        correction_authority: Some(&authority_path),
    };

    let cache = UtteranceCache::sqlite(Some(root.path().join("cache")))
        .await
        .expect("fixture cache");
    let count = SpeakerCount::Auto;
    let request = SpeakerEvidenceRequest::from_audio(
        &media,
        SpeakerBackendV2::PyannoteAiPrecision2,
        count.for_diarizer(),
        &SpeakerEvidenceModelRevision::for_backend(SpeakerBackendV2::PyannoteAiPrecision2),
    )
    .await
    .expect("matched speaker request");
    let fake = FixtureSpeakerInference::new(vec![segment(0, 400, "one"), segment(400, 800, "two")]);
    let evidence = resolve_speaker_evidence(
        &request,
        &cache,
        crate::params::CachePolicy::UseCache,
        &fake,
    )
    .await
    .expect("seed retained speaker reply");
    let witness_path = root.path().join("speaker.json");
    std::fs::write(
        &witness_path,
        serde_json::to_vec(&evidence.trace(SpeakerProjectionRevision::SegmentsV1))
            .expect("speaker trace"),
    )
    .expect("write exact trace");
    let replay = WhisperReplayCandidate::admit(files())
        .await
        .expect("approved capture")
        .with_retained_speakers(
            &cache,
            &witness_path,
            count,
            ReplaySpeakerMode::admit(SpeakerReplayPolicy::ProducerWitnessed, None)
                .expect("witnessed turns"),
        )
        .await
        .expect("retained speaker turns");
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let destination = root.path().join("corrected");
    std::fs::create_dir(&destination).expect("fresh output directory");
    let output =
        run_whisper_reprojection(replay, PipelineServices::new(&pool, &cache), &destination)
            .await
            .expect("model-free corrected comparison");
    let (chat, receipt) = publish_fixture(output, &destination).await;
    assert_eq!(
        receipt["output"]["current_chat_blake3"],
        blake3::hash(chat.as_bytes()).to_hex().to_string()
    );
    assert_eq!(
        receipt["speaker_projection"]["evidence"]["preparation_revision"],
        "lexical_hyphens_v2"
    );
    let replay = &receipt["whisper_replay"];
    assert_eq!(
        replay["qualification"],
        "comparison_corrected_from_captured_response"
    );
    assert_eq!(
        replay["prepared_word_input_blake3"],
        historical_digest.to_hex().to_string()
    );
    assert_eq!(replay["original_worker_invocation"], "unrecorded");
    let correction = &replay["lexical_correction"];
    assert_eq!(correction["timing_origin"], "derived_from_capture");
    assert_eq!(
        correction["captured_response_sha256"],
        digest(&response_bytes)
    );
    assert_eq!(
        correction["corrected_prepared_word_input_blake3"],
        receipt["speaker_projection"]["evidence"]["input_chunks_blake3"]
    );
    assert_ne!(
        correction["corrected_prepared_word_input_blake3"],
        replay["prepared_word_input_blake3"]
    );
    let changes = correction["changes"].as_array().expect("lexical changes");
    assert_eq!(changes.len(), 2);
    let hyphen = &changes[0];
    assert_eq!(hyphen["repair"], "leading_hyphen");
    assert_eq!(hyphen["historical"][0]["start_ms"], serde_json::Value::Null);
    assert_eq!(hyphen["corrected"][1]["start_ms"], 200);
    assert_eq!(
        hyphen["corrected"][1]["source_pieces"],
        serde_json::json!([2])
    );
    assert_eq!(changes[1]["repair"], "unicode_ellipsis");
    assert!(chat.contains("&+again"), "{chat}");
    assert!(!chat.contains('…'), "{chat}");
    assert_eq!(
        std::fs::read(&chat_path).expect("preserved history"),
        historic_chat.as_bytes()
    );
    assert_eq!(
        std::fs::read(&receipt_path).expect("preserved receipt"),
        original_receipt
    );

    let mut substituted = response;
    substituted.tokens[2].start_s = at(0.22);
    assert_eq!(
        *PreparedSpeakerInput::with_revision(
            historic_chunks(&substituted),
            historic_revision,
            &RecognitionReviews::empty()
        )
        .digest(),
        historical_digest
    );
    std::fs::write(
        &response_path,
        serde_json::to_vec(&substituted).expect("altered capture"),
    )
    .expect("substitute saved response");
    assert!(
        WhisperReplayCandidate::admit(files())
            .await
            .err()
            .is_some_and(|error| error
                .to_string()
                .contains("not in the correction authority"))
    );
}

/// Guards: An isolated ASR hyphen retains its original address and clock in
/// the receipt and comment, with no lexical slot or change to adjoining words.
/// Kind: journey
/// Not a type: The recognizer spelling and interval are external values.
/// Their effect on written CHAT, corroborated word timing and the old
/// prepared-word digest is observable only after running the transitions.
/// State: Authored PCM and a resolved response drive the real writer and a
/// private cache. No worker or provider starts.
/// Concurrency: The fixture owns all paths.
#[tokio::test]
async fn standalone_hyphen_is_source_evidence_without_a_written_word() {
    use batchalign_transform::asr_postprocess::{
        AsrPreparationRevision, AsrTextLanguage, chunk_monologues, prepare_recognition,
    };
    use talkbank_model::alignment::{
        WorSlotTiming, WorTimingBinding, WorTimingCorrespondence, bind_wor_timing,
        corroborate_wor_timing,
    };

    let root = tempfile::tempdir().expect("isolated fixture");
    let media = root.path().join("sample.wav");
    crate::media::probe::fixtures::write_pcm_wav_deciseconds(&media, 0, 10);
    let mut response = authored_whisper_response();
    response.tokens = [
        ("well", 0.0, 0.24),
        ("-", 0.24, 0.28),
        ("then", 0.28, 0.42),
        ("-again", 0.42, 0.42),
        ("today.", 0.42, 0.79),
    ]
    .into_iter()
    .map(|(text, start, end)| AsrToken {
        text: text.into(),
        start_s: at(start),
        end_s: at(end),
        speaker: None,
        confidence: None,
    })
    .collect();
    let revision = AsrPreparationRevision::QuotedSentenceEndV4;
    let (historic, reviews) = prepare_recognition(
        &crate::transcribe::convert_asr_response(&response),
        AsrTextLanguage::One("eng"),
        None,
        revision,
    )
    .expect("historical preparation remains available")
    .into_parts();
    let historic =
        PreparedSpeakerInput::with_revision(chunk_monologues(historic, "eng"), revision, &reviews);
    assert_eq!(
        historic.digest().to_hex().as_str(),
        "9757b7e48e85a7e3562da368f7665bdda6b58a278cbd6d7f55a6a80be7f1355f"
    );
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let cache = UtteranceCache::sqlite(Some(root.path().join("cache")))
        .await
        .expect("fixture cache");
    let (chat, receipt) =
        write_whisper_donor(&media, &media, root.path(), &response, &pool, &cache).await;
    let parsed = batchalign_transform::parse::parse_strict(&crate::chat_parser(), &chat)
        .expect("the writer produces readable CHAT")
        .into_editable();
    assert!(
        chat.lines().any(|line| line.starts_with("@Comment:")
            && line.contains("withheld standalone hyphen")
            && line.contains("ASR 0:1")),
        "{chat}"
    );
    assert!(chat.contains("&+again"), "{chat}");
    assert_eq!(
        receipt["withheld_standalone_hyphens"],
        serde_json::json!([
            {"monologue": 0, "element": 1, "raw": "-", "start_s": 0.24, "end_s": 0.28}
        ])
    );
    assert_eq!(
        receipt["output"]["current_chat_blake3"],
        blake3::hash(chat.as_bytes()).to_hex().as_str(),
    );
    let row = parsed.utterances().next().expect("written utterance");
    let WorTimingBinding::CountMatched(matched) = bind_wor_timing(&row.main, row.wor_tier()) else {
        panic!("the word tier must bind to the utterance: {chat}");
    };
    let WorTimingCorrespondence::Corroborated(timing) = corroborate_wor_timing(matched) else {
        panic!("the lexical slots must corroborate: {chat}");
    };
    let intervals: Vec<_> = timing
        .slots()
        .iter()
        .filter_map(|slot| match slot.timing() {
            WorSlotTiming::Timed(interval) => Some((
                slot.main_text().to_ascii_lowercase(),
                interval.start().get(),
                interval.end().get(),
            )),
            WorSlotTiming::Unaligned => None,
        })
        .collect();
    assert_eq!(
        intervals,
        [
            ("well".to_owned(), 0, 240),
            ("then".to_owned(), 280, 420),
            ("today".to_owned(), 420, 790),
        ]
    );
    if let Some(directory) = std::env::var_os("BA3_DONOR_FIXTURE_DIR").map(std::path::PathBuf::from)
    {
        let directory = directory.join("standalone-asr-hyphen");
        std::fs::create_dir_all(&directory).expect("export fixture directory");
        for file in ["sample.wav", "sample.cha", "sample_transcribe_donor.json"] {
            std::fs::copy(root.path().join(file), directory.join(file)).expect("export fixture");
        }
    }
}

/// Guards: Fresh English numeric observations reach the actual CHAT writer
/// and donor receipt with their original marks, addresses and clocks even
/// after a preceding compound changes the prepared token count. A
/// different raw mark with the same display word cannot replay that receipt.
/// Kind: journey
/// Not a type: The independently captured response, recording, SQLite
/// speaker rows and serialized transcript can disagree across a replay.
/// State: Authored recognizer elements, PCM and an isolated speaker cache
/// exercise the real writer without a model or provider.
/// Concurrency: The test owns all paths and has no shared mutable state.
#[tokio::test]
async fn numeric_reviews_keep_marks_and_refuse_replay_of_a_substituted_source() {
    let root = tempfile::tempdir().expect("isolated fixture");
    let original = root.path().join("original");
    let replay_dir = root.path().join("replay");
    std::fs::create_dir(&original).expect("original dir");
    std::fs::create_dir(&replay_dir).expect("replay dir");
    let media = root.path().join("sample.wav");
    crate::media::probe::fixtures::write_pcm_wav_deciseconds(&media, 0, 8);
    let mut response = authored_whisper_response();
    response.tokens = [
        ("air", 0.0, 0.02),
        ("plane", 0.02, 0.05),
        ("8", 0.05, 0.15),
        ("-3.", 0.15, 0.25),
        ("'6\".", 0.25, 0.35),
        ("8", 0.35, 0.45),
        ("'6\"?", 0.45, 0.55),
        ("8", 0.55, 0.60),
        ("'6\"!", 0.65, 0.75),
    ]
    .into_iter()
    .map(|(text, start, end)| AsrToken {
        text: text.into(),
        start_s: at(start),
        end_s: at(end),
        speaker: None,
        confidence: None,
    })
    .collect();
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let cache = UtteranceCache::sqlite(Some(root.path().join("cache")))
        .await
        .expect("fixture cache");
    let (chat, receipt) =
        write_whisper_donor(&media, &media, &original, &response, &pool, &cache).await;
    assert_eq!(
        receipt["speaker_projection"]["evidence"]["preparation_revision"],
        "standalone_hyphen_v5"
    );
    let reviews = receipt["unresolved_numeric_observations"]
        .as_array()
        .expect("written observations");
    let kinds: Vec<_> = reviews
        .iter()
        .map(|observation| &observation["kind"])
        .collect();
    assert_eq!(
        kinds,
        [
            "split_numeric_hyphen",
            "standalone_marked_numeric",
            "adjacent_marked_numeric",
            "standalone_marked_numeric",
        ],
    );
    assert_eq!(reviews[0]["preceding"]["end_s"], 0.15);
    assert_eq!(reviews[0]["preceding"]["element"], 2);
    assert_eq!(reviews[0]["fragment"]["element"], 3);
    assert_eq!(reviews[0]["fragment"]["start_s"], 0.15);
    assert_eq!(reviews[0]["fragment"]["end_s"], 0.25);
    assert_eq!(reviews[1]["fragment"]["raw"], "'6\".");
    assert_eq!(reviews[2]["fragment"]["element"], 6);
    assert_eq!(reviews[2]["fragment"]["raw"], "'6\"?");
    assert_eq!(reviews[3]["fragment"]["start_s"], 0.65);
    assert!(
        chat.lines().any(|line| line.starts_with("@Comment:")
            && line.contains("possible measurement")
            && line.contains("'6\"?")),
        "{chat}"
    );
    assert!(
        chat.lines()
            .any(|line| line.starts_with("*PAR0:") && line.contains("-3")),
        "{chat}"
    );

    let count = SpeakerCount::Auto;
    let request = SpeakerEvidenceRequest::from_audio(
        &media,
        SpeakerBackendV2::PyannoteAiPrecision2,
        count.for_diarizer(),
        &SpeakerEvidenceModelRevision::for_backend(SpeakerBackendV2::PyannoteAiPrecision2),
    )
    .await
    .expect("speaker request");
    let fake = FixtureSpeakerInference::new(vec![segment(0, 800, "one")]);
    let evidence = resolve_speaker_evidence(
        &request,
        &cache,
        crate::params::CachePolicy::UseCache,
        &fake,
    )
    .await
    .expect("seed retained turns");
    let witness = root.path().join("speaker.json");
    std::fs::write(
        &witness,
        serde_json::to_vec(&evidence.trace(SpeakerProjectionRevision::SegmentsV1))
            .expect("speaker trace"),
    )
    .expect("write witness");
    let response_path = root.path().join("response.json");
    let source_chat = original.join("sample.cha");
    let source_receipt = original.join("sample_transcribe_donor.json");

    let prepared_chunks = |response: &AsrResponse| {
        asr_postprocess::prepare_asr_chunks(&convert_asr_response(response), "eng")
            .expect("authored preparation")
    };
    let original_chunks = prepared_chunks(&response);
    for (ending, accepted) in [("'6\".", true), ("'6.", false)] {
        response.tokens[4].text = ending.into();
        assert_eq!(prepared_chunks(&response), original_chunks);
        std::fs::write(
            &response_path,
            serde_json::to_vec(&response).expect("response"),
        )
        .expect("write response");
        let replay = WhisperReplayCandidate::admit(ReplayFiles {
            media: media.clone(),
            retained_wav: None,
            chat: &source_chat,
            receipt: &source_receipt,
            response: &response_path,
            correction_authority: None,
        })
        .await
        .expect("same CHAT and recording")
        .with_retained_speakers(
            &cache,
            &witness,
            count,
            ReplaySpeakerMode::admit(SpeakerReplayPolicy::ProducerWitnessed, None)
                .expect("witnessed mode"),
        )
        .await
        .expect("retained turns");
        let result =
            run_whisper_reprojection(replay, PipelineServices::new(&pool, &cache), &replay_dir)
                .await;
        if accepted {
            let (_, replay_receipt) =
                publish_fixture(result.expect("exact observations"), &replay_dir).await;
            assert_eq!(
                replay_receipt["unresolved_numeric_observations"],
                receipt["unresolved_numeric_observations"]
            );
        } else {
            assert!(result.err().is_some_and(|error| {
                error
                    .to_string()
                    .contains("differ from the original speaker input")
            }));
        }
    }
}
