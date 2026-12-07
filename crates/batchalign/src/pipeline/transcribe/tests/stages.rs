use super::*;

/// Guards: An explicit speaker engine takes precedence over recognizer labels
/// when there is speech to project. Empty recognition skips the request.
/// Kind: policy
/// Not a type: Whether the engine returned any tokens is an observed result.
/// State: An authored labeled ASR response and an empty one, without a worker.
/// Concurrency: The test owns both responses and makes no shared calls.
#[test]
fn dedicated_speaker_diarization_uses_recognized_speech_when_present() {
    let response = AsrResponse {
        seam_ambiguities: Vec::new(),
        tokens: vec![AsrToken {
            text: "hello".into(),
            start_s: at(0.0),
            end_s: at(0.5),
            speaker: Some("SPEAKER_1".into()),
            confidence: None,
        }],
        lang: LanguageCode3::eng(),
        model: None,
        whisper_onsets: Vec::new(),
        source_monologues: None,
    };

    assert_eq!(
        dedicated_diarization_to_run(
            crate::transcribe::SpeakerPlan::for_test(2, Some(SpeakerBackendV2::Pyannote)),
            &response
        ),
        Some(SpeakerBackendV2::Pyannote),
        "explicit diarization should still run even when ASR already carries first-pass speaker labels"
    );
    let empty = AsrResponse {
        tokens: Vec::new(),
        ..response
    };
    assert_eq!(
        dedicated_diarization_to_run(
            crate::transcribe::SpeakerPlan::for_test(2, Some(SpeakerBackendV2::Pyannote)),
            &empty
        ),
        None,
        "empty ASR responses should not trigger dedicated speaker diarization"
    );
}

/// Guards: The speaker stage can complete without sending a worker request
/// when an admitted transcription has no dedicated speaker backend.
/// Kind: journey
/// Not a type: Skipping the worker is an observable effect of this route.
/// State: A private context with an empty worker pool and a local cache handle.
/// Concurrency: The temporary directory and worker pool belong to the test.
#[tokio::test]
async fn speaker_diarization_stage_skips_when_backend_is_unavailable() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let cache = UtteranceCache::sqlite(Some(tempdir.path().join("cache")))
        .await
        .expect("cache");
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let services = PipelineServices::new(&pool, &cache);
    let audio_path = tempdir.path().join("sample.wav");
    let opts = test_transcribe_options(None);
    let ctx = TranscribePipelineContext::new_with_rev_inference(
        &audio_path,
        services,
        &opts,
        DebugDumper::disabled(),
        UtsegEvidenceSink::Disabled,
        &PRODUCTION_REV_INFERENCE,
    );
    let mut ctx = ctx
        .admit_response(AsrResponse {
            seam_ambiguities: Vec::new(),
            tokens: vec![AsrToken {
                text: "hello".into(),
                start_s: at(0.0),
                end_s: at(0.5),
                speaker: None,
                confidence: None,
            }],
            lang: LanguageCode3::eng(),
            model: None,
            whisper_onsets: Vec::new(),
            source_monologues: None,
        })
        .expect("resolved ASR response");

    stage_speaker_diarization(&mut ctx)
        .await
        .expect("speaker stage should succeed");

    assert!(
        ctx.speaker_segments.is_none(),
        "dedicated speaker inference should be skipped when no speaker backend is configured"
    );
}

/// `--no-utseg` controls the whole transcribe segmentation execution, not
/// only the optional CHAT-level stage. English is deliberately used here:
/// with segmentation enabled these two words require a worker request, and
/// this pool has no worker to satisfy one.
/// Guards: Disabling segmentation keeps the authored English utterance and
/// bypasses the pre-CHAT worker boundary on the real preparation path.
/// Kind: journey
/// Not a type: The resulting utterance depends on lexical preparation and
/// successful execution without a worker present.
/// State: Two timed words, a private cache handle and a deliberately empty pool.
/// Concurrency: All stage resources belong to the test and are awaited locally.
#[tokio::test]
async fn no_utseg_bypasses_the_pre_chat_worker_for_a_supported_language() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let cache = UtteranceCache::sqlite(Some(tempdir.path().join("cache")))
        .await
        .expect("cache");
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let services = PipelineServices::new(&pool, &cache);
    let audio_path = tempdir.path().join("sample.wav");
    let mut opts = test_transcribe_options(None);
    opts.speakers = crate::transcribe::SpeakerPlan::for_test(2, None);
    let ctx = TranscribePipelineContext::new_with_rev_inference(
        &audio_path,
        services,
        &opts,
        DebugDumper::disabled(),
        UtsegEvidenceSink::Disabled,
        &PRODUCTION_REV_INFERENCE,
    );
    let ctx = ctx
        .admit_response(AsrResponse {
            seam_ambiguities: Vec::new(),
            tokens: vec![
                AsrToken {
                    text: "hello".into(),
                    start_s: at(0.0),
                    end_s: at(0.5),
                    speaker: None,
                    confidence: None,
                },
                AsrToken {
                    text: "there".into(),
                    start_s: at(0.5),
                    end_s: at(1.0),
                    speaker: None,
                    confidence: None,
                },
            ],
            lang: LanguageCode3::eng(),
            model: None,
            whisper_onsets: Vec::new(),
            source_monologues: None,
        })
        .expect("resolved ASR response");

    let ctx = stage_asr_postprocess(ctx)
        .await
        .expect("disabled segmentation must not dispatch a worker");

    assert_eq!(Some(ctx.state.utterances.len()), Some(1));
}

/// Requested evidence is an output obligation, not a best-effort log. A
/// deterministic blocked directory refuses the transition before CHAT build.
/// Guards: An unwritable requested speaker-evidence destination aborts
/// preprocessing with a persistence error identifying the obligation.
/// Kind: boundary
/// Not a type: The filesystem can refuse a destination after preparation.
/// State: A private regular file occupies the debug directory path. The speaker
/// span is authored and the pool performs no inference.
/// Concurrency: Destinations and pipeline resources are private to the test.
#[tokio::test]
async fn transcribe_speaker_projection_refuses_unwritable_requested_evidence() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let blocked = tempdir.path().join("blocked");
    std::fs::write(&blocked, b"not a directory").expect("blocked directory fixture");
    let audio = tempdir.path().join("sample.wav");
    let cache = UtteranceCache::sqlite(Some(tempdir.path().join("cache")))
        .await
        .expect("cache");
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let opts = test_transcribe_options(Some(SpeakerBackendV2::Pyannote));
    let mut ctx = TranscribePipelineContext::new_with_rev_inference(
        &audio,
        PipelineServices::new(&pool, &cache),
        &opts,
        DebugDumper::new(Some(&blocked)),
        UtsegEvidenceSink::Disabled,
        &PRODUCTION_REV_INFERENCE,
    )
    .admit_response(AsrResponse {
        seam_ambiguities: Vec::new(),
        tokens: vec![AsrToken {
            text: "hello".into(),
            start_s: at(0.0),
            end_s: at(0.5),
            speaker: Some("ASR_0".into()),
            confidence: None,
        }],
        lang: LanguageCode3::eng(),
        model: None,
        whisper_onsets: Vec::new(),
        source_monologues: None,
    })
    .expect("recognized response");
    ctx.speaker_segments = Some(vec![SpeakerSegmentV2 {
        interval: batchalign_types::interval::AdmittedInterval::admit_millis(0, 500)
            .expect("segment"),
        speaker: "A".into(),
    }]);
    let result = stage_asr_postprocess(ctx).await;
    assert!(matches!(result, Err(ServerError::Persistence(message))
        if message.contains("speaker projection evidence")));
}

/// Guards: The diagnostic trace preserves the original title and both
/// compound parts, then records the timed compound before title cleanup.
/// The lexical result keeps the title together and applies the requested
/// number spelling policy.
/// Kind: contract
/// Not a type: The snapshots record different observed spellings and
/// offsets. Their contents have to agree with the ordered lexical results.
/// State: Two authored monologues drive the production ASR transform.
/// Concurrency: All inputs and snapshots are test-owned.
#[test]
fn lexical_snapshot_records_compounds_before_title_cleanup() {
    use crate::api::AudioPositionSeconds;
    use batchalign_transform::asr_postprocess::{
        AsrElement, AsrElementKind, AsrMonologue, AsrOutput, AsrRawText, SpeakerIndex,
    };

    let element = |value: &str, ts: f64, end_ts: f64| AsrElement {
        value: AsrRawText::new(value),
        ts: Some(AudioPositionSeconds::try_from(ts).expect("fixture position")),
        end_ts: Some(AudioPositionSeconds::try_from(end_ts).expect("fixture position")),
        kind: AsrElementKind::Text,
    };
    let output = AsrOutput {
        monologues: vec![
            AsrMonologue {
                speaker: SpeakerIndex(0),
                elements: vec![
                    element("I", 0.0, 0.2),
                    element("counted", 0.2, 0.6),
                    element("100", 0.6, 1.0),
                    element("sheep", 1.0, 1.4),
                    element("in", 1.4, 1.6),
                    element("2001", 1.6, 2.2),
                    element(".", 2.2, 2.3),
                ],
            },
            AsrMonologue {
                speaker: SpeakerIndex(1),
                elements: vec![
                    element("Dr.", 3.0, 3.2),
                    element("air", 3.2, 3.4),
                    element("plane", 3.4, 3.8),
                    element(".", 3.8, 3.9),
                ],
            },
        ],
    };

    let plain = prepare_asr_chunks(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let mut snapshot = AsrPipelineSnapshot::default();
    let traced = prepare_asr_chunks_with_snapshot(
        &output,
        asr_postprocess::AsrTextLanguage::One("eng"),
        Some(&mut snapshot),
    )
    .expect("test: ASR post-processing must not refuse this input");

    assert!(
        plain.iter().any(|chunk| chunk
            .words
            .iter()
            .any(|word| word.text.as_str() == "hundred")),
        "the fixture must actually expand a number, or it proves nothing: {plain:?}"
    );
    assert_eq!(plain, traced, "one preparation step, two entry points");
    let values = |elements: &[AsrElement]| {
        elements
            .iter()
            .map(|element| element.value.as_str().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        values(&snapshot.raw_elements[7..]),
        ["Dr.", "air", "plane", "."]
    );
    assert_eq!(
        values(&snapshot.after_compound_merge[7..]),
        ["Dr.", "airplane", "."]
    );
    assert_eq!(snapshot.after_timing_extract[7].text, "Dr");
    assert_eq!(snapshot.after_timing_extract[8].text, "airplane");
    assert_eq!(snapshot.after_timing_extract[8].start_ms, Some(3200));
    assert_eq!(snapshot.after_timing_extract[8].end_ms, Some(3800));

    // The same holds for code-switched text, where both entry points must
    // keep the numerals rather than write them out.
    let switched = asr_postprocess::AsrTextLanguage::CodeSwitched { primary: "eng" };
    let plain = prepare_asr_chunks(&output, switched)
        .expect("test: ASR post-processing must not refuse this input");
    let mut snapshot = AsrPipelineSnapshot::default();
    let traced = prepare_asr_chunks_with_snapshot(&output, switched, Some(&mut snapshot))
        .expect("test: ASR post-processing must not refuse this input");
    assert!(
        plain
            .iter()
            .any(|chunk| chunk.words.iter().any(|word| word.text.as_str() == "100")),
        "{plain:?}"
    );
    assert_eq!(plain, traced, "one preparation step, two entry points");
}

/// When the request is detection, `stage_build_chat` must resolve to the
/// ASR-detected language for CHAT headers (regression test for job
/// 696870c7-02b where `@Languages: auto` leaked into output).
/// Guards: Auto language uses the recognized Spanish language when the real assembly path emits the CHAT header.
/// Kind: transcript
/// Not a type: The recognized response binds a resolved language, but CHAT assembly still chooses which declared codes to write.
/// State: A stage context owns a per-test SQLite cache while an authored Spanish ASR response supplies detection; no inference runs.
/// Concurrency: The cache and response belong to this test's temporary root.
#[tokio::test]
async fn build_chat_stage_resolves_auto_to_detected_language() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let cache = UtteranceCache::sqlite(Some(tempdir.path().join("cache")))
        .await
        .expect("cache");
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let services = PipelineServices::new(&pool, &cache);
    let audio_path = tempdir.path().join("sample.wav");

    // Opts with lang="auto": simulates --lang auto from CLI
    let mut opts = test_transcribe_options_in(None, crate::api::LanguageSpec::Auto);
    opts.speakers = crate::transcribe::SpeakerPlan::for_test(2, None);

    let ctx = TranscribePipelineContext::new_with_rev_inference(
        &audio_path,
        services,
        &opts,
        DebugDumper::disabled(),
        UtsegEvidenceSink::Disabled,
        &PRODUCTION_REV_INFERENCE,
    );

    // ASR response with detected language "spa"
    let ctx = ctx
        .admit_response(AsrResponse {
            seam_ambiguities: Vec::new(),
            tokens: vec![AsrToken {
                text: "hola".into(),
                start_s: at(0.0),
                end_s: at(0.5),
                speaker: None,
                confidence: None,
            }],
            lang: LanguageCode3::spa(),
            model: None,
            whisper_onsets: Vec::new(),
            source_monologues: None,
        })
        .expect("resolved ASR response");

    // Run post-processing to generate utterances
    let ctx = stage_asr_postprocess(ctx).await.expect("postprocess");

    // Run build_chat; this should resolve "auto" → "spa"
    let ctx = stage_build_chat(ctx, SpeakerNaming::Numbered)
        .await
        .expect("build_chat");

    let chat_text = ctx.state.as_str();

    // The @Languages header must contain the detected language, NOT "auto"
    let languages_line = chat_text
        .lines()
        .find(|l| l.starts_with("@Languages:"))
        .expect("@Languages header missing");
    assert!(
        languages_line.contains("spa"),
        "@Languages should contain detected 'spa', got: {languages_line}"
    );
    assert!(
        !languages_line.contains("auto"),
        "@Languages must NOT contain sentinel 'auto', got: {languages_line}"
    );
}

/// RED FIRST (2026-09-16): an ASR response with no tokens refuses the job,
/// naming the stage that produced nothing.
///
/// This used to return `Ok(())`, and `stage_build_chat` then wrote a
/// headers-only CHAT file, so a run that recognized not one word finished
/// as a completed job carrying an empty transcript.
///
/// It replaces `build_chat_stage_resolves_auto_for_empty_response`, which
/// asserted that the empty file carried the resolved language rather than
/// `auto`. There is no empty file to make that assertion about any more.
/// The property that test guarded, that `auto` is never stamped into
/// `@Languages`, is held on the path that still writes a file by
/// `build_chat_stage_resolves_auto_to_detected_language`.
/// Guards: Empty recognition is refused at ASR before CHAT build can
/// publish a headers-only result.
/// Kind: journey
/// Not a type: A real recognizer can return no words while detecting language.
/// State: An authored empty response carries observed French into an auto
/// transcribe context with an isolated cache and no worker.
/// Concurrency: The test owns the context, temp directory and worker pool.
#[tokio::test]
async fn an_asr_response_with_no_tokens_is_refused_naming_the_asr_stage() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let cache = UtteranceCache::sqlite(Some(tempdir.path().join("cache")))
        .await
        .expect("cache");
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let services = PipelineServices::new(&pool, &cache);
    let audio_path = tempdir.path().join("sample.wav");

    let opts = test_transcribe_options_in(None, crate::api::LanguageSpec::Auto);

    let ctx = TranscribePipelineContext::new_with_rev_inference(
        &audio_path,
        services,
        &opts,
        DebugDumper::disabled(),
        UtsegEvidenceSink::Disabled,
        &PRODUCTION_REV_INFERENCE,
    );
    let ctx = ctx
        .admit_response(AsrResponse {
            seam_ambiguities: Vec::new(),
            tokens: vec![],
            lang: LanguageCode3::fra(),
            model: None,
            whisper_onsets: Vec::new(),
            source_monologues: None,
        })
        .expect("resolved ASR response");

    let refusal = stage_asr_postprocess(ctx)
        .await
        .err()
        .expect("an ASR response with no tokens must refuse the job");
    assert!(
        matches!(
            refusal,
            ServerError::EmptyTranscription(EmptyTranscription::Asr)
        ),
        "the refusal must name the ASR stage, got: {refusal:?}"
    );
}

/// A repetition at a Whisper window seam that the reconciler kept once
/// (`worker::whisper_windows`) travels on the response through the lowering
/// (including the monotone fit of the overlapping copies), is placed on the
/// utterance that keeps the copy, is written there as a `%com`, and is the one
/// shortfall assembly records, located in the written document, so the file
/// finishes diagnosed (exit 7) rather than clean, and rather than refused.
/// Guards: A seam warning and its distinct compatible occurrences survive in
///   the published CHAT and the receipt bound to those exact bytes, with and
///   without a generated %wor tier. Two seams share one of three retraced
///   words on a single comment tier and preserve all three timed intervals.
/// Kind: journey
/// Not a type: Whether two acoustically compatible observations end up at
///   separate written slots depends on retrace detection and the real writer.
///   Lexical cleanup can remove a candidate or split it into several words.
///   The serialized words and their timing have to corroborate after readback.
/// State: An authored window reply drives production postprocessing and the
///   writer with an isolated cache and a fixture recording.
/// Concurrency: No worker starts; the fixture owns all paths.
#[tokio::test]
async fn shared_window_seams_keep_distinct_records_and_share_one_comment_tier() {
    use crate::params::WorTierPolicy;

    for policy in [WorTierPolicy::Omit, WorTierPolicy::Include] {
        assert_written_window_seam(policy).await;
    }
}

async fn assert_written_window_seam(policy: crate::params::WorTierPolicy) {
    use crate::params::WorTierPolicy;
    use crate::worker::asr_result_v2::test_fixtures::{test_requested, window_response};
    use talkbank_model::alignment::{
        WorSlotTiming, WorTimingBinding, WorTimingCorrespondence, bind_wor_timing,
        corroborate_wor_timing,
    };

    let tempdir = tempfile::tempdir().expect("tempdir");
    let cache = UtteranceCache::sqlite(Some(tempdir.path().join("cache")))
        .await
        .expect("cache");
    let pool = WorkerPool::new(PoolConfig::for_tests());
    let services = PipelineServices::new(&pool, &cache);
    let audio_path = tempdir.path().join("sample.wav");
    crate::media::probe::fixtures::write_pcm_wav_deciseconds(&audio_path, 0, 310);
    let recording = crate::transcribe::donor::SuppliedRecording::capture(audio_path.clone())
        .await
        .expect("fixture recording digest");
    let mut opts = test_transcribe_options(None);
    opts.write_wor = policy.should_write();
    opts.plan = crate::transcribe::types::AdmittedTranscribePlan::admit(
        crate::transcribe::TranscribeAsrPlan::from_request(
            AsrBackend::Worker(crate::transcribe::AsrWorkerMode::LocalWhisperV2),
            &Default::default(),
            &LanguageCode3::eng().into(),
        )
        .expect("stock Whisper plan"),
        false,
        UtsegFallbackPolicy::Refuse,
    )
    .expect("admitted Whisper plan");
    // Window 0 heard three "go" tokens in the shared audio. Window 1's
    // two observations fit A/B and B/C. Both are retained as review
    // evidence at the same seam without introducing any fourth word.
    let response = crate::worker::asr_result_v2::parse_asr_response_v2(
        &window_response(
            serde_json::json!([
                {"text":"we", "start_s":19.0, "end_s":19.4},
                {"text":"go", "start_s":20.0, "end_s":21.4},
                {"text":"go", "start_s":21.0, "end_s":22.0},
                {"text":"go", "start_s":21.6, "end_s":22.7},
                {"text":"now.", "start_s":24.0, "end_s":24.5},
                {"text":",", "start_s":24.53, "end_s":24.59},
                {"text":",", "start_s":24.57, "end_s":24.63},
                {"text":"some day.", "start_s":24.66, "end_s":24.80},
                {"text":"some day.", "start_s":24.75, "end_s":24.93}]),
            serde_json::json!([
                {"text":"go", "start_s":1.8, "end_s":2.5},
                {"text":"go", "start_s":2.5, "end_s":3.6},
                {"text":",", "start_s":5.54, "end_s":5.62},
                {"text":"some day.", "start_s":5.68, "end_s":5.85},
                {"text":"then", "start_s":11.0, "end_s":11.4},
                {"text":"home.", "start_s":11.5, "end_s":12.0}]),
        ),
        Some(&LanguageCode3::eng()),
        &test_requested(),
        crate::types::worker_v2::AsrBackendV2::LocalWhisper,
    )
    .expect("the recording is transcribed, with the seam recorded");
    let producer = opts
        .plan
        .asr()
        .identity()
        .with_loaded_models(response.model.clone().expect("observed fixture model"));
    let recognized = Recognized::admit(
        response,
        TranscriptLanguage::One(LanguageCode3::eng()),
        producer,
        &opts.plan,
    )
    .expect("resolved ASR response");
    let ctx = TranscribePipelineContext::new(
        recording.path(),
        services,
        &opts,
        DebugDumper::new(Some(tempdir.path())),
        UtsegEvidenceSink::Disabled,
        TranscribeUtsegExecution::production(false),
        recognized,
    );

    let ctx = stage_asr_postprocess(ctx).await.expect("postprocess");
    let ctx = stage_build_chat(ctx, SpeakerNaming::Numbered)
        .await
        .expect("build chat");
    let Built::Admitted(ChatReady {
        asr,
        document,
        shortfalls,
        speaker_assignments,
    }) = ctx.state
    else {
        panic!("the transcript is legal CHAT; the seam is a shortfall, not a finding");
    };
    let chat = document.as_str();
    let first = chat
        .lines()
        .position(|line| line.starts_with("*PAR0:"))
        .expect("first utterance");
    let comments: Vec<_> = chat
        .lines()
        .skip(first + 1)
        .take_while(|line| !line.starts_with('*'))
        .filter(|line| line.starts_with("%com:"))
        .collect();
    assert_eq!(comments.len(), 1, "{chat}");
    assert_eq!(
        comments[0]
            .matches("batchalign window seam at 22000 ms")
            .count(),
        2,
        "{chat}"
    );
    assert!(
        chat.contains("batchalign window seam at 22000 ms: repeated \"go\" kept once, review here"),
        "{chat}"
    );
    assert_eq!(
        chat.matches("batchalign window seam at ").count(),
        4,
        "{chat}"
    );
    let [
        Shortfall::WindowSeamAmbiguous {
            seams: 4,
            first_seams,
        },
    ] = shortfalls.as_slice()
    else {
        panic!("one seam shortfall, got {shortfalls:?}");
    };
    let record = first_seams.first().expect("located seam record");
    assert!(
        record.location.to_string().contains("We go"),
        "the record locates the written utterance: {}",
        record.location
    );
    assert_eq!(record.seam_ms, 22_000);
    assert_eq!(record.text, "go");
    assert_eq!(record.dropped_from_window, 1);
    // The shortfall is what makes the written file diagnosed rather than
    // clean: the route the CLI reports as exit code 7.
    let document = ProducedOutput::Admitted(document);
    assert!(matches!(
        OutputReport::of(&document, &shortfalls),
        OutputReport::Diagnosed(_)
    ));
    let output = transcribe_output(
        document,
        shortfalls,
        ctx.evidence,
        asr.identity,
        speaker_assignments,
    )
    .retain_donor(recording, tempdir.path())
    .expect("authored donor");
    let (written, receipt) =
        super::whisper_reprojection::publish_fixture(output, tempdir.path()).await;
    assert_eq!(
        receipt["output"]["current_chat_blake3"],
        blake3::hash(written.as_bytes()).to_hex().as_str(),
    );
    let projected = &receipt["whisper_window_seams"][0];
    assert_eq!(projected["selected_anchor"]["response_token"], 1);
    assert_eq!(
        projected["selected_anchor"]["descendants"],
        serde_json::json!([{"utterance": 0, "word": 1}]),
    );
    assert_eq!(projected["other_compatible"][0]["response_token"], 2);
    assert_eq!(
        projected["other_compatible"][0]["descendants"],
        serde_json::json!([{"utterance": 0, "word": 2}]),
    );
    let adjacent = &receipt["whisper_window_seams"][1];
    assert_eq!(
        adjacent["selected_anchor"],
        projected["other_compatible"][0]
    );
    assert_eq!(adjacent["other_compatible"][0]["response_token"], 3);
    assert_eq!(
        adjacent["other_compatible"][0]["descendants"],
        serde_json::json!([{"utterance": 0, "word": 3}]),
    );
    let removed = &receipt["whisper_window_seams"][2];
    assert_eq!(removed["selected_anchor"]["response_token"], 5);
    assert_eq!(
        removed["selected_anchor"]["mapping"],
        "no_surviving_main_word"
    );
    assert_eq!(
        removed["other_compatible"][0]["mapping"],
        "no_surviving_main_word",
    );
    let split = &receipt["whisper_window_seams"][3];
    assert_eq!(split["selected_anchor"]["response_token"], 7);
    assert_eq!(
        split["selected_anchor"]["descendants"],
        serde_json::json!([{"utterance": 2, "word": 0}, {"utterance": 2, "word": 1}]),
    );
    assert_eq!(
        split["other_compatible"][0]["descendants"],
        serde_json::json!([{"utterance": 3, "word": 0}, {"utterance": 3, "word": 1}]),
    );

    let reparsed = batchalign_transform::parse::parse_strict(&crate::chat_parser(), &written)
        .expect("written fixture stands on its own")
        .into_editable();
    let row = reparsed.utterances().next().expect("first CHAT utterance");
    match (policy, bind_wor_timing(&row.main, row.wor_tier())) {
        (WorTierPolicy::Omit, WorTimingBinding::Missing(_)) => {}
        (WorTierPolicy::Include, WorTimingBinding::CountMatched(matched)) => {
            let WorTimingCorrespondence::Corroborated(timing) = corroborate_wor_timing(matched)
            else {
                panic!("the written %wor tier must corroborate the main tier");
            };
            let intervals: Vec<_> = timing
                .slots()
                .iter()
                .filter(|slot| slot.main_text() == "go")
                .map(|slot| match slot.timing() {
                    WorSlotTiming::Timed(interval) => {
                        (interval.start().get(), interval.end().get())
                    }
                    WorSlotTiming::Unaligned => panic!("the retained go is timed"),
                })
                .collect();
            assert_eq!(
                intervals,
                [(20_000, 21_200), (21_200, 21_800), (21_800, 22_700)]
            );
        }
        (policy, binding) => panic!("unexpected timing binding for {policy:?}: {binding:?}"),
    }

    if let Some(directory) = std::env::var_os("BA3_DONOR_FIXTURE_DIR").map(std::path::PathBuf::from)
    {
        let directory = directory.join(match policy {
            WorTierPolicy::Omit => "whisper-seam",
            WorTierPolicy::Include => "whisper-seam-wor",
        });
        std::fs::create_dir_all(&directory).expect("export fixture directory");
        std::fs::copy(&audio_path, directory.join("sample.wav")).expect("export fixture WAV");
        std::fs::copy(
            tempdir.path().join("sample.cha"),
            directory.join("sample.cha"),
        )
        .expect("export fixture CHAT");
        std::fs::copy(
            tempdir.path().join("sample_transcribe_donor.json"),
            directory.join("sample_transcribe_donor.json"),
        )
        .expect("export fixture receipt");
    }
}
