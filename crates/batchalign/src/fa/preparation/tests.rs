//! Actual artifact preparation and routed lease ownership with a model-free
//! worker. This does not qualify acoustic execution or model allocations.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;
use crate::cache::UtteranceCache;
use crate::chat_ops::fa::coordinates::{FaWindow, Ms, Recording};
use crate::chat_ops::fa::{
    AnchorIndex, EndOverlapPolicy, ExistingWorBoundaryPolicy, GroupSpan, MainBulletPolicy,
    ReviewLevel, WhisperTextMode, WordGapHealing, group_utterances,
};
use crate::engine_reports::FaCacheNamespace;
use crate::pipeline::PipelineServices;
use crate::types::params::WorTierPolicy;
use crate::worker::pool::{GpuModelPlan, PoolConfig, WorkerPool};
use talkbank_parser::TreeSitterParser;
use talkbank_parser_tests::test_error::ParseProductTestExt;

fn params() -> FaParams {
    FaParams {
        boundaries: crate::options::AlignBoundaryOptions {
            word_gaps: WordGapHealing::Heal,
            existing_wor_boundaries: ExistingWorBoundaryPolicy::Preserve,
            end_overlap_policy: EndOverlapPolicy::ClampAllAdjacent,
            main_bullets: MainBulletPolicy::DeriveFromWords,
        },
        whisper_text: WhisperTextMode::SpaceJoined,
        engine: FaEngineName::Wave2Vec,
        cache_policy: CachePolicy::SkipCache,
        wor_tier: WorTierPolicy::Include,
        bullet_repair: false,
        review_level: ReviewLevel::None,
    }
}

/// Guards: A mixed candidate whose host refuses every request still produces the usable transcript intervals recovered by splitting.
/// Kind: policy
/// Not a type: A real planning decision depends on the exact recording windows, the actual retained CHAT slots and the returned memory constraints.
/// State: Authored CHAT, the production group planner and ledger, and a declared host-memory refusal double. No process or model is loaded.
/// Concurrency: The planner, document and model double are local to this control.
#[tokio::test]
async fn a_resource_partition_can_retain_transcript_timing_when_no_request_fits() {
    use crate::chat_ops::fa::resource_partition::test_support::DeclaredModel;
    use crate::fa::units::{DispatchPlan, RequestKeying, UnitLedger};

    let source = include_str!("../../../../../test-fixtures/fa_two_timed_utterances.cha").replacen(
        "*CHI:\tI want cookie",
        "%wor:\thello \u{15}100_850\u{15} world \u{15}900_1500\u{15} .\n*CHI:\tI want cookie",
        1,
    );
    let mut chat = TreeSitterParser::new()
        .unwrap()
        .parse_chat_file(&source)
        .expect_error_free()
        .into_document();
    let retained =
        PreservedWorTimings::from_refreshed(crate::chat_ops::fa::refresh_submitted_wor(&mut chat));
    let anchors = AnchorIndex::not_observed();
    let recording = Recording::of_duration(Ms(20_000)).unwrap();
    let groups =
        group_utterances(&chat, params().aggregation_target(), &recording, &anchors).groups;
    let [input] = resource_partition::planning_queue(groups)
        .collect::<Vec<_>>()
        .try_into()
        .ok()
        .expect("one mixed candidate");
    let SourceFaGroup::Candidate(input) = retained.classify_source(input) else {
        panic!("only one utterance has a word tier");
    };
    let split = resource_partition::prepare_group(
        input,
        &anchors,
        &mut DeclaredModel::HostMemory { fits_words: 0 },
        |_, _| panic!("no model request fits"),
    )
    .await
    .unwrap();
    let mut file = resource_partition::FilePlan::default();
    file.plan(split, PreparedFaGroup::Requests, |group| {
        retained.classify_partition(group)
    });
    let groups = file
        .finish()
        .expect("reused timing makes this a partial file, even with zero model capacity");
    let audio = crate::chat_ops::fa::RecordingIdentity::stable_for_tests();
    let params = params();
    let plan = DispatchPlan::prepared(
        &groups,
        RequestKeying::new(
            &audio,
            params.whisper_text,
            params.engine,
            &LanguageCode3::eng(),
        ),
    );
    let ledger = UnitLedger::open(&plan);
    assert!(ledger.replies.is_empty());
    let resolved = ledger.ledger.assemble("zero model capacity").unwrap();
    let intervals: Vec<_> = resolved
        .iter()
        .flat_map(|group| group.timings())
        .map(|slot| slot.as_ref().map(|timing| (timing.start_ms, timing.end_ms)))
        .collect();
    assert_eq!(
        intervals,
        [Some((100, 850)), Some((900, 1500)), None, None, None]
    );
}

/// Guards: A stored timing outside the request triggers preparation. Prepared audio then survives source removal through worker response admission.
/// Kind: journey
/// Not a type: A live worker bridge can accidentally reopen the original source after artifacts are owned.
/// State: One real WAV, an out-of-window versioned row written to private SQLite, and an actual echo worker.
/// Concurrency: The source is removed only after the prepared artifact exists.
#[tokio::test]
async fn worker_roundtrip_retained_preparation_reaches_reply_admission_without_reopening_media() {
    let directory = tempfile::tempdir().unwrap();
    let audio_path = directory.path().join("sample.wav");
    crate::media::probe::fixtures::write_pcm_wav(&audio_path, 1);
    let chat = TreeSitterParser::new().unwrap().parse_chat_file(
        "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tSPK Speaker\n@ID:\teng|test|SPK|||||Speaker|||\n@Media:\tsample, audio\n*SPK:\thello world . \u{15}0_100\u{15}\n@End\n"
    )
        .expect_error_free()
        .into_document();
    let identity = crate::chat_ops::fa::RecordingIdentity::stable_for_tests();
    let measured = crate::ensure_wav::MeasuredAudio::probe_fixture(&audio_path).await;
    let audio = AudioContext::new(&measured, &identity);
    let anchors = AnchorIndex::not_observed();
    let mut params = params();
    params.cache_policy = CachePolicy::UseCache;
    let groups = group_utterances(
        &chat,
        params.aggregation_target(),
        &audio.recording().expect("the staged WAV was measured"),
        &anchors,
    )
    .groups;
    let pool = WorkerPool::new(PoolConfig {
        test_echo: true,
        ..PoolConfig::for_tests()
    });
    let cache = UtteranceCache::sqlite(Some(directory.path().join("cache")))
        .await
        .unwrap();
    let namespace = FaCacheNamespace::for_test("test-echo");
    let gpu = GpuModelPlan::alignment(FaEngineName::Wave2Vec, None);
    let services = FaServices::for_tests(PipelineServices::new(&pool, &cache), &namespace, &gpu);
    let language = LanguageCode3::eng();
    let keys = {
        let plan = super::super::units::DispatchPlan::build(
            &groups,
            crate::fa::units::RequestKeying::new(
                &identity,
                params.whisper_text,
                params.engine,
                &language,
            ),
        );
        plan.units()
            .map(|unit| unit.cache_key().clone())
            .collect::<Vec<_>>()
    };
    let [key] = keys.as_slice() else {
        panic!("fixture has one request");
    };
    let corrupt = serde_json::to_value(super::super::VersionedCachedFaTimings {
        schema_version: super::super::FA_DERIVED_EVIDENCE_SCHEMA_VERSION,
        requested_engine: params.engine,
        request_engine_version: namespace.name().clone(),
        expected_words: 2,
        cache_key: key.clone(),
        timings: vec![crate::chat_ops::fa::WordTiming::fixture(5_000, 5_100), None],
    })
    .unwrap();
    let key = key.as_str().to_owned();
    cache
        .put_batch(
            &[(key.clone(), corrupt.clone())],
            crate::cache::tasks::FORCED_ALIGNMENT,
            &namespace,
        )
        .await
        .unwrap();
    let outcome = async {
        let population = prepare_population(
            groups,
            crate::chat_ops::fa::MainBulletAuthority::DeriveFromWords
                .supplied_retry_sources(&chat, &Recording::of_duration(Ms(100)).unwrap())
                .unwrap(),
            PreservedWorTimings::default(),
            &anchors,
            FaPreparationContext {
                audio: &audio,
                worker_lang: &language,
                services,
                params: &params,
            },
            None,
        )
        .await?;
        let prepared_root = population
            .work
            .registry
            .ready_values()
            .find_map(|input| match input {
                PreparedFaInput::Inference(prepared) => Some(prepared),
                PreparedFaInput::Cached(_) => None,
            })
            .expect("a cache row outside the request must not suppress preparation")
            .inputs
            .artifacts
            .root()
            .to_path_buf();
        assert!(prepared_root.is_dir(), "prepared inputs are still owned");
        assert!(
            prepared_root
                .join("audio")
                .read_dir()
                .unwrap()
                .next()
                .is_some()
        );
        std::fs::remove_file(&audio_path).unwrap();
        let (progress, mut updates) = tokio::sync::mpsc::unbounded_channel();
        let error =
            super::super::units::resolve_group_timings(super::super::units::FaDispatchInputs {
                population,
                progress: Some(&progress),
                context: "retained preparation roundtrip",
            })
            .await
            .err()
            .expect("echo placeholders cannot become real FA evidence");
        assert!(
            matches!(error, ServerError::Worker(WorkerError::Protocol(ref message))
            if message.contains("contains 0 timings for 2 request words"))
        );
        // The real stream reaches reply admission without decoding the deleted
        // source again. Echo deliberately supplies only an empty placeholder;
        // it must not complete a slot or publish that placeholder as evidence.
        assert!(
            !prepared_root.exists(),
            "terminal admission releases its owned artifacts"
        );
        let mut completions = Vec::new();
        while let Ok(update) = updates.try_recv() {
            if matches!(update.label, FileStage::Aligning) {
                completions.push((update.current, update.total));
            }
        }
        assert_eq!(completions, [(Some(0), Some(1))]);
        let (derived, raw) =
            super::super::cache_storage::read_values(std::slice::from_ref(&key), services).await;
        assert_eq!(
            derived.get(&key),
            Some(&corrupt),
            "a refused placeholder must not replace the row"
        );
        assert!(
            raw.is_empty(),
            "a refused placeholder is not raw cache evidence"
        );
        Ok::<_, ServerError>(())
    }
    .await;
    pool.shutdown().await;
    outcome.expect("no media decode after preparation");
}

/// Guards: Exact cached intervals are delivered through injection without an audio read or model setup.
/// Kind: contract
/// Not a type: A correctly typed cache result can still be followed by an unintended decoder or worker effect.
/// State: Private cache with replayable geometry, a refused audio fixture and unavailable interpreter.
/// Concurrency: No independent process can supply the prohibited effects.
#[tokio::test]
async fn admitted_cached_geometry_requires_neither_a_decoder_nor_a_model_preparer() {
    let directory = tempfile::tempdir().unwrap();
    let audio_path = directory.path().join("already-resolved.wav");
    let chat = TreeSitterParser::new().unwrap().parse_chat_file(
        "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tSPK Speaker\n@ID:\teng|test|SPK|||||Speaker|||\n@Media:\talready-resolved, audio\n*SPK:\thello world . \u{15}0_100\u{15}\n@End\n"
    )
        .expect_error_free()
        .into_document();
    let identity = crate::chat_ops::fa::RecordingIdentity::stable_for_tests();
    let measured = crate::ensure_wav::MeasuredAudio::unmeasurable_fixture(&audio_path);
    let audio = AudioContext::new(&measured, &identity);
    let anchors = AnchorIndex::not_observed();
    let mut params = params();
    params.cache_policy = CachePolicy::UseCache;
    let groups = group_utterances(
        &chat,
        params.aggregation_target(),
        &Recording::of_duration(Ms(100)).unwrap(),
        &anchors,
    )
    .groups;
    let pool = WorkerPool::new(PoolConfig {
        python_path: directory
            .path()
            .join("inference-is-forbidden")
            .to_string_lossy()
            .into_owned(),
        ..PoolConfig::for_tests()
    });
    let cache = UtteranceCache::sqlite(Some(directory.path().join("cache")))
        .await
        .unwrap();
    let namespace = FaCacheNamespace::for_test("declared-cached-wave-v1");
    let gpu = GpuModelPlan::alignment(FaEngineName::Wave2Vec, None);
    let services = FaServices::for_tests(PipelineServices::new(&pool, &cache), &namespace, &gpu);
    let language = LanguageCode3::eng();
    let key = {
        let plan = super::super::units::DispatchPlan::build(
            &groups,
            crate::fa::units::RequestKeying::new(
                &identity,
                params.whisper_text,
                params.engine,
                &crate::api::LanguageCode3::eng(),
            ),
        );
        plan.units().next().unwrap().cache_key().clone()
    };
    let response = ExecuteResponseV2::success(
        "declared-cache".into(),
        TaskResultV2::IndexedWordTimingResult(crate::types::worker_v2::IndexedWordTimingResultV2 {
            indexed_timings: vec![None, None],
        }),
        crate::api::NonNegativeSeconds::try_from(0.01).unwrap(),
    );
    let raw = super::super::raw_evidence::FaRawEvidence::admit_requested(
        &response,
        params.engine,
        &namespace,
        super::super::raw_evidence::ExpectedFaWords::new(2),
        &key,
        super::super::raw_evidence::FaEvidenceRoute::Direct,
    )
    .unwrap()
    .into_replayable()
    .unwrap();
    let timings = vec![
        crate::chat_ops::fa::WordTiming::fixture(10, 30),
        crate::chat_ops::fa::WordTiming::fixture(40, 60),
    ];
    let value = super::super::AdmittedCachedFaTimings::encode_from_raw(timings, &raw).unwrap();
    cache
        .put_batch(
            &[(key.as_str().to_owned(), value)],
            crate::cache::tasks::FORCED_ALIGNMENT,
            &namespace,
        )
        .await
        .unwrap();
    let context = FaPreparationContext {
        audio: &audio,
        worker_lang: &language,
        services,
        params: &params,
    };
    let mut probe = LiveResourceProbe {
        context,
        registry: PreparationRegistry::new(),
        cached: super::super::units::collect_candidate_cache(&[], context).await,
    };
    let GroupSpan::Single(single) = groups[0].span() else {
        panic!("source candidate")
    };
    let ResourceProbeOutcome::Prepared(_) = probe.prepare_window(single.request()).await.unwrap()
    else {
        panic!("unexamined child geometry has an admitted cache answer");
    };
    let selected_scope = ScopedFaRequest::proposed(single.request(), context).into_scope();
    let frozen = probe.registry.freeze(|scope| scope == &selected_scope);
    assert!(
        matches!(
            frozen.into_values().next(),
            Some(PreparedFaInput::Cached(_))
        ),
        "a child/context cache hit grants a cached answer, never a model-execution owner"
    );
    let population = prepare_population(
        groups,
        crate::chat_ops::fa::MainBulletAuthority::DeriveFromWords
            .supplied_retry_sources(&chat, &Recording::of_duration(Ms(100)).unwrap())
            .unwrap(),
        PreservedWorTimings::default(),
        &anchors,
        context,
        None,
    )
    .await
    .expect("exact cache evidence can prepare with neither media nor a model");
    let resolved =
        super::super::units::resolve_group_timings(super::super::units::FaDispatchInputs {
            population,
            progress: None,
            context: "geometry-admitted cache",
        })
        .await
        .expect("cache evidence needs neither media nor a model at dispatch");
    let mut chat = chat;
    let projection = crate::chat_ops::fa::FaProjection::new(
        params.projection_policy(),
        crate::chat_ops::fa::MainBulletAuthority::DeriveFromWords,
    );
    let injected = resolved.inject(&mut chat, projection, true).unwrap();
    let [group] = injected.evidence.as_slice() else {
        panic!("one word group")
    };
    assert!(matches!(
        group.group.span,
        crate::types::traces::FaGroupSpanTrace::Single {
            source: crate::types::traces::FaEvidenceSourceTrace::Cache,
            ..
        }
    ));
    assert_eq!(
        group
            .pre_injection_timings
            .iter()
            .map(|timing| {
                timing
                    .as_ref()
                    .map(|timing| (timing.start_ms, timing.end_ms))
            })
            .collect::<Vec<_>>(),
        [Some((10, 30)), Some((40, 60))]
    );
    pool.shutdown().await;
}

/// Guards: A genuinely empty window decode retains its measurement without model work.
/// Kind: contract
/// Not a type: A source path can exist while its requested decode produces no bytes.
/// State: Real shorter WAV, admitted larger window and private decode artifact.
/// Concurrency: The test owns the replacement bytes and prohibited worker setup.
#[tokio::test]
async fn an_empty_decode_keeps_its_measurement_without_loading_a_model_or_failing_the_file() {
    let directory = tempfile::tempdir().unwrap();
    let audio_path = directory.path().join("sample.wav");
    crate::media::probe::fixtures::write_pcm_wav(&audio_path, 1);
    // Declared container extent and actual decoder output deliberately disagree.
    // The decoder fact is separate from recording-window admission.
    let recording = Recording::of_duration(Ms(2_000)).unwrap();
    let window = FaWindow::within(
        &recording,
        crate::chat_ops::fa::coordinates::FileMs::new(1_000),
        crate::chat_ops::fa::coordinates::FileMs::new(2_000),
    )
    .unwrap();
    let identity = crate::chat_ops::fa::RecordingIdentity::stable_for_tests();
    let measured = crate::ensure_wav::MeasuredAudio::unmeasurable_fixture(&audio_path);
    let audio = AudioContext::new(&measured, &identity);
    let params = params();
    let pool = WorkerPool::new(PoolConfig {
        python_path: directory
            .path()
            .join("inference-is-forbidden")
            .to_string_lossy()
            .into_owned(),
        ..PoolConfig::for_tests()
    });
    let cache = UtteranceCache::sqlite(Some(directory.path().join("cache")))
        .await
        .unwrap();
    let namespace = FaCacheNamespace::for_test("declared-wave-v1");
    let gpu = GpuModelPlan::alignment(FaEngineName::Wave2Vec, None);
    let services = FaServices::for_tests(PipelineServices::new(&pool, &cache), &namespace, &gpu);
    let language = LanguageCode3::eng();
    let mut probe = LiveResourceProbe {
        context: FaPreparationContext {
            audio: &audio,
            worker_lang: &language,
            services,
            params: &params,
        },
        registry: PreparationRegistry::new(),
        cached: super::super::units::collect_candidate_cache(
            &[],
            FaPreparationContext {
                audio: &audio,
                worker_lang: &language,
                services,
                params: &params,
            },
        )
        .await,
    };
    let words = vec![FaWord {
        utterance_index: talkbank_model::UtteranceIdx::new(0),
        utterance_word_index: talkbank_model::WordIdx::new(0),
        text: "hello".into(),
    }];
    let group = FaGroup::test_fixture(
        crate::chat_ops::fa::TimeSpan::new(window.audio_start().get(), window.end().get()),
        words,
        vec![talkbank_model::UtteranceIdx::new(0)],
    );
    let GroupSpan::Single(single) = group.span() else {
        panic!("declared single input")
    };
    let outcome = probe.prepare_window(single.request()).await;
    pool.shutdown().await;
    assert!(
        matches!(
            outcome,
            Ok(ResourceProbeOutcome::Limited(
                FaResourceConstraintV2::EmptyDecodedAudio {
                    shortfall: crate::types::worker_v2::DecodedAudioShortfallV2::NoBytes
                }
            ))
        ),
        "empty input remains an explicit unavailable population"
    );
}

/// Guards: Two answer ranges share one native preparation. The direct and fallback executions carry distinct replies with the same prepared PCM after the source is removed.
/// Kind: journey
/// Not a type: Dispatch to the worker subprocess can reopen or release an artifact too early, and the file backing an admitted descriptor can change during the real roundtrip.
/// State: One private recording, shared resource preparation, an echo subprocess and cache.
/// Concurrency: The fixture owns its worker pool and artifact root. Reply states keep the root alive across each worker exchange.
#[tokio::test]
async fn worker_roundtrip_shared_contexts_reuse_native_preparation_and_execute_one_owner_for_two_answer_ranges()
 {
    let directory = tempfile::tempdir().unwrap();
    let audio_path = directory.path().join("shared.wav");
    crate::media::probe::fixtures::write_pcm_wav(&audio_path, 1);
    let identity = crate::chat_ops::fa::RecordingIdentity::stable_for_tests();
    let measured = crate::ensure_wav::MeasuredAudio::unmeasurable_fixture(&audio_path);
    let audio = AudioContext::new(&measured, &identity);
    let params = params();
    let pool = WorkerPool::new(PoolConfig {
        test_echo: true,
        ..PoolConfig::for_tests()
    });
    let cache = UtteranceCache::sqlite(Some(directory.path().join("cache")))
        .await
        .unwrap();
    let namespace = FaCacheNamespace::for_test("test-echo");
    let gpu = GpuModelPlan::alignment(FaEngineName::Wave2Vec, None);
    let services = FaServices::for_tests(PipelineServices::new(&pool, &cache), &namespace, &gpu);
    let language = LanguageCode3::eng();
    let group = FaGroup::test_fixture(
        crate::chat_ops::fa::TimeSpan::new(0, 100),
        ["hello", "world"]
            .into_iter()
            .enumerate()
            .map(|(index, text)| FaWord {
                utterance_index: talkbank_model::UtteranceIdx::new(0),
                utterance_word_index: talkbank_model::WordIdx::new(index),
                text: text.into(),
            })
            .collect(),
        vec![talkbank_model::UtteranceIdx::new(0)],
    );
    let outcome = async {
        let context = FaPreparationContext {
            audio: &audio,
            worker_lang: &language,
            services,
            params: &params,
        };
        let mut probe = LiveResourceProbe {
            context,
            registry: PreparationRegistry::new(),
            cached: super::super::units::collect_candidate_cache(
                &[],
                FaPreparationContext {
                    audio: &audio,
                    worker_lang: &language,
                    services,
                    params: &params,
                },
            )
            .await,
        };
        let GroupSpan::Single(single) = group.span() else {
            panic!("one source request")
        };
        let ResourceProbeOutcome::Prepared(_) = probe.prepare_window(single.request()).await?
        else {
            panic!("model-free preparation")
        };
        // Any second materialization now fails. Context expansion must reuse
        // the settled report before even constructing the decoder future.
        std::fs::remove_file(&audio_path).unwrap();
        let ResourceProbeOutcome::Prepared(_) = probe.prepare_window(single.request()).await?
        else {
            panic!("retained preparation")
        };
        let split = resource_partition::test_support::shared_context_partition(
            single.request(),
            &mut probe,
        )
        .await
        .map_err(plan_error)?;
        let split = split.finish(|_, _| {});
        let groups = vec![FaGroup::from_resource_split(split)];
        let plan = super::super::units::DispatchPlan::build(
            &groups,
            crate::fa::units::RequestKeying::new(
                &identity,
                params.whisper_text,
                params.engine,
                &crate::api::LanguageCode3::eng(),
            ),
        );
        let units: Vec<_> = plan.units().collect();
        assert_eq!(units.len(), 2);
        assert_eq!(units[0].words(), units[1].words());
        let frame = super::super::units::UnitLedger::open(&plan);
        let BoundFaWork { requests, .. } = PlannedFaWork {
            registry: probe.registry,
            sources: HashMap::new(),
        }
        .bind(&frame.replies);
        let super::super::transport::FaInferencePlan::Authorized(authorization) =
            super::super::transport::plan_fa_inference(CachePolicy::SkipCache, frame.replies)?
        else {
            panic!("two missed projections")
        };
        let mut dispatches = requests.bind(authorization)?;
        assert_eq!(
            dispatches.len(),
            1,
            "only one consuming execution capability"
        );
        let dispatch = dispatches.pop().unwrap();
        assert_eq!(dispatch.aliases.len(), 1);
        assert_eq!(dispatch.aliases[0].unit().ordinal(), units[1].ordinal());
        let root = dispatch.prepared.inputs.artifacts.root().to_path_buf();
        let execution = dispatch
            .prepared
            .execute(services, WorkerLanguage::from(language.clone()))
            .await?;
        let PreparedFaExecution::Direct(direct) = execution else {
            panic!("model-free direct path")
        };
        assert!(matches!(
            direct.executed().response().read(),
            ExecuteOutcomeRef::Success(TaskResultV2::IndexedWordTimingResult(_))
        ));
        let direct_id = direct.executed().response().request_id().clone();
        let decoded = direct.executed().audio();
        let window = decoded.window();
        let descriptor = decoded.descriptor().clone();
        let pcm_before_retry = std::fs::read(&*descriptor.path).unwrap();
        assert!(!pcm_before_retry.is_empty());
        // Exercise the fallback transition without re-opening the source. This
        // model-free control qualifies ownership/transport, not acoustic output.
        let fallback = direct
            .retry(
                services,
                WorkerLanguage::from(language.clone()),
                FaEngineName::Whisper,
                units[0].cache_key().as_str(),
            )
            .await?;
        let FaFallbackExecution::Executed(fallback) = fallback else {
            panic!("the echo worker executes the fallback");
        };
        assert_ne!(fallback.response().request_id(), &direct_id);
        let decoded = fallback.audio();
        assert_eq!(decoded.window(), window);
        assert_eq!(decoded.descriptor(), &descriptor);
        assert!(
            std::fs::read(&*decoded.descriptor().path).unwrap() == pcm_before_retry,
            "the same prepared PCM remains owned after both worker exchanges"
        );
        drop(fallback);
        assert!(
            !root.exists(),
            "releasing the final answer removes its artifacts"
        );
        Ok::<_, ServerError>(())
    }
    .await;
    pool.shutdown().await;
    outcome.unwrap();
}
