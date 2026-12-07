use super::*;
use crate::worker::error::WorkerError;

fn failure() -> ServerError {
    ServerError::Worker(WorkerError::WorkerResponse(
        "controlled provider refusal".into(),
    ))
}

/// A pass that matched one of two utterances, from responses that named no
/// models (so the stamp writes `utr=` alone).
fn partial_pass() -> UtrPassReport {
    UtrPassReport::reported_for_test(
        1,
        UtrProducer::new(&UtrEngine::Whisper, UtrModels::Unreported),
    )
}

/// Guards: Failed UTR passes survive JSON round-trip and remain in diagnostics and the CHAT stamp alongside any successful recovery.
/// Kind: wire
/// Not a type: The attempt history owns its reports. Serialization can still drop one failure, reorder passes or name a producer that did not contribute timing.
/// State: Typed provider refusals and observed unmatched counts feed real recovery transitions, diagnostic serialization and stamp extraction.
/// Concurrency: Each attempt history belongs to this test. Provider results are values and no service is called.
#[test]
fn utr_attempt_history_wire_and_stamp_are_independent_of_successful_timing() {
    let mut recovery = UtrRecovery::from_initial(&UtrEngine::RevAi, Err(failure())).unwrap();
    recovery.fallback().unwrap().record(Err(failure())).unwrap();
    let report = recovery.contribution();
    let shortfalls = report.shortfalls();
    insta::assert_json_snapshot!(shortfalls, @r#"
    [
      {
        "kind": "utr_unavailable",
        "engine": "rev_utr",
        "pass": "initial",
        "category": "provider_transient",
        "detail": "worker error: worker returned error: controlled provider refusal"
      },
      {
        "kind": "utr_unavailable",
        "engine": "rev_utr",
        "pass": "fallback",
        "category": "provider_transient",
        "detail": "worker error: worker returned error: controlled provider refusal"
      }
    ]
    "#);
    let wire = serde_json::to_value(&shortfalls).unwrap();
    assert_eq!(
        serde_json::from_value::<Vec<OutputShortfallRecord>>(wire).unwrap(),
        shortfalls
    );
    assert!(
        report
            .completed()
            .map(crate::provenance::UtrProducer::engine)
            .is_none()
    );
    insta::assert_snapshot!(report.unavailable_stamp().unwrap().as_str(), @"initial:rev:provider_transient+fallback:rev:provider_transient");

    let diagnostics = crate::api::FileOutputDiagnostics::of_findings(Vec::new(), shortfalls);
    assert!(
        diagnostics
            .summary()
            .contains("UTR initial pass unavailable")
    );

    let mut earlier_success =
        UtrRecovery::from_initial(&UtrEngine::Whisper, Ok(partial_pass())).unwrap();
    earlier_success
        .fallback()
        .unwrap()
        .record(Err(ServerError::Worker(WorkerError::WorkerResponse(
            "x; | ]\n".repeat(200),
        ))))
        .unwrap();
    let earlier_success = earlier_success.contribution();
    assert_eq!(
        earlier_success.completed().map(UtrProducer::engine),
        Some(&UtrEngine::Whisper)
    );
    let shortfalls = earlier_success.shortfalls();
    let [
        OutputShortfallRecord::UtrUnavailable {
            pass: UtrPass::Fallback,
            detail,
            ..
        },
    ] = shortfalls.as_slice()
    else {
        panic!("the failed fallback is the only shortfall");
    };
    assert_eq!(detail.chars().count(), 500);

    let mut later_success = UtrRecovery::from_initial(&UtrEngine::Whisper, Err(failure())).unwrap();
    later_success
        .fallback()
        .unwrap()
        .record(Ok(partial_pass()))
        .unwrap();
    let later_success = later_success.contribution();
    assert_eq!(
        later_success.completed().map(UtrProducer::engine),
        Some(&UtrEngine::Whisper)
    );
    assert!(matches!(
        later_success.shortfalls().as_slice(),
        [OutputShortfallRecord::UtrUnavailable {
            pass: UtrPass::Initial,
            ..
        }]
    ));

    let stamp = super::super::align_provenance(
        &crate::api::LanguageCode3::eng(),
        crate::provenance::AlignTiming::WithRecording {
            engine: &crate::engine_reports::FaCacheNamespace::for_test("test-fa"),
            utr: earlier_success,
            incremental: false,
        },
        crate::chat_ops::fa::MainBulletPolicy::DeriveFromWords,
    )
    .format();
    let text = format!("@Comment:\t{stamp}\n");
    let entries = crate::provenance::extract_provenance(&text).unwrap();
    let mut fields = entries[0].fields.clone();
    fields.remove("build");
    insta::assert_json_snapshot!(fields, @r#"
    {
      "fa": "test-fa",
      "lang": "eng",
      "main_bullets": "derive",
      "utr": "whisper",
      "utr_unavailable": "fallback:whisper:provider_transient"
    }
    "#);
}

/// Guards: Failure to write requested evidence remains terminal and carries both causes.
/// Kind: policy
/// Not a type: The recovery edge still chooses how a retention error affects retry and reporting.
/// State: The original and secondary failure enter through the initial recovery admission.
/// Concurrency: All values are local and neither error opens a file.
#[test]
fn failed_evidence_retention_stops_initial_recovery_without_a_shortfall() {
    let cause = ServerError::Persistence("original recovery failure".into());
    let error = ServerError::UtrEvidenceRetention(crate::error::UtrEvidenceRetentionFailure::new(
        cause,
        "evidence write failed".into(),
    ));
    let Err(UtrRecoveryStop::Failed(UtrRecoveryFailure::EvidenceRetention(failure))) =
        UtrRecovery::from_initial(&UtrEngine::RevAi, Err(error))
    else {
        panic!("evidence retention failure must stop recovery")
    };
    assert!(failure.to_string().contains("original recovery failure"));
    assert!(failure.to_string().contains("evidence write failed"));
}

/// Guards: Account, quota, model-access and boot failures withhold a retry while a transient model download preserves it.
/// Kind: policy
/// Not a type: Concrete error decoding and classification determine whether the same engine can help on another attempt.
/// State: Typed failure values pass through real recovery admission and shortfall projection. No provider or worker runs.
/// Concurrency: Cases own their outcomes and have no shared state.
#[test]
fn only_request_failures_grant_the_same_engine_fallback() {
    let withheld = [
        (
            UtrEngine::Whisper,
            ServerError::ModelAccessDenied("gated repository requires accepted terms".into()),
            FailureCategory::ModelAccessDenied,
        ),
        (
            UtrEngine::Whisper,
            ServerError::Worker(WorkerError::Bootstrap {
                message: "model weights could not be loaded".into(),
                worker: crate::worker::error::WorkerAfterError::Exits,
            }),
            FailureCategory::WorkerBootstrap,
        ),
        (
            UtrEngine::RevAi,
            ServerError::ProviderBillingRefused(crate::error::ProviderBillingRefusal::new(
                crate::error::BilledProduct::NotNamed,
                "resource pack exhausted".into(),
            )),
            FailureCategory::ProviderQuotaExhausted,
        ),
        (
            UtrEngine::RevAi,
            ServerError::AsrProvider {
                disposition: crate::error::AsrProviderDisposition::AccountRefused,
                message: "Rev.AI returned HTTP 401: unauthorized".into(),
            },
            FailureCategory::ProviderAccountRefused,
        ),
    ];
    for (engine, error, expected) in withheld {
        let mut recovery = UtrRecovery::from_initial(&engine, Err(error)).unwrap();
        assert!(recovery.fallback().is_none(), "{expected:?}");
        assert!(matches!(
            recovery.contribution().shortfalls().as_slice(),
            [OutputShortfallRecord::UtrUnavailable {
                pass: UtrPass::Initial,
                category,
                ..
            }] if *category == expected
        ));
    }

    let mut recovery = UtrRecovery::from_initial(
        &UtrEngine::Whisper,
        Err(ServerError::Worker(WorkerError::ModelDownload {
            message: "ensure_task failed: connection reset".into(),
            worker: crate::worker::error::WorkerAfterError::Exits,
        })),
    )
    .unwrap();
    assert!(recovery.fallback().is_some());
}

/// Guards: An align stamp names the agreed recovery model and omits `utr_model=` for an unreported or disagreeing set of responses.
/// Kind: wire
/// Not a type: The model agreement variants constrain what the producer knows. Actual `utr=` and `utr_model=` output is determined by the stamp encoder.
/// State: Local recovery observations with three kinds of model agreement exercise the real stamp formatter.
/// Concurrency: The fixture reads a built-in model identity. Each recovery report and rendered stamp is local to one iteration.
#[test]
fn the_align_stamp_names_the_models_the_recovery_responses_reported() {
    let stamp_of = |models: UtrModels| {
        let recovery = UtrRecovery::from_initial(
            &UtrEngine::RevAi,
            Ok(UtrPassReport::reported_for_test(
                1,
                UtrProducer::new(&UtrEngine::RevAi, models),
            )),
        )
        .unwrap();
        super::super::align_provenance(
            &crate::api::LanguageCode3::eng(),
            crate::provenance::AlignTiming::WithRecording {
                engine: &crate::engine_reports::FaCacheNamespace::for_test("test-fa"),
                utr: recovery.contribution(),
                incremental: false,
            },
            crate::chat_ops::fa::MainBulletPolicy::DeriveFromWords,
        )
        .format()
    };
    let rev = crate::model_manifest::rev_loaded_identity();
    let named = stamp_of(UtrModels::Reported(Box::new(rev.clone())));
    assert!(
        named.contains(&format!("utr=rev ; utr_model={}", rev.stamp_value())),
        "{named}"
    );
    for unnamed in [UtrModels::Unreported, UtrModels::Disagreeing] {
        let stamp = stamp_of(unnamed);
        assert!(
            stamp.contains("utr=rev ;") || stamp.contains("utr=rev |"),
            "{stamp}"
        );
        assert!(!stamp.contains("utr_model="), "{stamp}");
    }
}

/// Guards: The pass can name a model only when its saved responses supply matching identities.
/// Kind: policy
/// Not a type: Independently reported identities can agree, differ, or be absent, which the fold determines from their values.
/// State: Local response values carry two distinct model identities and an absent identity.
/// Concurrency: The fold owns its summary and borrows immutable response values.
#[test]
fn the_models_of_a_pass_fold_over_its_responses() {
    let response = |model| crate::transcribe::AsrResponse {
        tokens: Vec::new(),
        lang: crate::api::LanguageCode3::eng(),
        seam_ambiguities: Vec::new(),
        whisper_onsets: Vec::new(),
        source_monologues: None,
        model,
    };
    let rev = crate::model_manifest::rev_loaded_identity();
    let whisper = crate::worker::asr_result_v2::test_fixtures::test_identity();
    let reported = response(Some(rev.clone()));
    assert_eq!(
        UtrModels::of(&reported).and(&reported),
        UtrModels::Reported(Box::new(rev))
    );
    assert_eq!(
        UtrModels::of(&reported).and(&response(Some(whisper))),
        UtrModels::Disagreeing
    );
    assert_eq!(
        UtrModels::of(&reported).and(&response(None)),
        UtrModels::Unreported
    );
    assert_eq!(
        UtrModels::Disagreeing.and(&reported),
        UtrModels::Disagreeing
    );
}
