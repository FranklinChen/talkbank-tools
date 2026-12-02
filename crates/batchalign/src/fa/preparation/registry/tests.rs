#![allow(clippy::unwrap_used, clippy::panic)]

use super::*;
use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Guards: A consumed source retry cannot reselect its owner while unused preparation survives.
/// Kind: policy
/// Not a type: Dynamic request selection decides which actual resource survives each retry attempt.
/// State: Synthetic preparation scopes and their retained resource values.
/// Concurrency: One registry owns each inserted value.
#[tokio::test]
async fn source_retry_retains_unused_owner_and_cannot_repeat_selected_input() {
    let mut registry = PreparationRegistry::new();
    for key in ["exact-source", "padded-primary"] {
        let ResourceProbeOutcome::Prepared(_) = registry
            .prepare(scope(key), |_| async {
                Ok::<_, Infallible>(ResourceProbeOutcome::Prepared(key.to_owned()))
            })
            .await
            .unwrap()
        else {
            panic!("prepared control");
        };
    }
    let primary_scope = scope("padded-primary");
    let (primary, residual) = registry.freeze_retaining(
        [
            (scope("exact-source"), "exact-source"),
            (primary_scope.clone(), "padded-primary"),
        ]
        .into_iter()
        .collect(),
        |scope| scope == &primary_scope,
    );
    assert_eq!(
        primary.get(&primary_scope).map(String::as_str),
        Some("padded-primary")
    );
    let outcomes: HashMap<_, _> = residual.into_scoped().collect();
    assert!(
        matches!(outcomes.get("exact-source"), Some(RetainedPreparation::Ready(value)) if value == "exact-source")
    );
    assert!(matches!(
        outcomes.get("padded-primary"),
        Some(RetainedPreparation::Settled)
    ));
}

fn scope(key: &str) -> RequestScope {
    use crate::chat_ops::fa::{FaGroup, FaWord, TimeSpan};
    use talkbank_model::{UtteranceIdx, WordIdx};

    let utterance_index = UtteranceIdx::new(0);
    let groups = [FaGroup::test_fixture(
        TimeSpan::new(10, 100),
        vec![FaWord {
            utterance_index,
            utterance_word_index: WordIdx::new(0),
            text: key.to_owned(),
        }],
        vec![utterance_index],
    )];
    let plan = crate::fa::units::test_support::plan_for(&groups);
    plan.units().next().unwrap().scope().clone()
}

/// Guards: Changed request scope gets a new preparation and drops unselected owners.
/// Kind: policy
/// Not a type: Two valid requests can differ materially and therefore require independent resource work.
/// State: Synthetic original and changed scopes and their counted resource factory.
/// Concurrency: Selection consumes only the intended outcomes.
#[tokio::test]
async fn changed_input_is_a_new_preparation_and_unselected_inputs_are_dropped() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut registry = PreparationRegistry::new();
    for key in ["before-edit", "after-edit"] {
        let calls = Arc::clone(&calls);
        let ResourceProbeOutcome::Prepared(_) = registry
            .prepare(scope(key), move |_permit| {
                calls.fetch_add(1, Ordering::SeqCst);
                async {
                    Ok::<_, Infallible>(ResourceProbeOutcome::Prepared("declared-input".to_owned()))
                }
            })
            .await
            .unwrap()
        else {
            panic!("successful control")
        };
    }
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let changed = scope("after-edit");
    let frozen = registry.freeze(|scope| scope == &changed);
    assert_eq!(frozen.len(), 1);
    assert!(frozen.contains_key(&changed));
}

/// Guards: Cancelling an unsettled preparation cannot reissue its capability.
/// Kind: contract
/// Not a type: A factory can be suspended and dropped before a produced value exists.
/// State: Private registry with a deliberately pending preparation and a refusing second factory.
/// Concurrency: The caller cancels before the original factory settles.
#[tokio::test]
async fn dropping_a_claim_cannot_issue_a_second_preparation_capability() {
    let mut registry = PreparationRegistry::<String>::new();
    {
        let preparing = registry.prepare(scope("pending-input"), |_permit| {
            std::future::pending::<Result<ResourceProbeOutcome<String>, Infallible>>()
        });
        tokio::pin!(preparing);
        tokio::select! {
            biased;
            _ = &mut preparing => panic!("declared pending operation"),
            _ = tokio::task::yield_now() => {},
        }
    }
    let calls = AtomicUsize::new(0);
    let result = registry
        .prepare(scope("pending-input"), |_permit| {
            calls.fetch_add(1, Ordering::SeqCst);
            async { Ok::<_, Infallible>(ResourceProbeOutcome::Prepared("must not run".into())) }
        })
        .await;
    assert!(matches!(
        result,
        Err(PreparationRegistryError::UnsettledClaim { .. })
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

/// Guards: A recorded resource refusal surfaces on repeat without rerunning preparation.
/// Kind: policy
/// Not a type: Equivalent runtime inputs can encounter a retained inability to materialize audio.
/// State: One typed empty-audio outcome and a counted producer.
/// Concurrency: A single registry owns the refusal and prevents another effect.
#[tokio::test]
async fn an_unchanged_refused_input_cannot_repeat_materialization_or_model_preparation() {
    let calls = AtomicUsize::new(0);
    let mut registry = PreparationRegistry::<String>::new();
    for _ in 0..3 {
        let outcome = registry
            .prepare(scope("refused-input"), |_permit| {
                calls.fetch_add(1, Ordering::SeqCst);
                async {
                    Ok::<_, Infallible>(ResourceProbeOutcome::Limited(
                        FaResourceConstraintV2::EmptyDecodedAudio {
                            shortfall: crate::types::worker_v2::DecodedAudioShortfallV2::NoBytes,
                        },
                    ))
                }
            })
            .await
            .unwrap();
        assert!(matches!(
            outcome,
            ResourceProbeOutcome::Limited(FaResourceConstraintV2::EmptyDecodedAudio { .. })
        ));
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(registry.freeze(|_| true).is_empty());
}
