//! Bullet update / preservation rules: `update_utterance_bullet_*`, `apply_fa_results_preserves_pretimed_bullet`.

#![allow(unused_imports, dead_code)]

use super::*;

use talkbank_model::UtteranceIdx;
use talkbank_model::model::{Line, UtteranceContent, WriteChat};
use talkbank_parser::TreeSitterParser;

/// Guards: Compatibility projection preserves the submitted start that covers an untimed leading filler.
/// Kind: transcript
/// Not a type: The amount of earlier coverage depends on the actual submitted edge and the first settled word.
/// State: Authored CHAT with a leading filler and model-free timings produces a concrete main bullet.
/// Concurrency: Uses its own parsed model and fixed timing population.
#[test]
fn test_update_utterance_bullet_preserves_start_with_leading_fillers() {
    let input = include_str!("../../../../../../test-fixtures/fa_pretimed_with_fillers.cha");
    let mut chat = parse_chat(input);
    let utt = get_test_utterance(&mut chat, 0);

    // Verify pre-existing bullet
    let original_bullet = utt
        .main
        .content
        .bullet
        .clone()
        .unwrap()
        .into_parsed()
        .expect("numeric fixture timing");
    assert_eq!(original_bullet.timing.start_ms, 37397);
    assert_eq!(original_bullet.timing.end_ms, 42983);

    // Simulate FA: only "I", "went", "home" get timed (filler &-uh does not)
    let timings = vec![
        WordTiming::fixture(42221, 42582),
        WordTiming::fixture(42582, 42782),
        WordTiming::fixture(42782, 42983),
    ];
    project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
        ExistingWorBoundaryPolicy::Preserve,
    );
    update_utterance_bullet(utt);

    let bullet = utt
        .main
        .content
        .bullet
        .as_ref()
        .and_then(talkbank_model::BulletState::as_parsed)
        .unwrap();
    assert_eq!(
        bullet.timing.start_ms, 37397,
        "Bullet start must be preserved from original (covers leading filler), got {}",
        bullet.timing.start_ms,
    );
    assert_eq!(
        bullet.timing.end_ms, 42983,
        "Bullet end must be preserved from original, got {}",
        bullet.timing.end_ms,
    );
}

/// Guards: Compatibility projection retains trailing gesture coverage beyond the last timed word.
/// Kind: transcript
/// Not a type: The gesture and the last model endpoint can occupy different parts of the source bullet's span.
/// State: A parsed utterance with a gesture receives concrete word timings and publishes its main bullet.
/// Concurrency: The transcript and timings are test-owned.
#[test]
fn test_update_utterance_bullet_preserves_end_with_trailing_gesture() {
    let input = include_str!("../../../../../../test-fixtures/fa_pretimed_trailing_gesture.cha");
    let mut chat = parse_chat(input);
    let utt = get_test_utterance(&mut chat, 0);

    // Verify pre-existing bullet
    let original_bullet = utt
        .main
        .content
        .bullet
        .clone()
        .unwrap()
        .into_parsed()
        .expect("numeric fixture timing");
    assert_eq!(original_bullet.timing.start_ms, 50556);
    assert_eq!(original_bullet.timing.end_ms, 56221);

    // Simulate FA: "and", "it", "screwed", "up" get timed; &=laughs does not
    let timings = vec![
        WordTiming::fixture(50616, 52596),
        WordTiming::fixture(52596, 54637),
        WordTiming::fixture(54637, 55718),
        WordTiming::fixture(55718, 55898),
    ];
    project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
        ExistingWorBoundaryPolicy::Preserve,
    );
    update_utterance_bullet(utt);

    let bullet = utt
        .main
        .content
        .bullet
        .as_ref()
        .and_then(talkbank_model::BulletState::as_parsed)
        .unwrap();
    assert_eq!(
        bullet.timing.start_ms, 50556,
        "Bullet start must be preserved from original, got {}",
        bullet.timing.start_ms,
    );
    assert_eq!(
        bullet.timing.end_ms, 56221,
        "Bullet end must be preserved from original (covers trailing gesture), got {}",
        bullet.timing.end_ms,
    );
}

#[test]
fn test_apply_fa_results_preserves_pretimed_bullet() {
    let input = include_str!("../../../../../../test-fixtures/fa_pretimed_with_fillers.cha");
    let mut chat = parse_chat(input);

    let groups = vec![FaGroup::test_fixture(
        TimeSpan::new(37397, 42983),
        vec![
            FaWord {
                utterance_index: UtteranceIdx::new(0),
                utterance_word_index: WordIdx::new(0),
                text: "I".into(),
            },
            FaWord {
                utterance_index: UtteranceIdx::new(0),
                utterance_word_index: WordIdx::new(1),
                text: "went".into(),
            },
            FaWord {
                utterance_index: UtteranceIdx::new(0),
                utterance_word_index: WordIdx::new(2),
                text: "home".into(),
            },
        ],
        vec![UtteranceIdx::new(0)],
    )];

    let responses = vec![vec![
        WordTiming::fixture(42221, 42582),
        WordTiming::fixture(42582, 42782),
        WordTiming::fixture(42782, 42983),
    ]];

    let _ = apply_fa_results(
        &mut chat,
        &groups,
        &responses,
        WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
        true,
    );

    let utt = get_test_utterance(&mut chat, 0);
    let bullet = utt
        .main
        .content
        .bullet
        .as_ref()
        .and_then(talkbank_model::BulletState::as_parsed)
        .unwrap();
    assert_eq!(
        bullet.timing.start_ms, 37397,
        "Pipeline must preserve original bullet start (covers leading filler), got {}",
        bullet.timing.start_ms,
    );
    assert_eq!(
        bullet.timing.end_ms, 42983,
        "Pipeline must preserve original bullet end, got {}",
        bullet.timing.end_ms,
    );
}

/// Guards: Updating a revisable main bullet expands it to cover the observed inline word hull.
/// Kind: policy
/// Not a type: The relative geometry of the existing main bullet and the observed words is discovered in the parsed transcript.
/// State: Projects authored intervals onto words before running the compatibility update.
/// Concurrency: No external state or shared resources.
#[test]
fn test_update_utterance_bullet_expands_when_words_exceed_original() {
    let input = include_str!("../../../../../../test-fixtures/fa_pretimed_with_fillers.cha");
    let mut chat = parse_chat(input);
    let utt = get_test_utterance(&mut chat, 0);

    // Original bullet: 37397_42983
    // Simulate FA returning words that start before and end after the bullet
    let timings = vec![
        WordTiming::fixture(37000, 38000),
        WordTiming::fixture(38000, 43500),
        WordTiming::fixture(43500, 44000),
    ];
    project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
        ExistingWorBoundaryPolicy::RebuildFromEvidence,
    );
    update_utterance_bullet(utt);

    let bullet = utt
        .main
        .content
        .bullet
        .as_ref()
        .and_then(talkbank_model::BulletState::as_parsed)
        .unwrap();
    assert_eq!(
        bullet.timing.start_ms, 37000,
        "Bullet should expand to earlier word start, got {}",
        bullet.timing.start_ms,
    );
    assert_eq!(
        bullet.timing.end_ms, 44000,
        "Bullet should expand to later word end, got {}",
        bullet.timing.end_ms,
    );
}

/// Guards: A long stale lead is dropped when a rerun has direct word timing and no remaining filler coverage.
/// Kind: policy
/// Not a type: The duration of the lead is compared to the actual first timed word at runtime.
/// State: Uses an authored rerun with a prior word tier and exact fresh intervals.
/// Concurrency: Owns its full model and timing state.
#[test]
fn test_update_utterance_bullet_discards_large_stale_start_on_rerun_without_leading_filler() {
    let input = "\
@UTF8\n\
@Begin\n\
@Languages:\teng\n\
@Participants:\tPAR Participant\n\
@ID:\teng|test|PAR|||||Participant|||\n\
@Media:\ttest, audio\n\
*PAR:\thow did this happen ? \u{0015}2000_9970\u{0015}\n\
%wor:\thow did this happen ?\n\
@End\n\
";
    let mut chat = parse_chat(input);
    let utt = get_test_utterance(&mut chat, 0);

    let timings = vec![
        WordTiming::fixture(9443, 9643),
        WordTiming::fixture(9643, 9783),
        WordTiming::fixture(9783, 9970),
    ];
    project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
        ExistingWorBoundaryPolicy::RebuildFromEvidence,
    );
    update_utterance_bullet(utt);

    let bullet = utt
        .main
        .content
        .bullet
        .as_ref()
        .and_then(talkbank_model::BulletState::as_parsed)
        .unwrap();
    assert_eq!(
        bullet.timing.start_ms, 9443,
        "Large stale start with no untimed leading content must be replaced by first word start, got {}",
        bullet.timing.start_ms,
    );
    assert_eq!(
        bullet.timing.end_ms, 9970,
        "Bullet end should still reflect the last word end, got {}",
        bullet.timing.end_ms,
    );
}

/// Guards: A timed leading filler supplies its own boundary and cannot authorize an extra stale lead.
/// Kind: policy
/// Not a type: Whether the leading filler got a timing depends on the actual supplied answer.
/// State: An authored filler, prior word tier and concrete model intervals determine the revised main bullet.
/// Concurrency: Uses isolated parsed CHAT and no external inference.
#[test]
fn test_update_utterance_bullet_discards_large_stale_start_when_leading_filler_is_timed() {
    let input = "\
@UTF8\n\
@Begin\n\
@Languages:\teng\n\
@Participants:\tPAR Participant\n\
@ID:\teng|test|PAR|||||Participant|||\n\
@Media:\ttest, audio\n\
*PAR:\t&-uh you want me to talk as I'm going ? \u{0015}3480_10590\u{0015}\n\
%wor:\tuh you want me to talk as I'm going ?\n\
@End\n\
";
    let mut chat = parse_chat(input);
    let utt = get_test_utterance(&mut chat, 0);

    let timings = vec![
        WordTiming::fixture(8473, 8693),
        WordTiming::fixture(8693, 8813),
        WordTiming::fixture(8813, 8954),
        WordTiming::fixture(8954, 9074),
        WordTiming::fixture(9074, 9815),
        WordTiming::fixture(9815, 10136),
        WordTiming::fixture(10136, 10216),
        WordTiming::fixture(10216, 10437),
        WordTiming::fixture(10437, 10590),
    ];
    project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
        ExistingWorBoundaryPolicy::RebuildFromEvidence,
    );
    update_utterance_bullet(utt);

    let bullet = utt
        .main
        .content
        .bullet
        .as_ref()
        .and_then(talkbank_model::BulletState::as_parsed)
        .unwrap();
    assert_eq!(
        bullet.timing.start_ms, 8473,
        "Large stale start must snap to the timed leading filler, got {}",
        bullet.timing.start_ms,
    );
    assert_eq!(
        bullet.timing.end_ms, 10590,
        "Bullet end should still reflect the final word end, got {}",
        bullet.timing.end_ms,
    );
}
