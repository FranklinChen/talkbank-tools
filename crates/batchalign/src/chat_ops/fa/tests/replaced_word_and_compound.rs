//! `ReplacedWord` extraction/injection cursor accounting and compound-filler underscore-splitting tests.

#![allow(unused_imports, dead_code)]

use super::*;

use talkbank_model::UtteranceIdx;
use talkbank_model::model::{Line, UtteranceContent, WriteChat};
use talkbank_parser::TreeSitterParser;

/// A compound filler is sent to the FA engine as its parts, in place and in
/// order, while a plain filler and ordinary words go as they are.
///
/// Guards: `&-you_know` reaches forced alignment as `you` then `know`, never
///   the single token `you_know` that an acoustic model cannot match, and the
///   words around it keep their positions.
/// Kind: policy
/// Not a type: the underscore split is a rule over the text of a filler word
///   (`model_word_parts`); extraction and injection already share that one
///   helper, so what remains is the rule's output on real CHAT.
/// State: none
/// Concurrency: none
#[test]
fn compound_filler_extracted_as_separate_words_for_fa() {
    assert_eq!(
        collect_proof_fa_words("&-you_know I see &-um a boy ."),
        ["you", "know", "I", "see", "um", "a", "boy"]
    );
}

/// Guards: The projected compound word reports its original measured envelope and the duration-weighted contribution of each model score.
/// Kind: policy
/// Not a type: The numeric score and envelope depend on both actual model intervals and scores.
/// State: Two unequal-length scored token answers reach the projection for one parsed CHAT filler.
/// Concurrency: Uses no external state.
#[test]
fn compound_filler_merges_part_scores_by_aligned_duration() {
    let low = ModelAlignmentScore::try_from_f64(0.4).unwrap();
    let high = ModelAlignmentScore::try_from_f64(0.8).unwrap();
    let timings = vec![
        WordTiming::fixture(100, 200).map(|timing| timing.with_model_score(low)),
        WordTiming::fixture(200, 500).map(|timing| timing.with_model_score(high)),
    ];
    let mut chat = parse_chat(&proof_chat("&-you_know ."));
    let utterance = get_test_utterance(&mut chat, 0);
    use crate::chat_ops::fa::injection::{TimingCursor, project_timing_for_word};
    let mut cursor = TimingCursor::new(timings);
    let mut projected = None;
    extraction::walk_wor_units(&utterance.main.content.content, &mut |word| {
        projected = project_timing_for_word(word, &mut cursor);
    });
    let merged = projected.expect("merged timing");

    assert_eq!(merged.start_ms, 100);
    assert_eq!(merged.end_ms, 500);
    assert_eq!(
        merged
            .model_score()
            .expect("duration-weighted score")
            .millionths(),
        700_000
    );
}

#[test]
fn test_fa_extraction_replaced_word_uses_original() {
    // "foo [: bar baz] qux ." → extraction should see [foo, qux], NOT [bar, baz, qux]
    let chat = parse_chat(&proof_chat("foo [: bar baz] qux ."));
    let utt = get_utterance(&chat, 0);
    let fa_words = {
        let mut v = Vec::new();
        extraction::collect_fa_words(&utt.main.content.content, &mut v);
        v
    };
    assert_eq!(
        fa_words,
        vec!["foo", "qux"],
        "extraction should use original replaced word (foo), not replacements (bar baz)"
    );
}

/// Guards: Projecting a replacement consumes only the spoken original, leaving the next utterance's exact intervals aligned to their words.
/// Kind: transcript
/// Not a type: Authored CHAT replacements can contain several lexical words, which must never shift intervals in the written neighbouring utterance.
/// State: Parses a two-utterance transcript and writes the second word tier after projecting one real group cursor.
/// Concurrency: Owns the source and all timings within the test.
#[test]
fn test_fa_injection_cursor_stays_in_sync_across_utterance_boundary_with_replaced_word() {
    // FA group: [utt0: "a [: x y] .", utt1: "hello world ."]
    // Extraction (new): [a, hello, world] = 3 words (original for utt0)
    // FA returns 3 timings.
    // Old injection for utt0 consumed 2 (x, y) + 0 for 'a' = 2 slots,
    // leaving hello at slot 2 (T_world) and world at slot 3 (None).
    // Fixed injection for utt0 consumes 1 (a) = 1 slot → hello at slot 1, world at slot 2.
    let timings = vec![
        WordTiming::fixture(100, 200), // slot 0: a
        WordTiming::fixture(300, 500), // slot 1: hello
        WordTiming::fixture(600, 900), // slot 2: world
    ];

    // Build a two-utterance chat file
    let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n@ID:\teng|test|CHI|||||Target_Child|||\n*CHI:\ta [: x y] .\n*CHI:\thello world .\n@End\n".to_string();
    let mut chat = parse_chat(&chat_text);

    use crate::chat_ops::fa::injection::TimingCursor;
    use crate::chat_ops::fa::postprocess::ProjectedUtterance;
    let mut cursor = TimingCursor::new(timings);
    for index in 0..2 {
        ProjectedUtterance::from_model(
            get_test_utterance(&mut chat, index),
            &mut cursor,
            main_bullets::GivenMutability::ReadOnly,
        )
        .finish(
            WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
            ExistingWorBoundaryPolicy::Preserve,
        );
    }

    // Generate %wor for utt1 and verify hello/world timings are correct
    add_wor_tier(get_test_utterance(&mut chat, 1));
    let output = chat.unvalidated_text().into_unvalidated_string();
    assert!(
        output.contains("hello \u{15}300_500\u{15}"),
        "hello should have timing 300_500 (slot 1):\n{output}"
    );
    assert!(
        output.contains("world \u{15}600_900\u{15}"),
        "world should have timing 600_900 (slot 2):\n{output}"
    );
}
