//! Gap-healing postprocess pass: gap-bridging refusals, near-zero rebalancing, %wor clamping behavior.

use super::*;

/// Post-process one two-word utterance whose bullet runs 0 to 4000 ms.
///
/// The two tests below differ only in the timings they feed and the resolution
/// they claim, which is exactly the pair the code branches on, so everything
/// else is shared rather than written twice.
fn postprocess_two_words(
    timings: Vec<Option<WordTiming>>,
    policy: WordEndPolicy,
) -> Vec<Option<TimeSpan>> {
    let mut chat = parse_chat(&proof_chat("alpha beta . \u{0015}0_4000\u{0015}"));
    let utt = get_test_utterance(&mut chat, 0);
    project_fixture_timings(utt, &timings, policy, ExistingWorBoundaryPolicy::Preserve);

    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);
    collected
}

/// Guards: Gap healing preserves measured coverage on either side of an untimed spoken word, including at the utterance end.
/// Kind: transcript
/// Not a type: A model can return valid intervals on only part of a real sequence. Which CHAT words lack evidence depends on the actual projected reply.
/// State: Authored CHAT and sparse fixture answers exercise interior and trailing holes, untranscribed speech and an explicitly omitted word.
/// Concurrency: Each parsed utterance and its timing cursor belong to its fixture case.
#[test]
fn healing_does_not_assign_an_untimed_spoken_words_space_to_its_neighbour() {
    let mut mismatches = Vec::new();
    for (line, replies, policy, expected) in [
        (
            "alpha beta gamma . \u{15}0_800\u{15}",
            vec![
                WordTiming::fixture(100, 200),
                None,
                WordTiming::fixture(300, 450),
            ],
            WordEndPolicy::measured(WordGapHealing::Heal),
            vec![
                Some(TimeSpan::new(100, 200)),
                None,
                Some(TimeSpan::new(300, 450)),
            ],
        ),
        (
            "alpha beta . \u{15}0_800\u{15}",
            vec![WordTiming::fixture(100, 200), None],
            WordEndPolicy::onset_only(WordGapHealing::Heal),
            vec![Some(TimeSpan::new(100, 200)), None],
        ),
        (
            "alpha xxx gamma . \u{15}0_800\u{15}",
            vec![WordTiming::fixture(100, 200), WordTiming::fixture(300, 450)],
            WordEndPolicy::measured(WordGapHealing::Heal),
            vec![
                Some(TimeSpan::new(100, 200)),
                None,
                Some(TimeSpan::new(300, 450)),
            ],
        ),
        (
            "alpha 0beta gamma . \u{15}0_800\u{15}",
            vec![WordTiming::fixture(100, 200), WordTiming::fixture(300, 450)],
            WordEndPolicy::measured(WordGapHealing::Heal),
            vec![
                Some(TimeSpan::new(100, 300)),
                None,
                Some(TimeSpan::new(300, 450)),
            ],
        ),
    ] {
        let mut chat = parse_chat(&proof_chat(line));
        let utterance = get_test_utterance(&mut chat, 0);
        project_fixture_timings(
            utterance,
            &replies,
            policy,
            ExistingWorBoundaryPolicy::Preserve,
        );
        let mut written = Vec::new();
        postprocess::collect_word_timings(&utterance.main.content.content, &mut written);
        if written != expected {
            mismatches.push((line, written, expected));
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:#?}");
}

/// Guards: Final word write-back contains each healed endpoint inside its producing audio request.
/// Kind: transcript
/// Not a type: Two distinct model windows and the parsed bullet propose different limits at runtime.
/// State: An authored utterance and two matching bound model answers drive the actual projection.
/// Concurrency: Uses only owned fixture values.
#[test]
fn explicit_healing_cannot_escape_the_producing_request() {
    use crate::chat_ops::fa::coordinates::{FaWindow, FileMs, Ms, Recording};
    use crate::chat_ops::fa::origin::Origin;
    let recording = Recording::of_duration(Ms(5_000)).unwrap();
    let window = FaWindow::within(&recording, FileMs::new(0), FileMs::new(300)).unwrap();
    let mut chat = parse_chat(&proof_chat("alpha beta . \u{0015}0_4000\u{0015}"));
    let utt = get_test_utterance(&mut chat, 0);
    let timings = vec![
        Some(
            WordTiming::fixture(100, 200)
                .unwrap()
                .bind_request(window)
                .unwrap(),
        ),
        Some(
            WordTiming::new(
                600,
                800,
                Origin::FallbackDuration { assumed: Ms(200) },
                Origin::FallbackDuration { assumed: Ms(200) },
            )
            .unwrap()
            .bind_request(FaWindow::within(&recording, FileMs::new(500), FileMs::new(900)).unwrap())
            .unwrap(),
        ),
    ];
    let result = project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::onset_only(WordGapHealing::Heal),
        ExistingWorBoundaryPolicy::Preserve,
    );
    assert_eq!(result.dropped, DroppedWordTimings::default());
    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);
    assert_eq!(collected[0].as_ref().unwrap().end_ms, 300);
    assert_eq!(collected[1].as_ref().unwrap().end_ms, 900);
}

/// Guards: Healing a final compound filler retains the end bound from the request that supplied its final part.
/// Kind: transcript
/// Not a type: Which part supplies the final edge depends on the admitted intervals, and healing compares it with the input utterance bullet.
/// State: Parses an authored utterance and inspects its written word bullet. The request windows are model-free fixture values.
/// Concurrency: Uses a test-owned model with no process, environment, or shared mutable resource.
#[test]
fn compound_filler_healing_keeps_its_producing_end_bound() {
    use crate::chat_ops::fa::coordinates::{FaWindow, FileMs, Ms, Recording};
    let recording = Recording::of_duration(Ms(5_000)).unwrap();
    let first = FaWindow::within(&recording, FileMs::new(100), FileMs::new(300)).unwrap();
    let last = FaWindow::within(&recording, FileMs::new(300), FileMs::new(600)).unwrap();
    let mut chat = parse_chat(&proof_chat("&-you_know . \u{0015}0_4000\u{0015}"));
    let utt = get_test_utterance(&mut chat, 0);
    let timings = [
        WordTiming::fixture(120, 270).map(|timing| timing.bind_request(first).unwrap()),
        WordTiming::fixture(340, 540).map(|timing| timing.bind_request(last).unwrap()),
    ];
    let outcome = project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::onset_only(WordGapHealing::Heal),
        ExistingWorBoundaryPolicy::Preserve,
    );

    assert_eq!(outcome.dropped, DroppedWordTimings::default());
    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);
    assert_eq!(collected, vec![Some(TimeSpan::new(120, 600))]);
}

/// Guards: Rebalancing requires both the original shared boundary and the proposed move to lie within the producing requests.
/// Kind: transcript
/// Not a type: Request limits and model endpoints are runtime observations. A transient gap heal can create an apparent adjacency even when only the proposed destination fits.
/// State: A parsed authored utterance receives two real request-bound fixture answers and runs the normal healing and rebalance passes.
/// Concurrency: Each case owns its parsed CHAT and request evidence.
#[test]
fn shared_boundary_repair_checks_the_original_boundary_and_its_destination() {
    use crate::chat_ops::fa::coordinates::{FaWindow, FileMs, Ms, Recording};
    let recording = Recording::of_duration(Ms(1200)).unwrap();
    for (left_limit, right_floor, measured, expected, observed) in [
        (
            500,
            500,
            [(480, 500), (500, 900)],
            [(480, 500), (500, 900)],
            4,
        ),
        (
            500,
            500,
            [(100, 500), (500, 520)],
            [(100, 500), (500, 520)],
            4,
        ),
        // The next onset creates a transient touch at 600, past the left
        // request's limit. The proposed shared boundary at 580 lies within
        // both windows, but that cannot establish the old adjacency.
        (
            590,
            500,
            [(100, 480), (600, 620)],
            [(100, 590), (600, 620)],
            3,
        ),
        // The same measurements can rebalance if both windows admit the
        // original touch at 600 and the proposed boundary at 580.
        (
            650,
            500,
            [(100, 480), (600, 620)],
            [(100, 580), (580, 620)],
            2,
        ),
    ] {
        let left = FaWindow::within(&recording, FileMs::new(0), FileMs::new(left_limit)).unwrap();
        let right =
            FaWindow::within(&recording, FileMs::new(right_floor), FileMs::new(1000)).unwrap();
        let mut chat = parse_chat(&proof_chat("alpha beta ."));
        let utterance = get_test_utterance(&mut chat, 0);
        let model: Vec<_> = measured
            .into_iter()
            .zip([left, right])
            .map(|((start, end), window)| {
                WordTiming::fixture(start, end).map(|timing| timing.bind_request(window).unwrap())
            })
            .collect();
        let outcome = project_fixture_timings(
            utterance,
            &model,
            WordEndPolicy::measured(WordGapHealing::Heal),
            ExistingWorBoundaryPolicy::Preserve,
        );

        let mut written = Vec::new();
        postprocess::collect_word_timings(&utterance.main.content.content, &mut written);
        let expected = expected.map(|(start, end)| Some(TimeSpan::new(start, end)));
        assert_eq!(written, expected, "left request ends at {left_limit}");
        assert_eq!(outcome.provenance.observed, observed);
    }
}

/// A word is never healed backwards into a neighbour that precedes it.
///
/// Gap healing sets a word's end to the NEXT word's start. When a response is
/// non-monotonic, that start can be EARLIER than the word being healed, and
/// the gate above it cannot notice: `gap_ms` is computed with `saturating_sub`,
/// so a backwards neighbour yields a gap of zero, which is the most plausible
/// gap there is.
///
/// The result was a span running end-before-start, which reads as duration
/// zero everywhere downstream and reached the AST on any first-time alignment,
/// since the clamp that would have dropped it runs only when an authoritative
/// bullet and an existing `%wor` tier are both present. `WordTiming` refuses to
/// exist that way, so the heal declines and the measured span survives.
/// Guards: An earlier next onset leaves the current word's positive span in place.
/// Kind: policy
/// Not a type: Both individual model intervals are positive even though their onset order prevents healing.
/// State: The fixture writes the two intervals onto an owned utterance under explicit gap healing.
/// Concurrency: No shared state or external resources.
#[test]
fn a_word_is_not_healed_backwards_into_an_earlier_neighbour() {
    let collected = postprocess_two_words(
        vec![
            WordTiming::fixture(2_000, 3_000),
            // Begins before its predecessor ends: what a mistracked or
            // wrong-window response produces.
            WordTiming::fixture(1_000, 1_500),
        ],
        WordEndPolicy::measured(WordGapHealing::Heal),
    );

    assert_eq!(
        collected[0],
        Some(TimeSpan::new(2_000, 3_000)),
        "the first word must keep its measured extent rather than be given an \
         end that precedes its own start"
    );
}

/// Guards: Only an onset-only final word may extend to a retained source bullet.
/// Kind: policy
/// Not a type: Both input intervals have positive extent, but the origin of the last end determines whether it may be replaced.
/// State: The same authored utterance and model intervals exercise both word-end policies through projection.
/// Concurrency: Each case owns its CHAT and timing values.
#[test]
fn final_word_uses_a_retained_bullet_only_for_onset_only_alignment() {
    for (policy, expected_end) in [
        (WordEndPolicy::onset_only(WordGapHealing::Heal), 4_000),
        (WordEndPolicy::measured(WordGapHealing::Heal), 2_500),
    ] {
        let collected = postprocess_two_words(
            vec![
                WordTiming::fixture(1_000, 2_000),
                WordTiming::fixture(2_000, 2_500),
            ],
            policy,
        );
        assert_eq!(collected[1], Some(TimeSpan::new(2_000, expected_end)));
    }
}

/// Guards: A long internal pause remains visible between valid lexical model intervals.
/// Kind: policy
/// Not a type: Gap length is measured from an actual pair of intervals and compared to the healing policy.
/// State: Uses a parsed sentence and model-free word timings to inspect the written endpoints.
/// Concurrency: No effects outside the test-owned document.
#[test]
fn test_postprocess_continuous_does_not_extend_word_across_one_second_internal_gap() {
    let input = "\
@UTF8\n\
@Begin\n\
@Languages:\teng\n\
@Participants:\tCHI Target_Child\n\
@ID:\teng|test|CHI|||||Target_Child|||\n\
@Media:\ttest, audio\n\
*CHI:\tsorry keep going . \u{0015}4130_5860\u{0015}\n\
@End\n\
";
    let mut chat = parse_chat(input);
    let utt = get_test_utterance(&mut chat, 0);

    let timings = vec![
        WordTiming::fixture(4265, 4465),
        WordTiming::fixture(5548, 5668),
        WordTiming::fixture(5688, 5908),
    ];
    let dropped = project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::Heal),
        ExistingWorBoundaryPolicy::Preserve,
    )
    .dropped;
    assert_eq!(dropped, DroppedWordTimings::default());

    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);

    assert_eq!(
        collected[0],
        Some(TimeSpan::new(4265, 4465)),
        "gap healing must not stretch sorry across a one-second internal gap before keep"
    );
    assert_eq!(
        collected[1],
        Some(TimeSpan::new(5548, 5688)),
        "keep should retain its original pre-injection span"
    );
    assert_eq!(
        collected[2],
        Some(TimeSpan::new(5688, 5908)),
        "going should retain its original non-zero duration"
    );
}

/// Guards: Merging split filler tokens retains their own envelope when followed by a gap.
/// Kind: transcript
/// Not a type: Positive model parts can merge beside a later nonoverlapping word. The exact written envelope depends on both parts.
/// State: Authored CHAT with a compound filler and concrete model intervals through the normal projection.
/// Concurrency: Uses one isolated document and no worker.
#[test]
fn test_postprocess_continuous_does_not_extend_compound_filler_across_following_gap() {
    let mut chat = parse_chat(&proof_chat(
        "+\" &-you_know that's not gonna happen . \u{0015}3287_5860\u{0015}",
    ));
    let utt = get_test_utterance(&mut chat, 0);

    // Trace from align-regression-022: FA aligns the compound filler as
    // separate "you" / "know" words, injection merges them back into one CHAT
    // token, and continuous mode must not then stretch that merged filler
    // forward into the next lexical word.
    let timings = vec![
        WordTiming::fixture(3664, 3744),
        WordTiming::fixture(4446, 4646),
        WordTiming::fixture(5027, 5247),
        WordTiming::fixture(5288, 5428),
        WordTiming::fixture(5448, 5588),
        WordTiming::fixture(5689, 5949),
    ];
    let dropped = project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::Heal),
        ExistingWorBoundaryPolicy::Preserve,
    )
    .dropped;
    assert_eq!(dropped, DroppedWordTimings::default());

    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);

    assert_eq!(
        collected[0],
        Some(TimeSpan::new(3664, 4646)),
        "gap healing must not stretch merged compound filler timing into the following word gap"
    );
    assert_eq!(
        collected[1],
        Some(TimeSpan::new(5027, 5288)),
        "that's should retain its original pre-injection span"
    );
}

/// Guards: A healthy lexical word retains its measured end before a separated filler.
/// Kind: policy
/// Not a type: Runtime word roles and the measured duration decide whether the special lexical-to-filler bridge is allowed.
/// State: Parses a local lexical-plus-filler fixture and projects fixed model times.
/// Concurrency: Operates only on test-owned values.
#[test]
fn test_postprocess_continuous_does_not_extend_lexical_word_across_following_filler_gap() {
    let mut chat = parse_chat(&proof_chat("he seems &-um tired ."));
    let utt = get_test_utterance(&mut chat, 0);

    // Trace from align-regression-026: raw FA gives "seems" a normal span, then
    // continuous mode stretches it forward across the gap before a timed filler
    // word, making "seems" dominate the utterance.
    let timings = vec![
        WordTiming::fixture(3383, 3464),
        WordTiming::fixture(3624, 4045),
        WordTiming::fixture(4527, 4687),
        WordTiming::fixture(4868, 5409),
    ];
    let dropped = project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::Heal),
        ExistingWorBoundaryPolicy::Preserve,
    )
    .dropped;
    assert_eq!(dropped, DroppedWordTimings::default());

    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);

    assert_eq!(
        collected[1],
        Some(TimeSpan::new(3624, 4045)),
        "gap healing must not stretch a lexical word across the following filler gap"
    );
    assert_eq!(
        collected[2],
        Some(TimeSpan::new(4527, 4868)),
        "the filler may still extend to the following lexical word"
    );
}

/// Guards: Gap healing preserves a filler whose proposed extension would dominate the utterance.
/// Kind: policy
/// Not a type: The proportion compares runtime word timing and the actual utterance length.
/// State: A parsed filler-plus-lexical utterance carries authored model durations.
/// Concurrency: No model, files or shared resources.
#[test]
fn test_postprocess_continuous_does_not_extend_filler_across_gap_when_it_would_dominate_utterance()
{
    let mut chat = parse_chat(&proof_chat(
        "and &-um so , she goes to the ball . \u{0015}12990_15730\u{0015}",
    ));
    let utt = get_test_utterance(&mut chat, 0);

    // Trace from align-regression-031: raw FA gives "um" a modest filler span,
    // then continuous mode stretches it across an internal silence up to "so",
    // making the filler dominate the short utterance. Keep the filler's own span
    // instead of smoothing it into a dominant token.
    let timings = vec![
        WordTiming::fixture(12976, 13496),
        WordTiming::fixture(13597, 13997),
        WordTiming::fixture(14878, 14978),
        WordTiming::fixture(15139, 15219),
        WordTiming::fixture(15259, 15419),
        WordTiming::fixture(15419, 15479),
        WordTiming::fixture(15499, 15579),
        WordTiming::fixture(15599, 15759),
    ];
    let dropped = project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::Heal),
        ExistingWorBoundaryPolicy::Preserve,
    )
    .dropped;
    assert_eq!(dropped, DroppedWordTimings::default());

    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);

    assert_eq!(
        collected[1],
        Some(TimeSpan::new(13597, 13997)),
        "gap healing must not stretch a filler across a gap when the bridged filler span would dominate the utterance"
    );
    assert_eq!(
        collected[2],
        Some(TimeSpan::new(14878, 15139)),
        "the following lexical word may still extend to the next lexical boundary"
    );
}

/// Guards: A short lexical interval may reach the following filler without crossing its start or dominating the utterance.
/// Kind: policy
/// Not a type: The words' actual geometry determines whether the bridge is useful and within the proportion limit.
/// State: A parsed utterance and fixed model intervals produce observable inline bullets.
/// Concurrency: The fixture is isolated and model-free.
#[test]
fn test_postprocess_continuous_heals_near_zero_lexical_word_before_filler_when_not_dominant() {
    let mut chat = parse_chat(&proof_chat(
        "and I &-um put more butter in to make sure it gets nice and brown . \u{0015}4280_9540\u{0015}",
    ));
    let utt = get_test_utterance(&mut chat, 0);

    // Trace from align-regression-027: raw FA leaves "I" at 20 ms before a
    // timed filler gap. Gap healing should heal that near-zero lexical word
    // when extending it to the filler start still keeps the word well below the
    // dominance threshold for the utterance.
    let timings = vec![
        WordTiming::fixture(4281, 4521),
        WordTiming::fixture(5022, 5042),
        WordTiming::fixture(6383, 6443),
        WordTiming::fixture(7123, 7263),
        WordTiming::fixture(7283, 7423),
        WordTiming::fixture(7444, 7684),
        WordTiming::fixture(7744, 7844),
        WordTiming::fixture(7904, 7984),
        WordTiming::fixture(8064, 8224),
        WordTiming::fixture(8244, 8404),
        WordTiming::fixture(8604, 8724),
        WordTiming::fixture(8925, 9125),
        WordTiming::fixture(9165, 9365),
        WordTiming::fixture(9385, 9465),
        WordTiming::fixture(9485, 9785),
    ];
    let dropped = project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::Heal),
        ExistingWorBoundaryPolicy::Preserve,
    )
    .dropped;
    assert_eq!(dropped, DroppedWordTimings::default());

    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);

    assert_eq!(
        collected[1],
        Some(TimeSpan::new(5022, 6383)),
        "continuous mode should heal a near-zero lexical word by extending it to the following filler start when that bridge is not dominant"
    );
    assert_eq!(
        collected[2],
        Some(TimeSpan::new(6383, 7123)),
        "the filler should still extend to the following lexical word"
    );
}

/// Guards: A touching filler can donate just enough duration to heal a short lexical neighbour while retaining the rest.
/// Kind: policy
/// Not a type: Numeric adjacency, recipient length and donor capacity are runtime policy inputs.
/// State: Uses authored lexical and filler slots with exact synthetic durations and observes the shared boundary.
/// Concurrency: Owns its transcript and has no effects beyond projection.
#[test]
fn test_postprocess_continuous_rebalances_near_zero_lexical_word_from_following_filler_span() {
    let mut chat = parse_chat(&proof_chat(
        "I'm not sure if that's a [/] &-um a boat that's &-like flipped up on the top of the car . \u{0015}4360_8520\u{0015}",
    ));
    let utt = get_test_utterance(&mut chat, 0);

    // Trace from align-regression-028: raw FA already lands the first lexical
    // "a" exactly on the filler boundary at only 20 ms, while continuous mode
    // stretches the following filler forward into a much larger span. The
    // lexical word should reclaim enough time from that filler span to avoid a
    // near-zero collapse.
    let timings = vec![
        WordTiming::fixture(4323, 4403),
        WordTiming::fixture(4443, 4563),
        WordTiming::fixture(4603, 4764),
        WordTiming::fixture(4764, 4804),
        WordTiming::fixture(4824, 5004),
        WordTiming::fixture(5224, 5244),
        WordTiming::fixture(5244, 5284),
        WordTiming::fixture(5565, 5585),
        WordTiming::fixture(5805, 6105),
        WordTiming::fixture(6266, 6506),
        WordTiming::fixture(6807, 7027),
        WordTiming::fixture(7087, 7347),
        WordTiming::fixture(7387, 7488),
        WordTiming::fixture(7708, 7788),
        WordTiming::fixture(7848, 7908),
        WordTiming::fixture(7988, 8189),
        WordTiming::fixture(8229, 8289),
        WordTiming::fixture(8309, 8389),
        WordTiming::fixture(8429, 8689),
    ];
    let dropped = project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::Heal),
        ExistingWorBoundaryPolicy::Preserve,
    )
    .dropped;
    assert_eq!(dropped, DroppedWordTimings::default());

    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);

    assert_eq!(
        collected[5],
        Some(TimeSpan::new(5224, 5264)),
        "continuous mode should let a collapsed lexical word reclaim the minimum 40 ms from the following filler span"
    );
    assert_eq!(
        collected[6],
        Some(TimeSpan::new(5264, 5565)),
        "the filler should keep the rest of its expanded span after lending 20 ms back to the lexical word"
    );
}

/// Guards: The following lexical word can donate duration when ordinary healing leaves its predecessor short.
/// Kind: policy
/// Not a type: The resulting common boundary is computed from two admitted model intervals.
/// State: A parsed lexical utterance and authored durations exercise the two real word writes.
/// Concurrency: Owns all input and output state.
#[test]
fn test_postprocess_continuous_rebalances_near_zero_lexical_word_from_following_lexical_span() {
    let mut chat = parse_chat(&proof_chat(
        "and then I will put a thin layer of horseradish on one of the pieces , a thin layer of a Thousand Island dressing on the same piece . \u{0015}5310_14570\u{0015}",
    ));
    let utt = get_test_utterance(&mut chat, 0);

    // Trace from align-regression-029: raw FA already leaves the second-clause
    // determiner "a" at 20 ms directly against the following lexical word
    // "Thousand". Gap healing should rebalance that shared boundary so the
    // near-zero lexical word reaches the minimum duration floor instead of being
    // preserved as an implausible sliver.
    let timings = vec![
        WordTiming::fixture(5381, 5501),
        WordTiming::fixture(5582, 5822),
        WordTiming::fixture(6202, 6222),
        WordTiming::fixture(6282, 6502),
        WordTiming::fixture(6842, 7082),
        WordTiming::fixture(7303, 7323),
        WordTiming::fixture(7623, 7823),
        WordTiming::fixture(7863, 8083),
        WordTiming::fixture(8103, 8143),
        WordTiming::fixture(8203, 8803),
        WordTiming::fixture(9284, 9364),
        WordTiming::fixture(9464, 9564),
        WordTiming::fixture(9584, 9624),
        WordTiming::fixture(9644, 9724),
        WordTiming::fixture(9784, 10264),
        WordTiming::fixture(10945, 10965),
        WordTiming::fixture(11405, 11585),
        WordTiming::fixture(11645, 11845),
        WordTiming::fixture(11865, 11925),
        WordTiming::fixture(11925, 11945),
        WordTiming::fixture(11945, 12305),
        WordTiming::fixture(12385, 12545),
        WordTiming::fixture(12565, 12926),
        WordTiming::fixture(13486, 13706),
        WordTiming::fixture(13786, 13886),
        WordTiming::fixture(13966, 14226),
        WordTiming::fixture(14266, 14687),
    ];
    let dropped = project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::Heal),
        ExistingWorBoundaryPolicy::Preserve,
    )
    .dropped;
    assert_eq!(dropped, DroppedWordTimings::default());

    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);

    assert_eq!(
        collected[19],
        Some(TimeSpan::new(11925, 11965)),
        "continuous mode should let a collapsed lexical word reclaim the minimum 40 ms from the following lexical span"
    );
    assert_eq!(
        collected[20],
        Some(TimeSpan::new(11965, 12385)),
        "the following lexical word should keep the rest of its span after lending 20 ms back to the collapsed word"
    );
}

/// Guards: A preceding filler can donate duration by moving its end and the lexical word's start together.
/// Kind: policy
/// Not a type: The editable pair has to meet at runtime, and the amount borrowed depends on the admitted extents.
/// State: An owned transcript with fixed timings exercises the reverse direction of an allowed donation.
/// Concurrency: No external effects or shared state.
#[test]
fn test_postprocess_continuous_rebalances_near_zero_lexical_word_from_preceding_filler_span() {
    let mut chat = parse_chat(&proof_chat(
        "and &-um I first let it cool a little bit . \u{0015}10510_14824\u{0015}",
    ));
    let utt = get_test_utterance(&mut chat, 0);

    // Trace from align-regression-030: raw FA leaves "I" at 20 ms after a
    // leading filler, and continuous mode expands that filler right up to the
    // collapsed lexical word. The lexical word should reclaim enough time back
    // from the preceding filler span to reach the minimum duration floor.
    let timings = vec![
        WordTiming::fixture(10503, 10883),
        WordTiming::fixture(11063, 11303),
        WordTiming::fixture(11903, 11923),
        WordTiming::fixture(13184, 13584),
        WordTiming::fixture(13984, 14124),
        WordTiming::fixture(14124, 14164),
        WordTiming::fixture(14204, 14444),
        WordTiming::fixture(14504, 14524),
        WordTiming::fixture(14524, 14724),
        WordTiming::fixture(14744, 14824),
    ];
    let dropped = project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::Heal),
        ExistingWorBoundaryPolicy::Preserve,
    )
    .dropped;
    assert_eq!(dropped, DroppedWordTimings::default());

    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);

    assert_eq!(
        collected[1],
        Some(TimeSpan::new(11063, 11883)),
        "continuous mode should let the preceding filler lend 20 ms back to a collapsed lexical word"
    );
    assert_eq!(
        collected[2],
        Some(TimeSpan::new(11883, 11923)),
        "the collapsed lexical word should reclaim enough duration from the preceding filler span to reach the 40 ms floor"
    );
}

/// Guards: A small allowed final overrun retains the usable word instead of truncating it to a near-zero tail.
/// Kind: policy
/// Not a type: The retained source bullet and model end can disagree by a runtime amount that is eligible for the compatibility exception.
/// State: Parses authored prior timing and writes the final word from an exact model response.
/// Concurrency: Works only on test-owned CHAT and fake timing values.
#[test]
fn test_postprocess_with_existing_wor_does_not_clamp_final_word_to_near_zero_duration() {
    let input = "\
@UTF8\n\
@Begin\n\
@Languages:\teng\n\
@Participants:\tCHI Target_Child\n\
@ID:\teng|test|CHI|||||Target_Child|||\n\
@Media:\ttest, audio\n\
*CHI:\talpha beta gamma delta . \u{0015}0_1000\u{0015}\n\
%wor:\talpha \u{0015}100_200\u{0015} beta \u{0015}200_300\u{0015} gamma \u{0015}300_400\u{0015} delta \u{0015}400_500\u{0015} .\n\
@End\n\
";
    let mut chat = parse_chat(input);
    let utt = get_test_utterance(&mut chat, 0);

    let timings = vec![
        WordTiming::fixture(100, 300),
        WordTiming::fixture(300, 500),
        WordTiming::fixture(500, 700),
        WordTiming::fixture(940, 1200),
    ];
    let dropped = project_fixture_timings(
        utt,
        &timings,
        WordEndPolicy::measured(WordGapHealing::Heal),
        ExistingWorBoundaryPolicy::Preserve,
    )
    .dropped;
    assert_eq!(dropped, DroppedWordTimings::default());
    update_utterance_bullet(utt);

    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);

    assert_eq!(
        collected[3],
        Some(TimeSpan::new(940, 1200)),
        "a rerun with existing %wor must keep the worker's final-word duration when clamping would collapse it to a near-zero tail"
    );
    let bullet = utt
        .main
        .content
        .bullet
        .as_ref()
        .and_then(talkbank_model::BulletState::as_parsed)
        .expect("bullet should remain");
    assert_eq!(
        bullet.timing.end_ms, 1200,
        "utterance bullet end should expand to the healed final word end"
    );
}

/// Guards: Rebuilding rejects stale outer coverage as a clamp and derives the main bullet from the intact model intervals.
/// Kind: transcript
/// Not a type: The input tier is structurally valid even though its start conflicts with the new timing.
/// State: Two model timings and prior CHAT flow through actual word and main-bullet projection.
/// Concurrency: Uses an isolated parsed document and no audio or inference.
#[test]
fn rebuild_policy_keeps_fresh_measurement_before_prior_wor_boundary() {
    let input = "\
@UTF8\n\
@Begin\n\
@Languages:\teng\n\
@Participants:\tCHI Target_Child\n\
@ID:\teng|test|CHI|||||Target_Child|||\n\
@Media:\ttest, audio\n\
*CHI:\tfrog where . \u{0015}30215_33959\u{0015}\n\
%wor:\tfrog \u{0015}32193_32553\u{0015} where \u{0015}32553_32914\u{0015} .\n\
@End\n\
";
    let mut chat = parse_chat(input);
    let utt = get_test_utterance(&mut chat, 0);
    let timings = vec![
        WordTiming::fixture(29427, 30089),
        WordTiming::fixture(30129, 30669),
    ];
    let outcome = postprocess::ProjectedUtterance::from_model(
        utt,
        &mut injection::TimingCursor::new(timings),
        main_bullets::GivenMutability::Revisable,
    )
    .finish(
        WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
        ExistingWorBoundaryPolicy::RebuildFromEvidence,
    );
    assert_eq!(outcome.dropped, DroppedWordTimings::default());
    let mut collected = Vec::new();
    postprocess::collect_word_timings(&utt.main.content.content, &mut collected);
    assert_eq!(
        collected,
        vec![
            Some(TimeSpan::new(29427, 30089)),
            Some(TimeSpan::new(30129, 30669)),
        ]
    );
    assert_eq!(
        utt.main
            .content
            .bullet
            .as_ref()
            .and_then(talkbank_model::BulletState::as_parsed)
            .map(|bullet| (bullet.timing.start_ms, bullet.timing.end_ms)),
        Some((29427, 30669))
    );
}

/// Guards: Compatibility clamping uses a retained source bullet only when a prior word tier corroborates the rerun shape.
/// Kind: transcript
/// Not a type: Runtime source and tier admission select clamping. The exact clipped interval and two withdrawn intervals depend on the supplied geometry.
/// State: Owns parsed CHAT with or without its submitted word tier and the same three model-free timings.
/// Concurrency: Every case owns its edited transcript and has no external or shared resources.
#[test]
fn only_retained_source_boundaries_with_wor_can_clamp_fresh_timings() {
    use talkbank_model::model::BulletSource;

    let main = "alpha beta gamma . \u{15}100_250\u{15}";
    let first = proof_chat(main);
    let rerun = first.replace(
        "@End",
        "%wor:\talpha \u{15}100_150\u{15} beta \u{15}150_200\u{15} gamma \u{15}200_250\u{15} .\n@End",
    );
    let model = [
        WordTiming::fixture(125, 300),
        WordTiming::fixture(300, 700),
        WordTiming::fixture(700, 950),
    ];
    let full = [
        Some(TimeSpan::new(125, 300)),
        Some(TimeSpan::new(300, 700)),
        Some(TimeSpan::new(700, 950)),
    ];
    let clipped = [Some(TimeSpan::new(125, 250)), None, None];
    for (input, source, expected, dropped) in [
        (&first, BulletSource::Authoritative, full, 0),
        (&rerun, BulletSource::Utr, full, 0),
        (&rerun, BulletSource::Authoritative, clipped, 2),
    ] {
        let mut chat = parse_chat(input);
        let utterance = get_test_utterance(&mut chat, 0);
        utterance
            .edit_tiers()
            .main
            .content
            .bullet
            .as_mut()
            .and_then(talkbank_model::BulletState::as_parsed_mut)
            .unwrap()
            .source = source.clone();
        let outcome = project_fixture_timings(
            utterance,
            &model,
            WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
            ExistingWorBoundaryPolicy::Preserve,
        );
        let mut written = Vec::new();
        postprocess::collect_word_timings(&utterance.main.content.content, &mut written);
        assert_eq!(written, expected, "{source:?}");
        assert_eq!(outcome.dropped.clamped_to_utterance_boundary, dropped);
    }
}
