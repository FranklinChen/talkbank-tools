//! Anchored-region boundary tests: synthetic transcripts through the public
//! injection entry point, including banded recovery and local budget refusal.

use super::*;
use batchalign_transform::dp_align::interleaving::{LocalInterleaving, SpeakerTurn};
use batchalign_transform::parse_source_with_parser;
use talkbank_model::{
    NullErrorSink,
    model::{FileStem, TranscriptName},
};
use talkbank_parser::TreeSitterParser;

/// One synthetic turn: speaker, its distinct alphabetic words, the span it
/// was "spoken" in, and whether the transcript carries that span as a bullet.
struct Turn {
    speaker: &'static str,
    words: Vec<String>,
    start_ms: u64,
    end_ms: u64,
    timed: bool,
}

/// A distinct, CHAT-valid lowercase word for each ordinal.
fn word(ordinal: usize) -> String {
    let letters = |mut n: usize| {
        let mut out = Vec::new();
        for _ in 0..3 {
            out.push(b'a' + (n % 26) as u8);
            n /= 26;
        }
        String::from_utf8(out).expect("ascii")
    };
    format!("ka{}", letters(ordinal))
}

/// Alternating two-speaker turns of three words, one second apart.
/// `timed(index)` says which turns the transcript bullets.
fn dialogue(turns: usize, timed: impl Fn(usize) -> bool) -> Vec<Turn> {
    (0..turns)
        .map(|index| Turn {
            speaker: if index % 2 == 0 { "PAR" } else { "INV" },
            words: (0..3).map(|j| word(index * 3 + j)).collect(),
            start_ms: index as u64 * 1_000,
            end_ms: index as u64 * 1_000 + 900,
            timed: timed(index),
        })
        .collect()
}

fn chat(turns: &[Turn]) -> ChatFile {
    // A transcript with no bullet declares its media unlinked (E544).
    let linkage = if turns.iter().any(|turn| turn.timed) {
        ""
    } else {
        ", unlinked"
    };
    let mut text = format!(
        "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant, INV Investigator\n\
         @ID:\teng|test|PAR|||||Participant|||\n@ID:\teng|test|INV|||||Investigator|||\n\
         @Media:\tinput, audio{linkage}\n",
    );
    for turn in turns {
        text.push_str(&format!("*{}:\t{} .", turn.speaker, turn.words.join(" ")));
        if turn.timed {
            text.push_str(&format!(" \u{15}{}_{}\u{15}", turn.start_ms, turn.end_ms));
        }
        text.push('\n');
    }
    text.push_str("@End\n");
    let parser = TreeSitterParser::new().expect("parser");
    parse_source_with_parser(&parser, &text)
        .admit(
            TranscriptName::Named(
                FileStem::from_path(std::path::Path::new("input.cha")).expect("name"),
            ),
            &NullErrorSink,
        )
        .expect("synthetic CHAT admission")
        .into_valid_file()
        .into_unchecked()
}

/// Every word heard where it was spoken, 300 ms apart inside its turn.
fn heard(turns: &[Turn]) -> Vec<AsrTimingToken> {
    turns
        .iter()
        .flat_map(|turn| {
            turn.words
                .iter()
                .enumerate()
                .map(|(j, text)| AsrTimingToken {
                    text: text.clone(),
                    start_ms: turn.start_ms + j as u64 * 300,
                    end_ms: turn.start_ms + j as u64 * 300 + 250,
                })
        })
        .collect()
}

fn bullets(chat: &ChatFile) -> Vec<Option<(u64, u64)>> {
    chat.lines()
        .iter()
        .filter_map(|line| match line {
            Line::Utterance(utterance) => Some(
                utterance
                    .main
                    .content
                    .bullet
                    .as_ref()
                    .and_then(talkbank_model::BulletState::as_parsed)
                    .map(|bullet| (bullet.timing.start_ms, bullet.timing.end_ms)),
            ),
            _ => None,
        })
        .collect()
}

/// One joint search over the whole file, without help from timing anchors.
fn whole_file_search_is_refused(turns: &[Turn], tokens: &[AsrTimingToken]) -> bool {
    let reference: Vec<String> = tokens.iter().map(|token| token.text.clone()).collect();
    let speaker_turns: Vec<_> = turns
        .iter()
        .map(|turn| SpeakerTurn::new(turn.speaker, &turn.words))
        .collect();
    LocalInterleaving::observe(&speaker_turns, &reference, MatchMode::CaseInsensitive).is_err()
}

fn long_turns(timed: impl Fn(usize) -> bool) -> Vec<Turn> {
    let mut turns = dialogue(280, timed);
    for (index, turn) in turns.iter_mut().enumerate() {
        turn.words = (0..10).map(|j| word(index * 10 + j)).collect();
        turn.start_ms = index as u64 * 4_000;
        turn.end_ms = turn.start_ms + 3_000;
    }
    turns
}

/// The retained 2,800-word control, also exercised through the owned task.
pub fn long_turn_fixture(anchored: bool) -> (ChatFile, Vec<AsrTimingToken>) {
    let turns = long_turns(|index| anchored && index % 2 == 0);
    (chat(&turns), heard(&turns))
}

#[test]
fn long_turn_dialogue_recovers_with_and_without_anchors() {
    // Retained regression: the dense formulation refused all 280 turns.
    // An exact feasible-score band now fits without changing speaker order.
    let mut turns = long_turns(|_| false);
    let tokens = heard(&turns);
    let mut document = chat(&turns);
    let result = inject_spaced(&mut document, &tokens);
    assert_eq!((result.injected(), result.unmatched()), (280, 0));
    let UtrAlignmentEvidence::Global { plan } = result.alignment() else {
        panic!("global plan");
    };
    assert_eq!(plan.regions().len(), 1);
    assert!(
        !plan
            .utterances()
            .iter()
            .any(|evidence| matches!(evidence, UtrUtteranceAlignmentEvidence::Refused { .. }))
    );
    for (turn, bullet) in turns.iter().zip(bullets(&document)) {
        assert_eq!(bullet, Some((turn.start_ms, turn.start_ms + 2_950)));
    }

    // The identical words and ASR evidence recover when retained bullets
    // divide the problem; original timing remains unchanged.
    for (index, turn) in turns.iter_mut().enumerate() {
        turn.timed = index % 2 == 0;
    }
    let mut anchored = chat(&turns);
    let result = inject_spaced(&mut anchored, &tokens);
    assert_eq!(
        (result.injected(), result.skipped(), result.unmatched()),
        (140, 140, 0)
    );
    for (turn, bullet) in turns.iter().zip(bullets(&anchored)) {
        let (start, end) = bullet.expect("every turn timed");
        if turn.timed {
            assert_eq!((start, end), (turn.start_ms, turn.end_ms));
        } else {
            assert_eq!((start, end), (turn.start_ms, turn.start_ms + 2_950));
        }
    }
}

#[test]
fn formerly_over_budget_file_recovers_fully_through_its_anchors() {
    // 1,200 alternating turns; every other one timed. One joint search over
    // the whole file formerly exceeded its fixed budget. The band now admits
    // it too. Each anchored region is still a few turns.
    let turns = dialogue(1_200, |index| index % 2 == 0);
    let tokens = heard(&turns);
    assert!(
        !whole_file_search_is_refused(&turns, &tokens),
        "the exact band also admits the formerly refused whole-file problem"
    );
    let mut document = chat(&turns);
    let result = inject_spaced(&mut document, &tokens);
    assert_eq!(
        (result.injected(), result.skipped(), result.unmatched()),
        (600, 600, 0),
        "every untimed turn recovered, every timed one kept"
    );
    for (turn, bullet) in turns.iter().zip(bullets(&document)) {
        let (start, end) = bullet.expect("every turn timed");
        assert!(
            start >= turn.start_ms && end <= turn.end_ms,
            "recovered span lies inside where the turn was spoken"
        );
    }
    let UtrAlignmentEvidence::Global { plan } = result.alignment() else {
        panic!("global plan");
    };
    assert_eq!(plan.regions().len(), 600, "one region per anchor");
    assert!(!plan.utterances().iter().any(|evidence| matches!(
        evidence,
        UtrUtteranceAlignmentEvidence::Refused { .. }
            | UtrUtteranceAlignmentEvidence::RetainedUnsearched { .. }
    )));
}

#[test]
fn long_unanchored_dialogue_with_missing_end_words_recovers_proven_interior_turns() {
    let turns = dialogue(3000, |_| false);
    let mut tokens = heard(&turns);
    tokens.first_mut().expect("first token").text = "absentfirst".into();
    tokens.last_mut().expect("last token").text = "absentlast".into();
    let mut document = chat(&turns);
    let result = inject_spaced(&mut document, &tokens);
    let recovered = bullets(&document);
    assert_eq!(result.injected(), turns.len() - 2);
    assert_eq!(
        recovered[0], None,
        "an unobserved first endpoint grants no timing"
    );
    assert_eq!(
        recovered[turns.len() - 1],
        None,
        "an unobserved last endpoint grants no timing"
    );
    for (index, turn) in turns.iter().enumerate().skip(1).take(turns.len() - 2) {
        assert_eq!(
            recovered[index],
            Some((turn.start_ms, turn.start_ms + 850)),
            "turn {index}"
        );
    }
}

#[test]
fn one_oversized_region_is_refused_alone_and_its_neighbours_recover() {
    // Timed anchors around small gaps at both ends, and one stretch of
    // two untimed turns whose overlap product exceeds graph memory admission.
    // A 1,200-short-turn work-refusal fixture is now exactly searchable; do not
    // silently turn a proof improvement into a supposed budget regression.
    const BIG: std::ops::Range<usize> = 3..5;
    let total = BIG.end + 3;
    let timed = |index: usize| index.is_multiple_of(2) && !BIG.contains(&index);
    let mut turns = dialogue(total, |index| timed(index) || index == BIG.end);
    for index in BIG.clone() {
        turns[index].words = (0..600)
            .map(|j| word(9_000 + (index - BIG.start) * 600 + j))
            .collect();
    }
    let tokens: Vec<_> = turns
        .iter()
        .flat_map(|turn| {
            turn.words
                .iter()
                .enumerate()
                .map(|(j, text)| AsrTimingToken {
                    text: text.clone(),
                    start_ms: turn.start_ms + (j * 800 / turn.words.len()) as u64,
                    end_ms: turn.start_ms + (j * 800 / turn.words.len()) as u64 + 1,
                })
        })
        .collect();
    let mut document = chat(&turns);
    let before = bullets(&document);
    let result = inject_spaced(&mut document, &tokens);
    let after = bullets(&document);

    let UtrAlignmentEvidence::Global { plan } = result.alignment() else {
        panic!("global plan");
    };
    // The oversized region owns its leading anchor (turn 2) and the untimed
    // stretch; its search exceeded a budget, which every refusal names.
    let refused_region = plan
        .regions()
        .iter()
        .map(UtrRegionSummary::span)
        .find(|span| span.first_utterance().index() == 2)
        .expect("region opened by turn 2");
    assert_eq!(refused_region.last_utterance().index(), BIG.end - 1);
    for (index, evidence) in plan.utterances().iter().enumerate() {
        match evidence {
            UtrUtteranceAlignmentEvidence::Refused {
                reason: UtrCorrespondenceRefusal::BudgetExhausted(refusal),
                ..
            } => {
                assert!(BIG.contains(&index), "only the oversized region is refused");
                assert_eq!(refusal.region(), refused_region);
                if let UtrSearchBudget::InterleavingWork {
                    limit,
                    phase,
                    required_at_least,
                } = refusal.budget()
                {
                    let wire = serde_json::to_value(refusal.budget()).expect("budget wire");
                    assert_eq!(wire["kind"], "interleaving_work");
                    assert_eq!(wire["limit"], limit);
                    assert_eq!(wire["phase"], phase);
                    assert_eq!(wire["required_at_least"], required_at_least);
                    assert!(required_at_least > limit);
                    assert_eq!(phase, "banded_search");
                }
                assert!(matches!(
                    refusal.budget(),
                    UtrSearchBudget::InterleavingWork { .. }
                        | UtrSearchBudget::InterleavingMemory { .. }
                        | UtrSearchBudget::InterleavingCandidates { .. }
                ));
            }
            UtrUtteranceAlignmentEvidence::RetainedUnsearched { unsearched, .. } => {
                assert_eq!(index, 2, "the refused region's own anchor keeps its timing");
                assert_eq!(unsearched.region(), refused_region);
            }
            other => assert!(
                !BIG.contains(&index),
                "turn {index} in the oversized region has {other:?}"
            ),
        }
    }
    // Every timed bullet is unchanged, the refused stretch stays untimed and
    // the small gaps on either side are recovered.
    for (index, (was, now)) in before.iter().zip(&after).enumerate() {
        match was {
            Some(original) => assert_eq!(now.as_ref(), Some(original), "turn {index} kept"),
            None if BIG.contains(&index) => assert_eq!(*now, None, "turn {index} refused"),
            None => assert!(now.is_some(), "neighbouring turn {index} recovered"),
        }
    }
    assert_eq!(
        result.unmatched(),
        BIG.len(),
        "exactly the refused untimed stretch"
    );
    let budget_decisions = result
        .decisions()
        .iter()
        .filter(|decision| {
            matches!(
                decision.strategy,
                batchalign_transform::decisions::DecisionStrategy::Utr(
                    batchalign_transform::decisions::UtrStrategy::CorrespondenceBudgetExhausted
                )
            ) && decision.reason.contains("region=[utterances=2..=")
        })
        .count();
    assert_eq!(
        budget_decisions,
        BIG.len(),
        "each refusal is a visible decision"
    );
}

#[test]
fn previously_work_refused_reversed_region_is_proved_without_inventing_hints() {
    const BIG: std::ops::Range<usize> = 3..1_203;
    let timed = |index: usize| index.is_multiple_of(2) && !BIG.contains(&index);
    let turns = dialogue(BIG.end + 3, |index| timed(index) || index == BIG.end);
    let mut tokens = heard(&turns);
    let reversed: Vec<_> = tokens[BIG.start * 3..BIG.end * 3]
        .iter()
        .rev()
        .map(|token| token.text.clone())
        .collect();
    for (token, text) in tokens[BIG.start * 3..BIG.end * 3].iter_mut().zip(reversed) {
        token.text = text;
    }
    let mut document = chat(&turns);
    let before = bullets(&document);
    let result = inject_spaced(&mut document, &tokens);
    let after = bullets(&document);
    let UtrAlignmentEvidence::Global { plan } = result.alignment() else {
        panic!("global plan");
    };
    assert!(!plan.utterances().iter().any(|evidence| matches!(
        evidence,
        UtrUtteranceAlignmentEvidence::Refused { .. }
            | UtrUtteranceAlignmentEvidence::RetainedUnsearched { .. }
    )));
    for (i, (was, now)) in before.iter().zip(&after).enumerate() {
        if let Some(original) = was {
            assert_eq!(now.as_ref(), Some(original));
        } else if BIG.contains(&i) {
            assert_eq!(*now, None, "no endpoint authority for turn {i}");
        } else {
            assert!(now.is_some(), "neighbour {i} recovered");
        }
    }
}

#[test]
fn large_unmatchable_region_completes_without_budget_refusal_or_invented_timing() {
    const BIG: std::ops::Range<usize> = 3..1_203;
    let timed = |index: usize| index.is_multiple_of(2) && !BIG.contains(&index);
    let turns = dialogue(BIG.end + 3, |index| timed(index) || index == BIG.end);
    let mut tokens = heard(&turns);
    for token in &mut tokens[BIG.start * 3..BIG.end * 3] {
        token.text = "unheard".into();
    }
    let mut document = chat(&turns);
    let before = bullets(&document);
    let result = inject_spaced(&mut document, &tokens);
    let after = bullets(&document);
    let UtrAlignmentEvidence::Global { plan } = result.alignment() else {
        panic!("global plan");
    };
    for index in BIG.clone() {
        assert!(matches!(
            &plan.utterances()[index],
            UtrUtteranceAlignmentEvidence::Unmatched {
                alignable_words: 3,
                ..
            }
        ));
        assert_eq!(after[index], None);
    }
    for (index, (was, now)) in before.iter().zip(&after).enumerate() {
        if let Some(original) = was {
            assert_eq!(now.as_ref(), Some(original));
        } else if !BIG.contains(&index) {
            assert!(now.is_some(), "neighbour {index} recovers");
        }
    }
    assert_eq!(result.unmatched(), BIG.len());
    assert!(
        !plan
            .utterances()
            .iter()
            .any(|evidence| matches!(evidence, UtrUtteranceAlignmentEvidence::Refused { .. }))
    );
}

#[test]
fn interior_only_evidence_bounds_search_between_proved_neighbours_without_a_hint() {
    // Single speaker, so the monotonic proof runs. The middle utterance's
    // first word was never heard: no endpoint proof, so no hint, but its
    // neighbours' proved words bound where all of its words can be.
    let turns = vec![
        Turn {
            speaker: "PAR",
            words: vec!["alpha".into(), "beta".into()],
            start_ms: 100,
            end_ms: 300,
            timed: false,
        },
        Turn {
            speaker: "PAR",
            words: vec!["unheard".into(), "gamma".into(), "delta".into()],
            start_ms: 300,
            end_ms: 600,
            timed: false,
        },
        Turn {
            speaker: "PAR",
            words: vec!["epsilon".into(), "zeta".into()],
            start_ms: 700,
            end_ms: 900,
            timed: false,
        },
    ];
    let tokens: Vec<AsrTimingToken> = [
        ("alpha", 100),
        ("beta", 200),
        ("gamma", 400),
        ("delta", 500),
        ("epsilon", 700),
        ("zeta", 800),
    ]
    .into_iter()
    .map(|(text, start_ms)| AsrTimingToken {
        text: text.into(),
        start_ms,
        end_ms: start_ms + 80,
    })
    .collect();
    let mut document = chat(&turns);
    let result = inject_spaced(&mut document, &tokens);
    assert_eq!(bullets(&document)[1], None, "interior proof is not a hint");
    let UtrAlignmentEvidence::Global { plan } = result.alignment() else {
        panic!("global plan");
    };
    assert!(matches!(
        plan.utterances()[1],
        UtrUtteranceAlignmentEvidence::InteriorOnly { .. }
    ));
    insta::assert_json_snapshot!(plan.search_envelopes[1], @r#"
    {
      "words": [
        "unheard",
        "gamma",
        "delta"
      ],
      "floor": {
        "kind": "preceding_measured",
        "ms": 200,
        "utterance": 0
      },
      "ceiling": {
        "kind": "following_measured",
        "ms": 780,
        "utterance": 2
      },
      "scope": {
        "kind": "order_corridor"
      }
    }
    "#);
    assert!(result.decisions().iter().any(|decision| matches!(
        decision.strategy,
        batchalign_transform::decisions::DecisionStrategy::Utr(
            batchalign_transform::decisions::UtrStrategy::IncompleteBoundary
        )
    )
        && decision.reason.contains("bounded_search_window")));
}

/// Review 10 (cross-region claims). Neighbouring regions share the anchor
/// between them, so a token inside the anchor's span is in both windows. Here
/// an untimed turn before the anchor (one region) and an untimed turn of a
/// third speaker after it (the next region) both say the one word heard
/// inside the anchor's span, and each region alone proves its claim. The file
/// cannot have both, and the decomposition cannot say which: neither claim is
/// admitted, neither turn is hinted, and both regions record the withdrawal.
/// Guards: A shared claim can supply neither a hint nor the next turn's search floor.
/// Kind: transcript
/// Not a type: Whether regional optima compete for this token depends on actual CHAT, overlap and ASR positions.
/// State: Authored CHAT and timed observations enter the real regional proof and projection.
/// Concurrency: The fixture owns the transcript and token population.
#[test]
fn a_token_claimed_across_an_anchor_by_two_regions_is_withdrawn_from_both() {
    let text = "@UTF8\n@Begin\n@Languages:\teng\n\
        @Participants:\tPAR Participant, INV Investigator, CHI Target_Child\n\
        @ID:\teng|test|PAR|||||Participant|||\n@ID:\teng|test|INV|||||Investigator|||\n\
        @ID:\teng|test|CHI|||||Target_Child|||\n@Media:\tinput, audio\n\
        *PAR:\tkaone katwo kathree . \u{15}0_900\u{15}\n\
        *INV:\tyes .\n\
        *PAR:\tkafour kafive kasix . \u{15}2000_2900\u{15}\n\
        *CHI:\t+< yes .\n\
        *CHI:\tperhaps .\n\
        *PAR:\tkaseven kaeight kanine . \u{15}4000_4900\u{15}\n@End\n";
    let parser = TreeSitterParser::new().expect("parser");
    let mut chat = parse_source_with_parser(&parser, text)
        .admit(
            TranscriptName::Named(
                FileStem::from_path(std::path::Path::new("input.cha")).expect("name"),
            ),
            &NullErrorSink,
        )
        .expect("synthetic CHAT admission")
        .into_valid_file()
        .into_unchecked();
    let token = |text: &str, start_ms: u64| AsrTimingToken {
        text: text.to_owned(),
        start_ms,
        end_ms: start_ms + 200,
    };
    let tokens = vec![
        token("kaone", 0),
        token("katwo", 300),
        token("kathree", 600),
        token("kafour", 2000),
        token("kafive", 2200),
        token("kasix", 2400),
        // The one "yes", inside the middle anchor's span: token 6.
        AsrTimingToken {
            end_ms: 2850,
            ..token("yes", 2750)
        },
        token("kaseven", 4000),
        token("kaeight", 4300),
        token("kanine", 4600),
    ];
    let result = inject_spaced(&mut chat, &tokens);
    let UtrAlignmentEvidence::Global { plan } = &result.alignment else {
        panic!("global plan");
    };
    assert_eq!(plan.order_model(), UtrOrderModel::Interleaved);
    let withdrawn: Vec<Vec<usize>> = plan
        .regions()
        .iter()
        .map(|region| {
            region
                .withdrawn_claims
                .iter()
                .map(|token| token.index())
                .collect()
        })
        .collect();
    assert_eq!(withdrawn, vec![vec![6], vec![6], vec![]]);
    let hints = bullets(&chat);
    assert_eq!(hints[1], None, "the turn before the anchor is not hinted");
    assert_eq!(hints[3], None, "the turn after the anchor is not hinted");
    assert_eq!(hints[2], Some((2000, 2900)), "the anchor keeps its bullet");
    let bound = serde_json::to_value(&plan.search_envelopes[4]).unwrap();
    assert_eq!(
        bound["floor"],
        serde_json::json!({"kind": "preceding_measured", "ms": 2400, "utterance": 2}),
        "the next turn is bounded by the corroborated anchor word, without the withdrawn yes"
    );
}

/// The same contest where the contested token is the ENDPOINT of a turn
/// that has other proved words. Withdrawing only the common match is not
/// enough: the endpoint must not be bounded by the contested token either,
/// or the hint's hull would still include it. The turn is interior-only, so
/// it gets no hint.
#[test]
fn a_withdrawn_endpoint_token_does_not_bound_its_turn() {
    let text = "@UTF8\n@Begin\n@Languages:\teng\n\
        @Participants:\tPAR Participant, INV Investigator, CHI Target_Child\n\
        @ID:\teng|test|PAR|||||Participant|||\n@ID:\teng|test|INV|||||Investigator|||\n\
        @ID:\teng|test|CHI|||||Target_Child|||\n@Media:\tinput, audio\n\
        *PAR:\tkaone katwo kathree . \u{15}0_900\u{15}\n\
        *INV:\tkaoh yes .\n\
        *PAR:\tkafour kafive kasix . \u{15}2000_2900\u{15}\n\
        *CHI:\tyes .\n\
        *PAR:\tkaseven kaeight kanine . \u{15}4000_4900\u{15}\n@End\n";
    let parser = TreeSitterParser::new().expect("parser");
    let mut chat = parse_source_with_parser(&parser, text)
        .admit(
            TranscriptName::Named(
                FileStem::from_path(std::path::Path::new("input.cha")).expect("name"),
            ),
            &NullErrorSink,
        )
        .expect("synthetic CHAT admission")
        .into_valid_file()
        .into_unchecked();
    let token = |text: &str, start_ms: u64| AsrTimingToken {
        text: text.to_owned(),
        start_ms,
        end_ms: start_ms + 200,
    };
    let tokens = vec![
        token("kaone", 0),
        token("katwo", 300),
        token("kathree", 600),
        token("kaoh", 1200),
        token("kafour", 2000),
        token("kafive", 2250),
        token("yes", 2500),
        token("kasix", 2700),
        token("kaseven", 4000),
        token("kaeight", 4300),
        token("kanine", 4600),
    ];
    let result = inject_spaced(&mut chat, &tokens);
    let UtrAlignmentEvidence::Global { plan } = &result.alignment else {
        panic!("global plan");
    };
    let withdrawn: Vec<Vec<usize>> = plan
        .regions()
        .iter()
        .map(|region| {
            region
                .withdrawn_claims
                .iter()
                .map(|token| token.index())
                .collect()
        })
        .collect();
    assert_eq!(
        withdrawn,
        vec![vec![6], vec![6], vec![]],
        "both regions claimed `yes`"
    );
    assert!(
        matches!(
            plan.utterances[1],
            UtrUtteranceAlignmentEvidence::InteriorOnly {
                missing_endpoints: MissingUtrEndpoints::Last,
                ..
            }
        ),
        "{:?}",
        plan.utterances[1]
    );
    let hints = bullets(&chat);
    assert_eq!(
        hints[1], None,
        "no hint whose hull reaches the withdrawn token"
    );
    assert_eq!(hints[3], None);
}

/// The evidence wire form of each search inconsistency, as a region of a real
/// plan reports it. The serializer was hand-written beside the type it
/// spelled and untested, so a variant or field renamed in the search changed
/// stored evidence silently; it is the type's own derive now, held here.
#[test]
fn a_search_inconsistency_is_reported_in_the_evidence_with_its_fields() {
    use batchalign_transform::dp_align::interleaving::LocalInterleavingInconsistency;
    let turns = dialogue(3, |index| index != 1);
    let mut document = chat(&turns);
    let result = inject_spaced(&mut document, &heard(&turns));
    let UtrAlignmentEvidence::Global { plan } = result.alignment() else {
        panic!("global plan");
    };
    let region = plan.regions()[0].span();
    let wire = |inconsistency| {
        serde_json::to_value(evidence::UtrUnsearchedRegion::Inconsistent(
            evidence::UtrSearchInconsistency {
                region,
                inconsistency,
            },
        ))
        .expect("evidence serializes")["inconsistent"]["inconsistency"]
            .clone()
    };
    insta::assert_json_snapshot!(
        [
            wire(LocalInterleavingInconsistency::NoCompleteComposition),
            wire(LocalInterleavingInconsistency::OptimumBelowFeasible {
                optimum: 3,
                feasible: 5,
            }),
            wire(LocalInterleavingInconsistency::ReconstructionMismatch {
                selected: 4,
                optimum: 5,
            }),
            wire(LocalInterleavingInconsistency::TracebackStalled { reference: 7 }),
        ],
        @r#"
    [
      {
        "kind": "no_complete_composition"
      },
      {
        "feasible": 5,
        "kind": "optimum_below_feasible",
        "optimum": 3
      },
      {
        "kind": "reconstruction_mismatch",
        "optimum": 5,
        "selected": 4
      },
      {
        "kind": "traceback_stalled",
        "reference": 7
      }
    ]
    "#
    );
}

/// A recording of a stated length, for the corridor tests below.
fn recording(ms: u64) -> crate::chat_ops::fa::coordinates::Recording {
    crate::chat_ops::fa::coordinates::Recording::of_duration(crate::chat_ops::fa::coordinates::Ms(
        ms,
    ))
    .expect("test recordings are non-empty")
}

/// The over-budget refusals among a grouping's decisions.
fn over_budget_refusals(
    grouped: &crate::chat_ops::fa::Grouping,
) -> Vec<&batchalign_transform::decisions::RefusedWindow> {
    use batchalign_transform::decisions::{DecisionStrategy, FaStrategy, RefusedWindow};
    grouped
        .decisions
        .iter()
        .filter_map(|decision| match &decision.strategy {
            DecisionStrategy::Fa(FaStrategy::WindowRefused(
                refused @ RefusedWindow::OverBudget { .. },
            )) => Some(refused),
            _ => None,
        })
        .collect()
}

/// The fixture behind the corridor tests: a heard first turn, an unheard
/// one-word acknowledgement by the other speaker, and a heard third turn
/// beginning `third_start_ms` into the recording. Only the acknowledgement
/// has no token, so its word can only be searched for; with two speakers the
/// region is planned by the joint (interleaving) producer, whose episode
/// model lets the acknowledgement interleave with either neighbour, so no
/// required word bounds it below. Each heard word is a 250 ms token, 300 ms
/// apart from the next, from its turn's start.
fn unheard_acknowledgement(third_start_ms: u64) -> (ChatFile, Vec<AsrTimingToken>) {
    let turns = vec![
        Turn {
            speaker: "PAR",
            words: vec!["alpha".into(), "beta".into(), "gamma".into()],
            start_ms: 1_000,
            end_ms: 1_900,
            timed: false,
        },
        Turn {
            speaker: "INV",
            words: vec!["mm".into()],
            start_ms: third_start_ms - 1_000,
            end_ms: third_start_ms - 500,
            timed: false,
        },
        Turn {
            speaker: "PAR",
            words: vec!["delta".into(), "epsilon".into(), "zeta".into()],
            start_ms: third_start_ms,
            end_ms: third_start_ms + 900,
            timed: false,
        },
    ];
    let tokens = heard(&turns)
        .into_iter()
        .filter(|token| token.text != "mm")
        .collect();
    (chat(&turns), tokens)
}

/// RED FIRST: the unheard acknowledgement sits between two turns whose words
/// were heard. Its search corridor used to start at 0 beside the measured
/// first turn, so in a long recording the window exceeded the engine budget
/// and the word was refused before any request; the one such word a
/// listener checked was there, inside the corridor the preceding measured
/// edge would have given. The corridor now runs from the first turn's last
/// heard token to the third turn's first heard token, each named, and the
/// utterance is requested where it was refused: the over-budget refusal
/// count on this file drops from one to none.
#[test]
fn an_unheard_utterance_between_measured_neighbours_is_searched_between_their_edges() {
    let (mut document, tokens) = unheard_acknowledgement(15_000);
    let result = inject_spaced(&mut document, &tokens);
    assert_eq!(bullets(&document)[1], None, "an unheard word gets no hint");
    let UtrAlignmentEvidence::Global { plan } = result.alignment() else {
        panic!("global plan");
    };
    insta::assert_json_snapshot!(plan.search_envelopes[1], @r#"
    {
      "words": [
        "mm"
      ],
      "floor": {
        "kind": "preceding_measured",
        "ms": 1600,
        "utterance": 0
      },
      "ceiling": {
        "kind": "following_measured",
        "ms": 15250,
        "utterance": 2
      },
      "scope": {
        "kind": "order_corridor"
      }
    }
    "#);
    let anchors = AnchorIndex::from_plan(plan);
    let grouped = crate::chat_ops::fa::group_with_declared_window_limit(
        &document,
        15_000,
        &recording(60_000),
        &anchors,
    );
    assert!(
        over_budget_refusals(&grouped).is_empty(),
        "a 13650 ms corridor fits the 15000 ms budget: {:?}",
        grouped.decisions
    );
    assert!(
        grouped.groups.iter().any(|group| group
            .utterance_indices()
            .contains(&talkbank_model::UtteranceIdx::new(1))),
        "the acknowledgement is requested"
    );
    // The request evidence names the window and where each edge came from.
    let corridors: Vec<_> = grouped
        .decisions
        .iter()
        .filter_map(|decision| match &decision.strategy {
            batchalign_transform::decisions::DecisionStrategy::Fa(
                batchalign_transform::decisions::FaStrategy::SearchCorridor(_),
            ) => Some((
                decision.line_idx.raw(),
                decision.needs_review,
                decision.reason.as_str(),
            )),
            _ => None,
        })
        .collect();
    assert_eq!(
        corridors,
        vec![(
            8,
            false,
            "search window 1600ms-15250ms from the order corridor; floor: 1600ms from \
             utterance 0's measurement; ceiling: 15250ms from utterance 2's measurement"
        )]
    );
}

/// With no measured utterance before it, the corridor floor is the file's
/// start, and says so, rather than a 0 that could mean either.
#[test]
fn an_unheard_utterance_with_nothing_measured_before_it_searches_from_the_file_start() {
    let turns = vec![
        Turn {
            speaker: "INV",
            words: vec!["mm".into()],
            start_ms: 500,
            end_ms: 900,
            timed: false,
        },
        Turn {
            speaker: "PAR",
            words: vec!["alpha".into(), "beta".into(), "gamma".into()],
            start_ms: 3_000,
            end_ms: 3_900,
            timed: false,
        },
    ];
    let tokens: Vec<AsrTimingToken> = heard(&turns)
        .into_iter()
        .filter(|token| token.text != "mm")
        .collect();
    let mut document = chat(&turns);
    let result = inject_spaced(&mut document, &tokens);
    let UtrAlignmentEvidence::Global { plan } = result.alignment() else {
        panic!("global plan");
    };
    insta::assert_json_snapshot!(plan.search_envelopes[0], @r#"
    {
      "words": [
        "mm"
      ],
      "floor": {
        "kind": "file_start"
      },
      "ceiling": {
        "kind": "following_measured",
        "ms": 3250,
        "utterance": 1
      },
      "scope": {
        "kind": "order_corridor"
      }
    }
    "#);
}

/// A corridor that is still longer than the budget once bounded is refused
/// by name, with the bounded window as its figures: the floor narrows the
/// search, it never clips it to fit.
#[test]
fn a_bounded_corridor_over_the_budget_is_still_refused_by_name() {
    let (mut document, tokens) = unheard_acknowledgement(18_000);
    let result = inject_spaced(&mut document, &tokens);
    let UtrAlignmentEvidence::Global { plan } = result.alignment() else {
        panic!("global plan");
    };
    let anchors = AnchorIndex::from_plan(plan);
    let grouped = crate::chat_ops::fa::group_with_declared_window_limit(
        &document,
        15_000,
        &recording(60_000),
        &anchors,
    );
    assert_eq!(
        over_budget_refusals(&grouped),
        vec![
            &batchalign_transform::decisions::RefusedWindow::OverBudget {
                start_ms: 1_600,
                end_ms: 18_250,
                budget_ms: 15_000,
            }
        ]
    );
}
