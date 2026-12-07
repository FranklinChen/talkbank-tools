//! Particle division over authored utterances and authored pieces.
//!
//! The pieces here stand in for the dividing model's answer, so these tests
//! pin the division's own decisions (where it cuts, what it refuses, what it
//! does to the other tiers) apart from what any model returns. What Stanza
//! actually returns for the same words is pinned by the Python golden test
//! `test_ud_pieces_golden.py`.

// Test code: the panic family is relaxed by policy here, as at every other
// test site in this workspace.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use talkbank_model::WriteChat;
use talkbank_model::model::{Line, Utterance};

use super::{
    Division, DivisionCandidates, DivisionWithheld, UdPiece, WordKeptWhole, divide_utterance,
};
use crate::inject::RewrittenWordTiming;

// Test state authored-utterance: parses one authored Japanese CHAT utterance
// in memory with the tree-sitter parser and divides it with authored pieces;
// no model, no files, no network.

const HEADER: &str = "@UTF8\n@Begin\n@Languages:\tjpn\n@Participants:\tCHI Target_Child\n\
                      @ID:\tjpn|corpus|CHI|2;||||Target_Child|||\n";

/// The one utterance of a file whose body is `tiers` (main tier first).
fn utterance(tiers: &str) -> Utterance {
    let source = format!("{HEADER}*CHI:\t{tiers}\n@End\n");
    let parser = talkbank_parser::TreeSitterParser::new().expect("parser");
    let chat = crate::parse_and_validate_with_parser(
        &parser,
        &source,
        talkbank_model::ParseValidateOptions::default(),
    )
    .unwrap_or_else(|error| panic!("fixture {tiers:?} must parse: {error:?}"));
    chat.lines()
        .iter()
        .find_map(|line| match line {
            Line::Utterance(utterance) => Some((**utterance).clone()),
            _ => None,
        })
        .expect("one utterance")
}

/// Authored pieces, `text/UPOS` separated by spaces.
fn pieces(spec: &str) -> Vec<UdPiece> {
    spec.split(' ')
        .map(|piece| {
            let (text, tags) = piece.split_once('/').expect("text/UPOS");
            let (upos, xpos) = tags
                .split_once(':')
                .map_or((tags, None), |(upos, xpos)| (upos, Some(xpos.to_owned())));
            UdPiece::admit(text.to_string(), upos, xpos).expect("a UPOS tag")
        })
        .collect()
}

/// Divide the utterance of `tiers` with `spec`, after checking the request
/// would have sent exactly the pieces' words.
fn divide(tiers: &str, spec: &str) -> (Utterance, Division) {
    let mut utterance = utterance(tiers);
    let sent = DivisionCandidates::of(&utterance).expect("collectable");
    let spelled: String = pieces(spec)
        .iter()
        .map(|piece| piece.text.clone())
        .collect();
    assert_eq!(
        sent.words().concat(),
        spelled,
        "the pieces answer the words sent"
    );
    let outcome = divide_utterance(&mut utterance, pieces(spec));
    (utterance, outcome)
}

fn main_tier(utterance: &Utterance) -> String {
    utterance.main.to_chat_string()
}

/// Guards: independent particles split, observed suffixes stay attached,
/// and words with only ordinary pieces remain unwritten.
/// Kind: policy
/// Not a type: Model-supplied tags select between linguistic roles at runtime.
/// This fixture compares the written main tier after each choice.
/// State: [authored-utterance]
/// Concurrency: none.
#[test]
fn divides_beside_particles_and_nowhere_else() {
    for (body, spec, expected) in [
        (
            "ボールを とって .",
            "ボール/NOUN を/ADP とって/VERB",
            Some("*CHI:\tボール を とって ."),
        ),
        (
            "また バナナ くれるの .",
            "また/ADV バナナ/NOUN くれる/VERB の/PART:助詞-終助詞",
            Some("*CHI:\tまた バナナ くれる の ."),
        ),
        (
            "使おうと 思った .",
            "使おう/VERB と/ADP 思った/VERB",
            Some("*CHI:\t使おう と 思った ."),
        ),
        (
            "お母さんが 来た .",
            "お/NOUN 母/NOUN さん/NOUN が/ADP 来/VERB た/AUX",
            Some("*CHI:\tお母さん が 来た ."),
        ),
        ("これ 食べたい .", "これ/PRON 食べ/VERB たい/AUX", None),
        ("見て 見て .", "見/VERB て/SCONJ 見/VERB て/SCONJ", None),
        (
            "経済的 だ .",
            "経済/NOUN 的/PART:接尾辞-形状詞的 だ/AUX",
            None,
        ),
        (
            "経済的な 話を した .",
            "経済/NOUN 的/PART:接尾辞-形状詞的 な/AUX 話/NOUN を/ADP した/VERB",
            Some("*CHI:\t経済的な 話 を した ."),
        ),
    ] {
        let (utterance, outcome) = divide(body, spec);
        match (outcome, expected) {
            (
                Division::Divided {
                    timing: RewrittenWordTiming::Unaffected,
                    kept_whole,
                },
                Some(expected),
            ) if kept_whole.is_empty() => {
                assert_eq!(main_tier(&utterance), expected, "{body}");
            }
            (Division::Unchanged { kept_whole }, None) if kept_whole.is_empty() => {
                assert_eq!(main_tier(&utterance), format!("*CHI:\t{body}"), "{body}");
            }
            (other, _) => panic!("{body}: unexpected {other:?}"),
        }
    }
}

/// Guards: a cut beside a shortening cuts the spoken text around it and
/// keeps the shortening whole in its piece, by cutting typed content.
/// Kind: policy
/// Not a type: where a shortening may be cut is a CHAT convention over
/// content order, not a property of any one content item.
/// State: [authored-utterance]
/// Concurrency: none.
#[test]
fn cuts_typed_content_around_a_shortening() {
    let (utterance, outcome) = divide(
        "は(し)ごを 持って .",
        "はしご/NOUN を/ADP 持っ/VERB て/SCONJ",
    );
    assert_eq!(
        outcome,
        Division::Divided {
            timing: RewrittenWordTiming::Unaffected,
            kept_whole: Vec::new(),
        }
    );
    assert_eq!(main_tier(&utterance), "*CHI:\tは(し)ご を 持って .");
}

/// Guards: a word the split edge refuses stays whole, with its reason, and
/// the utterance's other words are still divided: a wholly unspoken piece, a
/// cut inside a shortening, a form type, a language marker, and an annotated
/// word.
/// Kind: policy
/// Not a type: these are refusals of authored content the type graph
/// admits; the kept-whole outcome IS the typed result, and this pins which
/// content meets which refusal.
/// State: [authored-utterance]
/// Concurrency: none.
#[test]
fn a_refused_word_stays_whole_and_its_neighbours_still_divide() {
    // Real Stanza tags this けど SCONJ, so it is never cut; the row pins the
    // refusal for a model that tags it PART.
    for (refused, spec, reason) in [
        (
            "ころ(けど)",
            "ころ/NOUN けど/PART:助詞-終助詞",
            "UnspokenPiece",
        ),
        ("ボール(を)", "ボール/NOUN を/ADP", "UnspokenPiece"),
        ("ボー(ルを)", "ボール/NOUN を/ADP", "CutInsideShortening"),
        ("ボールを@o", "ボール/NOUN を/ADP", "Marked"),
        ("ボールを@s:eng", "ボール/NOUN を/ADP", "Marked"),
        ("ボールを [*]", "ボール/NOUN を/ADP", "Scoped"),
    ] {
        let body = format!("{refused} バナナが .");
        let (utterance, outcome) = divide(&body, &format!("{spec} バナナ/NOUN が/ADP"));
        let Division::Divided {
            timing: RewrittenWordTiming::Unaffected,
            kept_whole,
        } = outcome
        else {
            panic!("{body}: expected the neighbour divided, got {outcome:?}");
        };
        let named: Vec<&str> = kept_whole
            .iter()
            .map(|kept| match kept {
                WordKeptWhole::UnspokenPiece { .. } => "UnspokenPiece",
                WordKeptWhole::CutInsideShortening { .. } => "CutInsideShortening",
                WordKeptWhole::Marked { .. } => "Marked",
                WordKeptWhole::Scoped { .. } => "Scoped",
                other => panic!("{body}: unexpected reason {other}"),
            })
            .collect();
        assert_eq!(named, [reason], "{body}");
        assert_eq!(
            main_tier(&utterance),
            format!("*CHI:\t{refused} バナナ が ."),
            "{body}"
        );
    }
}

/// Guards: a division removes the `%mor`/`%gra` that annotated the old
/// words and a `%wor` whose words it changed, and is withheld when an
/// authored `%pho` would go stale, leaving that utterance untouched.
/// Kind: contract
/// Not a type: which dependent tiers follow a main-tier rewrite is decided
/// from the tiers the utterance happens to carry, at run time.
/// State: [authored-utterance]
/// Concurrency: none.
#[test]
fn division_follows_derived_tiers_and_refuses_authored_ones() {
    let (utterance, outcome) = divide(
        "ボールを . \u{15}0_900\u{15}\n%wor:\tボールを \u{15}0_900\u{15} .\n\
         %mor:\tnoun|ボールを .\n%gra:\t1|0|ROOT 2|1|PUNCT",
        "ボール/NOUN を/ADP",
    );
    assert_eq!(
        outcome,
        Division::Divided {
            timing: RewrittenWordTiming::Removed,
            kept_whole: Vec::new(),
        }
    );
    assert_eq!(
        utterance.to_chat_string(),
        "*CHI:\tボール を . \u{15}0_900\u{15}\n"
    );

    let (utterance, outcome) = divide("ボールを .\n%pho:\tboruwo .", "ボール/NOUN を/ADP");
    assert!(
        matches!(
            outcome,
            Division::Withheld(DivisionWithheld::AuthoredTiers(_))
        ),
        "{outcome:?}"
    );
    assert_eq!(main_tier(&utterance), "*CHI:\tボールを .");
}

/// Guards: pieces that do not re-spell the words sent withhold the division,
/// whether they fall short of a word, run past it, or are left over.
/// Kind: boundary
/// Not a type: the pieces arrive from another process; that they re-spell
/// the words is exactly what `UdPieces::take` admits at this edge.
/// State: [authored-utterance]
/// Concurrency: none.
#[test]
fn pieces_that_do_not_spell_the_words_are_refused() {
    let mut short = utterance("ボールを .");
    assert!(matches!(
        divide_utterance(&mut short, pieces("ボール/NOUN")),
        Division::Withheld(DivisionWithheld::PiecesDoNotSpellWord { .. })
    ));
    let mut over = utterance("ボールを .");
    assert!(matches!(
        divide_utterance(&mut over, pieces("ボール/NOUN をと/ADP")),
        Division::Withheld(DivisionWithheld::PiecesDoNotSpellWord { .. })
    ));
    let mut left = utterance("ボールを .");
    assert!(matches!(
        divide_utterance(&mut left, pieces("ボール/NOUN を/ADP と/ADP")),
        Division::Withheld(DivisionWithheld::PiecesLeftOver { .. })
    ));
    assert!(UdPiece::admit("を".into(), "PARTICLE", None).is_err());
}

/// Guards: An unclassified PART cannot cause a speculative cut, while an
/// independent particle in a neighboring word still divides.
/// Kind: transcript
/// Not a type: The worker can omit XPOS and return the same UPOS for a
/// suffix or final particle. Check the resulting CHAT and the reason carried
/// for the specific piece.
/// State: [authored-utterance]
/// Concurrency: none.
#[test]
fn unspecified_part_keeps_its_word_and_reports_missing_evidence() {
    let (utterance, outcome) = divide(
        "経済的な 話を した .",
        "経済/NOUN 的/PART な/AUX 話/NOUN を/ADP した/VERB",
    );
    assert_eq!(main_tier(&utterance), "*CHI:\t経済的な 話 を した .");
    let Division::Divided { kept_whole, .. } = outcome else {
        panic!("expected a neighboring word to divide");
    };
    assert!(matches!(
        kept_whole.as_slice(),
        [WordKeptWhole::UnclassifiedParticle { word, piece, xpos: None }]
            if word == "経済的な" && piece == "的"
    ));
}
