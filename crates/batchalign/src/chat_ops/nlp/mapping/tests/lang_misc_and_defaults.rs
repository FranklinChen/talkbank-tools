//! Italian early-MWT contraction, default verbform/number, 3-letter language-code dispatch, garbage-deprel rejection, and the four `is_terminator_punct`/`mid_utterance_comma`/`sentence_terminator`/`comma_kept` non-test_-named integration tests.

#![allow(unused_imports, dead_code)]

use super::*;

use crate::chat_ops::nlp::mapping::validate_generated_gra;
use crate::chat_ops::nlp::mapping::*;
use crate::chat_ops::nlp::{UdId, UdPunctable, UdSentence, UdWord, UniversalPos};
use crate::chat_ops::nlp::{clean_lemma, map_ud_word};
use talkbank_model::model::GrammaticalRelation;
use talkbank_model::model::dependent_tier::mor::Mor;

#[test]
fn test_italian_mwt_contraction_della() {
    // ba2: Italian "della" → "di" + "la" via MWT Range
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("it").expect("valid test language code"),
    };
    let sentence = UdSentence {
        words: vec![
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Range(1, 2),
                text: "della".into(),
                lemma: "della".into(),
                upos: UdPunctable::Punct("X".into()),
                xpos: None,
                feats: None,
                head: 0,
                deprel: "dep".into(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(1),
                text: "di".into(),
                lemma: "di".into(),
                upos: UdPunctable::Value(UniversalPos::Adp),
                xpos: None,
                feats: None,
                head: 3,
                deprel: "case".into(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(2),
                text: "la".into(),
                lemma: "il".into(),
                upos: UdPunctable::Value(UniversalPos::Det),
                xpos: None,
                feats: Some("Definite=Def|Gender=Fem|Number=Sing|PronType=Art".into()),
                head: 3,
                deprel: "det".into(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(3),
                text: "casa".into(),
                lemma: "casa".into(),
                upos: UdPunctable::Value(UniversalPos::Noun),
                xpos: None,
                feats: Some("Gender=Fem|Number=Sing".into()),
                head: 0,
                deprel: "root".into(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
        ],
    };
    let mors = map_ud_sentence_to_mors(&sentence, &ctx);
    assert_eq!(mors.len(), 2, "Expected 2 MOR items for 'della casa'");

    let mut out0 = String::new();
    mors[0].write_chat(&mut out0).unwrap();
    assert!(
        out0.contains("adp|di") && out0.contains("det|il"),
        "Expected adp|di~det|il clitic for Italian, got: {out0}"
    );
}

#[test]
fn a_verb_without_verbform_or_number_is_written_bare() {
    // BA2 wrote an invented `Inf` and `S` on a verb whose analysis lacked
    // `VerbForm` and `Number`, in every language. Nothing the analysis does
    // not give is written now.
    for lang in ["fr", "de", "es", "it", "pt", "ja", "ko", "he"] {
        let ctx = MappingContext {
            lang: talkbank_model::model::LanguageCode::new(lang).expect("valid test language code"),
        };
        let ud = UdWord::try_from(UdWordAnalysis {
            id: UdId::Single(1),
            text: "x".into(),
            lemma: "x".into(),
            upos: UdPunctable::Value(UniversalPos::Verb),
            xpos: None,
            feats: None,
            head: 0,
            deprel: "root".into(),
            deps: None,
            misc: None,
        })
        .expect("test analysis carries no padding feature");
        let mor = map_ud_word(&ud, &ctx).unwrap();
        let mut out = String::new();
        mor.write_chat(&mut out).unwrap();
        assert_eq!(out, "verb|x", "lang={lang}");
    }
}

#[test]
fn test_garbage_deprel_rejected() {
    // A deprel with garbage characters is rejected, not silently fixed. Two
    // gates, in order: a padding relation (`<PAD>`) never becomes a `UdWord`
    // at all, because the worker's repair boundary owns that rewrite and the
    // admission refuses what it should have repaired; a relation that is no
    // padding but still cannot be a `%gra` label is admitted as the model's
    // and refused by the mapper.
    let analysis =
        |id: usize, text: &str, upos: UniversalPos, head: usize, deprel: &str| UdWordAnalysis {
            id: UdId::Single(id),
            text: text.to_string(),
            lemma: text.to_string(),
            upos: UdPunctable::Value(upos),
            xpos: None,
            feats: None,
            head,
            deprel: deprel.to_string(),
            deps: None,
            misc: None,
        };
    let refused = UdWord::try_from(analysis(2, "big", UniversalPos::Adj, 1, "<PAD>"));
    assert!(
        matches!(
            refused,
            Err(batchalign_transform::morphosyntax::UdWordAdmissionError::PaddingRelation { .. })
        ),
        "a padding relation is refused at admission, got: {refused:?}"
    );

    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let sentence = UdSentence {
        words: vec![
            UdWord::try_from(analysis(1, "dog", UniversalPos::Noun, 0, "root"))
                .expect("a UD relation is admitted"),
            // A space is no character of a `%gra` relation label.
            UdWord::try_from(analysis(2, "big", UniversalPos::Adj, 1, "bad relation"))
                .expect("the admission judges padding and lemmas, not label spelling"),
        ],
    };
    let err = map_ud_sentence(&sentence, &ctx).unwrap_err();
    assert!(
        matches!(err, MappingError::InvalidDeprel { .. }),
        "Expected InvalidDeprel, got: {err}"
    );
}

/// Guards: A PUNCT word is a terminator only when its text is a CHAT
/// terminator: `.` and `+...` are; content punctuation, tag markers and the
/// CA-prosody arrows (separators per CHECK) are not; and a `.` tagged with
/// a non-PUNCT UPOS is not.
/// Kind: policy
/// Not a type: The input is a UD word from Stanza whose text is a free
/// string; which strings name a terminator is CHAT's vocabulary applied to
/// that text, and the arrows' exclusion is a classification ruling.
/// State: None. In-memory UD words built by the test.
/// Concurrency: None. Pure classification over values the test owns.
#[test]
fn is_terminator_punct_matches_only_sentence_terminators() {
    let make = |text: &str, lemma: &str| {
        UdWord::try_from(UdWordAnalysis {
            id: UdId::Single(1),
            text: text.to_string(),
            lemma: lemma.to_string(),
            upos: UdPunctable::Value(UniversalPos::Punct),
            xpos: None,
            feats: None,
            head: 0,
            deprel: "punct".to_string(),
            deps: None,
            misc: None,
        })
        .expect("test analysis carries no padding feature")
    };

    // The positive direction, on two representatives. The vocabulary belongs
    // to the model, and `is_terminator_punct` calls it, so a copy of the list
    // here would only assert that the model agrees with itself, and would go
    // stale in silence when a fourteenth terminator is added.
    assert!(super::is_terminator_punct(&make(".", ".")));
    assert!(super::is_terminator_punct(&make("+...", "+...")));

    // Content punctuation MUST NOT be classified as a terminator: a comma
    // flows through `map_ud_word` (`cm|cm`), and the tag markers `„` and `‡`
    // are written by `TagMarker::mor` after `map_ud_word_item` classifies
    // them. The CA-prosody arrows (`⇗ ↗ → ↘ ⇘ ≋ ≈`) belong here too: per
    // CHECK they are separators, not terminators (BUG-009), and the model
    // has no terminator for them.
    for t in [
        ",",
        ";",
        ":",
        "\u{2014}",
        "(",
        ")",
        "\"",
        "„",
        "‡",
        "\u{21D7}", // ⇗
        "\u{2197}", // ↗
        "\u{2192}", // →
        "\u{2198}", // ↘
        "\u{21D8}", // ⇘
        "\u{224B}", // ≋
        "+\u{224B}",
        "\u{2248}", // ≈
        "+\u{2248}",
    ] {
        assert!(
            !super::is_terminator_punct(&make(t, t)),
            "content punct {t:?} must NOT be treated as a terminator \
             (CA-prosody arrows: separators per CHECK, BUG-009)"
        );
    }

    // Non-PUNCT UPOS is never a terminator even with a '.' text.
    let non_punct = UdWord::try_from(UdWordAnalysis {
        id: UdId::Single(1),
        text: ".".to_string(),
        lemma: ".".to_string(),
        upos: UdPunctable::Value(UniversalPos::Noun),
        xpos: None,
        feats: None,
        head: 0,
        deprel: "root".to_string(),
        deps: None,
        misc: None,
    })
    .expect("test analysis carries no padding feature");
    assert!(!super::is_terminator_punct(&non_punct));
}

#[test]
fn mid_utterance_comma_produces_cm_mor_item() {
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let sentence = UdSentence {
        words: vec![
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(1),
                text: "hello".to_string(),
                lemma: "hello".to_string(),
                upos: UdPunctable::Value(UniversalPos::Intj),
                xpos: None,
                feats: None,
                head: 0,
                deprel: "root".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(2),
                text: ",".to_string(),
                lemma: ",".to_string(),
                upos: UdPunctable::Value(UniversalPos::Punct),
                xpos: None,
                feats: None,
                head: 1,
                deprel: "punct".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(3),
                text: "world".to_string(),
                lemma: "world".to_string(),
                upos: UdPunctable::Value(UniversalPos::Noun),
                xpos: None,
                feats: None,
                head: 1,
                deprel: "parataxis".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
        ],
    };
    let (mors, _gras) = map_ud_sentence(&sentence, &ctx).unwrap();
    assert_eq!(
        mors.len(),
        3,
        "expected 3 Mor items (hello, cm, world); got: {:?}",
        mors.iter()
            .map(|m| {
                let mut s = String::new();
                m.write_chat(&mut s).unwrap();
                s
            })
            .collect::<Vec<_>>()
    );
    let mut comma_str = String::new();
    mors[1].write_chat(&mut comma_str).unwrap();
    assert_eq!(comma_str, "cm|cm");
}

#[test]
fn sentence_terminator_is_dropped_from_mor_output() {
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let sentence = UdSentence {
        words: vec![
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(1),
                text: "hi".to_string(),
                lemma: "hi".to_string(),
                upos: UdPunctable::Value(UniversalPos::Intj),
                xpos: None,
                feats: None,
                head: 0,
                deprel: "root".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(2),
                text: ".".to_string(),
                lemma: ".".to_string(),
                upos: UdPunctable::Value(UniversalPos::Punct),
                xpos: None,
                feats: None,
                head: 1,
                deprel: "punct".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
        ],
    };
    let (mors, _gras) = map_ud_sentence(&sentence, &ctx).unwrap();
    assert_eq!(mors.len(), 1, "terminator '.' must not produce a Mor item");
    let mut out = String::new();
    mors[0].write_chat(&mut out).unwrap();
    assert_eq!(out, "intj|hi");
}

#[test]
fn comma_kept_terminator_dropped_together() {
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let mk = |id: usize, text: &str, upos: UniversalPos, head: usize, deprel: &str| {
        UdWord::try_from(UdWordAnalysis {
            id: UdId::Single(id),
            text: text.to_string(),
            lemma: text.to_string(),
            upos: UdPunctable::Value(upos),
            xpos: None,
            feats: None,
            head,
            deprel: deprel.to_string(),
            deps: None,
            misc: None,
        })
        .expect("test analysis carries no padding feature")
    };
    let sentence = UdSentence {
        words: vec![
            mk(1, "yes", UniversalPos::Intj, 0, "root"),
            mk(2, ",", UniversalPos::Punct, 1, "punct"),
            mk(3, "ok", UniversalPos::Intj, 1, "parataxis"),
            mk(4, ".", UniversalPos::Punct, 1, "punct"),
        ],
    };
    let (mors, _gras) = map_ud_sentence(&sentence, &ctx).unwrap();
    let items: Vec<String> = mors
        .iter()
        .map(|m| {
            let mut s = String::new();
            m.write_chat(&mut s).unwrap();
            s
        })
        .collect();
    assert_eq!(items, vec!["intj|yes", "cm|cm", "intj|ok"]);
}
