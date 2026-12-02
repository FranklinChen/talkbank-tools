//! MWT GRA alignment cases (dont contraction) and structural-error paths (apostrophe fallback, empty stem, unmapped head, no-root parse).

#![allow(unused_imports, dead_code)]

use super::*;

use crate::chat_ops::nlp::mapping::validate_generated_gra;
use crate::chat_ops::nlp::mapping::*;
use crate::chat_ops::nlp::{UdId, UdPunctable, UdSentence, UdWord, UniversalPos};
use crate::chat_ops::nlp::{clean_lemma, map_ud_word};
use talkbank_model::model::GrammaticalRelation;
use talkbank_model::model::dependent_tier::mor::Mor;

#[test]
fn test_mwt_gra_dont_contraction() {
    let sentence = UdSentence {
        words: vec![
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(1),
                text: "I".into(),
                lemma: "I".into(),
                upos: UdPunctable::Value(UniversalPos::Pron),
                xpos: Some("PRP".into()),
                feats: Some("Case=Nom|Number=Sing|Person=1|PronType=Prs".into()),
                head: 4,
                deprel: "nsubj".into(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            // Range entry for "don't"
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Range(2, 3),
                text: "don't".into(),
                lemma: "don't".into(),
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
                id: UdId::Single(2),
                text: "do".into(),
                lemma: "do".into(),
                upos: UdPunctable::Value(UniversalPos::Aux),
                xpos: Some("VBP".into()),
                feats: Some("Mood=Ind|Number=Sing|Person=1|Tense=Pres|VerbForm=Fin".into()),
                head: 4,
                deprel: "aux".into(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(3),
                text: "n't".into(),
                lemma: "not".into(),
                upos: UdPunctable::Value(UniversalPos::Part),
                xpos: Some("RB".into()),
                feats: Some("Polarity=Neg".into()),
                head: 4,
                deprel: "advmod".into(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(4),
                text: "know".into(),
                lemma: "know".into(),
                upos: UdPunctable::Value(UniversalPos::Verb),
                xpos: Some("VB".into()),
                feats: Some("VerbForm=Inf".into()),
                head: 0,
                deprel: "root".into(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
        ],
    };

    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("eng").expect("valid test language code"),
    };
    let (mors, gras) = map_ud_sentence(&sentence, &ctx).unwrap();

    // MOR: I + (do~n't) + know = 3 items
    assert_eq!(mors.len(), 3, "Expected 3 MOR items");
    // Chunks: I(1) + do(1) + n't(1) + know(1) = 4
    let total_chunks: usize = mors.iter().map(|m| m.count_chunks()).sum();
    assert_eq!(total_chunks, 4, "Expected 4 MOR chunks");

    // GRA: 4 chunks + 1 terminator = 5 relations
    assert_eq!(
        gras.len(),
        5,
        "Expected 5 GRA entries (4 chunks + terminator), got {gras:?}"
    );
}

#[test]
fn test_clean_lemma_apostrophe_fallback_to_text() {
    // clean_lemma("'", "'") must not return empty, fallback to surface text
    let result = clean_lemma("'", "'");
    assert!(
        !result.is_empty(),
        "clean_lemma must never return empty string"
    );
    assert_eq!(result, "'", "Expected fallback to surface text \"'\"");
}

#[test]
fn test_map_ud_word_apostrophe_no_empty_stem() {
    // map_ud_word with an apostrophe-only PUNCT token must produce
    // "punct|'" (non-empty stem), not "punct|" (E342).
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let ud = UdWord::try_from(UdWordAnalysis {
        id: UdId::Single(2),
        text: "'".to_string(),
        lemma: "'".to_string(),
        upos: UdPunctable::Value(UniversalPos::Punct),
        xpos: None,
        feats: None,
        head: 1,
        deprel: "case".to_string(),
        deps: None,
        misc: None,
    })
    .expect("test analysis carries no padding feature");

    let mor = map_ud_word(&ud, &ctx).unwrap();
    let mut out = String::new();
    mor.write_chat(&mut out).unwrap();

    assert!(!out.ends_with('|'), "Empty stem produces E342: got {out:?}");
    // Should produce "punct|'": apostrophe preserved as stem
    assert_eq!(out, "punct|'", "Expected punct|' not punct|");
}

#[test]
fn test_unmapped_head_reference() {
    // A word's head points to a decimal ID (not in chunk index map).
    // Should return Err(InvalidHeadReference), not silently fall back to 0.
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let sentence = UdSentence {
        words: vec![
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(1),
                text: "dog".to_string(),
                lemma: "dog".to_string(),
                upos: UdPunctable::Value(UniversalPos::Noun),
                xpos: None,
                feats: None,
                head: 0,
                deprel: "root".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            // Decimal word (empty/enhanced token), not indexed in chunk map
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Decimal(1.1),
                text: "of".to_string(),
                lemma: "of".to_string(),
                upos: UdPunctable::Value(UniversalPos::Adp),
                xpos: None,
                feats: None,
                head: 1,
                deprel: "case".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(2),
                text: "cat".to_string(),
                lemma: "cat".to_string(),
                upos: UdPunctable::Value(UniversalPos::Noun),
                xpos: None,
                feats: None,
                // Head 99 does not exist in the chunk map
                head: 99,
                deprel: "nmod".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
        ],
    };
    // The walk refuses a head that is no word of the sentence, before any
    // `%gra` is built.
    let err = map_ud_sentence(&sentence, &ctx).unwrap_err();
    assert!(
        matches!(
            err,
            MappingError::Sentence(
                batchalign_transform::morphosyntax::alignment::UdSentenceError::HeadOutsideSentence {
                    word: 2,
                    head: 99
                }
            )
        ),
        "Expected HeadOutsideSentence, got: {err}"
    );
}

#[test]
fn test_no_root_in_ud_parse() {
    // All words have non-zero heads forming a chain, no root.
    // Should return Err(InvalidRoot), not silently use root_chunk_idx=0.
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let sentence = UdSentence {
        words: vec![
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(1),
                text: "the".to_string(),
                lemma: "the".to_string(),
                upos: UdPunctable::Value(UniversalPos::Det),
                xpos: None,
                feats: None,
                head: 2, // not root
                deprel: "det".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(2),
                text: "dog".to_string(),
                lemma: "dog".to_string(),
                upos: UdPunctable::Value(UniversalPos::Noun),
                xpos: None,
                feats: None,
                head: 1, // circular, but no head=0
                deprel: "nsubj".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
        ],
    };
    let err = map_ud_sentence(&sentence, &ctx).unwrap_err();
    assert!(
        matches!(err, MappingError::InvalidRoot { .. }),
        "Expected InvalidRoot for no-root parse, got: {err}"
    );
}
