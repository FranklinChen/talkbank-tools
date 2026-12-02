//! Core UD-to-CHAT mapping tests: simple POS, MWT assembly, GRA index shifting, feature mapping, generated-GRA validation, talkbank GRA conventions.

#![allow(unused_imports, dead_code)]

use super::*;

use crate::chat_ops::nlp::mapping::validate_generated_gra;
use crate::chat_ops::nlp::mapping::*;
use crate::chat_ops::nlp::{UdId, UdPunctable, UdSentence, UdWord, UniversalPos};
use crate::chat_ops::nlp::{clean_lemma, map_ud_word};
use talkbank_model::model::GrammaticalRelation;
use talkbank_model::model::dependent_tier::mor::Mor;

#[test]
fn test_simple_noun_mapping() {
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let ud = UdWord::try_from(UdWordAnalysis {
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
    .expect("test analysis carries no padding feature");

    let mor = map_ud_word(&ud, &ctx).unwrap();
    let mut out = String::new();
    mor.write_chat(&mut out).unwrap();
    // Python: noun|dog (UPOS lowercased)
    assert_eq!(out, "noun|dog");
}

#[test]
fn test_sanitization_prevents_corruption() {
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let ud = UdWord::try_from(UdWordAnalysis {
        id: UdId::Single(1),
        text: "bad|word".to_string(),
        lemma: "bad|word".to_string(), // Lemma contains a reserved CHAT character!
        upos: UdPunctable::Value(UniversalPos::Noun),
        xpos: None,
        feats: None,
        head: 0,
        deprel: "root".to_string(),
        deps: None,
        misc: None,
    })
    .expect("test analysis carries no padding feature");

    let mor = map_ud_word(&ud, &ctx).unwrap();
    let mut out = String::new();
    mor.write_chat(&mut out).unwrap();

    // clean_lemma takes everything before '|' → "bad"
    assert_eq!(out, "noun|bad");
    assert!(
        out.matches('|').count() == 1,
        "Sanitization failed to remove illegal reserved character '|' from stem"
    );
}

#[test]
fn test_mwt_assembly_english_dont() {
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let sentence = UdSentence {
        words: vec![
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Range(1, 2),
                text: "don't".to_string(),
                lemma: "do not".to_string(),
                upos: UdPunctable::Value(UniversalPos::Verb),
                xpos: None,
                feats: None,
                head: 0,
                deprel: "root".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(1),
                text: "do".to_string(),
                lemma: "do".to_string(),
                upos: UdPunctable::Value(UniversalPos::Aux),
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
                text: "n't".to_string(),
                lemma: "not".to_string(),
                upos: UdPunctable::Value(UniversalPos::Part),
                xpos: None,
                feats: None,
                head: 1,
                deprel: "advmod".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
        ],
    };

    let mors = map_ud_sentence_to_mors(&sentence, &ctx);
    assert_eq!(mors.len(), 1);
    let mut out = String::new();
    mors[0].write_chat(&mut out).unwrap();

    // AUX "do" and PART "not" have no features here, so neither gets a
    // suffix (see the POS Mapping table in the book's morphosyntax reference).
    assert_eq!(out, "aux|do~part|not");
}

/// Guards: A multi-word token's components become separate %gra chunks, so a later word's UD head is renumbered to its component's chunk position and the terminator attaches to the root chunk.
/// Kind: wire
/// Not a type: `build_gra_and_validate` already resolves every head through the chunk map, so an unmapped head cannot be written; which chunk a UD id lands in depends on the tagger's range lines, and only this mapping shows the renumbering is right.
/// State: none
/// Concurrency: none
#[test]
fn test_gra_index_shifting_with_mwt() {
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let sentence = UdSentence {
        words: vec![
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Range(1, 2),
                text: "don't".to_string(),
                lemma: "do not".to_string(),
                upos: UdPunctable::Value(UniversalPos::Verb),
                xpos: None,
                feats: None,
                head: 0,
                deprel: "root".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(1),
                text: "do".to_string(),
                lemma: "do".to_string(),
                upos: UdPunctable::Value(UniversalPos::Aux),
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
                text: "n't".to_string(),
                lemma: "not".to_string(),
                upos: UdPunctable::Value(UniversalPos::Part),
                xpos: None,
                feats: None,
                head: 1,
                deprel: "advmod".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(3),
                text: "go".to_string(),
                lemma: "go".to_string(),
                upos: UdPunctable::Value(UniversalPos::Verb),
                xpos: None,
                feats: None,
                head: 1,
                deprel: "conj".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
        ],
    };

    let (_mors, gras) = map_ud_sentence(&sentence, &ctx).unwrap();

    // MWT "don't" produces 2 chunks (do + n't), "go" is 1 chunk, + terminator = 4
    // Chunk indices: do=1, n't=2, go=3, .=4
    assert_eq!(gras.len(), 4);

    // "do" component (root: head=0)
    assert_eq!(gras[0].index().get(), 1);
    assert_eq!(gras[0].head().as_raw(), 0);
    assert_eq!(gras[0].relation().as_str(), "ROOT");

    // "n't" component (advmod of "do", chunk 1)
    assert_eq!(gras[1].index().get(), 2);
    assert_eq!(gras[1].head().as_raw(), 1);
    assert_eq!(gras[1].relation().as_str(), "ADVMOD");

    // "go" (conj of "do", chunk 1)
    assert_eq!(gras[2].index().get(), 3);
    assert_eq!(gras[2].head().as_raw(), 1);
    assert_eq!(gras[2].relation().as_str(), "CONJ");

    // Terminator
    assert_eq!(gras[3].index().get(), 4);
    assert_eq!(gras[3].head().as_raw(), 1);
    assert_eq!(gras[3].relation().as_str(), "PUNCT");
}

#[test]
fn test_feature_mapping_plural() {
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let ud = UdWord::try_from(UdWordAnalysis {
        id: UdId::Single(1),
        text: "dogs".to_string(),
        lemma: "dog".to_string(),
        upos: UdPunctable::Value(UniversalPos::Noun),
        xpos: None,
        feats: Some("Number=Plur".to_string()),
        head: 0,
        deprel: "root".to_string(),
        deps: None,
        misc: None,
    })
    .expect("test analysis carries no padding feature");

    let mor = map_ud_word(&ud, &ctx).unwrap();
    let mut out = String::new();
    mor.write_chat(&mut out).unwrap();
    // Python: noun|dog-Plur (NOUN suffix: Number kept as-is)
    assert_eq!(out, "noun|dog-Plur");
}

#[test]
fn test_feature_mapping_past_tense() {
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let ud = UdWord::try_from(UdWordAnalysis {
        id: UdId::Single(1),
        text: "walked".to_string(),
        lemma: "walk".to_string(),
        upos: UdPunctable::Value(UniversalPos::Verb),
        xpos: None,
        feats: Some("Tense=Past".to_string()),
        head: 0,
        deprel: "root".to_string(),
        deps: None,
        misc: None,
    })
    .expect("test analysis carries no padding feature");

    let mor = map_ud_word(&ud, &ctx).unwrap();
    let mut out = String::new();
    mor.write_chat(&mut out).unwrap();
    // No VerbForm or Number in the analysis: only the observed `Past` is
    // written.
    assert_eq!(out, "verb|walk-Past");
}

#[test]
fn test_english_gerund_fix() {
    let ctx = MappingContext {
        lang: talkbank_model::model::LanguageCode::new("en").expect("valid test language code"),
    };
    let ud = UdWord::try_from(UdWordAnalysis {
        id: UdId::Single(1),
        text: "walking".to_string(),
        lemma: "walk".to_string(),
        upos: UdPunctable::Value(UniversalPos::Noun),
        xpos: None,
        feats: None,
        head: 0,
        deprel: "root".to_string(),
        deps: None,
        misc: None,
    })
    .expect("test analysis carries no padding feature");

    let mor = map_ud_word(&ud, &ctx).unwrap();
    let mut out = String::new();
    mor.write_chat(&mut out).unwrap();
    // No `Ger` by spelling: BA2 added one to any English noun ending in
    // `-ing`; nothing in the analysis says so, so nothing is written.
    assert_eq!(out, "noun|walk");
}

/// Guards: A relation list with neither a ROOT-headed word nor a ROOT self-loop is refused as InvalidRoot, the gate the L2 splice relies on after it rewrites %gra.
/// Kind: policy
/// Not a type: `GraHeadRef` makes each head ROOT-or-word, but rootedness belongs to the whole list; the mapper's builder refuses a rootless sentence earlier, so this branch is reached by spliced relations built from two tagger outputs.
/// State: none
/// Concurrency: none
#[test]
fn test_validate_generated_gra_rejects_no_root() {
    let gras = vec![
        GrammaticalRelation::from_numbers(
            1,
            2,
            talkbank_model::GrammaticalRelationType::new("SUBJ")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
        GrammaticalRelation::from_numbers(
            2,
            3,
            talkbank_model::GrammaticalRelationType::new("ROOT")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
        GrammaticalRelation::from_numbers(
            3,
            1,
            talkbank_model::GrammaticalRelationType::new("OBJ").expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
        GrammaticalRelation::from_numbers(
            4,
            1,
            talkbank_model::GrammaticalRelationType::new("PUNCT")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
    ];
    let err = validate_generated_gra(&gras).unwrap_err();
    assert!(
        matches!(err, MappingError::InvalidRoot { .. }),
        "Expected InvalidRoot, got: {err}"
    );
}

/// Guards: Two ROOT relations among the non-terminator words are refused, although each relation alone is well formed.
/// Kind: policy
/// Not a type: Root count is a fact about the list, not a relation; the builder writes `GraHeadRef::Root` for every `ChunkHead::Root` the tagger reports, so a two-root analysis reaches this check rather than any constructor.
/// State: none
/// Concurrency: none
#[test]
fn test_validate_generated_gra_rejects_multiple_roots() {
    let gras = vec![
        GrammaticalRelation::from_numbers(
            1,
            1,
            talkbank_model::GrammaticalRelationType::new("ROOT")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
        GrammaticalRelation::from_numbers(
            2,
            2,
            talkbank_model::GrammaticalRelationType::new("ROOT")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
        GrammaticalRelation::from_numbers(
            3,
            1,
            talkbank_model::GrammaticalRelationType::new("PUNCT")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
    ];
    let err = validate_generated_gra(&gras).unwrap_err();
    assert!(
        matches!(err, MappingError::InvalidRoot { .. }),
        "Expected InvalidRoot, got: {err}"
    );
}

/// Guards: Two words headed by each other (a FLAT/APPOS loop beside a valid root) are refused as CircularDependency instead of being written as a tree.
/// Kind: policy
/// Not a type: Acyclicity needs a walk over every head; the heads are tagger data, and no per-relation type can see a loop that exists only across two relations.
/// State: none
/// Concurrency: none
#[test]
fn test_validate_generated_gra_rejects_cycle() {
    let gras = vec![
        GrammaticalRelation::from_numbers(
            1,
            2,
            talkbank_model::GrammaticalRelationType::new("FLAT")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
        GrammaticalRelation::from_numbers(
            2,
            1,
            talkbank_model::GrammaticalRelationType::new("APPOS")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
        GrammaticalRelation::from_numbers(
            3,
            3,
            talkbank_model::GrammaticalRelationType::new("ROOT")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
        GrammaticalRelation::from_numbers(
            4,
            3,
            talkbank_model::GrammaticalRelationType::new("PUNCT")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
    ];
    let err = validate_generated_gra(&gras).unwrap_err();
    assert!(
        matches!(err, MappingError::CircularDependency { .. }),
        "Expected CircularDependency, got: {err}"
    );
}

/// Guards: A head pointing past the last relation (word 99 in a three-relation list) is refused as InvalidHeadReference.
/// Kind: policy
/// Not a type: `SemanticWordIndex1` rules out zero but not a position beyond the utterance; the upper bound is the list length, known only once the whole tier exists.
/// State: none
/// Concurrency: none
#[test]
fn test_validate_generated_gra_rejects_invalid_head() {
    let gras = vec![
        GrammaticalRelation::from_numbers(
            1,
            99,
            talkbank_model::GrammaticalRelationType::new("SUBJ")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
        GrammaticalRelation::from_numbers(
            2,
            2,
            talkbank_model::GrammaticalRelationType::new("ROOT")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
        GrammaticalRelation::from_numbers(
            3,
            2,
            talkbank_model::GrammaticalRelationType::new("PUNCT")
                .expect("fixture relation spelling"),
        )
        .expect("fixture relation"),
    ];
    let err = validate_generated_gra(&gras).unwrap_err();
    assert!(
        matches!(err, MappingError::InvalidHeadReference { .. }),
        "Expected InvalidHeadReference, got: {err}"
    );
}

/// Guards: UD deprels reach %gra in TalkBank spelling (upper case, `acl:relcl` as ACL-RELCL), the root keeps head 0, and the terminator's PUNCT points at the root word even when the root is not the first word.
/// Kind: wire
/// Not a type: `normalize_deprel` chooses the spelling before `GrammaticalRelationType` admits it; the colon-to-dash and case rules are a TalkBank convention applied to tagger strings, and the terminator's attachment is a placement the builder chooses.
/// State: none
/// Concurrency: none
#[test]
fn test_gra_talkbank_conventions() {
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
                head: 2,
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
                head: 0,
                deprel: "root".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(3),
                text: "that".to_string(),
                lemma: "that".to_string(),
                upos: UdPunctable::Value(UniversalPos::Pron),
                xpos: None,
                feats: None,
                head: 4,
                deprel: "nsubj".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(4),
                text: "barks".to_string(),
                lemma: "bark".to_string(),
                upos: UdPunctable::Value(UniversalPos::Verb),
                xpos: None,
                feats: None,
                head: 2,
                // UD uses colon for subtypes: "acl:relcl"
                deprel: "acl:relcl".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
        ],
    };

    let (_mors, gras) = map_ud_sentence(&sentence, &ctx).unwrap();

    // 4 words + 1 terminator
    assert_eq!(gras.len(), 5);

    // Convention 1: ROOT head=0 (virtual root node)
    assert_eq!(gras[1].index().get(), 2);
    assert_eq!(
        gras[1].head().as_raw(),
        0,
        "ROOT head must be 0 (virtual root)"
    );
    assert_eq!(gras[1].relation().as_str(), "ROOT");

    // Convention 2: UD colon subtypes become TalkBank dashes
    assert_eq!(gras[3].index().get(), 4);
    assert_eq!(gras[3].head().as_raw(), 2);
    assert_eq!(
        gras[3].relation().as_str(),
        "ACL-RELCL",
        "TalkBank uses dashes for subtypes, not colons"
    );

    // Convention 3: All labels uppercase
    assert_eq!(gras[0].relation().as_str(), "DET");
    assert_eq!(gras[2].relation().as_str(), "NSUBJ");

    // Convention 4: Terminator PUNCT head points to ROOT word
    assert_eq!(gras[4].index().get(), 5);
    assert_eq!(
        gras[4].head().as_raw(),
        2,
        "Terminator PUNCT head must point to ROOT word"
    );
    assert_eq!(gras[4].relation().as_str(), "PUNCT");
}
