//! Finite-verb-requirement rescue for English copula-progressive constructions.
//!
//! Stanza reads `the sink's overflowing .` with `'s` as a possessive, leaving
//! the clause without a finite verb. It has misparsed this in two shapes:
//!
//! - through 1.14, a noun phrase: `sink` is `nmod:poss` of the `-ing` word,
//!   which is a NOUN carrying the NOUN lemma (`washing`, `barking`);
//! - from 1.15 (UD 2.18), `sink` is the `nsubj` of the `-ing` word, which is a
//!   VERB with `VerbForm=Ger` and a verbal lemma, while `'s` is still the
//!   possessive `case` marker on `sink`.
//!
//! Both are rewritten to the same analysis: `'s` is the finite copula `be`, the
//! `-ing` word the present participle heading the clause. The participle must
//! carry a VERB lemma. In the gerund shape Stanza supplies one; in the noun
//! shape the worker asks Stanza's lemmatizer for the word's verb reading and
//! sends it in the UD MISC field as `VerbReadingLemma=...`
//! (`batchalign/inference/_english_verb_reading.py`). Without a verb lemma
//! there is no rescue: a VERB with a noun lemma (`verb|barking`) is a
//! fabricated analysis, which is what this rule existed to prevent.

use crate::morphosyntax::{
    CuratedFeats, DepRel, FeatName, UdHead, UdId, UdPunctable, UdSentence, UdWord, UdWordId,
    UniversalPos, ud_pair_value,
};
use verb_lemma::VerbLemma;

/// The UD MISC key under which the worker sends an English `-ing` noun's
/// lemma as a verb. Must match `VERB_READING_LEMMA_MISC_KEY` in
/// `batchalign/inference/_english_verb_reading.py`.
pub const VERB_READING_LEMMA_MISC_KEY: &str = "VerbReadingLemma";

/// The rescue's analysis of `'s`: the finite copula, present, third person
/// singular.
const FINITE_COPULA_PRES_3SG: CuratedFeats =
    CuratedFeats::new("Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin");

/// The rescue's analysis of the `-ing` word: a present participle.
const PRESENT_PARTICIPLE: CuratedFeats = CuratedFeats::new("Tense=Pres|VerbForm=Part");

/// English-specific rewrite, in place. Returns the input untouched when no
/// rescue applies.
#[must_use]
pub(super) fn rescue_english_copula_progressive(mut sentence: UdSentence) -> UdSentence {
    if let Some(plan) = RescuePlan::admit(&mut sentence) {
        plan.write();
    }
    sentence
}

mod verb_lemma {
    /// The verb lemma the promoted `-ing` word will carry: a non-empty lemma
    /// from Stanza's own verbal analysis. Its field is private to this module,
    /// so [`VerbLemma::parse`] is the only way to make one and the rescue
    /// cannot promote a word to VERB with a missing or placeholder lemma.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) struct VerbLemma(String);

    impl VerbLemma {
        /// Stanza writes `_` for a lemma it could not produce; that and the
        /// empty string are not lemmas.
        pub(super) fn parse(raw: &str) -> Option<Self> {
            match raw {
                "" | "_" => None,
                lemma => Some(Self(lemma.to_string())),
            }
        }

        pub(super) fn into_string(self) -> String {
            self.0
        }
    }
}

/// A single syntactic word's position in the sentence and its dependency ID.
#[derive(Clone, Copy)]
struct SyntacticRow {
    index: usize,
    id: UdWordId,
}

impl SyntacticRow {
    fn read(index: usize, word: &UdWord) -> Option<Self> {
        Some(Self {
            index,
            id: single_id(word)?,
        })
    }
}

/// An `-ing` word in one of the two misparse shapes, with its verb lemma
/// when the analysis supplies one.
struct IngHead {
    row: SyntacticRow,
    verb_lemma: Option<VerbLemma>,
}

/// The admitted rows and verbal lemma belong to this exact sentence.
/// Admission establishes distinct IDs for the copula, subject and predicate.
struct RescuePlan<'sentence> {
    sentence: &'sentence mut UdSentence,
    part: SyntacticRow,
    subject: SyntacticRow,
    predicate: SyntacticRow,
    lemma: VerbLemma,
    displaced_root: Option<SyntacticRow>,
}

impl<'sentence> RescuePlan<'sentence> {
    fn admit(sentence: &'sentence mut UdSentence) -> Option<Self> {
        if sentence.words.iter().any(UdWord::has_finite_verb_form) {
            return None;
        }

        // Only sentences with a multi-word token (`sink's`) can carry the
        // possessive-particle misreading this rescue corrects.
        sentence.mwt_component_ranges().next()?;

        let (part_index, part) = sentence
            .words
            .iter()
            .enumerate()
            .find(|(_, w)| is_possessive_part(w))?;
        let part_row = SyntacticRow::read(part_index, part)?;
        let possessor_id = part.head.word()?;
        let (subject_index, possessor) = sentence
            .words
            .iter()
            .enumerate()
            .find(|(_, word)| single_id(word) == Some(possessor_id))?;
        let subject_row = SyntacticRow {
            index: subject_index,
            id: possessor_id,
        };
        if !matches!(
            possessor.upos,
            UdPunctable::Value(UniversalPos::Noun | UniversalPos::Propn)
        ) {
            return None;
        }

        if part_row.id == subject_row.id {
            return None;
        }
        let mut ing_heads = sentence
            .words
            .iter()
            .enumerate()
            .filter_map(|(index, word)| ing_head(index, word))
            .filter(|head| head.row.id != part_row.id && head.row.id != subject_row.id);
        let IngHead {
            row: predicate,
            verb_lemma,
        } = ing_heads.next()?;
        if ing_heads.next().is_some() {
            return None;
        }
        // Admit a possessor of the noun phrase or the subject of this gerund.
        match possessor.dep_rel() {
            DepRel::NmodPoss => {}
            DepRel::NSubj if possessor.head.is(predicate.id) => {}
            _ => return None,
        }
        let lemma = verb_lemma?;

        let (root_index, root) = sentence
            .words
            .iter()
            .enumerate()
            .find(|(_, w)| w.head == UdHead::Root && w.dep_rel() == DepRel::Root)?;
        let root = SyntacticRow::read(root_index, root)?;
        Some(Self {
            sentence,
            part: part_row,
            subject: subject_row,
            predicate,
            lemma,
            displaced_root: (root.id != predicate.id).then_some(root),
        })
    }

    fn write(self) {
        let Self {
            sentence,
            part,
            subject,
            predicate,
            lemma,
            displaced_root,
        } = self;
        let verb_id = predicate.id;
        let copula = &mut sentence.words[part.index];
        copula.upos = UdPunctable::Value(UniversalPos::Aux);
        copula.lemma = "be".to_string();
        copula.xpos = Some("VBZ".to_string());
        copula.apply_curated(FINITE_COPULA_PRES_3SG);
        copula.deprel = DepRel::Aux.as_str().to_string();
        copula.head = UdHead::Word(verb_id);

        let subject = &mut sentence.words[subject.index];
        subject.deprel = DepRel::NSubj.as_str().to_string();
        subject.head = UdHead::Word(verb_id);

        let predicate = &mut sentence.words[predicate.index];
        predicate.upos = UdPunctable::Value(UniversalPos::Verb);
        predicate.lemma = lemma.into_string();
        predicate.xpos = Some("VBG".to_string());
        predicate.apply_curated(PRESENT_PARTICIPLE);
        predicate.deprel = DepRel::Root.as_str().to_string();
        predicate.head = UdHead::Root;

        if let Some(root) = displaced_root {
            let old_root = &mut sentence.words[root.index];
            old_root.deprel = DepRel::Obj.as_str().to_string();
            old_root.head = UdHead::Word(verb_id);
            for word in &mut sentence.words {
                if word.head.is(root.id)
                    && single_id(word).is_some()
                    && matches!(
                        word.dep_rel(),
                        DepRel::Cc | DepRel::Punct | DepRel::Discourse | DepRel::Mark,
                    )
                {
                    word.head = UdHead::Word(verb_id);
                }
            }
        }
    }
}

/// The id of a syntactic word (a `UdId::Single` row); `None` for a range
/// row or an empty node.
fn single_id(word: &UdWord) -> Option<UdWordId> {
    match word.id {
        UdId::Single(_) => UdWordId::of_row(word),
        UdId::Range(..) | UdId::Decimal(_) => None,
    }
}

fn is_possessive_part(word: &UdWord) -> bool {
    matches!(&word.upos, UdPunctable::Value(UniversalPos::Part))
        && word.lemma == "'s"
        && word.dep_rel() == DepRel::Case
}

/// Classify a word as an `-ing` head of either misparse shape, once: a NOUN
/// (verb lemma from the worker's `VerbReadingLemma`), or a gerund VERB (verb
/// lemma from Stanza). Only single-id words can head the clause.
fn ing_head(index: usize, word: &UdWord) -> Option<IngHead> {
    let row = SyntacticRow::read(index, word)?;
    if !ends_with_ing(&word.text) {
        return None;
    }
    let verb_lemma = match &word.upos {
        UdPunctable::Value(UniversalPos::Noun) => {
            ud_pair_value(word.misc.as_deref(), VERB_READING_LEMMA_MISC_KEY)
                .and_then(VerbLemma::parse)
        }
        UdPunctable::Value(UniversalPos::Verb)
            if word.features().value(FeatName::VerbForm) == Some("Ger") =>
        {
            VerbLemma::parse(&word.lemma)
        }
        _ => return None,
    };
    Some(IngHead { row, verb_lemma })
}

fn ends_with_ing(text: &str) -> bool {
    text.len() >= 4 && text.as_bytes()[text.len() - 3..].eq_ignore_ascii_case(b"ing")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::morphosyntax::UdWordAnalysis;

    fn word(
        id: UdId,
        text: &str,
        lemma: &str,
        upos: UniversalPos,
        feats: Option<&str>,
        head: usize,
        deprel: &str,
    ) -> UdWord {
        UdWord::try_from(UdWordAnalysis {
            id,
            text: text.to_string(),
            lemma: lemma.to_string(),
            upos: UdPunctable::Value(upos),
            xpos: None,
            feats: feats.map(|s| s.to_string()),
            head,
            deprel: deprel.to_string(),
            deps: None,
            misc: None,
        })
        .expect("test analysis carries no padding feature")
    }

    /// `w` as the worker sends an English `-ing` noun: with its verb lemma.
    fn with_verb_reading(mut w: UdWord, lemma: &str) -> UdWord {
        w.misc = Some(format!("{VERB_READING_LEMMA_MISC_KEY}={lemma}"));
        w
    }

    fn punct_word(id: UdId, text: &str, head: usize) -> UdWord {
        UdWord::try_from(UdWordAnalysis {
            id,
            text: text.to_string(),
            lemma: text.to_string(),
            upos: UdPunctable::Punct(text.to_string()),
            xpos: None,
            feats: None,
            head,
            deprel: "punct".to_string(),
            deps: None,
            misc: None,
        })
        .expect("test analysis carries no padding feature")
    }

    fn range_parent(start: usize, end: usize, text: &str) -> UdWord {
        UdWord::try_from(UdWordAnalysis {
            id: UdId::Range(start, end),
            text: text.to_string(),
            lemma: String::new(),
            upos: UdPunctable::Value(UniversalPos::X),
            xpos: None,
            feats: None,
            head: 0,
            deprel: String::new(),
            deps: None,
            misc: None,
        })
        .expect("test analysis carries no padding feature")
    }

    fn fixture_sink() -> UdSentence {
        UdSentence {
            words: vec![
                word(
                    UdId::Single(1),
                    "and",
                    "and",
                    UniversalPos::Cconj,
                    None,
                    5,
                    "cc",
                ),
                word(
                    UdId::Single(2),
                    "the",
                    "the",
                    UniversalPos::Det,
                    Some("Definite=Def|PronType=Art"),
                    3,
                    "det",
                ),
                range_parent(3, 4, "sink's"),
                word(
                    UdId::Single(3),
                    "sink",
                    "sink",
                    UniversalPos::Noun,
                    Some("Number=Sing"),
                    5,
                    "nmod:poss",
                ),
                word(
                    UdId::Single(4),
                    "'s",
                    "'s",
                    UniversalPos::Part,
                    None,
                    3,
                    "case",
                ),
                with_verb_reading(
                    word(
                        UdId::Single(5),
                        "overflowing",
                        "overflow",
                        UniversalPos::Noun,
                        Some("Number=Sing"),
                        0,
                        "root",
                    ),
                    "overflow",
                ),
                punct_word(UdId::Single(6), ".", 5),
            ],
        }
    }

    fn fixture_lady() -> UdSentence {
        UdSentence {
            words: vec![
                word(
                    UdId::Single(1),
                    "the",
                    "the",
                    UniversalPos::Det,
                    Some("Definite=Def|PronType=Art"),
                    2,
                    "det",
                ),
                range_parent(2, 3, "lady's"),
                word(
                    UdId::Single(2),
                    "lady",
                    "lady",
                    UniversalPos::Noun,
                    Some("Number=Sing"),
                    5,
                    "nmod:poss",
                ),
                word(
                    UdId::Single(3),
                    "'s",
                    "'s",
                    UniversalPos::Part,
                    None,
                    2,
                    "case",
                ),
                with_verb_reading(
                    word(
                        UdId::Single(4),
                        "washing",
                        "washing",
                        UniversalPos::Noun,
                        Some("Number=Sing"),
                        5,
                        "compound",
                    ),
                    "wash",
                ),
                word(
                    UdId::Single(5),
                    "dishes",
                    "dish",
                    UniversalPos::Noun,
                    Some("Number=Plur"),
                    0,
                    "root",
                ),
                punct_word(UdId::Single(6), ".", 5),
            ],
        }
    }

    fn find_by_id(s: &UdSentence, id: usize) -> &UdWord {
        s.words
            .iter()
            .find(|w| w.id == UdId::Single(id))
            .expect("expected Single id to exist")
    }

    fn assert_unchanged(sentence: UdSentence) {
        let out = rescue_english_copula_progressive(sentence.clone());
        assert_eq!(sentence, out, "expected rule to be a no-op");
    }

    #[test]
    fn an_ing_subject_cannot_be_its_own_progressive_predicate() {
        let mut sentence = fixture_sink();
        // Controlled nominal reading: building's units, no independent
        // progressive predicate. Even a valid verbal reading of "building"
        // must not authorize a self-dependent subject/predicate rewrite.
        let subject = sentence
            .words
            .iter_mut()
            .find(|word| word.id == UdId::Single(3))
            .unwrap();
        subject.text = "building".into();
        subject.lemma = "building".into();
        *subject = with_verb_reading(subject.clone(), "build");
        let root = sentence
            .words
            .iter_mut()
            .find(|word| word.id == UdId::Single(5))
            .unwrap();
        root.text = "units".into();
        root.lemma = "unit".into();
        root.misc = None;
        assert_unchanged(sentence);
    }

    #[test]
    fn an_ing_subject_does_not_hide_a_distinct_progressive_predicate() {
        let mut sentence = fixture_sink();
        let subject = sentence
            .words
            .iter_mut()
            .find(|word| word.id == UdId::Single(3))
            .unwrap();
        subject.text = "building".into();
        subject.lemma = "building".into();
        *subject = with_verb_reading(subject.clone(), "build");
        let output = rescue_english_copula_progressive(sentence);
        assert_eq!(find_by_id(&output, 3).head.conllu(), 5);
        assert_eq!(find_by_id(&output, 5).head.conllu(), 0);
        assert_eq!(find_by_id(&output, 4).lemma, "be");
        assert!(crate::morphosyntax::alignment::UdTokens::walk(&output).is_ok());
    }

    #[test]
    fn sink_pattern_a_rewrite() {
        let out = rescue_english_copula_progressive(fixture_sink());
        let s = find_by_id(&out, 4);
        assert!(matches!(s.upos, UdPunctable::Value(UniversalPos::Aux)));
        assert_eq!(s.lemma, "be");
        assert_eq!(s.deprel, "aux");
        assert_eq!(s.head.conllu(), 5);
        assert!(s.has_finite_verb_form());
        // The rescue's own table wrote both words' features.
        for word in [s, find_by_id(&out, 5)] {
            assert!(
                word.features()
                    .iter()
                    .all(|(_, value)| value.source() == crate::morphosyntax::FeatSource::Curated)
            );
        }

        let v = find_by_id(&out, 5);
        assert!(matches!(v.upos, UdPunctable::Value(UniversalPos::Verb)));
        assert_eq!(v.deprel, "root");
        assert_eq!(v.head.conllu(), 0);
        assert_eq!(v.features().to_string(), "Tense=Pres|VerbForm=Part");

        let p = find_by_id(&out, 3);
        assert_eq!(p.deprel, "nsubj");
        assert_eq!(p.head.conllu(), 5);
    }

    #[test]
    fn lady_pattern_b_rewrite() {
        let out = rescue_english_copula_progressive(fixture_lady());
        let s = find_by_id(&out, 3);
        assert!(matches!(s.upos, UdPunctable::Value(UniversalPos::Aux)));
        assert_eq!(s.lemma, "be");
        assert_eq!(s.deprel, "aux");
        assert_eq!(s.head.conllu(), 4);

        let v = find_by_id(&out, 4);
        assert!(matches!(v.upos, UdPunctable::Value(UniversalPos::Verb)));
        // Stanza's NOUN lemma was `washing`; the verb carries the verb reading.
        assert_eq!(v.lemma, "wash");
        assert_eq!(v.deprel, "root");
        assert_eq!(v.head.conllu(), 0);
        assert_eq!(v.features().to_string(), "Tense=Pres|VerbForm=Part");

        let p = find_by_id(&out, 2);
        assert_eq!(p.deprel, "nsubj");
        assert_eq!(p.head.conllu(), 4);

        let old = find_by_id(&out, 5);
        assert_eq!(old.deprel, "obj");
        assert_eq!(old.head.conllu(), 4);

        let dot = find_by_id(&out, 6);
        assert_eq!(dot.head.conllu(), 4);
    }

    /// Stanza 1.15's shape: the subject is `nsubj` of a gerund VERB whose
    /// lemma is already verbal, and `'s` is still the possessive marker.
    fn fixture_sink_gerund() -> UdSentence {
        let mut s = fixture_sink();
        for w in &mut s.words {
            match w.id {
                UdId::Single(3) => w.deprel = "nsubj".to_string(),
                UdId::Single(5) => {
                    *w = word(
                        w.id.clone(),
                        &w.text,
                        &w.lemma,
                        UniversalPos::Verb,
                        Some("VerbForm=Ger"),
                        w.head.conllu(),
                        &w.deprel,
                    );
                }
                _ => {}
            }
        }
        s
    }

    #[test]
    fn gerund_shape_from_stanza_1_15_is_rescued() {
        let out = rescue_english_copula_progressive(fixture_sink_gerund());
        let s = find_by_id(&out, 4);
        assert!(matches!(s.upos, UdPunctable::Value(UniversalPos::Aux)));
        assert_eq!(s.lemma, "be");
        let v = find_by_id(&out, 5);
        assert!(matches!(v.upos, UdPunctable::Value(UniversalPos::Verb)));
        assert_eq!(v.lemma, "overflow");
        assert_eq!(v.features().to_string(), "Tense=Pres|VerbForm=Part");
        assert_eq!(find_by_id(&out, 3).deprel, "nsubj");
    }

    #[test]
    fn gerund_shape_whose_subject_heads_elsewhere_is_left_alone() {
        let mut s = fixture_sink_gerund();
        for w in &mut s.words {
            if w.id == UdId::Single(3) {
                w.head = UdHead::of_conllu(2);
            }
        }
        assert_unchanged(s);
    }

    /// Guards: A noun with an absent, empty or placeholder verb reading
    /// cannot authorize the progressive rewrite.
    /// Kind: boundary
    /// Not a type: The worker can send these raw MISC values. The authored
    /// sentence checks that refusal preserves the complete noun analysis.
    /// State: A model sentence otherwise eligible for copula rescue.
    /// Concurrency: none
    #[test]
    fn noun_shape_requires_a_verb_reading_from_the_model() {
        for reading in [None, Some(""), Some("_")] {
            let mut sentence = fixture_lady();
            let predicate = sentence
                .words
                .iter_mut()
                .find(|word| word.id == UdId::Single(4))
                .expect("fixture has a potential predicate");
            predicate.misc = reading.map(|lemma| format!("{VERB_READING_LEMMA_MISC_KEY}={lemma}"));
            assert_unchanged(sentence);
        }
    }

    #[test]
    fn negative_copula_adj_no_ing() {
        let s = UdSentence {
            words: vec![
                word(
                    UdId::Single(1),
                    "the",
                    "the",
                    UniversalPos::Det,
                    None,
                    2,
                    "det",
                ),
                range_parent(2, 3, "boy's"),
                word(
                    UdId::Single(2),
                    "boy",
                    "boy",
                    UniversalPos::Noun,
                    Some("Number=Sing"),
                    4,
                    "nmod:poss",
                ),
                word(
                    UdId::Single(3),
                    "'s",
                    "'s",
                    UniversalPos::Part,
                    None,
                    2,
                    "case",
                ),
                word(
                    UdId::Single(4),
                    "tall",
                    "tall",
                    UniversalPos::Adj,
                    Some("Degree=Pos"),
                    0,
                    "root",
                ),
                punct_word(UdId::Single(5), ".", 4),
            ],
        };
        assert_unchanged(s);
    }

    #[test]
    fn negative_existential_there_no_ing() {
        let s = UdSentence {
            words: vec![
                range_parent(1, 2, "there's"),
                word(
                    UdId::Single(1),
                    "there",
                    "there",
                    UniversalPos::Pron,
                    None,
                    2,
                    "expl",
                ),
                word(
                    UdId::Single(2),
                    "'s",
                    "be",
                    UniversalPos::Verb,
                    Some("Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin"),
                    0,
                    "root",
                ),
                word(UdId::Single(3), "a", "a", UniversalPos::Det, None, 4, "det"),
                word(
                    UdId::Single(4),
                    "cat",
                    "cat",
                    UniversalPos::Noun,
                    Some("Number=Sing"),
                    2,
                    "nsubj",
                ),
                punct_word(UdId::Single(5), ".", 2),
            ],
        };
        assert_unchanged(s);
    }

    #[test]
    fn ends_with_ing_predicate_is_conservative() {
        assert!(ends_with_ing("going"));
        assert!(ends_with_ing("WASHING"));
        assert!(!ends_with_ing("ing"));
        assert!(!ends_with_ing("dog"));
        assert!(!ends_with_ing("sinking things"));
    }
}
