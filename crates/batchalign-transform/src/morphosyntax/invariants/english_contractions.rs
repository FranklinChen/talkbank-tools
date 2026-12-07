//! English CHAT contractions that Stanza's multi-word-token vocabulary lacks.
//!
//! Stanza's English MWT expander knows `gonna`, `wanna` and `gotta` from its
//! training data and returns them as a range parent plus components (`gon` +
//! `na`), which the mapping renders as `verb|go-Part-Pres-S~part|to`. CHAT
//! transcribers also write `hafta`, `hasta`, `hadta`, `oughta`, `useta`,
//! `sposta`, `gimme`, `lemme` and `dunno`, which the expander has never seen:
//! it leaves them whole and the tagger invents a category and a lemma
//! (`aux|hafta-Fin-Ind-Pres-S2`, or `verb|haft-Inf-S`). Hinting the expander
//! to split them would only produce a seq2seq guess.
//!
//! The expansion of each of these is fixed, so it is done here, at the
//! post-depparse stage, by synthesizing exactly the shape Stanza produces for
//! the expanded words: a `Range` parent followed by its components, every
//! later id and head renumbered, and the tree reshaped the way Stanza parses
//! `have to put`: the host is the clause head and the verb it governs is its
//! `xcomp`, with `to` marking that verb. When Stanza read the whole token as
//! a dependent of that verb (an auxiliary, an adverb, an interjection), the
//! host is raised into the verb's position; the verb's clause-level
//! dependents (subject, auxiliaries, negation, punctuation) move to the
//! host, its arguments stay, and an adjunct goes with whichever of the two
//! it precedes or follows, which is where Stanza puts it. The person and number Stanza read off the subject
//! are kept on the finite part; the table supplies what the token hid (the
//! lemma, the tense the form spells, and the particle or pronoun).
//!
//! `gonna`, `wanna` and `gotta` are in the table as well, so a Stanza build
//! that fails to expand them gets the same treatment; the rewrite never
//! touches a token Stanza already expanded.

use std::ops::RangeInclusive;

use crate::morphosyntax::{
    CuratedFeats, FeatName, UdHead, UdId, UdSentence, UdWord, UdWordId, UniversalPos,
};

/// One component of an expanded contraction.
#[derive(Debug, Clone, Copy)]
struct Part {
    text: &'static str,
    lemma: &'static str,
    upos: UniversalPos,
    /// UD features the form itself spells. The finite part (`VerbForm=Fin`)
    /// also carries the `Person` and `Number` Stanza read off the subject
    /// for the whole token, where the table does not fix them.
    feats: CuratedFeats,
}

const TO: Part = Part {
    text: "to",
    lemma: "to",
    upos: UniversalPos::Part,
    feats: CuratedFeats::NONE,
};

const ME: Part = Part {
    text: "me",
    lemma: "I",
    upos: UniversalPos::Pron,
    feats: CuratedFeats::new("Case=Acc|Number=Sing|Person=1|PronType=Prs"),
};

const fn part(
    text: &'static str,
    lemma: &'static str,
    upos: UniversalPos,
    feats: &'static str,
) -> Part {
    Part {
        text,
        lemma,
        upos,
        feats: CuratedFeats::new(feats),
    }
}

const PRESENT: &str = "Mood=Ind|Tense=Pres|VerbForm=Fin";
const PRESENT_3SG: &str = "Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin";
const PAST: &str = "Mood=Ind|Tense=Past|VerbForm=Fin";
const IMPERATIVE: &str = "Mood=Imp|VerbForm=Fin";

/// The ways the contraction table can supply additional words. A table row
/// always names one host. Its shape determines where the other parts go and
/// whether the host may govern a following predicate.
enum ContractionShape {
    ToInfinitive,
    BareInfinitiveWithPronoun,
    ObjectPronoun,
    AuxiliaryNegation,
}

enum PronounAttachment {
    DirectObject,
    IndirectObject,
}

impl PronounAttachment {
    fn read(sentence: &UdSentence, id: UdWordId) -> Self {
        if sentence
            .words
            .iter()
            .any(|word| word.head.is(id) && word.deprel == "obj")
        {
            Self::IndirectObject
        } else {
            Self::DirectObject
        }
    }
}

enum TrailingPart {
    To,
    Me(PronounAttachment),
}

const DO_NOT: &[(Part, &str)] = &[
    (part("do", "do", UniversalPos::Aux, PRESENT), "aux"),
    (
        part("n't", "not", UniversalPos::Part, "Polarity=Neg"),
        "advmod",
    ),
];

/// The mandatory host is separate from its dependents. This layout supplies
/// every position used by the rewrite.
struct ContractionParts {
    host: Part,
    leading: &'static [(Part, &'static str)],
    trailing: Option<TrailingPart>,
}

/// The sentence and the lazily collected ranges from the model, in the
/// sentence's current ID space. Each write advances both together.
struct ContractionWalk {
    sentence: UdSentence,
    model_components: Option<Vec<RangeInclusive<usize>>>,
}

/// A table match admitted outside the model's ranges. Holds the sentence and
/// its range evidence through renumbering and replacement.
struct ContractionPlan<'sentence> {
    sentence: &'sentence mut UdSentence,
    model_components: &'sentence mut [RangeInclusive<usize>],
    row: usize,
    id: UdWordId,
    original: UdWord,
    parts: ContractionParts,
    governance: Governance,
}

impl ContractionParts {
    fn additional_words(&self) -> usize {
        self.leading.len() + usize::from(self.trailing.is_some())
    }
}

impl ContractionPlan<'_> {
    /// Install the expansion and return the next original row in the walk.
    fn write(self) -> usize {
        let Self {
            sentence,
            model_components,
            row,
            id,
            original,
            parts,
            governance,
        } = self;
        let shift = parts.additional_words();
        let host_id = id.after(parts.leading.len());

        renumber(sentence, id, shift, host_id);
        let shifted = |word: UdWordId| if word > id { word.after(shift) } else { word };
        let as_parsed = || (original.head.map_word(shifted), original.deprel.clone());
        let (attachment, governed) = match governance {
            Governance::ClauseHead { verb } | Governance::DanglingHead { verb } => {
                (as_parsed(), Some(shifted(verb)))
            }
            Governance::Raisable(predicate) => {
                let (attachment, verb) = predicate.raise(&mut sentence.words, shift, host_id);
                (attachment, Some(verb))
            }
            Governance::StandsAlone => (as_parsed(), None),
        };

        let replacement = build_parts(parts, &original, id, host_id, attachment, governed);
        sentence.words.splice(row..=row, replacement);
        for range in model_components {
            if *range.start() > id.get() {
                *range = range.start() + shift..=range.end() + shift;
            }
        }
        row + shift + 2
    }
}

/// One contraction: its surface form (ASCII lowercase), its parts, and what
/// its host governs.
struct Contraction {
    surface: &'static str,
    host: Part,
    shape: ContractionShape,
}

impl ContractionWalk {
    fn admit(&mut self, row: usize) -> Option<ContractionPlan<'_>> {
        let sentence = &mut self.sentence;
        let word = &sentence.words[row];
        if !matches!(word.id, UdId::Single(_)) {
            return None;
        }
        // Id 0 is reserved; the alignment walk diagnoses a sentence using it.
        let id = UdWordId::of_row(word)?;
        let contraction = expansion_of(&word.text)?;
        let model_components = self
            .model_components
            .get_or_insert_with(|| sentence.mwt_component_ranges().collect());
        if model_components
            .iter()
            .any(|range| range.contains(&id.get()))
        {
            return None;
        }

        let original = word.clone();
        let pronoun = || Some(TrailingPart::Me(PronounAttachment::read(sentence, id)));
        let governed = || Governance::read(sentence, &original, id);
        let (leading, trailing, governance) = match contraction.shape {
            ContractionShape::ToInfinitive => (&[][..], Some(TrailingPart::To), governed()),
            ContractionShape::BareInfinitiveWithPronoun => (&[][..], pronoun(), governed()),
            ContractionShape::ObjectPronoun => (&[][..], pronoun(), Governance::StandsAlone),
            ContractionShape::AuxiliaryNegation => (DO_NOT, None, Governance::StandsAlone),
        };
        Some(ContractionPlan {
            sentence,
            model_components,
            row,
            id,
            original,
            parts: ContractionParts {
                host: contraction.host,
                leading,
                trailing,
            },
            governance,
        })
    }
}

const fn infinitive(surface: &'static str, host: Part) -> Contraction {
    Contraction {
        surface,
        host,
        shape: ContractionShape::ToInfinitive,
    }
}

/// The contractions and their expansions.
const CONTRACTIONS: &[Contraction] = &[
    infinitive("hafta", part("have", "have", UniversalPos::Verb, PRESENT)),
    infinitive("havta", part("have", "have", UniversalPos::Verb, PRESENT)),
    infinitive(
        "hasta",
        part("has", "have", UniversalPos::Verb, PRESENT_3SG),
    ),
    infinitive("hadta", part("had", "have", UniversalPos::Verb, PAST)),
    infinitive(
        "oughta",
        part("ought", "ought", UniversalPos::Aux, "VerbForm=Fin"),
    ),
    infinitive("useta", part("used", "use", UniversalPos::Verb, PAST)),
    infinitive(
        "sposta",
        part(
            "supposed",
            "suppose",
            UniversalPos::Verb,
            "Tense=Past|VerbForm=Part",
        ),
    ),
    infinitive(
        "gonna",
        part(
            "going",
            "go",
            UniversalPos::Verb,
            "Tense=Pres|VerbForm=Part",
        ),
    ),
    infinitive("wanna", part("want", "want", UniversalPos::Verb, PRESENT)),
    infinitive("gotta", part("got", "get", UniversalPos::Verb, PAST)),
    Contraction {
        surface: "gimme",
        host: part("give", "give", UniversalPos::Verb, IMPERATIVE),
        shape: ContractionShape::ObjectPronoun,
    },
    Contraction {
        surface: "lemme",
        host: part("let", "let", UniversalPos::Verb, IMPERATIVE),
        shape: ContractionShape::BareInfinitiveWithPronoun,
    },
    Contraction {
        surface: "dunno",
        host: part("know", "know", UniversalPos::Verb, "VerbForm=Inf"),
        shape: ContractionShape::AuxiliaryNegation,
    },
];

/// The table entry for a surface form, if any. The surfaces are ASCII, so
/// the comparison needs no allocation.
fn expansion_of(text: &str) -> Option<&'static Contraction> {
    CONTRACTIONS
        .iter()
        .find(|c| text.eq_ignore_ascii_case(c.surface))
}

/// Expand, in place, every whole token the table knows that Stanza left as a
/// single word. Tokens Stanza already expanded are ranges and are skipped.
#[must_use]
pub(super) fn expand_english_contractions(sentence: UdSentence) -> UdSentence {
    let mut walk = ContractionWalk {
        sentence,
        model_components: None,
    };
    let mut row = 0;
    while row < walk.sentence.words.len() {
        row = match walk.admit(row) {
            Some(plan) => plan.write(),
            None => row + 1,
        };
    }
    walk.sentence
}

/// Relations that belong to the clause, not to the verb's own phrase: when
/// the host is raised over the verb they follow the host wherever they
/// stand.
const CLAUSE_LEVEL: &[&str] = &[
    "nsubj",
    "nsubj:pass",
    "nsubj:outer",
    "csubj",
    "csubj:pass",
    "expl",
    "punct",
    "discourse",
    "vocative",
    "parataxis",
    "dislocated",
];

/// The verb's own arguments: they stay with the verb wherever they stand
/// (`what dyou hafta do ?` keeps `what` as the object of `do`).
const VERB_ARGUMENTS: &[&str] = &["obj", "iobj", "xcomp", "ccomp", "compound:prt"];

/// Whether a dependent of the governed verb follows the host when the host
/// is raised. Clause-level relations always do and the verb's arguments
/// never do; everything else (auxiliaries, copulas, negation, markers,
/// conjunctions, adjuncts) belongs to the predicate it precedes or follows,
/// which is where Stanza attaches it in the expanded sentence: `do` and
/// `n't` in `I don't hafta go` to the host, `be` in `hafta be good` and a
/// final `now` to the verb.
fn moves_to_host(word: &UdWord, host: UdWordId) -> bool {
    if CLAUSE_LEVEL.contains(&word.deprel.as_str()) {
        return true;
    }
    if VERB_ARGUMENTS.contains(&word.deprel.as_str()) {
        return false;
    }
    matches!(word.id, UdId::Single(id) if id < host.get())
}

/// Move every id and head after the token down by `shift`; what depended on
/// the token now depends on the host.
fn renumber(sentence: &mut UdSentence, id: UdWordId, shift: usize, host_id: UdWordId) {
    for word in &mut sentence.words {
        word.id = match &word.id {
            UdId::Single(n) if *n > id.get() => UdId::Single(n + shift),
            UdId::Range(s, e) if *s > id.get() => UdId::Range(s + shift, e + shift),
            other => other.clone(),
        };
        word.head = word.head.map_word(|head| match head.cmp(&id) {
            std::cmp::Ordering::Equal => host_id,
            std::cmp::Ordering::Greater => head.after(shift),
            std::cmp::Ordering::Less => head,
        });
    }
}

/// The original row of a predicate proven present by the admission walk.
#[derive(Debug, PartialEq, Eq)]
struct RaisablePredicate {
    id: UdWordId,
    row: usize,
}

impl RaisablePredicate {
    /// Raise the host into this predicate's place. The plan still owns the
    /// same row layout, though IDs are now renumbered.
    fn raise(
        self,
        words: &mut [UdWord],
        shift: usize,
        host: UdWordId,
    ) -> ((UdHead, String), UdWordId) {
        let predicate_id = self.id.after(shift);
        let predicate = &mut words[self.row];
        let attachment = (
            predicate.head,
            std::mem::replace(&mut predicate.deprel, "xcomp".into()),
        );
        predicate.head = UdHead::Word(host);
        for word in words {
            if word.head.is(predicate_id)
                && word.id != UdId::Single(predicate_id.get())
                && moves_to_host(word, host)
            {
                word.head = UdHead::Word(host);
            }
        }
        (attachment, predicate_id)
    }
}

/// The range parent and the component words, ids from `id` upward.
fn build_parts(
    parts: ContractionParts,
    original: &UdWord,
    id: UdWordId,
    host_id: UdWordId,
    (host_head, host_deprel): (UdHead, String),
    governed: Option<UdWordId>,
) -> Vec<UdWord> {
    let shift = parts.additional_words();
    let mut replacement = Vec::with_capacity(shift + 2);
    // The range row carries no analysis of its own; its head is the root,
    // as on every range row the analysis sends.
    replacement.push(UdWord::synthetic(
        UdId::Range(id.get(), id.get() + shift),
        original.text.clone(),
        String::new(),
        UniversalPos::X,
        CuratedFeats::NONE,
        UdHead::Root,
        String::new(),
    ));
    let render = |id: UdWordId, part: Part, head: UdHead, deprel: String| {
        // The table's category and features, always: `gotta` renders as
        // `verb|get~part|to` from Stanza's own expansion, and `hafta` must
        // render the same way whether Stanza read the whole token as an
        // auxiliary, an adverb or an interjection.
        let mut word = UdWord::synthetic(
            UdId::Single(id.get()),
            part.text,
            part.lemma,
            part.upos,
            part.feats,
            head,
            deprel,
        );
        // The finite part keeps the person and number Stanza read off the
        // subject for the whole token, as the analysis's values.
        if word.has_finite_verb_form() {
            word.adopt_observed(original.features(), &[FeatName::Person, FeatName::Number]);
        }
        word
    };
    for (offset, &(part, deprel)) in parts.leading.iter().enumerate() {
        replacement.push(render(
            id.after(offset),
            part,
            UdHead::Word(host_id),
            deprel.into(),
        ));
    }
    replacement.push(render(host_id, parts.host, host_head, host_deprel));
    if let Some(trailing) = parts.trailing {
        let (part, head, relation) = match trailing {
            TrailingPart::To => (TO, governed.unwrap_or(host_id), "mark"),
            TrailingPart::Me(PronounAttachment::DirectObject) => (ME, host_id, "obj"),
            TrailingPart::Me(PronounAttachment::IndirectObject) => (ME, host_id, "iobj"),
        };
        replacement.push(render(
            host_id.after(1),
            part,
            UdHead::Word(head),
            relation.into(),
        ));
    }
    replacement
}

/// What the contraction token governs, read once from Stanza's parse by the
/// token's original ids ([`Governance::read`], its only constructor and the
/// one checked edge).
#[derive(Debug, PartialEq, Eq)]
enum Governance {
    /// Stanza already parsed the token as the clause head: `verb` is its
    /// `xcomp` (or `ccomp`) child, which the marker `to` attaches to.
    /// Nothing is raised.
    ClauseHead {
        /// The governed verb.
        verb: UdWordId,
    },
    /// Stanza attached the token to the predicate it governs, after it, as
    /// the kind of dependent a misread contraction becomes (a verb, or a
    /// copular predicate such as `good` in `you hafta be good`): the host is
    /// raised over that predicate.
    Raisable(RaisablePredicate),
    /// A raisable relation names an absent predicate. Retain the dangling
    /// head for model validation and withhold authority to raise it.
    DanglingHead { verb: UdWordId },
    /// Nothing to raise over: no infinitival complement, the token stands
    /// alone (`hafta .`), or Stanza made it anything other than a dependent
    /// of a following predicate (a relative-clause head with no complement
    /// child, a verb's subject or object).
    StandsAlone,
}

/// The relations by which Stanza attaches a whole contraction to the verb
/// it governs: what a misread `hafta` or `sposta` becomes (an auxiliary, an
/// adverb, an interjection, an unlabelled dependent, a copula). A positive,
/// closed set: any other relation (`nsubj`, `obj`, `nmod`, `acl:relcl`...)
/// says the token is an argument or modifier of a word it does not govern,
/// and raising over that word built a wrong `%gra` (2026-11-12 reviews).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RaisableRelation {
    Aux,
    Advmod,
    Discourse,
    Dep,
    Cop,
}

impl RaisableRelation {
    /// The raisable relation `deprel` names, by its universal part (so
    /// `aux:pass` is `aux`), or `None`.
    fn of(deprel: &str) -> Option<Self> {
        let universal = deprel
            .split_once(':')
            .map_or(deprel, |(universal, _)| universal);
        match universal {
            "aux" => Some(Self::Aux),
            "advmod" => Some(Self::Advmod),
            "discourse" => Some(Self::Discourse),
            "dep" => Some(Self::Dep),
            "cop" => Some(Self::Cop),
            _ => None,
        }
    }
}

impl Governance {
    /// Read what an infinitival contraction governs from Stanza's original ids.
    fn read(sentence: &UdSentence, original: &UdWord, id: UdWordId) -> Self {
        // The governed predicate always follows an English contraction; a
        // head before the token is a word it modifies, never one it governs.
        let proposed_head = original
            .head
            .word()
            .filter(|&head| head > id && RaisableRelation::of(&original.deprel).is_some());
        let mut predicate = None;
        for (row, word) in sentence.words.iter().enumerate() {
            let UdId::Single(number) = word.id else {
                continue;
            };
            if word.head.is(id)
                && matches!(word.deprel.as_str(), "xcomp" | "ccomp")
                && let Some(verb) = UdWordId::of_row(word)
            {
                return Self::ClauseHead { verb };
            }
            if predicate.is_none()
                && let Some(verb) = proposed_head
                && verb.get() == number
            {
                predicate = Some(RaisablePredicate { id: verb, row });
            }
        }
        match (predicate, proposed_head) {
            (Some(predicate), Some(_) | None) => Self::Raisable(predicate),
            (None, Some(verb)) => Self::DanglingHead { verb },
            (None, None) => Self::StandsAlone,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::morphosyntax::evidence::UtteranceEvidence;
    use crate::morphosyntax::invariants::EnglishGrammar;
    use crate::morphosyntax::invariants::test_support::{english, punct, word};
    use crate::morphosyntax::map_ud_sentence;
    use crate::morphosyntax::{FeatSource, FeatValue, UdPunctable};
    use talkbank_model::WriteChat;

    /// Stanza 1.14.0 for `you hafta put that one in .`: `hafta` is a single
    /// AUX attached to `put`, with the subject's person and number.
    fn stanza_hafta() -> UdSentence {
        UdSentence {
            words: vec![
                word(
                    1,
                    "you",
                    "you",
                    UniversalPos::Pron,
                    Some("Case=Nom|Person=2|PronType=Prs"),
                    3,
                    "nsubj",
                ),
                word(
                    2,
                    "hafta",
                    "hafta",
                    UniversalPos::Aux,
                    Some("Mood=Ind|Number=Sing|Person=2|Tense=Pres|VerbForm=Fin"),
                    3,
                    "aux",
                ),
                word(
                    3,
                    "put",
                    "put",
                    UniversalPos::Verb,
                    Some("VerbForm=Inf"),
                    0,
                    "root",
                ),
                word(
                    4,
                    "that",
                    "that",
                    UniversalPos::Det,
                    Some("Number=Sing|PronType=Dem"),
                    5,
                    "det",
                ),
                word(
                    5,
                    "one",
                    "one",
                    UniversalPos::Noun,
                    Some("Number=Sing"),
                    3,
                    "obj",
                ),
                word(6, "in", "in", UniversalPos::Adp, None, 3, "compound:prt"),
                punct(7, ".", 3),
            ],
        }
    }

    /// `the one you hafta read .`: `hafta` heads a relative clause on the
    /// NOUN `one` (`acl:relcl`), with `read` as its `ccomp` child. The host
    /// keeps the token's own attachment and is the clause head, so `to`
    /// marks the governed verb `read`, as UD parses `have to read`; nothing
    /// is attached under the noun as if it were a verb. Raising over
    /// whatever head the token had rewrote `one` as the host's `xcomp`.
    #[test]
    fn a_contraction_heading_a_relative_clause_is_not_raised_over_the_noun() {
        let sentence = UdSentence {
            words: vec![
                word(1, "the", "the", UniversalPos::Det, None, 2, "det"),
                word(
                    2,
                    "one",
                    "one",
                    UniversalPos::Noun,
                    Some("Number=Sing"),
                    0,
                    "root",
                ),
                word(
                    3,
                    "you",
                    "you",
                    UniversalPos::Pron,
                    Some("Case=Nom|Person=2|PronType=Prs"),
                    4,
                    "nsubj",
                ),
                word(
                    4,
                    "hafta",
                    "hafta",
                    UniversalPos::Verb,
                    Some("Mood=Ind|Tense=Pres|VerbForm=Fin"),
                    2,
                    "acl:relcl",
                ),
                word(
                    5,
                    "read",
                    "read",
                    UniversalPos::Verb,
                    Some("VerbForm=Inf"),
                    4,
                    "ccomp",
                ),
                punct(6, ".", 2),
            ],
        };
        let out = expand_english_contractions(sentence);
        let one = out
            .words
            .iter()
            .find(|w| w.text == "one")
            .expect("the noun");
        assert_eq!(one.deprel, "root", "the noun keeps its own relation");
        assert!(one.head.word().is_none(), "the noun stays the root");
        let have = out
            .words
            .iter()
            .find(|w| w.text == "have")
            .expect("the host");
        assert_eq!(
            have.deprel, "acl:relcl",
            "the host keeps the token's attachment"
        );
        let read = out
            .words
            .iter()
            .find(|w| w.text == "read")
            .expect("the governed verb");
        let to = out
            .words
            .iter()
            .find(|w| w.text == "to")
            .expect("the marker");
        assert!(
            to.head
                .word()
                .is_some_and(|head| UdId::Single(head.get()) == read.id),
            "`to` marks the governed verb, not the noun or the host: {to:?}"
        );
    }

    /// A contraction Stanza made the SUBJECT or OBJECT of a following verb
    /// (a mention, or a misrecognition: `what hafta means`) is an argument of
    /// that verb, not its governor, so nothing is raised over it.
    /// Guards: Subject and object readings of a mention leave the following verb as its governor.
    /// Kind: policy
    /// Not a type: The decision depends on the actual relation and head emitted by the model.
    /// State: Two authored UD argument readings exercise governance admission in memory.
    /// Concurrency: none
    #[test]
    fn a_contraction_that_is_an_argument_of_a_verb_stands_alone() {
        for relation in ["nsubj", "obj"] {
            let sentence = UdSentence {
                words: vec![
                    word(1, "what", "what", UniversalPos::Pron, None, 3, "obj"),
                    word(
                        2,
                        "hafta",
                        "hafta",
                        UniversalPos::Noun,
                        Some("Number=Sing"),
                        3,
                        relation,
                    ),
                    word(
                        3,
                        "means",
                        "mean",
                        UniversalPos::Verb,
                        Some("Mood=Ind|Tense=Pres|VerbForm=Fin"),
                        0,
                        "root",
                    ),
                    punct(4, ".", 3),
                ],
            };
            assert_eq!(
                Governance::read(
                    &sentence,
                    &sentence.words[1],
                    UdWordId::of_row(&sentence.words[1]).expect("id"),
                ),
                Governance::StandsAlone,
                "{relation}"
            );
        }
    }

    /// Guards: An adverbial contraction leaves an earlier predicate in place. A missing following head stays missing after renumbering and is rejected by model admission.
    /// Kind: boundary
    /// Not a type: The input head's position and whether an actual row carries its ID are model-supplied facts. The rewrite must preserve them in the earlier and dangling cases.
    /// State: Two authored UD responses exercise rewrite and production mapping in memory.
    /// Concurrency: none
    #[test]
    fn earlier_and_dangling_heads_do_not_authorize_raising() {
        use crate::morphosyntax::MappingError;
        use crate::morphosyntax::alignment::UdSentenceError;

        for (head, host_head, marker_head) in [(1, 1, 2), (9, 10, 10)] {
            let sentence = UdSentence {
                words: vec![
                    word(
                        1,
                        "go",
                        "go",
                        UniversalPos::Verb,
                        Some("VerbForm=Inf"),
                        0,
                        "root",
                    ),
                    word(2, "hafta", "hafta", UniversalPos::Adv, None, head, "advmod"),
                    punct(3, ".", 1),
                ],
            };
            let out = expand_english_contractions(sentence);
            assert_eq!(out.words[0].head, UdHead::Root);
            assert_eq!(
                (out.words[2].text.as_str(), out.words[2].head.conllu()),
                ("have", host_head)
            );
            assert_eq!(
                (out.words[3].text.as_str(), out.words[3].head.conllu()),
                ("to", marker_head)
            );
            match map_ud_sentence(&out, &english()) {
                Ok(_) => assert_eq!(head, 1),
                Err(MappingError::Sentence(UdSentenceError::HeadOutsideSentence {
                    head: missing,
                    ..
                })) => {
                    assert_eq!(head, 9);
                    assert_eq!(missing, host_head);
                }
                Err(error) => panic!("unexpected mapping failure: {error}"),
            }
        }
    }

    /// Guards: The whole-token reply writes the expanded contraction and a
    /// grammar rooted at its host. Tense comes from the table and person from
    /// the analysis, with both carried into the written form.
    /// Kind: contract
    /// Not a type: The mapper decides which stems, features and relation heads
    /// appear in CHAT for this particular Stanza analysis.
    /// State: An authored Stanza sentence enters the production dispatcher and mapper.
    /// Concurrency: No worker or external resources.
    #[test]
    fn hafta_writes_expanded_morphology_and_host_rooted_grammar() {
        let ctx = english();
        let rewritten = EnglishGrammar::for_context(&ctx)
            .expect("English fixture")
            .rewrite(stanza_hafta(), UtteranceEvidence::none);
        let have = rewritten
            .words
            .iter()
            .find(|word| word.id == UdId::Single(2))
            .expect("the first component of the authored contraction");
        let source = |name| have.features().get(name).map(FeatValue::source);
        assert_eq!(source(FeatName::Tense), Some(FeatSource::Curated));
        assert_eq!(source(FeatName::Person), Some(FeatSource::Analysis));
        let (mors, gras) = map_ud_sentence(&rewritten, &ctx).expect("mapping succeeds");
        let rendered_mor: Vec<_> = mors
            .iter()
            .map(talkbank_model::WriteChat::to_chat_string)
            .collect();
        assert_eq!(
            rendered_mor,
            vec![
                "pron|you-Prs-Nom-2",
                "verb|have-Fin-Ind-Pres-S2~part|to",
                "verb|put-Inf",
                "det|that-Dem-Sing",
                "noun|one",
                "adp|in",
            ]
        );
        let rendered: Vec<String> = gras
            .iter()
            .map(|g| {
                let mut out = String::new();
                g.write_chat(&mut out).expect("gra renders");
                out
            })
            .collect();
        assert_eq!(
            rendered,
            vec![
                "1|2|NSUBJ",
                "2|0|ROOT",
                "3|4|MARK",
                "4|2|XCOMP",
                "5|6|DET",
                "6|4|OBJ",
                "7|4|COMPOUND-PRT",
                "8|2|PUNCT",
            ]
        );
    }

    #[test]
    fn a_misread_host_takes_the_table_category_and_the_form_spells_its_tense() {
        // Stanza read `hadta` as an interjection with no features.
        let sentence = UdSentence {
            words: vec![
                word(
                    1,
                    "she",
                    "she",
                    UniversalPos::Pron,
                    Some("Case=Nom|Number=Sing|Person=3|PronType=Prs"),
                    3,
                    "nsubj",
                ),
                word(2, "hadta", "hadta", UniversalPos::Intj, None, 3, "aux"),
                word(
                    3,
                    "go",
                    "go",
                    UniversalPos::Verb,
                    Some("VerbForm=Inf"),
                    0,
                    "root",
                ),
            ],
        };
        let out = expand_english_contractions(sentence);
        let had = &out.words[2];
        assert_eq!(had.upos, UdPunctable::Value(UniversalPos::Verb));
        assert_eq!(had.lemma, "have");
        assert_eq!(
            had.features().to_string(),
            "Mood=Ind|Tense=Past|VerbForm=Fin"
        );
    }

    #[test]
    fn a_host_read_as_a_modifier_is_raised_over_the_verb() {
        // `gonna call him ?` with Stanza's `gonna` left whole as an adverb.
        let sentence = UdSentence {
            words: vec![
                word(1, "gonna", "gonna", UniversalPos::Adv, None, 2, "advmod"),
                word(
                    2,
                    "call",
                    "call",
                    UniversalPos::Verb,
                    Some("VerbForm=Inf"),
                    0,
                    "root",
                ),
                word(
                    3,
                    "him",
                    "he",
                    UniversalPos::Pron,
                    Some("Case=Acc|Person=3|PronType=Prs"),
                    2,
                    "obj",
                ),
            ],
        };
        let out = expand_english_contractions(sentence);
        assert_eq!(out.words[2].text, "to");
        // `going` takes the root, `call` becomes its xcomp, `to` marks `call`.
        assert_eq!(
            (out.words[2].head.conllu(), out.words[2].deprel.as_str()),
            (3, "mark")
        );
        assert_eq!(
            (out.words[1].head.conllu(), out.words[1].deprel.as_str()),
            (0, "root")
        );
        assert_eq!(
            (out.words[3].head.conllu(), out.words[3].deprel.as_str()),
            (1, "xcomp")
        );
        assert_eq!(
            (out.words[4].head.conllu(), out.words[4].deprel.as_str()),
            (3, "obj")
        );
        assert_eq!(out.words[1].upos, UdPunctable::Value(UniversalPos::Verb));
        assert_eq!(out.words[1].lemma, "go");
    }

    /// A host Stanza already made the clause head keeps its place; `to`
    /// marks its existing xcomp child.
    #[test]
    fn a_host_that_is_already_the_head_keeps_its_xcomp_child() {
        let sentence = UdSentence {
            words: vec![
                word(1, "I", "I", UniversalPos::Pron, None, 2, "nsubj"),
                word(
                    2,
                    "hafta",
                    "hafta",
                    UniversalPos::Verb,
                    Some(PRESENT),
                    0,
                    "root",
                ),
                word(
                    3,
                    "go",
                    "go",
                    UniversalPos::Verb,
                    Some("VerbForm=Inf"),
                    2,
                    "xcomp",
                ),
            ],
        };
        let out = expand_english_contractions(sentence);
        assert_eq!(
            (out.words[2].head.conllu(), out.words[2].deprel.as_str()),
            (0, "root")
        );
        assert_eq!(
            (out.words[3].head.conllu(), out.words[3].deprel.as_str()),
            (4, "mark")
        );
        assert_eq!(
            (out.words[4].head.conllu(), out.words[4].deprel.as_str()),
            (2, "xcomp")
        );
    }

    /// `gimme that`: `me` is the indirect object when the host already has
    /// an object, as Stanza parses `give me that`.
    #[test]
    fn gimme_with_an_object_makes_me_the_indirect_object() {
        let sentence = UdSentence {
            words: vec![
                word(
                    1,
                    "gimme",
                    "gimme",
                    UniversalPos::Verb,
                    Some(IMPERATIVE),
                    0,
                    "root",
                ),
                word(
                    2,
                    "that",
                    "that",
                    UniversalPos::Pron,
                    Some("Number=Sing|PronType=Dem"),
                    1,
                    "obj",
                ),
                punct(3, ".", 1),
            ],
        };
        let out = expand_english_contractions(sentence);
        assert_eq!(
            (
                out.words[2].text.as_str(),
                out.words[2].head.conllu(),
                out.words[2].deprel.as_str()
            ),
            ("me", 1, "iobj")
        );
        assert_eq!(
            (out.words[3].head.conllu(), out.words[3].deprel.as_str()),
            (1, "obj")
        );
    }

    /// `lemme see` with Stanza reading `lemme` as an interjection on `see`:
    /// `let` is raised, `see` is its bare-infinitive complement.
    #[test]
    fn lemme_is_raised_over_the_bare_infinitive() {
        let sentence = UdSentence {
            words: vec![
                word(
                    1,
                    "lemme",
                    "lemme",
                    UniversalPos::Intj,
                    None,
                    2,
                    "discourse",
                ),
                word(
                    2,
                    "see",
                    "see",
                    UniversalPos::Verb,
                    Some(IMPERATIVE),
                    0,
                    "root",
                ),
                punct(3, ".", 2),
            ],
        };
        let out = expand_english_contractions(sentence);
        let shape: Vec<(&str, usize, &str)> = out.words[1..]
            .iter()
            .map(|w| (w.text.as_str(), w.head.conllu(), w.deprel.as_str()))
            .collect();
        assert_eq!(
            shape,
            vec![
                ("let", 0, "root"),
                ("me", 1, "obj"),
                ("see", 1, "xcomp"),
                (".", 1, "punct")
            ]
        );
    }

    /// Guards: Expanding whole contractions on either side of a model range
    /// preserves the model's analysis and redirects heads to the expanded host.
    /// Kind: boundary
    /// Not a type: The model can supply the same spelling for a whole word
    /// and a component. The supplied IDs determine membership after a shift.
    /// State: An authored model sentence with a range between two contractions.
    /// Concurrency: none
    #[test]
    fn expands_whole_contractions_around_an_existing_model_range() {
        let mut parent = word(0, "gonna", "", UniversalPos::X, None, 0, "");
        parent.id = UdId::Range(3, 4);
        let sentence = UdSentence {
            words: vec![
                word(1, "I", "I", UniversalPos::Pron, None, 5, "nsubj"),
                word(2, "hafta", "have", UniversalPos::Verb, None, 5, "parataxis"),
                parent,
                word(3, "gon", "go", UniversalPos::Verb, None, 5, "xcomp"),
                word(
                    4,
                    "gonna",
                    "to",
                    UniversalPos::Verb,
                    Some("Tense=Pres|VerbForm=Part"),
                    3,
                    "mark",
                ),
                word(
                    5,
                    "dunno",
                    "dunno",
                    UniversalPos::Verb,
                    Some("Mood=Ind|Number=Sing|Person=1|Tense=Pres|VerbForm=Fin"),
                    0,
                    "root",
                ),
                punct(6, ".", 5),
            ],
        };
        let out = expand_english_contractions(sentence);
        let shape: Vec<_> = out
            .words
            .iter()
            .map(|w| (w.text.as_str(), &w.id, w.head.conllu(), w.deprel.as_str()))
            .collect();
        assert_eq!(
            shape,
            [
                ("I", &UdId::Single(1), 8, "nsubj"),
                ("hafta", &UdId::Range(2, 3), 0, ""),
                ("have", &UdId::Single(2), 8, "parataxis"),
                ("to", &UdId::Single(3), 2, "mark"),
                ("gonna", &UdId::Range(4, 5), 0, ""),
                ("gon", &UdId::Single(4), 8, "xcomp"),
                ("gonna", &UdId::Single(5), 4, "mark"),
                ("dunno", &UdId::Range(6, 8), 0, ""),
                ("do", &UdId::Single(6), 8, "aux"),
                ("n't", &UdId::Single(7), 8, "advmod"),
                ("know", &UdId::Single(8), 0, "root"),
                (".", &UdId::Single(9), 8, "punct"),
            ]
        );
        assert_eq!(
            out.words[8].features().to_string(),
            "Mood=Ind|Number=Sing|Person=1|Tense=Pres|VerbForm=Fin"
        );
        assert_eq!(
            out.words[6].features().to_string(),
            "Tense=Pres|VerbForm=Part"
        );
    }

    /// `I don't hafta go there .` with Stanza's `hafta` as an adverb of
    /// `go`: the subject follows the host; the auxiliary and negation
    /// precede the host and follow it too; `there` follows the verb and
    /// stays with it.
    #[test]
    fn raising_moves_clause_level_dependents_and_leaves_the_verbs_adjunct() {
        let sentence = UdSentence {
            words: vec![
                word(
                    1,
                    "I",
                    "I",
                    UniversalPos::Pron,
                    Some("Case=Nom|Number=Sing|Person=1|PronType=Prs"),
                    5,
                    "nsubj",
                ),
                word(
                    2,
                    "do",
                    "do",
                    UniversalPos::Aux,
                    Some("Mood=Ind|Number=Sing|Person=1|Tense=Pres|VerbForm=Fin"),
                    5,
                    "aux",
                ),
                word(
                    3,
                    "n't",
                    "not",
                    UniversalPos::Part,
                    Some("Polarity=Neg"),
                    5,
                    "advmod",
                ),
                word(4, "hafta", "hafta", UniversalPos::Adv, None, 5, "advmod"),
                word(
                    5,
                    "go",
                    "go",
                    UniversalPos::Verb,
                    Some("VerbForm=Inf"),
                    0,
                    "root",
                ),
                word(
                    6,
                    "there",
                    "there",
                    UniversalPos::Adv,
                    Some("PronType=Dem"),
                    5,
                    "advmod",
                ),
                punct(7, ".", 5),
            ],
        };
        let out = expand_english_contractions(sentence);
        let shape: Vec<(&str, usize, &str)> = out
            .words
            .iter()
            .filter(|w| matches!(w.id, UdId::Single(_)))
            .map(|w| (w.text.as_str(), w.head.conllu(), w.deprel.as_str()))
            .collect();
        assert_eq!(
            shape,
            vec![
                ("I", 4, "nsubj"),
                ("do", 4, "aux"),
                ("n't", 4, "advmod"),
                ("have", 0, "root"),
                ("to", 6, "mark"),
                ("go", 4, "xcomp"),
                ("there", 6, "advmod"),
                (".", 4, "punct"),
            ]
        );
    }

    /// `what dyou hafta do ?` keeps `what` as the object of `do`; a fronted
    /// `now` goes to the clause head, as Stanza attaches them in the
    /// expanded sentences.
    #[test]
    fn raising_keeps_the_verbs_arguments_and_moves_fronted_adjuncts() {
        let sentence = UdSentence {
            words: vec![
                word(1, "now", "now", UniversalPos::Adv, None, 5, "advmod"),
                word(
                    2,
                    "what",
                    "what",
                    UniversalPos::Pron,
                    Some("PronType=Int"),
                    5,
                    "obj",
                ),
                word(3, "you", "you", UniversalPos::Pron, None, 5, "nsubj"),
                word(
                    4,
                    "hafta",
                    "hafta",
                    UniversalPos::Aux,
                    Some(PRESENT),
                    5,
                    "aux",
                ),
                word(
                    5,
                    "do",
                    "do",
                    UniversalPos::Verb,
                    Some("VerbForm=Inf"),
                    0,
                    "root",
                ),
                punct(6, "?", 5),
            ],
        };
        let out = expand_english_contractions(sentence);
        let shape: Vec<(&str, usize, &str)> = out
            .words
            .iter()
            .filter(|w| matches!(w.id, UdId::Single(_)))
            .map(|w| (w.text.as_str(), w.head.conllu(), w.deprel.as_str()))
            .collect();
        assert_eq!(
            shape,
            vec![
                ("now", 4, "advmod"),
                ("what", 6, "obj"),
                ("you", 4, "nsubj"),
                ("have", 0, "root"),
                ("to", 6, "mark"),
                ("do", 4, "xcomp"),
                ("?", 4, "punct"),
            ]
        );
    }

    /// `you hafta be good .`: the copula belongs to the predicate `good`,
    /// which is what the host governs.
    #[test]
    fn raising_leaves_a_copula_with_its_predicate() {
        let sentence = UdSentence {
            words: vec![
                word(1, "you", "you", UniversalPos::Pron, None, 4, "nsubj"),
                word(
                    2,
                    "hafta",
                    "hafta",
                    UniversalPos::Aux,
                    Some(PRESENT),
                    4,
                    "aux",
                ),
                word(
                    3,
                    "be",
                    "be",
                    UniversalPos::Aux,
                    Some("VerbForm=Inf"),
                    4,
                    "cop",
                ),
                word(
                    4,
                    "good",
                    "good",
                    UniversalPos::Adj,
                    Some("Degree=Pos"),
                    0,
                    "root",
                ),
                punct(5, ".", 4),
            ],
        };
        let out = expand_english_contractions(sentence);
        let shape: Vec<(&str, usize, &str)> = out
            .words
            .iter()
            .filter(|w| matches!(w.id, UdId::Single(_)))
            .map(|w| (w.text.as_str(), w.head.conllu(), w.deprel.as_str()))
            .collect();
        assert_eq!(
            shape,
            vec![
                ("you", 2, "nsubj"),
                ("have", 0, "root"),
                ("to", 5, "mark"),
                ("be", 5, "cop"),
                ("good", 2, "xcomp"),
                (".", 2, "punct"),
            ]
        );
    }
}
