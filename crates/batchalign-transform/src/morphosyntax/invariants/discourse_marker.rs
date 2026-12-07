//! Tag questions and stand-alone responses: `... (.) okay ?`, `oh (.) okay .`
//!
//! A word the lexicon licenses as a communicator among other categories
//! (`okay` is an adjective too) is genuinely ambiguous to MOR, and Stanza,
//! shown the terminator, resolves it as the adjective in a tag question:
//! `put the lady on the chair (.) okay ?` came out as `adj|okay-S1`. What
//! settles it is not in the words Stanza saw but in the transcript: the
//! transcriber set the word off with a pause, and a word set off on both
//! sides (pause, separator or utterance edge) is a discourse element.
//!
//! Which readings the evidence can overturn is decided by whether the
//! reading can head an utterance on its own. An imperative can (`look !`,
//! `see ?`, `wait .` are complete clauses, and UD tags them VERB), so a verb
//! or auxiliary reading stands. An isolated adjective, adverb, determiner,
//! noun or pronoun cannot be a whole utterance without an elided predicate,
//! so when the lexicon has the communicator reading, that is the one:
//! `okay ?`, `right .`, `no (.) ...`, `boom !`, `oh (.) my .`. Measured on
//! the 100 Bates files against the isolation evidence, and against 716
//! files of CLAN MOR+POST output for the convention on `see` (verb, 124 of
//! 124) versus `okay` (communicator, 731 of 768).
//!
//! Pure communicators (`whoops`) are handled by the lexicon rule without
//! needing evidence.

use crate::morphosyntax::UniversalPos;

/// Whether an isolated word with this Stanza category takes the lexicon's
/// communicator reading. Exhaustive so a new category is a decision, not a
/// fall-through.
pub(super) const fn evidence_overturns(upos: UniversalPos) -> bool {
    match upos {
        // A predicate or a name stands on its own.
        UniversalPos::Verb
        | UniversalPos::Aux
        | UniversalPos::Propn
        | UniversalPos::Intj
        | UniversalPos::Punct
        | UniversalPos::Num
        | UniversalPos::Sym => false,
        // A response token, a tag, a vocative, an onomatopoeia.
        UniversalPos::Adj
        | UniversalPos::Adv
        | UniversalPos::Det
        | UniversalPos::Noun
        | UniversalPos::Pron
        | UniversalPos::Adp
        | UniversalPos::Part
        | UniversalPos::Cconj
        | UniversalPos::Sconj
        | UniversalPos::X => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::morphosyntax::UdSentence;
    use crate::morphosyntax::evidence::{UtteranceEvidence, WordIsolation};
    use crate::morphosyntax::invariants::test_support::{mor_texts, punct, word};

    /// Stanza 1.14.0 for `put the lady on the chair (.) okay ?`: `okay` is an
    /// adjective modifying `put`.
    fn stanza_tag_okay() -> UdSentence {
        UdSentence {
            words: vec![
                word(
                    1,
                    "put",
                    "put",
                    UniversalPos::Verb,
                    Some("Mood=Imp|VerbForm=Fin"),
                    0,
                    "root",
                ),
                word(
                    2,
                    "the",
                    "the",
                    UniversalPos::Det,
                    Some("Definite=Def|PronType=Art"),
                    3,
                    "det",
                ),
                word(
                    3,
                    "lady",
                    "lady",
                    UniversalPos::Noun,
                    Some("Number=Sing"),
                    1,
                    "obj",
                ),
                word(4, "on", "on", UniversalPos::Adp, None, 6, "case"),
                word(
                    5,
                    "the",
                    "the",
                    UniversalPos::Det,
                    Some("Definite=Def|PronType=Art"),
                    6,
                    "det",
                ),
                word(
                    6,
                    "chair",
                    "chair",
                    UniversalPos::Noun,
                    Some("Number=Sing"),
                    1,
                    "obl",
                ),
                word(
                    7,
                    "okay",
                    "okay",
                    UniversalPos::Adj,
                    Some("Degree=Pos"),
                    1,
                    "advmod",
                ),
                punct(8, "?", 1),
            ],
        }
    }

    fn evidence(isolated_last: bool, n: usize) -> UtteranceEvidence {
        if !isolated_last {
            return UtteranceEvidence::none();
        }
        UtteranceEvidence::from_isolation(
            (0..n)
                .map(|i| WordIsolation {
                    break_before: i + 1 == n,
                    break_after: i + 1 == n || i + 2 == n,
                })
                .collect(),
        )
    }

    /// Guards: The same ambiguous `okay` analysis writes as an interjection
    /// with an isolating pause and as an adjective without one.
    /// Kind: contract
    /// Not a type: The lexical ambiguity and the isolation evidence together
    /// determine the written reading.
    /// State: An authored provider sentence enters the real dispatcher and writer
    /// with both evidence choices, using the embedded lexicon.
    /// Concurrency: The fixture is local and the embedded lexicon is immutable.
    #[test]
    fn isolation_selects_the_written_reading_of_okay() {
        let sentence = stanza_tag_okay();
        for (isolated, expected) in [(true, "intj|okay"), (false, "adj|okay")] {
            let mors = mor_texts(&sentence, evidence(isolated, 7));
            assert_eq!(mors.last().map(String::as_str), Some(expected));
        }
    }
}
