//! Lexicon-licensed category constraint for English.
//!
//! Stanza's English model reads a sentence-final period as evidence for a
//! plural noun (`whoops .` becomes `whoop` + `Number=Plur`). The CHILDES MOR
//! lexicon licenses `whoops` only as a communicator, and MOR+POST would never
//! have produced that analysis. This rewrite applies the lexicon the way MOR
//! does: where the lexicon's verdict is unambiguous and Stanza's part of
//! speech contradicts it, the lexicon wins; everywhere else Stanza's analysis
//! is left alone. The dependency parse is kept, as the Cantonese POS override
//! keeps it: only the word's category, lemma and category-determined features
//! change.

mod whole_words;

use std::borrow::Borrow;
use std::cell::LazyCell;

use crate::morphosyntax::evidence::UtteranceEvidence;
use crate::morphosyntax::lexicon::{LexiconVerdict, LexiconVerdicts, NounVerdict};
use crate::morphosyntax::{UdPunctable, UdSentence, UniversalPos};

use super::discourse_marker::evidence_overturns;
use whole_words::{WholeWord, whole_words};

/// CHAT main tiers are lowercase, so a capitalized word is the transcriber
/// marking a proper name (`Gin (.) look at Momma !`): evidence the lexicon
/// does not carry, and a reason to leave the word alone.
fn is_transcriber_marked_name(text: &str) -> bool {
    text.chars().next().is_some_and(char::is_uppercase)
}

pub(super) fn rewrite_readings<E: Borrow<UtteranceEvidence>>(
    mut sentence: UdSentence,
    verdicts: &LexiconVerdicts,
    evidence: impl FnOnce() -> E,
) -> UdSentence {
    // The normal input can require a walk over the source CHAT tier. Only
    // eligible communicator candidates ask for isolation, sharing its result.
    let evidence = LazyCell::new(evidence);
    for word in whole_words(&mut sentence) {
        if let Some(plan) =
            ReadingRewrite::admit(word, verdicts, || LazyCell::force(&evidence).borrow())
        {
            plan.write();
        }
    }
    sentence
}

enum LicensedReading<'verdict> {
    IsolatedCommunicator,
    LexiconCommunicator,
    LexiconNoun(&'verdict NounVerdict),
}

/// This whole word can be rewritten once, with the verdict and original
/// category carried from admission into the write.
struct ReadingRewrite<'word, 'verdict> {
    word: WholeWord<'word>,
    original: UniversalPos,
    reading: LicensedReading<'verdict>,
}

impl<'word, 'verdict> ReadingRewrite<'word, 'verdict> {
    fn admit<'evidence>(
        word: WholeWord<'word>,
        verdicts: &'verdict LexiconVerdicts,
        evidence: impl Fn() -> &'evidence UtteranceEvidence,
    ) -> Option<Self> {
        let row = word.read();
        let UdPunctable::Value(original) = row.upos else {
            return None;
        };
        if is_transcriber_marked_name(&row.text) {
            return None;
        }
        let verdict = verdicts.verdict(&row.text)?;
        let reading = match verdict {
            LexiconVerdict::Communicator | LexiconVerdict::CommunicatorAmongOthers
                if evidence_overturns(original)
                    && word.isolation(&evidence).is_some_and(|i| i.is_isolated()) =>
            {
                LicensedReading::IsolatedCommunicator
            }
            LexiconVerdict::Communicator if original != UniversalPos::Intj => {
                LicensedReading::LexiconCommunicator
            }
            LexiconVerdict::Noun(noun)
                if !matches!(original, UniversalPos::Noun | UniversalPos::Propn) =>
            {
                LicensedReading::LexiconNoun(noun)
            }
            LexiconVerdict::Communicator
            | LexiconVerdict::CommunicatorAmongOthers
            | LexiconVerdict::Noun(_) => return None,
        };
        Some(Self {
            word,
            original,
            reading,
        })
    }

    fn write(self) {
        let Self {
            word,
            original,
            reading,
        } = self;
        let text = &word.read().text;
        match reading {
            LicensedReading::IsolatedCommunicator => {
                tracing::debug!(%text, from = ?original, "discourse marker: isolated communicator");
                word.write_communicator();
            }
            LicensedReading::LexiconCommunicator => {
                tracing::debug!(%text, from = ?original, "lexicon: communicator");
                word.write_communicator();
            }
            LicensedReading::LexiconNoun(noun) => {
                tracing::debug!(%text, from = ?original, "lexicon: noun");
                word.write_noun(noun);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::morphosyntax::evidence::{UtteranceEvidence, WordIsolation};
    use crate::morphosyntax::invariants::test_support::{mor_texts, punct, word};
    use crate::morphosyntax::lexicon::{NounNumber, RawVerdicts, VerdictSource};
    use crate::morphosyntax::{UdId, UdWord};

    fn verdicts() -> LexiconVerdicts {
        LexiconVerdicts::try_from(RawVerdicts {
            source: VerdictSource {
                repo: "test".into(),
                commit: "test".into(),
                path: "test".into(),
                generator: "test".into(),
            },
            communicator: vec!["whoops".into()],
            communicator_among_others: vec!["okay".into(), "see".into()],
            noun: vec![
                NounVerdict {
                    form: "doggy".into(),
                    lemma: "doggy".into(),
                    number: NounNumber::Singular,
                },
                NounVerdict {
                    form: "children".into(),
                    lemma: "child".into(),
                    number: NounNumber::Plural,
                },
            ],
        })
        .expect("test verdicts are well-formed")
    }

    fn with_xpos(mut word: UdWord, xpos: &str) -> UdWord {
        word.xpos = Some(xpos.to_string());
        word
    }

    fn range_parent(start: usize, end: usize, text: &str) -> UdWord {
        let mut w = word(0, text, "", UniversalPos::X, None, 0, "");
        w.id = UdId::Range(start, end);
        w
    }

    /// Exactly what Stanza 1.14.0 (`combined_charlm`) returns for `whoops .`
    /// when handed the terminator: a plural noun with lemma `whoop`.
    fn stanza_whoops() -> UdSentence {
        UdSentence {
            words: vec![
                with_xpos(
                    word(
                        1,
                        "whoops",
                        "whoop",
                        UniversalPos::Noun,
                        Some("Number=Plur"),
                        0,
                        "root",
                    ),
                    "NNS",
                ),
                punct(2, ".", 1),
            ],
        }
    }

    /// Guards: The English lexicon overrides the observed wrong categories of
    /// `whoops` and `banana`, and preserves the analysis for derivable `doggy`.
    /// Kind: contract
    /// Not a type: The embedded verdict/compiler policy and actual Stanza
    /// analyses determine each written MOR category and lemma.
    /// State: Three authored worker replies traverse the production dispatcher and mapper.
    /// Concurrency: No worker; the embedded verdict table is immutable.
    #[test]
    fn lexical_verdicts_project_to_written_morphology() {
        let banana = UdSentence {
            words: vec![
                with_xpos(
                    word(1, "banana", "banana", UniversalPos::Intj, None, 0, "root"),
                    "UH",
                ),
                punct(2, "!", 1),
            ],
        };
        let doggy = UdSentence {
            words: vec![
                with_xpos(
                    word(
                        1,
                        "doggy",
                        "doggy",
                        UniversalPos::Adj,
                        Some("Degree=Pos"),
                        0,
                        "root",
                    ),
                    "JJ",
                ),
                punct(2, "?", 1),
            ],
        };
        for (sentence, expected) in [
            (stanza_whoops(), "intj|whoops"),
            (banana, "noun|banana"),
            (doggy, "adj|doggy"),
        ] {
            assert_eq!(mor_texts(&sentence, UtteranceEvidence::none()), [expected]);
        }
    }

    /// Guards: `na` keeps its subword reading and `okay` becomes a
    /// communicator after a range parent and kept comma each count as one slot.
    /// Kind: contract
    /// Not a type: The provider's range and the authored isolation sequence
    /// jointly determine which readings the mapper writes.
    /// State: The authored UD rows and payload isolation traverse the real
    /// English dispatcher, embedded lexicon and mapper.
    /// Concurrency: The inputs are owned and the embedded lexicon is immutable.
    #[test]
    fn multiword_token_and_separator_keep_the_following_isolation_in_sync() {
        let sentence = UdSentence {
            words: vec![
                range_parent(1, 2, "gonna"),
                word(
                    1,
                    "gon",
                    "go",
                    UniversalPos::Verb,
                    Some("Tense=Pres|VerbForm=Part"),
                    0,
                    "root",
                ),
                word(2, "na", "to", UniversalPos::Part, None, 3, "mark"),
                word(
                    3,
                    "go",
                    "go",
                    UniversalPos::Verb,
                    Some("VerbForm=Inf"),
                    1,
                    "xcomp",
                ),
                punct(4, ",", 1),
                word(5, "there", "there", UniversalPos::Adv, None, 3, "advmod"),
                word(6, "too", "too", UniversalPos::Adv, None, 3, "advmod"),
                word(
                    7,
                    "okay",
                    "okay",
                    UniversalPos::Adj,
                    Some("Degree=Pos"),
                    1,
                    "advmod",
                ),
                punct(8, ".", 1),
            ],
        };
        let evidence = UtteranceEvidence::from_isolation(vec![
            WordIsolation {
                break_before: true,
                break_after: false,
            },
            WordIsolation {
                break_before: false,
                break_after: true,
            },
            WordIsolation {
                break_before: true,
                break_after: true,
            },
            WordIsolation {
                break_before: true,
                break_after: false,
            },
            WordIsolation {
                break_before: false,
                break_after: true,
            },
            WordIsolation {
                break_before: true,
                break_after: true,
            },
        ]);
        let mors = mor_texts(&sentence, evidence);
        assert!(mors[0].ends_with("~part|to"));
        assert_eq!(mors.last().map(String::as_str), Some("intj|okay"));
    }

    /// Guards: Only the contradictory noun reading changes. The new noun
    /// carries the lexical stem and number, while ranges, components,
    /// punctuation, names and already-licensed readings preserve the model.
    /// These cases never ask for a CHAT isolation projection.
    /// Kind: boundary
    /// Not a type: Stanza's supplied IDs, categories and spellings decide
    /// which real rows qualify. The lexicon supplies the number and stem.
    /// State: An authored UD sentence and admitted lexical verdicts. The
    /// test double refuses any request to compute the CHAT projection.
    /// Concurrency: No workers or mutable shared state.
    #[test]
    fn only_the_admitted_reading_changes() {
        let kept = vec![
            range_parent(1, 2, "whoops"),
            word(
                1,
                "whoops",
                "whoop",
                UniversalPos::Noun,
                Some("Number=Plur"),
                0,
                "root",
            ),
            word(2, "'s", "'s", UniversalPos::Part, None, 1, "case"),
            punct(3, "whoops", 1),
            word(4, "Doggy", "doggy", UniversalPos::Adj, None, 1, "amod"),
            word(5, "doggy", "doggy", UniversalPos::Propn, None, 1, "conj"),
            word(
                6,
                "whoop",
                "whoop",
                UniversalPos::Noun,
                Some("Number=Sing"),
                1,
                "conj",
            ),
            word(
                7,
                "whoops",
                "whoop",
                UniversalPos::Intj,
                None,
                1,
                "discourse",
            ),
            word(8, "okay", "okay", UniversalPos::Intj, None, 1, "discourse"),
            word(
                9,
                "see",
                "see",
                UniversalPos::Verb,
                Some("Mood=Imp|VerbForm=Fin"),
                1,
                "conj",
            ),
        ];
        let mut words = kept.clone();
        words.push(word(
            10,
            "children",
            "children",
            UniversalPos::Adj,
            None,
            1,
            "amod",
        ));
        let out = rewrite_readings(
            UdSentence { words },
            &verdicts(),
            || -> UtteranceEvidence { panic!("no admitted word needs an isolation projection") },
        );
        let (noun, unchanged) = out
            .words
            .split_last()
            .expect("authored sentence has a noun");
        assert_eq!(unchanged, kept);
        assert_eq!(noun.upos, UdPunctable::Value(UniversalPos::Noun));
        assert_eq!(noun.lemma, "child");
        assert_eq!(noun.features().to_string(), "Number=Plur");
        assert_eq!(
            noun.features()
                .get(crate::morphosyntax::FeatName::Number)
                .map(crate::morphosyntax::FeatValue::source),
            Some(crate::morphosyntax::FeatSource::Curated)
        );
        assert_eq!(noun.xpos.as_deref(), Some("NNS"));
    }
}
