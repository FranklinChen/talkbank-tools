//! Runs of consecutive one-character Han words, and the proof that a lexical
//! segmenter's words re-spell each run exactly.
//!
//! Two stages read Han text written one character per word and need the
//! words a lexicon finds in it: transcribe, which merges a recognizer's timed
//! characters into words (`asr_postprocess::word_segmentation`), and
//! utterance segmentation, which keeps a model's cut out of a lexical word
//! (`crate::utseg_lexical`). This module is the one owner of what a run is
//! and of the re-spelling check, so the two cannot come to disagree.
//!
//! ```text
//! word sequences --(HanRuns::find)--> None (no run)
//!                                \-> HanRuns --(texts)--> a segmenter
//! HanRuns + token lists --(HanRuns::respelled_by)--> SegmentedRuns (per sequence)
//! ```
//!
//! A segmenter is outside code (a lexicon in a Python worker, or a Rust
//! crate), so its answer is evidence to admit, never trusted: a token list
//! that dropped, added or changed a character would put a word boundary, or
//! a timing, where no word is. [`SegmentedRuns`] exists only for an answer
//! that re-spells every run exactly.

/// The character of a word that is exactly one Han character: the one test
/// of what may join a run, shared by every caller that reads words as text.
#[must_use]
pub fn sole_han(word: &str) -> Option<char> {
    let mut characters = word.chars();
    match (characters.next(), characters.next()) {
        (Some(character), None) if crate::asr_postprocess::is_cjk_ideograph(character) => {
            Some(character)
        }
        _ => None,
    }
}

/// One run of consecutive one-character Han words inside one sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HanRun {
    /// Position of the run's first word in its sequence.
    start: usize,
    /// The run's characters, one per word, so its character count is its
    /// word count.
    text: String,
}

impl HanRun {
    /// Position of the run's first word in its sequence.
    #[must_use]
    pub const fn start(&self) -> usize {
        self.start
    }

    /// How many words (one character each) the run spans; never zero.
    #[must_use]
    pub fn word_count(&self) -> usize {
        self.text.chars().count()
    }
}

/// The runs found in a set of word sequences, kept per sequence in the
/// order the sequences were given (a sequence without a run has an empty
/// list), with at least one run in all, so an empty request can never reach
/// a segmenter.
#[derive(Debug)]
pub struct HanRuns(Vec<Vec<HanRun>>);

/// Why a segmenter's answer was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SegmentationRefusal {
    /// The segmenter answered for a different number of runs.
    #[error("the segmenter returned {returned} token lists for {sent} runs")]
    RunCount {
        /// Runs sent.
        sent: usize,
        /// Token lists returned.
        returned: usize,
    },
    /// A token list does not re-spell its run.
    #[error("the segmenter re-spelled run {run:?} as {tokens:?}")]
    Respelled {
        /// The run's characters.
        run: String,
        /// The tokens returned for it.
        tokens: Vec<String>,
    },
}

impl HanRuns {
    /// Find the runs in `sequences`, each given as one entry per word: the
    /// word's character when the word is exactly one Han character, `None`
    /// for any other word. `None` when there is no run anywhere.
    ///
    /// The caller decides what counts as a one-character Han word for its
    /// own word type; a run is then any maximal stretch of them.
    pub fn find<Words>(sequences: impl IntoIterator<Item = Words>) -> Option<Self>
    where
        Words: IntoIterator<Item = Option<char>>,
    {
        let mut found = false;
        let per_sequence: Vec<Vec<HanRun>> = sequences
            .into_iter()
            .map(|words| {
                let mut runs = Vec::new();
                let mut open: Option<HanRun> = None;
                for (position, han) in words.into_iter().enumerate() {
                    match (han, open.as_mut()) {
                        (Some(character), Some(run)) => run.text.push(character),
                        (Some(character), None) => {
                            open = Some(HanRun {
                                start: position,
                                text: character.to_string(),
                            });
                        }
                        (None, _) => runs.extend(open.take()),
                    }
                }
                runs.extend(open);
                found |= !runs.is_empty();
                runs
            })
            .collect();
        found.then_some(Self(per_sequence))
    }

    /// The runs' texts, in the order their token lists must come back:
    /// sequence by sequence, each sequence's runs in order.
    pub fn texts(&self) -> impl Iterator<Item = &str> {
        self.0.iter().flatten().map(|run| run.text.as_str())
    }

    /// Admit a segmenter's answer: one token list per run, in
    /// [`Self::texts`] order, each re-spelling its run exactly with no empty
    /// token. Every run is checked before any is admitted.
    ///
    /// # Errors
    ///
    /// [`SegmentationRefusal::RunCount`] when the answer has a different
    /// number of lists; [`SegmentationRefusal::Respelled`] for the first list
    /// that does not re-spell its run.
    pub fn respelled_by(
        self,
        tokens: Vec<Vec<String>>,
    ) -> Result<SegmentedRuns, SegmentationRefusal> {
        let sent = self.0.iter().map(Vec::len).sum();
        if tokens.len() != sent {
            return Err(SegmentationRefusal::RunCount {
                sent,
                returned: tokens.len(),
            });
        }
        for (run, list) in self.0.iter().flatten().zip(&tokens) {
            let respelled = list.iter().flat_map(|token| token.chars());
            if list.iter().any(String::is_empty) || !respelled.eq(run.text.chars()) {
                return Err(SegmentationRefusal::Respelled {
                    run: run.text.clone(),
                    tokens: list.clone(),
                });
            }
        }
        let mut tokens = tokens.into_iter();
        Ok(SegmentedRuns(
            self.0
                .into_iter()
                .map(|runs| {
                    runs.into_iter()
                        .zip(tokens.by_ref())
                        .map(|(run, words)| SegmentedRun { run, words })
                        .collect()
                })
                .collect(),
        ))
    }
}

/// One run and the lexical words that re-spell it. Only
/// [`HanRuns::respelled_by`] makes one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentedRun {
    run: HanRun,
    words: Vec<String>,
}

impl SegmentedRun {
    /// The run's first word's position in its sequence.
    #[must_use]
    pub const fn start(&self) -> usize {
        self.run.start
    }

    /// The run and its words, for a stage that consumes both.
    #[must_use]
    pub fn into_parts(self) -> (HanRun, Vec<String>) {
        (self.run, self.words)
    }

    /// Every word, by its position in the run's sequence, that one lexical
    /// word joins to the word after it, with that lexical word: a cut after
    /// such a position would fall inside the word.
    pub fn joined_positions(&self) -> impl Iterator<Item = (usize, &str)> + '_ {
        let mut start = self.run.start;
        self.words.iter().flat_map(move |word| {
            let characters = word.chars().count();
            let joined = start..start + characters - 1;
            start += characters;
            joined.map(move |position| (position, word.as_str()))
        })
    }
}

/// Every run of a [`HanRuns`] with the words that re-spell it, per sequence,
/// in the order the sequences were given. Only [`HanRuns::respelled_by`]
/// makes one.
#[derive(Debug)]
pub struct SegmentedRuns(Vec<Vec<SegmentedRun>>);

impl IntoIterator for SegmentedRuns {
    /// One sequence's segmented runs, in order; empty for a sequence
    /// without a run.
    type Item = Vec<SegmentedRun>;
    type IntoIter = std::vec::IntoIter<Vec<SegmentedRun>>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guards: A run is a maximal stretch of one-character Han words in one
    /// sequence, with its start position, and a sequence without one keeps
    /// its place with no runs.
    /// Kind: policy
    /// Not a type: Where runs begin and end is a property of the words
    /// given, known only by reading them.
    /// State: none
    /// Concurrency: none
    #[test]
    fn runs_are_maximal_stretches_of_one_character_han_words() {
        let runs = HanRuns::find([
            ["耳", "朵", "ok", "李", "明"].map(sole_han),
            ["hello", "world", "a", "b", "c"].map(sole_han),
            ["我", "们", "走", "吧", "."].map(sole_han),
        ])
        .expect("runs");
        let found: Vec<Vec<_>> = runs
            .0
            .iter()
            .map(|runs| {
                runs.iter()
                    .map(|run| (run.start, run.text.as_str()))
                    .collect()
            })
            .collect();
        assert_eq!(
            found,
            [
                vec![(0, "耳朵"), (3, "李明")],
                vec![],
                vec![(0, "我们走吧")]
            ]
        );
        assert!(HanRuns::find([["ok", "today"].map(sole_han)]).is_none());
    }

    /// Guards: An answer is admitted only when every list re-spells its run,
    /// and the joined positions are the word-internal gaps of each lexical
    /// word, in sequence positions, each with its word.
    /// Kind: contract
    /// Not a type: A segmenter's token lists come from outside code; that
    /// they spell the run is a fact about the returned strings.
    /// State: none
    /// Concurrency: none
    #[test]
    fn only_an_exact_respelling_is_admitted() {
        let runs = || HanRuns::find([["x", "竖", "起", "耳", "朵"].map(sole_han)]).expect("run");
        let refused = runs().respelled_by(vec![vec!["竖起".into(), "耳".into()]]);
        assert!(matches!(
            refused,
            Err(SegmentationRefusal::Respelled { .. })
        ));
        let refused = runs().respelled_by(vec![]);
        assert!(matches!(refused, Err(SegmentationRefusal::RunCount { .. })));

        let segmented = runs()
            .respelled_by(vec![vec!["竖起".into(), "耳朵".into()]])
            .expect("exact");
        let joined: Vec<_> = segmented
            .into_iter()
            .flatten()
            .flat_map(|run| {
                run.joined_positions()
                    .map(|(position, word)| (position, word.to_owned()))
                    .collect::<Vec<_>>()
            })
            .collect();
        // 竖起 joins words 1 and 2; 耳朵 joins words 3 and 4.
        assert_eq!(joined, [(1, "竖起".to_owned()), (3, "耳朵".to_owned())]);
    }
}
