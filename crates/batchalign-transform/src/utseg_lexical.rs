//! Keeping a Mandarin utterance segmentation's cuts out of dictionary words.
//!
//! The Mandarin boundary model classifies one CHAT word at a time. A
//! transcript that writes Chinese one character per word (`我 们 要 竖 起 耳
//! 朵`) therefore lets the model cut between two characters of one word
//! (`耳 . 朵`), and nothing in the model prevents it (BUG-031). A Mandarin
//! segmentation is applied only after the runs of one-character Han words in
//! its requests have been segmented into dictionary words, and every cut that
//! falls inside one of those words has been removed.
//!
//! ```text
//! language + batch's request words --(RequestLexicalWords::for_batch, jieba-rs)--> one RequestLexicalWords per request
//! RequestLexicalWords + segmentation --(guard, consuming)--> GuardedSegmentation
//! record + words + segmentation --(GuardedSegmentation::readmit: guard again from the record's words, compare)--> GuardedSegmentation
//! ```
//!
//! Only jieba's dictionary decides, with its HMM off. Measured on
//! one-character-per-word Mandarin conversation, the HMM's invented words
//! (`耶是`, `講他`) straddled real utterance boundaries far more often than
//! they protected a word, while dictionary words mostly caught true cuts
//! inside a word (`知|道`, `休|息`). The price is that names the dictionary
//! lacks (李明) are not protected. Cantonese is not guarded: PyCantonese's
//! segmenter, the available lexicon, invents long words on unpunctuated runs
//! and removed only real boundaries on the same kind of test.
//!
//! A removed cut is never moved to a word edge: where else the utterance
//! ended is not something the boundary model said. The segmenter's answer is
//! admitted through [`HanRuns::respelled_by`] before it can decide anything.
//! [`GuardedSegmentation`] is the only form in which a segmentation leaves
//! this module, and it carries the record ([`LexicalGuard`]) a replay
//! re-admits.

use std::collections::BTreeMap;

use batchalign_types::domain::LanguageCode3;
use batchalign_types::segmentation::{SuppressedCut, UtteranceSegmentation};
use serde::{Deserialize, Serialize};

use crate::han_runs::{HanRuns, SegmentationRefusal, SegmentedRun, sole_han};

/// The lexicon whose words an utterance segmentation may not cut, chosen by
/// the transcript's language. A closed set: each variant is one segmenter and
/// one way of running it, which is what a retained record must name.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum UtsegLexicon {
    /// Mandarin (`zho`, `cmn`): jieba's embedded dictionary, HMM off, run
    /// in Rust by `jieba-rs`.
    JiebaMandarinDictionary,
}

impl UtsegLexicon {
    /// The lexicon a transcript in `language` is guarded by, if any.
    #[must_use]
    pub fn for_language(language: &LanguageCode3) -> Option<Self> {
        match language.as_ref() {
            "zho" | "cmn" => Some(Self::JiebaMandarinDictionary),
            _ => None,
        }
    }

    /// The engine name provenance records for this lexicon's segmenter. Its
    /// version is the one this build's lockfile pins, which the build
    /// identity in the same stamp names.
    #[must_use]
    pub const fn engine_name(self) -> &'static str {
        match self {
            Self::JiebaMandarinDictionary => "jieba-rs",
        }
    }

    /// Segment each run's text into this lexicon's words. jieba-rs keeps its
    /// embedded dictionary in its own process-wide cache, so only the first
    /// call in a process pays to load it.
    fn words(self, runs: &HanRuns) -> Vec<Vec<String>> {
        match self {
            Self::JiebaMandarinDictionary => {
                let jieba = jieba_rs::Jieba::new();
                runs.texts()
                    .map(|text| {
                        jieba
                            .cut(text, false)
                            .into_iter()
                            .map(|token| token.word.to_owned())
                            .collect()
                    })
                    .collect()
            }
        }
    }
}

/// The runs of one-character Han words in `requests`, one sequence per
/// request, in request order.
fn find_runs<'a, Words>(requests: impl IntoIterator<Item = Words>) -> Option<HanRuns>
where
    Words: IntoIterator<Item = &'a String>,
{
    HanRuns::find(
        requests
            .into_iter()
            .map(|words| words.into_iter().map(|word| sole_han(word))),
    )
}

/// One request's lexical words, ready to guard its segmentation. Consumed
/// by [`Self::guard`], so each request is guarded once and with its own
/// words; made only by [`Self::for_batch`] (or, inside this module, from a
/// retained record's words).
#[derive(Debug)]
pub struct RequestLexicalWords(Words_);

/// The states of [`RequestLexicalWords`], private so no caller can claim a
/// request had nothing to segment.
#[derive(Debug)]
enum Words_ {
    /// The language has no lexicon.
    NoLexicon,
    /// The language's lexicon and the request's segmented runs, empty when
    /// the request has none.
    Lexicon {
        lexicon: UtsegLexicon,
        runs: Vec<SegmentedRun>,
    },
}

impl RequestLexicalWords {
    /// Segment the runs of one-character Han words in the batch whose
    /// requests' words are `requests`, for a transcript in `language`: one
    /// value per request, in request order.
    ///
    /// # Errors
    ///
    /// A [`SegmentationRefusal`] if the segmenter did not re-spell a run,
    /// which would be a defect in the segmenter rather than in the input.
    pub fn for_batch<'a, Words>(
        language: &LanguageCode3,
        requests: impl ExactSizeIterator<Item = Words>,
    ) -> Result<Vec<Self>, SegmentationRefusal>
    where
        Words: IntoIterator<Item = &'a String>,
    {
        Self::segmented_by(language, requests, UtsegLexicon::words)
    }

    /// The one construction: find the runs, have `segment` answer for them,
    /// admit the answer by re-spelling, and hand each request its runs.
    fn segmented_by<'a, Words>(
        language: &LanguageCode3,
        requests: impl ExactSizeIterator<Item = Words>,
        segment: impl FnOnce(UtsegLexicon, &HanRuns) -> Vec<Vec<String>>,
    ) -> Result<Vec<Self>, SegmentationRefusal>
    where
        Words: IntoIterator<Item = &'a String>,
    {
        let request_count = requests.len();
        let Some(lexicon) = UtsegLexicon::for_language(language) else {
            return Ok((0..request_count)
                .map(|_| Self(Words_::NoLexicon))
                .collect());
        };
        let Some(runs) = find_runs(requests) else {
            return Ok((0..request_count)
                .map(|_| {
                    Self(Words_::Lexicon {
                        lexicon,
                        runs: Vec::new(),
                    })
                })
                .collect());
        };
        let tokens = segment(lexicon, &runs);
        // One list of segmented runs per request, in request order.
        Ok(runs
            .respelled_by(tokens)?
            .into_iter()
            .map(|runs| Self(Words_::Lexicon { lexicon, runs }))
            .collect())
    }

    /// Guard this request's segmentation: remove every cut that falls inside
    /// one of its lexical words.
    #[must_use]
    pub fn guard(self, segmentation: UtteranceSegmentation) -> GuardedSegmentation {
        match self.0 {
            Words_::NoLexicon => GuardedSegmentation {
                segmentation,
                record: LexicalGuard::NoLexicon,
            },
            Words_::Lexicon { lexicon, runs } if runs.is_empty() => GuardedSegmentation {
                segmentation,
                record: LexicalGuard::NoHanRun { lexicon },
            },
            Words_::Lexicon { lexicon, runs } => {
                GuardedSegmentation::checked(segmentation, lexicon, runs)
            }
        }
    }
}

/// One run's lexical words as a record retains them: the run's first word's
/// position in its request, and the words that re-spell it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LexicalRun {
    /// Position of the run's first word in its request.
    pub start: usize,
    /// The lexical words, in order.
    pub words: Vec<String>,
}

/// A cut removed because it fell inside a lexical word, with that word.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SuppressedInsideWord {
    /// The cut, and what the boundary model predicted at it.
    #[serde(flatten)]
    pub cut: SuppressedCut,
    /// The lexical word the cut fell inside.
    pub word: String,
}

/// How a request's segmentation was guarded, as a record retains it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LexicalGuard {
    /// The transcript's language has no lexicon; the segmentation applies as
    /// the segmenter stated it.
    NoLexicon,
    /// The request has no run of one-character Han words, so no cut can fall
    /// inside one.
    NoHanRun {
        /// The language's lexicon, which had nothing to segment.
        lexicon: UtsegLexicon,
    },
    /// The request's runs were segmented and every cut inside a word removed.
    Checked {
        /// The language's lexicon, which names the segmenter.
        lexicon: UtsegLexicon,
        /// Each run's lexical words.
        runs: Vec<LexicalRun>,
        /// The cuts removed, each with the word it fell inside and what the
        /// boundary model predicted at it.
        suppressed: Vec<SuppressedInsideWord>,
    },
}

/// Why a retained guard record was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LexicalGuardRefusal {
    /// The recorded words are not an answer for the request's runs: too
    /// few or too many lists (a record claiming no run for a request with
    /// one), or a list that does not re-spell its run.
    #[error(transparent)]
    Words(#[from] SegmentationRefusal),
    /// Guarding the request again from the record's words decides something
    /// other than the record says: another lexicon, other runs, or other
    /// suppressed cuts.
    #[error("the record is not what guarding the request with its recorded words decides")]
    Disagrees,
}

/// A segmentation every one of whose cuts falls between lexical words (or
/// whose language has no lexicon), with the record of how that was decided.
///
/// Fields are private: the record describes this segmentation. Made only by
/// [`RequestLexicalWords::guard`] and [`Self::readmit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardedSegmentation {
    segmentation: UtteranceSegmentation,
    record: LexicalGuard,
}

impl GuardedSegmentation {
    fn checked(
        segmentation: UtteranceSegmentation,
        lexicon: UtsegLexicon,
        runs: Vec<SegmentedRun>,
    ) -> Self {
        // Every word-internal gap of the request, with the word it is inside.
        let joined: BTreeMap<usize, &str> = runs
            .iter()
            .flat_map(SegmentedRun::joined_positions)
            .collect();
        let (segmentation, suppressed) =
            segmentation.without_cuts_inside_words(|word| joined.get(&word).copied());
        let suppressed = suppressed
            .into_iter()
            .map(|(cut, word)| SuppressedInsideWord {
                cut,
                word: word.to_owned(),
            })
            .collect();
        Self {
            segmentation,
            record: LexicalGuard::Checked {
                lexicon,
                runs: runs
                    .into_iter()
                    .map(|run| {
                        let start = run.start();
                        let (_, words) = run.into_parts();
                        LexicalRun { start, words }
                    })
                    .collect(),
                suppressed,
            },
        }
    }

    /// Re-admit a retained record: guard `segmentation` (the boundary
    /// model's own, as retained) of a request with `words` in `language`
    /// again, with the record's lexical words standing in for the segmenter,
    /// and accept the record only if it is exactly what that decides.
    ///
    /// The segmenter is not run again; its recorded words are evidence,
    /// admitted through the same re-spelling check a live answer passes.
    /// One equality then covers the lexicon, the runs and the suppressed
    /// cuts together.
    ///
    /// # Errors
    ///
    /// [`LexicalGuardRefusal::Words`] when the recorded words are not an
    /// answer for the request's runs; [`LexicalGuardRefusal::Disagrees`] for
    /// any other difference.
    pub fn readmit(
        language: &LanguageCode3,
        words: &[String],
        segmentation: UtteranceSegmentation,
        record: LexicalGuard,
    ) -> Result<Self, LexicalGuardRefusal> {
        let recorded_words = match &record {
            LexicalGuard::Checked { runs, .. } => {
                runs.iter().map(|run| run.words.clone()).collect()
            }
            LexicalGuard::NoLexicon | LexicalGuard::NoHanRun { .. } => Vec::new(),
        };
        let guarded =
            RequestLexicalWords::segmented_by(language, std::iter::once(words), |_, _| {
                recorded_words
            })?
            .into_iter()
            .next()
            .ok_or(LexicalGuardRefusal::Disagrees)?
            .guard(segmentation);
        if guarded.record == record {
            Ok(guarded)
        } else {
            Err(LexicalGuardRefusal::Disagrees)
        }
    }

    /// The segmentation to apply.
    #[must_use]
    pub const fn segmentation(&self) -> &UtteranceSegmentation {
        &self.segmentation
    }

    /// How it was guarded.
    #[must_use]
    pub const fn record(&self) -> &LexicalGuard {
        &self.record
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use batchalign_types::segmentation::BoundaryTerminator;

    // Test state jieba-dictionary: jieba's embedded Mandarin dictionary,
    // loaded once per process and only read; each test then guards its own
    // in-memory request and stated cuts.

    fn words(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_owned).collect()
    }

    /// `request` with a model cut after each word in `cuts`.
    fn cut_after(request: &[String], cuts: &[usize]) -> UtteranceSegmentation {
        let mut boundaries = vec![None; request.len()];
        for &cut in cuts {
            boundaries[cut] = Some(BoundaryTerminator::Period);
        }
        UtteranceSegmentation::from_boundaries(boundaries)
    }

    /// The cuts the Mandarin model made in BUG-031's fixture
    /// (`batchalign/tests/fixtures/utseg/bug-031-2026-05-07/02-bad-output.cha`):
    /// inside 耳朵 and inside 李明, beside a cut between words (吧 | 当).
    fn bug_031_mandarin() -> (Vec<String>, UtteranceSegmentation) {
        let request = words("竖 起 耳 朵 仔 细 听 好 吧 当 李 明 在 客 厅 里 看 书");
        let mut boundaries = vec![None; request.len()];
        boundaries[2] = Some(BoundaryTerminator::Period); // 耳 | 朵
        boundaries[8] = Some(BoundaryTerminator::Question); // 吧 | 当
        boundaries[10] = Some(BoundaryTerminator::Period); // 李 | 明
        (request, UtteranceSegmentation::from_boundaries(boundaries))
    }

    /// Guard one request, as one batch of one.
    fn guard_one(
        language: &LanguageCode3,
        request: &[String],
        segmentation: UtteranceSegmentation,
    ) -> GuardedSegmentation {
        let [request] = <[RequestLexicalWords; 1]>::try_from(
            RequestLexicalWords::for_batch(language, std::iter::once(request))
                .expect("jieba re-spells its runs"),
        )
        .expect("one value per request");
        request.guard(segmentation)
    }

    /// Guards: BUG-031: a Mandarin cut inside the dictionary word 耳朵 is
    /// removed and recorded with its word and prediction; the cut between 吧
    /// and 当 stands with its question mark; the cut inside 李明, a name
    /// jieba's dictionary lacks, stands, which is the price of leaving the
    /// HMM off.
    /// Kind: policy
    /// Not a type: Which character pairs are one word is jieba's dictionary
    /// applied to these characters, known only by segmenting them.
    /// State: [jieba-dictionary] with the BUG-031 reproducer request and its
    /// stated cuts.
    /// Concurrency: none
    #[test]
    fn a_cut_inside_a_dictionary_word_is_removed_and_others_stand() {
        let (request, segmentation) = bug_031_mandarin();
        let guarded = guard_one(&LanguageCode3::zho(), &request, segmentation);

        let groups = guarded.segmentation().assignments();
        assert_eq!(groups[2], groups[3], "耳朵 stays one utterance");
        assert_ne!(groups[8], groups[9], "the cut between words stands");
        assert_ne!(groups[10], groups[11], "李明 is not in the dictionary");
        assert_eq!(
            guarded.segmentation().cut_end(0),
            Some(BoundaryTerminator::Question)
        );
        let LexicalGuard::Checked { suppressed, .. } = guarded.record() else {
            panic!(
                "a Mandarin request with runs is checked: {:?}",
                guarded.record()
            );
        };
        assert_eq!(
            suppressed,
            &[SuppressedInsideWord {
                cut: SuppressedCut {
                    after_word: 2,
                    predicted: Some(BoundaryTerminator::Period),
                },
                word: "耳朵".to_owned(),
            }]
        );
    }

    /// Guards: The HMM stays off: a real utterance boundary after a
    /// sentence-final particle (很有趣耶 | 是一个) stands, where jieba's HMM
    /// would invent the word 耶是 across it and remove the cut.
    /// Kind: policy
    /// Not a type: Whether a segmenter invents a word across a boundary is a
    /// property of its model on these characters.
    /// State: [jieba-dictionary] with an eleven-character request cut after
    /// 耶.
    /// Concurrency: none
    #[test]
    fn an_invented_word_never_removes_a_cut() {
        let request = words("很 有 趣 耶 是 一 个 很 有 趣 的");
        let guarded = guard_one(&LanguageCode3::zho(), &request, cut_after(&request, &[3]));
        let groups = guarded.segmentation().assignments();
        assert_ne!(groups[3], groups[4], "耶 | 是 is a real boundary");
    }

    /// Guards: A retained record is re-admitted when it is what guarding
    /// again from its words decides, and refused when its suppressed cuts
    /// were edited, its words do not re-spell the runs, or it is offered for
    /// a language without a lexicon.
    /// Kind: contract
    /// Not a type: The record is read back from disk; whether it agrees with
    /// the request's words is a fact about those bytes.
    /// State: [jieba-dictionary] with the BUG-031 reproducer, its live record
    /// and three edited copies of it.
    /// Concurrency: none
    #[test]
    fn a_retained_record_is_readmitted_only_as_decided() {
        let (request, segmentation) = bug_031_mandarin();
        let zho = LanguageCode3::zho();
        let live = guard_one(&zho, &request, segmentation.clone());
        let readmit = |language: &LanguageCode3, record: LexicalGuard| {
            GuardedSegmentation::readmit(language, &request, segmentation.clone(), record)
        };

        assert_eq!(readmit(&zho, live.record().clone()), Ok(live.clone()));

        let LexicalGuard::Checked {
            lexicon,
            runs,
            mut suppressed,
        } = live.record().clone()
        else {
            panic!("checked");
        };
        suppressed.pop();
        let forged = LexicalGuard::Checked {
            lexicon,
            runs: runs.clone(),
            suppressed,
        };
        assert_eq!(readmit(&zho, forged), Err(LexicalGuardRefusal::Disagrees));

        let mut respelled = runs;
        respelled[0].words[0] = "坐".to_owned();
        let respelled = LexicalGuard::Checked {
            lexicon,
            runs: respelled,
            suppressed: Vec::new(),
        };
        assert!(matches!(
            readmit(&zho, respelled),
            Err(LexicalGuardRefusal::Words(_))
        ));

        assert_eq!(
            readmit(&LanguageCode3::eng(), live.record().clone()),
            Err(LexicalGuardRefusal::Disagrees)
        );
    }

    /// Guards: A language without a lexicon (English, and Cantonese, which
    /// is not guarded), and a guarded language whose request has no
    /// one-character Han run, keep the segmentation as stated and say which
    /// of the two it was.
    /// Kind: policy
    /// Not a type: Whether a request has a run depends on its words.
    /// State: none
    /// Concurrency: none
    #[test]
    fn nothing_to_segment_keeps_the_segmentation_and_says_why() {
        let segmentation =
            UtteranceSegmentation::from_boundaries([Some(BoundaryTerminator::Period), None]);
        for (language, text) in [
            (LanguageCode3::eng(), "hello there"),
            (LanguageCode3::yue(), "原 來"),
        ] {
            let guarded = guard_one(&language, &words(text), segmentation.clone());
            assert_eq!(guarded.record(), &LexicalGuard::NoLexicon, "{language}");
            assert_eq!(guarded.segmentation(), &segmentation, "{language}");
        }

        let cmn = LanguageCode3::try_new("cmn").expect("cmn is a language code");
        let guarded = guard_one(&cmn, &words("今天 天气"), segmentation);
        assert_eq!(
            guarded.record(),
            &LexicalGuard::NoHanRun {
                lexicon: UtsegLexicon::JiebaMandarinDictionary
            }
        );
    }
}
