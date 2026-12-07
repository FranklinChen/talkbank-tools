//! Preserve source-addressed marks that preparation withholds or cannot interpret.

use batchalign_types::domain::AudioPositionSeconds;
use serde::Serialize;

use super::cleanup::{CommentQuoting, quoted_for_comment};
use super::compounds::OriginalElement;
use super::{
    AsrElement, AsrElementKind, AsrPreparationRevision, AsrTextLanguage, AsrWord, WordKind,
    WordTiming,
};

/// Source observations from this recognition, retained independently of its words.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct RecognitionReviews {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    unresolved_numeric_observations: Vec<NumericObservation>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    withheld_standalone_hyphens: Vec<ObservedElement>,
}

impl RecognitionReviews {
    /// A preparation stage that has collected no source observations.
    pub const fn empty() -> Self {
        Self {
            unresolved_numeric_observations: Vec::new(),
            withheld_standalone_hyphens: Vec::new(),
        }
    }

    /// Render each observation in the opening comments, in source order within
    /// its category.
    pub fn comments(&self) -> impl Iterator<Item = String> + '_ {
        self.unresolved_numeric_observations
            .iter()
            .map(NumericObservation::comment)
            .chain(self.withheld_standalone_hyphens.iter().map(|observation| {
                format!(
                    "batchalign withheld standalone hyphen at {}",
                    observation.comment()
                )
            }))
    }

    /// Bind the observations used by the writer. An empty evidence category
    /// makes no change to the previous fingerprint domain.
    pub fn extend_fingerprint(&self, hash: &mut blake3::Hasher) {
        let numeric = &self.unresolved_numeric_observations;
        if !numeric.is_empty() {
            hash.update(b"batchalign-numeric-observations-v1\0");
            hash.update(&(numeric.len() as u64).to_le_bytes());
            for observation in numeric {
                observation.extend_fingerprint(hash);
            }
        }
        let hyphens = &self.withheld_standalone_hyphens;
        if !hyphens.is_empty() {
            hash.update(b"batchalign-standalone-hyphen-observations-v1\0");
            hash.update(&(hyphens.len() as u64).to_le_bytes());
            for observation in hyphens {
                observation.extend_fingerprint(hash);
            }
        }
    }
}

/// A source coordinate in the ASR output before monologues are prepared or
/// speaker projection changes their boundaries.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct ObservedElement {
    monologue: usize,
    element: usize,
    raw: super::AsrRawText,
    start_s: Option<AudioPositionSeconds>,
    end_s: Option<AudioPositionSeconds>,
}

impl ObservedElement {
    fn at(monologue: usize, element: usize, source: &AsrElement) -> Self {
        Self {
            monologue,
            element,
            raw: source.value.clone(),
            start_s: source.ts,
            end_s: source.end_ts,
        }
    }

    fn comment(&self) -> String {
        let raw = quoted_for_comment(self.raw.as_str(), CommentQuoting::Token);
        let timing = match (self.start_s, self.end_s) {
            (Some(start), Some(end)) => format!("{start}–{end}"),
            (Some(start), None) => format!("from {start}"),
            (None, Some(end)) => format!("until {end}"),
            (None, None) => "time unobserved".to_owned(),
        };
        format!("ASR {}:{} {raw} ({timing})", self.monologue, self.element)
    }

    fn extend_fingerprint(&self, hash: &mut blake3::Hasher) {
        hash.update(&(self.monologue as u64).to_le_bytes());
        hash.update(&(self.element as u64).to_le_bytes());
        let bytes = self.raw.as_str().as_bytes();
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
        for time in [self.start_s, self.end_s] {
            match time {
                Some(time) => {
                    hash.update(&[1]);
                    hash.update(&time.get().to_bits().to_le_bytes());
                }
                None => {
                    hash.update(&[0]);
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum NumericObservation {
    SplitNumericHyphen {
        preceding: ObservedElement,
        fragment: ObservedElement,
    },
    StandaloneNumericHyphen {
        fragment: ObservedElement,
    },
    AdjacentMarkedNumeric {
        preceding: ObservedElement,
        fragment: ObservedElement,
    },
    StandaloneMarkedNumeric {
        fragment: ObservedElement,
    },
    ApostropheNumeric {
        fragment: ObservedElement,
    },
}

impl NumericObservation {
    fn parts(&self) -> (u8, &'static str, Option<&ObservedElement>, &ObservedElement) {
        match self {
            Self::SplitNumericHyphen {
                preceding,
                fragment,
            } => (0, "split numeric hyphen", Some(preceding), fragment),
            Self::StandaloneNumericHyphen { fragment } => {
                (1, "leading-hyphen number", None, fragment)
            }
            Self::AdjacentMarkedNumeric {
                preceding,
                fragment,
            } => (2, "possible measurement", Some(preceding), fragment),
            Self::StandaloneMarkedNumeric { fragment } => {
                (3, "standalone numeric marks", None, fragment)
            }
            Self::ApostropheNumeric { fragment } => (4, "apostrophe-number", None, fragment),
        }
    }

    fn comment(&self) -> String {
        let (_, kind, preceding, fragment) = self.parts();
        let mut text = format!("batchalign unresolved numeric reading ({kind})");
        if let Some(preceding) = preceding {
            text.push_str(": ");
            text.push_str(&preceding.comment());
        }
        text.push_str(if preceding.is_some() {
            " followed by "
        } else {
            ": "
        });
        text.push_str(&fragment.comment());
        text
    }

    fn extend_fingerprint(&self, hash: &mut blake3::Hasher) {
        let (tag, _, preceding, fragment) = self.parts();
        hash.update(&[tag]);
        if let Some(source) = preceding {
            source.extend_fingerprint(hash);
        }
        fragment.extend_fingerprint(hash);
    }
}

#[derive(Clone, Copy)]
enum Mark {
    Hyphen,
    Apostrophe,
    ApostropheAndQuote,
}

/// Admitted ASCII numeric syntax. The surface omits a possible inch mark
/// only in the displayed review word. The observed element keeps it verbatim.
pub(super) struct MarkedDigits<'a> {
    mark: Mark,
    review_word: &'a str,
    ending: Option<char>,
}

impl<'a> MarkedDigits<'a> {
    fn admit(element: &'a AsrElement) -> Option<Self> {
        if element.kind != AsrElementKind::Text {
            return None;
        }
        let surface = element.value.as_str().trim();
        let (body, ending) = match surface.chars().next_back() {
            Some(end @ ('.' | '?' | '!')) => (&surface[..surface.len() - 1], Some(end)),
            _ => (surface, None),
        };
        let (mark, review_word, digits) = if let Some(digits) = body.strip_prefix('-') {
            (Mark::Hyphen, body, digits)
        } else {
            let digits = body.strip_prefix('\'')?;
            match digits.strip_suffix('"') {
                Some(digits) => (Mark::ApostropheAndQuote, &body[..body.len() - 1], digits),
                None => (Mark::Apostrophe, body, digits),
            }
        };
        is_digits(digits).then_some(Self {
            mark,
            review_word,
            ending,
        })
    }

    /// Adjacency uses positive admitted spans and the observed boundary
    /// before millisecond rounding. It conveys no spoken operator or unit.
    fn observation(&self, monologue: usize, original: &OriginalElement<'_>) -> NumericObservation {
        let right = original.element();
        let fragment = ObservedElement::at(monologue, original.index(), right);
        if matches!(self.mark, Mark::Apostrophe) {
            return NumericObservation::ApostropheNumeric { fragment };
        }
        let preceding = original.previous().and_then(|(previous, left)| {
            (left.kind == AsrElementKind::Text
                && is_digits(left.value.as_str().trim())
                && left.timed_interval().is_some()
                && right.timed_interval().is_some()
                && left.end_ts == right.ts)
                .then(|| ObservedElement::at(monologue, previous, left))
        });
        match (self.mark, preceding) {
            (Mark::Hyphen, Some(preceding)) => NumericObservation::SplitNumericHyphen {
                preceding,
                fragment,
            },
            (Mark::Hyphen, None) => NumericObservation::StandaloneNumericHyphen { fragment },
            (Mark::ApostropheAndQuote, Some(preceding)) => {
                NumericObservation::AdjacentMarkedNumeric {
                    preceding,
                    fragment,
                }
            }
            (Mark::ApostropheAndQuote, None) => {
                NumericObservation::StandaloneMarkedNumeric { fragment }
            }
            (Mark::Apostrophe, _) => NumericObservation::ApostropheNumeric { fragment },
        }
    }

    pub(super) fn into_words(
        self,
        timing: WordTiming,
        ancestry: super::PreparedTokenAncestry,
    ) -> (AsrWord, Option<AsrWord>) {
        let (start, end) = timing.into_optional_millis();
        let mut word = AsrWord::new(self.review_word, start, end);
        word.kind = WordKind::UnresolvedNumeric;
        word.ancestry = ancestry;
        let terminator = self
            .ending
            .map(|ending| AsrWord::new(ending.to_string(), None, None));
        (word, terminator)
    }
}

fn is_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

/// The admitted treatment of a source mark, before lexical normalization.
pub(super) enum ReviewedElement<'a> {
    Number(MarkedDigits<'a>),
    WithholdHyphen,
}

#[derive(Clone, Copy)]
pub(super) struct ReviewPolicy {
    review_number: bool,
    withhold_hyphen: bool,
}

impl ReviewPolicy {
    pub(super) fn for_recognition(
        revision: AsrPreparationRevision,
        language: AsrTextLanguage<'_>,
    ) -> Self {
        Self {
            review_number: revision.admits_numeric_observations()
                && matches!(language, AsrTextLanguage::One(lang) if lang.eq_ignore_ascii_case("eng")),
            withhold_hyphen: revision.withholds_standalone_hyphens(),
        }
    }

    pub(super) fn observe<'a>(
        self,
        original: &OriginalElement<'a>,
        monologue: usize,
        evidence: &mut RecognitionReviews,
    ) -> Option<ReviewedElement<'a>> {
        let element = original.element();
        if self.withhold_hyphen && element.value.as_str().trim() == "-" {
            evidence
                .withheld_standalone_hyphens
                .push(ObservedElement::at(monologue, original.index(), element));
            Some(ReviewedElement::WithholdHyphen)
        } else if self.review_number
            && let Some(admitted) = MarkedDigits::admit(element)
        {
            evidence
                .unresolved_numeric_observations
                .push(admitted.observation(monologue, original));
            Some(ReviewedElement::Number(admitted))
        } else {
            None
        }
    }
}
