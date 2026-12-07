//! Compound word merging for ASR post-processing.
//!
//! Merges adjacent ASR tokens that form known English compound words
//! (e.g. "air" + "plane" → "airplane"). The compound list is loaded from
//! `data/compounds.json` at compile time (3,660 raw entries, 3,584 unique
//! pairs after `HashSet` dedup).
//!
//! # Timing
//!
//! The merged word covers both parts: it starts where the earlier part starts
//! and ends where the later part ends. A pair is merged only when both parts
//! are timed ([`AsrElement::timed_interval`]); a pair with an untimed part is
//! kept as two words, exactly as recognized. Both rules are the abbreviation
//! merge's, taken from the one owner, [`covering_all_timed`]: a merged word
//! timed from one part would claim an end (or start) nobody observed, and an
//! untimed merged word would discard the timing the other part did have.

use std::collections::HashSet;
use std::sync::LazyLock;

use super::{
    AdmittedInterval, AsrElement, AsrElementKind, AsrRawText, WordTiming, covering_all_timed,
};

/// Compound word pairs loaded from the JSON data file at compile time.
///
/// Each pair is `(first_word, second_word)` where adjacent occurrence
/// in ASR output should be merged into a single compound.
// Data is compile-time-constant: `include_str!` embeds the JSON at build time.
#[allow(clippy::unwrap_used)]
static COMPOUNDS: LazyLock<HashSet<(&'static str, &'static str)>> = LazyLock::new(|| {
    let data: Vec<[&str; 2]> =
        serde_json::from_str(include_str!("../../data/compounds.json")).unwrap();
    data.into_iter().map(|[a, b]| (a, b)).collect()
});

/// The original coordinates and immediate context of one unchanged element.
pub(super) struct OriginalElement<'a> {
    preceding: &'a [AsrElement],
    element: &'a AsrElement,
}

impl<'a> OriginalElement<'a> {
    pub(super) fn index(&self) -> usize {
        self.preceding.len()
    }

    pub(super) fn element(&self) -> &'a AsrElement {
        self.element
    }

    pub(super) fn previous(&self) -> Option<(usize, &'a AsrElement)> {
        self.preceding
            .last()
            .map(|previous| (self.index() - 1, previous))
    }
}

/// A lexical source piece owns the geometry of its original input. Only an
/// original element can be reviewed as a verbatim recognizer observation.
pub(super) enum CompoundPiece<'a> {
    Original(OriginalElement<'a>),
    Pair {
        source_end: usize,
        merged: TimedCompound,
    },
}

/// The spelling and admitted union produced by merging two timed parts.
pub(super) struct TimedCompound {
    value: String,
    interval: AdmittedInterval,
}

impl CompoundPiece<'_> {
    pub(super) fn source_end(&self) -> usize {
        match self {
            Self::Original(original) => original.index() + 1,
            Self::Pair { source_end, .. } => *source_end,
        }
    }

    pub(super) fn surface(&self) -> &str {
        match self {
            Self::Original(original) => original.element().value.as_str(),
            Self::Pair { merged, .. } => &merged.value,
        }
    }

    pub(super) fn timing(&self) -> WordTiming {
        match self {
            Self::Original(original) => {
                let element = original.element();
                WordTiming::admit_positions_or_untimed(element.ts, element.end_ts)
            }
            Self::Pair { merged, .. } => WordTiming::Timed(merged.interval),
        }
    }

    /// Project the original diagnostic format only for an active snapshot.
    pub(super) fn snapshot_element(&self) -> AsrElement {
        match self {
            Self::Original(original) => original.element().clone(),
            Self::Pair { merged, .. } => {
                let (start, end) = merged.interval.as_positions();
                AsrElement {
                    value: AsrRawText::new(merged.value.clone()),
                    ts: Some(start),
                    end_ts: Some(end),
                    kind: AsrElementKind::Text,
                }
            }
        }
    }
}

pub(super) fn compound_pieces(elements: &[AsrElement]) -> impl Iterator<Item = CompoundPiece<'_>> {
    let mut index = 0;
    std::iter::from_fn(move || {
        let element = elements.get(index)?;
        if let Some(merged) = elements
            .get(index + 1)
            .and_then(|next| merge_pair(element, next))
        {
            index += 2;
            return Some(CompoundPiece::Pair {
                source_end: index,
                merged,
            });
        }
        let piece = CompoundPiece::Original(OriginalElement {
            preceding: &elements[..index],
            element,
        });
        index += 1;
        Some(piece)
    })
}

/// The compound two adjacent elements form, when they spell a known compound
/// and both are timed.
fn merge_pair(first: &AsrElement, second: &AsrElement) -> Option<TimedCompound> {
    let (w1, w2) = (first.value.as_str(), second.value.as_str());
    if !COMPOUNDS.contains(&(w1, w2)) {
        return None;
    }
    match covering_all_timed([first.timed_interval(), second.timed_interval()]) {
        Some(interval) => Some(TimedCompound {
            value: format!("{w1}{w2}"),
            interval,
        }),
        None => {
            tracing::debug!(
                first = w1,
                second = w2,
                "compound kept as two words: a part has no timing"
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asr_postprocess::observed;

    fn elem(value: &str, ts: f64, end_ts: f64) -> AsrElement {
        AsrElement {
            value: AsrRawText::new(value),
            ts: observed(ts),
            end_ts: observed(end_ts),
            kind: AsrElementKind::Text,
        }
    }

    fn merge_compounds(elements: &[AsrElement]) -> Vec<AsrElement> {
        compound_pieces(elements)
            .map(|piece| piece.snapshot_element())
            .collect()
    }

    /// Guards: A dictionary pair keeps both original elements and their
    /// supplied clocks when the second has a missing end or a zero-width span.
    /// Kind: policy
    /// Not a type: The producer can supply any of these timing shapes for a
    /// known compound. The output must preserve both raw tokens as observed.
    /// State: Authored element streams and the embedded compound dictionary.
    /// Concurrency: Immutable dictionary and test-owned inputs.
    #[test]
    fn a_compound_requires_two_positive_intervals() {
        for end_ts in [None, observed(0.5)] {
            let elements = [
                elem("air", 0.0, 0.5),
                AsrElement {
                    end_ts,
                    ..elem("plane", 0.5, 0.5)
                },
            ];
            assert_eq!(merge_compounds(&elements), elements);
        }
    }

    // -- Verb-particle merge policy regression tests --
    //
    // `data/compounds.json` contains `["come","back"]` and `["put","down"]`,
    // and `merge_compounds()` applies them unconditionally with no POS /
    // phrase-vs-noun disambiguation. The empirical CHAT corpora strongly
    // favor the open form for these verb-particle pairs.
    //
    // These tests encode the policy that the bare 2-token sequence
    // should survive as two tokens when the usage is verb-particle.
    // They are `#[ignore]` pending the compound-list audit proposed in
    // the decision document.

    #[test]
    #[ignore = "pending compound-list audit: verb-particle 'come back' should not merge to 'comeback'"]
    fn come_back_not_merged() {
        let elems = vec![elem("come", 0.0, 0.5), elem("back", 0.5, 1.0)];
        let merged = merge_compounds(&elems);
        assert_eq!(
            merged.len(),
            2,
            "'come back' (verb + particle) must stay two tokens; got {:?}",
            merged.iter().map(|e| e.value.as_str()).collect::<Vec<_>>()
        );
        assert_eq!(merged[0].value, "come");
        assert_eq!(merged[1].value, "back");
    }

    #[test]
    #[ignore = "pending compound-list audit: verb-particle 'put down' should not merge to 'putdown'"]
    fn put_down_not_merged() {
        let elems = vec![elem("put", 0.0, 0.5), elem("down", 0.5, 1.0)];
        let merged = merge_compounds(&elems);
        assert_eq!(
            merged.len(),
            2,
            "'put down' (verb + particle) must stay two tokens; got {:?}",
            merged.iter().map(|e| e.value.as_str()).collect::<Vec<_>>()
        );
        assert_eq!(merged[0].value, "put");
        assert_eq!(merged[1].value, "down");
    }
}
