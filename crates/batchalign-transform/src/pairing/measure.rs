//! One pair's measurement: testable phrases, anchors, the ordered chain,
//! its spread over the transcript, and the recognition's exposure.

use std::collections::HashMap;

use super::counts::{
    DiscountedExposure, DistinctiveExposure, OrderedAnchors, RawExposure, SharedAnchors,
    TestablePhrases, TranscriptDeciles, UnitCount,
};
use super::input::{LexicalUnit, Recognition, Transcript};
use super::order::{self, OrderEvidence};
use super::phrases::{Occurrence, PhraseIndex, PhraseReference, Position};
use super::rule::QUALIFIED_RULE;

/// How much distinctive speech a recognition offered: the opportunity a
/// correct pairing had to show ordered anchors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exposure {
    raw: RawExposure,
    distinctive: DistinctiveExposure,
    discounted: DiscountedExposure,
}

impl Exposure {
    /// Every recognized unit.
    #[must_use]
    pub const fn raw(self) -> RawExposure {
        self.raw
    }

    /// Recognition phrases occurring once there and distinctive in the job.
    #[must_use]
    pub const fn distinctive(self) -> DistinctiveExposure {
        self.distinctive
    }

    /// Distinctive phrases outside any later repetition of an exact phrase.
    #[must_use]
    pub const fn discounted(self) -> DiscountedExposure {
        self.discounted
    }

    fn observe(
        recognition: &PhraseIndex<'_, Recognition>,
        reference: &PhraseReference<'_>,
    ) -> Self {
        let units = recognition.units();
        let width = QUALIFIED_RULE.phrase_width.get();
        let masked = repeat_mask(units);
        let (mut distinctive, mut discounted) = (0, 0);
        // A phrase occurring once has exactly one window, so counting the
        // index's single occurrences counts the research scorer's windows.
        for (phrase, occurrence) in recognition.phrases() {
            match occurrence {
                Occurrence::Once(start) if reference.distinctive(phrase) => {
                    distinctive += 1;
                    if !masked[start.get()..start.get() + width].contains(&true) {
                        discounted += 1;
                    }
                }
                Occurrence::Once(_) | Occurrence::Repeated => {}
            }
        }
        Self {
            raw: RawExposure::new(units.len()),
            distinctive: DistinctiveExposure::new(distinctive),
            discounted: DiscountedExposure::new(discounted),
        }
    }
}

/// Positions covered by an exact `repeat_width` phrase occurring again at
/// least its width after its first occurrence. A recognizer stuck in a loop
/// covers almost everything after the loop's first cycle; ordinary speech
/// covers little. Measured on the original sequence, so masking never joins
/// the surviving pieces into new phrases.
fn repeat_mask(units: &[LexicalUnit]) -> Vec<bool> {
    let width = QUALIFIED_RULE.repeat_width.get();
    let mut first_seen: HashMap<&[LexicalUnit], usize> =
        HashMap::with_capacity(units.len().saturating_sub(width - 1));
    let mut masked = vec![false; units.len()];
    let mut covered_until = 0;
    for (at, phrase) in units.windows(width).enumerate() {
        let first = *first_seen.entry(phrase).or_insert(at);
        if at - first >= width {
            let end = at + width;
            for slot in masked.iter_mut().take(end).skip(covered_until.max(at)) {
                *slot = true;
            }
            covered_until = covered_until.max(end);
        }
    }
    masked
}

/// Everything the rule reads about one pair.
#[derive(Debug, Clone, PartialEq)]
pub struct PairMeasurement {
    transcript_units: UnitCount,
    testable: TestablePhrases,
    shared: SharedAnchors,
    ordered: OrderedAnchors,
    order: OrderEvidence,
    deciles: TranscriptDeciles,
    exposure: Exposure,
}

impl PairMeasurement {
    /// Units in the transcript.
    #[must_use]
    pub const fn transcript_units(&self) -> UnitCount {
        self.transcript_units
    }

    /// Transcript phrases a recording could confirm.
    #[must_use]
    pub const fn testable(&self) -> TestablePhrases {
        self.testable
    }

    /// Anchors shared with the recognition, in any order.
    #[must_use]
    pub const fn shared(&self) -> SharedAnchors {
        self.shared
    }

    /// The longest chain of them in the same order on both sides.
    #[must_use]
    pub const fn ordered(&self) -> OrderedAnchors {
        self.ordered
    }

    /// The order test.
    #[must_use]
    pub const fn order(&self) -> OrderEvidence {
        self.order
    }

    /// Tenths of the transcript where the ordered chain's anchors start.
    #[must_use]
    pub const fn deciles(&self) -> TranscriptDeciles {
        self.deciles
    }

    /// The recognition's exposure.
    #[must_use]
    pub const fn exposure(&self) -> Exposure {
        self.exposure
    }

    /// Measure one pair against the job's phrase reference.
    pub(super) fn observe(
        transcript: &PhraseIndex<'_, Transcript>,
        recognition: &PhraseIndex<'_, Recognition>,
        reference: &PhraseReference<'_>,
    ) -> Self {
        let mut testable = 0;
        let mut anchors: Vec<Anchor> = Vec::new();
        for (phrase, occurrence) in transcript.phrases() {
            let Occurrence::Once(transcript_at) = occurrence else {
                continue;
            };
            if !reference.distinctive(phrase) {
                continue;
            }
            testable += 1;
            match recognition.occurrence(phrase) {
                Some(Occurrence::Once(recognition_at)) => anchors.push(Anchor {
                    transcript: transcript_at,
                    recognition: recognition_at,
                }),
                Some(Occurrence::Repeated) | None => {}
            }
        }
        anchors.sort_unstable_by_key(|anchor| anchor.transcript);
        let chain = OrderedChain::longest(&anchors);
        let shared = SharedAnchors::new(anchors.len());
        let ordered = OrderedAnchors::new(chain.length);
        Self {
            transcript_units: UnitCount::new(transcript.units().len()),
            testable: TestablePhrases::new(testable),
            shared,
            ordered,
            order: order::score(shared, ordered),
            deciles: chain.deciles(&anchors, transcript.units().len()),
            exposure: Exposure::observe(recognition, reference),
        }
    }
}

/// A shared phrase's start on each side.
struct Anchor {
    transcript: Position<Transcript>,
    recognition: Position<Recognition>,
}

/// The longest chain of anchors increasing on both sides, by patience
/// sorting with back-pointers (indices into the sorted anchors). The same
/// strict tie rule as the research scorer and as the null in `order`, so the
/// same chain is chosen and its spread agrees.
struct OrderedChain {
    length: usize,
    last: Option<usize>,
    parents: Vec<Option<usize>>,
}

impl OrderedChain {
    /// `anchors` must be sorted by transcript position.
    fn longest(anchors: &[Anchor]) -> Self {
        let mut tails: Vec<usize> = Vec::new();
        let mut parents = Vec::with_capacity(anchors.len());
        for (index, anchor) in anchors.iter().enumerate() {
            let rank = tails
                .partition_point(|&previous| anchors[previous].recognition < anchor.recognition);
            parents.push(rank.checked_sub(1).map(|previous| tails[previous]));
            match tails.get_mut(rank) {
                Some(tail) => *tail = index,
                None => tails.push(index),
            }
        }
        Self {
            length: tails.len(),
            last: tails.last().copied(),
            parents,
        }
    }

    /// Tenths of a transcript of `length` units in which a chain anchor
    /// starts.
    fn deciles(&self, anchors: &[Anchor], length: usize) -> TranscriptDeciles {
        let mut tenths: u16 = 0;
        let mut current = self.last;
        while let Some(index) = current {
            tenths |= 1 << (anchors[index].transcript.get() * 10 / length).min(9);
            current = self.parents[index];
        }
        TranscriptDeciles::new(tenths.count_ones() as usize)
    }
}
