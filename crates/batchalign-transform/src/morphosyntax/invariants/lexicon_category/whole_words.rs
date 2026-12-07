//! Whole-word projection and consuming reading edits for the lexicon rules.

use crate::morphosyntax::evidence::{UtteranceEvidence, WordIsolation};
use crate::morphosyntax::lexicon::{NounNumber, NounVerdict};
use crate::morphosyntax::sentence_mapping::is_terminator_punct;
use crate::morphosyntax::{CuratedFeats, UdId, UdPunctable, UdSentence, UdWord, UniversalPos};

const SINGULAR: CuratedFeats = CuratedFeats::new("Number=Sing");
const PLURAL: CuratedFeats = CuratedFeats::new("Number=Plur");

/// A single UD row outside every multiword-token range. The shared read
/// view exposes the original row. The write methods edit only its reading.
pub(super) struct WholeWord<'a> {
    word: &'a mut UdWord,
    payload_slot: Option<usize>,
}

impl WholeWord<'_> {
    pub(super) fn read(&self) -> &UdWord {
        self.word
    }

    pub(super) fn isolation<'evidence>(
        &self,
        evidence: impl FnOnce() -> &'evidence UtteranceEvidence,
    ) -> Option<WordIsolation> {
        self.payload_slot
            .and_then(|slot| evidence().isolation(slot))
    }

    pub(super) fn write_communicator(self) {
        self.word.upos = UdPunctable::Value(UniversalPos::Intj);
        self.word.lemma = self.word.text.to_lowercase();
        self.word.xpos = Some("UH".to_string());
        self.word.clear_features();
    }

    pub(super) fn write_noun(self, noun: &NounVerdict) {
        let (xpos, feats) = match noun.number {
            NounNumber::Singular => ("NN", SINGULAR),
            NounNumber::Plural => ("NNS", PLURAL),
        };
        self.word.upos = UdPunctable::Value(UniversalPos::Noun);
        self.word.lemma.clone_from(&noun.lemma);
        self.word.xpos = Some(xpos.to_string());
        self.word.apply_curated(feats);
    }
}

/// Range starts and the maximum end through each start. This preserves the
/// union of all nonempty ranges even for overlapping or out-of-order rows.
struct ComponentMembership(Vec<(usize, usize)>);

impl ComponentMembership {
    fn index(sentence: &UdSentence) -> Self {
        let mut spans: Vec<_> = sentence
            .mwt_component_ranges()
            .filter(|range| !range.is_empty())
            .map(std::ops::RangeInclusive::into_inner)
            .collect();
        spans.sort_unstable_by_key(|span| span.0);
        let mut furthest = 0;
        for (_, end) in &mut spans {
            furthest = furthest.max(*end);
            *end = furthest;
        }
        Self(spans)
    }

    fn contains(&self, id: usize) -> bool {
        let count = self.0.partition_point(|&(start, _)| start <= id);
        self.0[..count].last().is_some_and(|&(_, end)| id <= end)
    }
}

/// Project payload positions in row order while exposing only whole words
/// to the rewriters. A range parent occupies one slot and is never editable
/// here. A terminator has no payload slot. Decimal rows and components are
/// neither payload slots nor whole words.
pub(super) fn whole_words(sentence: &mut UdSentence) -> impl Iterator<Item = WholeWord<'_>> {
    let membership = ComponentMembership::index(sentence);
    let mut next_slot = 0;
    sentence.words.iter_mut().filter_map(move |word| {
        match word.id {
            UdId::Range(..) => {
                next_slot += 1;
                return None;
            }
            UdId::Single(id) if !membership.contains(id) => {}
            UdId::Single(_) | UdId::Decimal(_) => return None,
        }
        let payload_slot = if is_terminator_punct(word) {
            None
        } else {
            let slot = next_slot;
            next_slot += 1;
            Some(slot)
        };
        Some(WholeWord { word, payload_slot })
    })
}
