//! Translate canonical word-tier slots to main-tier word leaves.
use talkbank_model::alignment::CorroboratedWorTimings;
use talkbank_model::alignment::helpers::{WordItem, walk_words};
use talkbank_model::model::{Utterance, Word};
use talkbank_model::{Location, WordIdx};

/// Position among all main-tier word leaves, including leaves that are not
/// represented on `%wor`. Retain the source location across timing-only edits.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct MainLeaf {
    pub(super) ordinal: usize,
    pub(super) location: Location,
}

/// One required lexical slot's main leaf and physical `%wor` position.
/// The containing vector is already in canonical lexical slot order.
struct WorPosition {
    main: MainLeaf,
    written: usize,
}

/// The canonical correspondence from written word-tier slots to main leaves.
pub(super) struct WorPositions(Vec<WorPosition>);

impl WorPositions {
    pub(super) fn of(utterance: &Utterance) -> Option<Self> {
        Self::with_leaves(utterance, || main_leaves(utterance))
    }

    pub(super) fn written_main_ordinals(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.0
            .iter()
            .map(|position| (position.written, position.main.ordinal))
    }

    pub(super) fn for_leaves(utterance: &Utterance, leaves: &[&Word]) -> Option<Self> {
        Self::with_leaves(utterance, || leaves.iter().copied())
    }

    fn with_leaves<'a, Leaves: IntoIterator<Item = &'a Word>>(
        utterance: &Utterance,
        leaves: impl FnOnce() -> Leaves,
    ) -> Option<Self> {
        let tier = utterance.wor_tier()?;
        let pairing: CorroboratedWorTimings<'_> =
            super::orchestrate::corroborated_wor(&utterance.main, tier)?;
        let mut main = leaves().into_iter().enumerate();
        let mut wor = tier.words().enumerate();
        let mut positions = Vec::with_capacity(pairing.slots().len());
        for slot in pairing.slots() {
            let (ordinal, leaf) = main.find(|&(_, word)| std::ptr::eq(word, slot.main_word()))?;
            let (written, _) = wor.find(|&(_, word)| std::ptr::eq(word, slot.wor_word()))?;
            positions.push(WorPosition {
                main: MainLeaf {
                    ordinal,
                    location: leaf.location,
                },
                written,
            });
        }
        Some(Self(positions))
    }

    pub(super) fn main_at(&self, written: usize) -> Option<MainLeaf> {
        let at = self
            .0
            .binary_search_by_key(&written, |position| position.written)
            .ok()?;
        Some(self.0[at].main)
    }

    fn position(&self, source: MainLeaf) -> Option<usize> {
        let at = self
            .0
            .binary_search_by_key(&source.ordinal, |position| position.main.ordinal)
            .ok()?;
        (self.0[at].main == source).then_some(at)
    }

    pub(super) fn written_at(&self, source: MainLeaf) -> Option<usize> {
        Some(self.0[self.position(source)?].written)
    }

    pub(super) fn required_at(&self, source: MainLeaf) -> Option<WordIdx> {
        self.position(source).map(WordIdx::new)
    }
}

pub(super) fn main_leaves(utterance: &Utterance) -> Vec<&Word> {
    let mut leaves = Vec::new();
    walk_words(
        &utterance.main.content.content,
        None,
        &mut |item| match item {
            WordItem::Word(word) => leaves.push(word),
            WordItem::ReplacedWord(replaced) => leaves.push(&replaced.word),
            WordItem::Separator(_) => (),
        },
    );
    leaves
}
