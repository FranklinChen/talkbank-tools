//! Project model-token timings into the CHAT word domain.

use talkbank_model::alignment::WorSlotMembershipPolicy;
use talkbank_model::model::{Bullet, Word, WordCategory};

use super::coordinates::FileMs;
use super::origin::Origin;

use super::{ModelAlignmentScore, WordRequestBounds, WordTiming};

/// Whether every part of a merged CHAT word supplied a model score.
///
/// A plain `(sum, count)` can accidentally average only the scored subset.
/// Once one part is missing, this state cannot return to `Complete`, so a
/// compound score exists only when it honestly describes every aligned part.
enum MergedScore {
    Complete {
        weighted_millionths: u128,
        duration_ms: u128,
    },
    Missing,
}

impl MergedScore {
    fn add(self, timing: &WordTiming) -> Self {
        match (self, timing.model_score()) {
            (
                Self::Complete {
                    weighted_millionths,
                    duration_ms,
                },
                Some(score),
            ) => {
                let duration = u128::from(timing.duration_ms());
                Self::Complete {
                    weighted_millionths: weighted_millionths
                        + u128::from(score.millionths()) * duration,
                    duration_ms: duration_ms + duration,
                }
            }
            _ => Self::Missing,
        }
    }

    fn finish(self) -> Option<ModelAlignmentScore> {
        match self {
            Self::Complete {
                weighted_millionths,
                duration_ms,
            } => ModelAlignmentScore::from_weighted_millionths(weighted_millionths, duration_ms),
            Self::Missing => None,
        }
    }
}

/// Own the admitted timing for every model-token slot of this request
/// population. Each value moves into at most one CHAT word.
pub(super) struct TimingCursor(std::vec::IntoIter<Option<WordTiming>>);

impl TimingCursor {
    pub(super) fn new(timings: Vec<Option<WordTiming>>) -> Self {
        Self(timings.into_iter())
    }

    fn take(&mut self) -> Option<WordTiming> {
        self.0.next().flatten()
    }
}

/// The same selection determines both model-token consumption and healing
/// behavior. Each role is carried beside the timing of its own CHAT word.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WordRole {
    Excluded,
    UnalignableSpeech,
    Lexical,
    Filler,
    CompoundFiller,
}

impl WordRole {
    fn classify(word: &Word) -> (Self, usize) {
        match Self::for_coverage(word) {
            role @ (Self::Excluded | Self::UnalignableSpeech) => (role, 0),
            Self::Lexical => (Self::Lexical, 1),
            Self::Filler | Self::CompoundFiller => {
                let parts = super::model_word_parts(word).count();
                let role = if parts > 1 {
                    Self::CompoundFiller
                } else {
                    Self::Filler
                };
                (role, parts)
            }
        }
    }

    pub(super) fn for_coverage(word: &Word) -> Self {
        match (
            WorSlotMembershipPolicy::FilteredLexicalV1.admits(word),
            word.category(),
        ) {
            (false, Some(WordCategory::Omission | WordCategory::CAOmission)) => Self::Excluded,
            (false, Some(WordCategory::Nonword | WordCategory::PhonologicalFragment)) => {
                Self::UnalignableSpeech
            }
            (false, _) if word.untranscribed().is_some() => Self::UnalignableSpeech,
            (false, _) => Self::Excluded,
            (true, Some(WordCategory::Filler)) => Self::Filler,
            (true, _) => Self::Lexical,
        }
    }

    pub(super) const fn has_wor_slot(self) -> bool {
        match self {
            Self::Excluded | Self::UnalignableSpeech => false,
            Self::Lexical | Self::Filler | Self::CompoundFiller => true,
        }
    }

    pub(super) const fn is_filler(self) -> bool {
        matches!(self, Self::Filler | Self::CompoundFiller)
    }
}

/// Primary repair uses the role as well as the timing. The supplied-window
/// retry uses the same projection to pick timings for still-missing slots.
pub(super) fn project_word(
    word: &Word,
    cursor: &mut TimingCursor,
) -> (WordRole, Option<WordTiming>) {
    let (role, parts) = WordRole::classify(word);
    let timing = match parts {
        0 => None,
        1 => cursor.take(),
        count => merge_parts(count, cursor),
    };
    (role, timing)
}

pub(super) fn project_timing_for_word(
    word: &Word,
    cursor: &mut TimingCursor,
) -> Option<WordTiming> {
    project_word(word, cursor).1
}

#[derive(Clone, Copy)]
struct ContributingEdge<Limit> {
    at: u64,
    limit: Option<Limit>,
}

impl ContributingEdge<FileMs> {
    fn earlier_than(self, other: Self) -> bool {
        self.at < other.at || (self.at == other.at && self.limit > other.limit)
    }
}

impl ContributingEdge<super::RequestEndLimit> {
    fn later_than(self, other: Self) -> bool {
        self.at > other.at
            || (self.at == other.at
                && self
                    .limit
                    .is_some_and(|limit| other.limit.is_none_or(|was| limit.at() < was.at())))
    }
}

fn merge_parts(parts: usize, cursor: &mut TimingCursor) -> Option<WordTiming> {
    // Compound filler: consume N timings and merge into one span. The parts
    // were measured; the envelope is OUR arithmetic over them and covers any
    // silence between, so it says so rather than inheriting one part's origin.
    let mut earliest = None;
    let mut latest = None;
    let mut merged = 0usize;
    let mut merged_score = MergedScore::Complete {
        weighted_millionths: 0,
        duration_ms: 0,
    };
    for _ in 0..parts {
        if let Some(t) = cursor.take() {
            let start = ContributingEdge {
                at: t.start_ms,
                limit: t.request_bounds.start(),
            };
            let end = ContributingEdge {
                at: t.end_ms,
                limit: t.request_bounds.end_limit(),
            };
            if earliest.is_none_or(|was| start.earlier_than(was)) {
                earliest = Some(start);
            }
            if latest.is_none_or(|was| end.later_than(was)) {
                latest = Some(end);
            }
            merged += 1;
            merged_score = merged_score.add(&t);
        } else {
            merged_score = MergedScore::Missing;
        }
    }
    let (start, end) = (earliest?, latest?);
    // The merged envelope is admitted as a positive timing FIRST, and the
    // bullet is built from that proof, never from the two numbers.
    let mut timing = WordTiming::new(
        start.at,
        end.at,
        Origin::MergedFromParts { parts: merged },
        Origin::MergedFromParts { parts: merged },
    )?;
    timing.request_bounds = WordRequestBounds::from_limits(start.limit, end.limit);
    Some(timing.with_model_score_option(merged_score.finish()))
}

impl WordTiming {
    /// THE construction of a forced-alignment word bullet: from a positive
    /// word timing only. Every FA site that writes a word bullet (injection,
    /// timing post-processing, the bound clamp) goes through here.
    pub(super) fn bullet(&self) -> Bullet {
        Bullet::new(
            talkbank_model::Location::Unlocated,
            self.start_ms,
            self.end_ms,
        )
    }
}
