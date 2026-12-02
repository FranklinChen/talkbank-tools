//! Own main-bullet observation and projection from final inline word coverage.

use talkbank_model::alignment::helpers::{WordItem, walk_words};
use talkbank_model::model::{Bullet, BulletSource, Utterance, UtteranceContent};
use talkbank_model::{BulletState, Location};

use super::injection::WordRole;
use super::main_bullets::GivenMutability;
use super::{ExistingWorBoundaryPolicy, TimeSpan, get_word_timing};

#[derive(Clone, Copy)]
pub(super) enum ExistingWordTier {
    Present,
    Absent,
}

impl ExistingWordTier {
    pub(super) fn of(utterance: &Utterance) -> Self {
        if utterance.wor_tier().is_some() {
            Self::Present
        } else {
            Self::Absent
        }
    }
}

/// The parsed bullet supplied by the document instead of a provisional
/// UTR hint. It can supply a derived word end or authorize clamping.
#[derive(Clone, Copy)]
pub(super) struct TranscriptBoundary(TimeSpan);

impl TranscriptBoundary {
    pub(super) const fn span(self) -> TimeSpan {
        self.0
    }
}

#[derive(Clone, Copy)]
enum SourceBoundary {
    Unbulleted,
    Hint(TimeSpan),
    Retained {
        extent: TranscriptBoundary,
        prior_wor: ExistingWordTier,
    },
}

impl SourceBoundary {
    const fn span(self) -> Option<TimeSpan> {
        match self {
            Self::Unbulleted => None,
            Self::Hint(extent) => Some(extent),
            Self::Retained { extent, .. } => Some(extent.span()),
        }
    }
}

/// Bind the observed source once. Only a revisable source can retain a
/// mutable destination for its new bullet.
pub(super) struct MainBulletProjection<'chat> {
    source: SourceBoundary,
    destination: Option<&'chat mut Option<BulletState>>,
}

impl<'chat> MainBulletProjection<'chat> {
    pub(super) fn bind(
        bullet: &'chat mut Option<BulletState>,
        prior_wor: ExistingWordTier,
        mutability: GivenMutability,
    ) -> Self {
        let source = match bullet.as_ref().and_then(BulletState::as_parsed) {
            None => SourceBoundary::Unbulleted,
            Some(bullet) => {
                let extent = TimeSpan::new(bullet.timing.start_ms, bullet.timing.end_ms);
                match bullet.source {
                    BulletSource::Utr => SourceBoundary::Hint(extent),
                    BulletSource::Authoritative => SourceBoundary::Retained {
                        extent: TranscriptBoundary(extent),
                        prior_wor,
                    },
                }
            }
        };
        let destination = match mutability {
            GivenMutability::ReadOnly => None,
            GivenMutability::Revisable => Some(bullet),
        };
        Self {
            source,
            destination,
        }
    }

    pub(super) fn duration(&self) -> Option<u64> {
        self.source.span().map(|span| span.duration_ms())
    }

    pub(super) fn retained(&self) -> Option<TranscriptBoundary> {
        match self.source {
            SourceBoundary::Retained { extent, .. } => Some(extent),
            SourceBoundary::Unbulleted | SourceBoundary::Hint(_) => None,
        }
    }

    pub(super) fn clamp_bound(
        &self,
        policy: ExistingWorBoundaryPolicy,
    ) -> Option<TranscriptBoundary> {
        match (policy, self.source) {
            (
                ExistingWorBoundaryPolicy::Preserve,
                SourceBoundary::Retained {
                    extent,
                    prior_wor: ExistingWordTier::Present,
                },
            ) => Some(extent),
            (ExistingWorBoundaryPolicy::RebuildFromEvidence, _)
            | (
                ExistingWorBoundaryPolicy::Preserve,
                SourceBoundary::Unbulleted
                | SourceBoundary::Hint(_)
                | SourceBoundary::Retained {
                    prior_wor: ExistingWordTier::Absent,
                    ..
                },
            ) => None,
        }
    }

    pub(super) fn write(self, coverage: WordCoverage, policy: ExistingWorBoundaryPolicy) {
        const MAX_AUTHORITATIVE_START_LEAD_MS: u64 = 2_000;

        let Some(bullet) = self.destination else {
            return;
        };
        let Some(hull) = coverage.hull else {
            // With no word evidence, leave a usable source bullet in place.
            // A previously generated zero-duration bullet can be cleared.
            if self
                .source
                .span()
                .is_some_and(|span| span.duration_ms() == 0)
            {
                *bullet = None;
            }
            return;
        };
        let projected = match (policy, self.source) {
            (
                ExistingWorBoundaryPolicy::Preserve,
                SourceBoundary::Retained { extent, prior_wor },
            ) => {
                let source = extent.span();
                let lead_ms = hull.start_ms.saturating_sub(source.start_ms);
                let start = if matches!(prior_wor, ExistingWordTier::Absent)
                    || matches!(coverage.leading, LeadingCoverage::UntimedFiller)
                    || lead_ms <= MAX_AUTHORITATIVE_START_LEAD_MS
                {
                    hull.start_ms.min(source.start_ms)
                } else {
                    hull.start_ms
                };
                TimeSpan::new(start, hull.end_ms.max(source.end_ms))
            }
            (ExistingWorBoundaryPolicy::RebuildFromEvidence, _)
            | (
                ExistingWorBoundaryPolicy::Preserve,
                SourceBoundary::Unbulleted | SourceBoundary::Hint(_),
            ) => hull,
        };
        *bullet = (projected.start_ms < projected.end_ms)
            .then(|| Bullet::new(Location::Unlocated, projected.start_ms, projected.end_ms).into());
    }
}

#[derive(Default)]
enum LeadingCoverage {
    #[default]
    BeforeTimedWord,
    BeginsWithTimedWord,
    UntimedFiller,
}

/// Whole utterance timing and its leading filler coverage, accumulated during
/// word write-back. Legacy refresh can build the same value in one traversal
/// of its resulting model, including inline timing outside canonical slots.
#[derive(Default)]
pub(super) struct WordCoverage {
    hull: Option<TimeSpan>,
    leading: LeadingCoverage,
}

impl WordCoverage {
    pub(super) fn observe(&mut self, role: WordRole, timing: Option<TimeSpan>) {
        if let Some(span) = timing {
            self.hull = Some(match self.hull {
                None => span,
                Some(previous) => TimeSpan::new(
                    previous.start_ms.min(span.start_ms),
                    previous.end_ms.max(span.end_ms),
                ),
            });
        }
        if !matches!(self.leading, LeadingCoverage::BeforeTimedWord) || !role.has_wor_slot() {
            return;
        }
        if timing.is_some() {
            self.leading = LeadingCoverage::BeginsWithTimedWord;
        } else if role.is_filler() {
            self.leading = LeadingCoverage::UntimedFiller;
        }
    }

    fn from_word_bullets(content: &[UtteranceContent]) -> Self {
        let mut coverage = Self::default();
        walk_words(content, None, &mut |leaf| {
            let word = match leaf {
                WordItem::Word(word) => word,
                WordItem::ReplacedWord(replaced) => &replaced.word,
                WordItem::Separator(_) => return,
            };
            coverage.observe(WordRole::for_coverage(word), get_word_timing(word));
        });
        coverage
    }
}

/// Project compatible leading and trailing coverage from existing inline
/// timings under the explicitly selected boundary policy.
pub fn update_utterance_bullet_with_boundary_policy(
    utterance: &mut Utterance,
    policy: ExistingWorBoundaryPolicy,
) {
    let coverage = WordCoverage::from_word_bullets(&utterance.main.content.content);
    let prior_wor = ExistingWordTier::of(utterance);
    MainBulletProjection::bind(
        &mut utterance.edit_tiers().main.content.bullet,
        prior_wor,
        GivenMutability::Revisable,
    )
    .write(coverage, policy);
}

/// Derive a main bullet while preserving compatible submitted coverage.
pub fn update_utterance_bullet(utterance: &mut Utterance) {
    update_utterance_bullet_with_boundary_policy(utterance, ExistingWorBoundaryPolicy::Preserve);
}
