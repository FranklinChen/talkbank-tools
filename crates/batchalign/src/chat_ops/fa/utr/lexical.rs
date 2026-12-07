//! Word matching retains the provider token that owns each timing interval.

use super::evidence::{UtrAsrTokenOrdinal, UtrAsrUnitOrdinal};
use super::{
    AsrTimingToken, UtrAsrTokenAddress, UtrLexicalRelation, UtrTimingProposal, UtrWordAddress,
    UtrWordMatch, lexical_relation,
};
use batchalign_transform::dp_align::CommonCorrespondences;

/// A lexical projection of one retained ASR stream.
/// Raw provider segments cannot be passed directly to word alignment.
pub(super) struct UtrLexicalStream<'source> {
    tokens: &'source [AsrTimingToken],
    words: Vec<UtrLexicalWord<'source>>,
}

/// One local search owns its remaining windows and its unclaimed provider
/// positions. A retry borrows the expanded corpus only after new lexical
/// units enter it.
pub(super) struct GrowingOverlapWindows<'source> {
    windows: std::array::IntoIter<std::ops::Range<u64>, 3>,
    previous: Option<std::ops::Range<u64>>,
    remaining: Vec<(UtrAsrTokenOrdinal, &'source AsrTimingToken)>,
    units: super::token_text::UtrLexicalUnits,
    current: UtrLexicalStream<'source>,
}

impl<'source> GrowingOverlapWindows<'source> {
    pub(super) fn bind<C: batchalign_transform::dp_align::control::WorkControl + ?Sized>(
        prepared: &'source super::PreparedUtrTokens,
        claimed: &super::evidence::ClaimedTokens,
        anchor_start: u64,
        predecessor_end: u64,
        buffers: [u64; 3],
        control: &C,
    ) -> Result<Self, C::Error> {
        let window =
            |buffer| anchor_start.saturating_sub(buffer)..predecessor_end.saturating_add(buffer);
        let [tight, middle, wide] = buffers;
        let enclosing = window(tight.max(middle).max(wide));
        let mut remaining = Vec::new();
        for (index, token) in prepared.tokens().iter().enumerate() {
            if index.is_multiple_of(1024) {
                control.check()?;
            }
            let ordinal = UtrAsrTokenOrdinal(index);
            if overlaps(token, &enclosing) && !claimed.holds(ordinal) {
                remaining.push((ordinal, token));
            }
        }
        Ok(Self {
            windows: buffers.map(window).into_iter(),
            previous: None,
            remaining,
            units: prepared.units(),
            current: UtrLexicalStream {
                tokens: prepared.tokens(),
                words: Vec::new(),
            },
        })
    }

    /// Consume windows in order. A smaller window cannot withdraw evidence,
    /// and an unchanged population has no new proof attempt.
    pub(super) fn advance<C: batchalign_transform::dp_align::control::WorkControl + ?Sized>(
        &mut self,
        control: &C,
    ) -> Result<Option<&UtrLexicalStream<'source>>, C::Error> {
        for window in self.windows.by_ref() {
            control.check()?;
            if self.previous.as_ref().is_some_and(|previous| {
                window.start >= previous.start && window.end <= previous.end
            }) {
                continue;
            }
            let before = self.current.words.len();
            self.current.words.extend(
                self.remaining
                    .extract_if(.., |(_, token)| overlaps(token, &window))
                    .flat_map(|(ordinal, token)| project_token(self.units, ordinal, token)),
            );
            self.previous = Some(window);
            if self.current.words.len() > before {
                if before != 0 {
                    self.current.words.sort_unstable_by_key(|word| {
                        (word.address.token_index, word.address.unit_index)
                    });
                }
                return Ok(Some(&self.current));
            }
        }
        Ok(None)
    }
}

fn overlaps(token: &AsrTimingToken, window: &std::ops::Range<u64>) -> bool {
    token.start_ms < window.end && token.end_ms > window.start
}

/// Project one provider spelling once while preserving the original token
/// position and the interval shared by its lexical units.
fn project_token(
    units: super::token_text::UtrLexicalUnits,
    ordinal: UtrAsrTokenOrdinal,
    token: &AsrTimingToken,
) -> impl Iterator<Item = UtrLexicalWord<'_>> {
    let surfaces = units.split(&token.text);
    std::num::NonZeroUsize::new(surfaces.len())
        .map(|units| {
            let observation = TokenObservation {
                interval: ObservedWordTiming {
                    start_ms: token.start_ms,
                    end_ms: token.end_ms,
                },
                units,
            };
            surfaces
                .into_iter()
                .enumerate()
                .map(move |(index, surface)| {
                    UtrLexicalWord::from_provider_word(
                        surface,
                        UtrAsrTokenAddress {
                            token_index: ordinal,
                            unit_index: UtrAsrUnitOrdinal(index),
                        },
                        observation,
                    )
                })
        })
        .into_iter()
        .flatten()
}

/// A nonempty whitespace-delimited word borrowed from its provider token.
/// Only projection constructs the word and its original-stream address.
struct UtrLexicalWord<'source> {
    text: &'source str,
    surface: &'source str,
    address: UtrAsrTokenAddress,
    observation: TokenObservation,
}

/// One provider token's observation, shared by each of its units: the
/// token's interval and how many units it holds.
///
/// A token of one unit observes that unit's timing; units of a longer token
/// share only its containing interval, never a timing of their own. Whether a
/// whole TRANSCRIPT word is observed is decided per word, from all its units
/// together (`anchors::WordAnchor`).
#[derive(Clone, Copy)]
struct TokenObservation {
    interval: ObservedWordTiming,
    units: std::num::NonZeroUsize,
}

impl TokenObservation {
    fn word(self) -> Option<ObservedWordTiming> {
        (self.units.get() == 1).then_some(self.interval)
    }

    const fn envelope(self) -> ObservedWordTiming {
        self.interval
    }
}

impl<'source> UtrLexicalWord<'source> {
    /// Remove provider sentence punctuation, never internal punctuation,
    /// apostrophes or hyphens. Keep the source surface and original address.
    ///
    /// `surface` is a unit of the token's projection, which holds a letter
    /// or a digit (`UtrLexicalUnits::split`), so the trimmed text is never
    /// empty: a punctuation-only piece is no unit, and is neither matched
    /// nor counted among the token's units.
    fn from_provider_word(
        surface: &'source str,
        address: UtrAsrTokenAddress,
        observation: TokenObservation,
    ) -> Self {
        Self {
            text: surface.trim_end_matches(['.', ',', '!', '?', ';', ':']),
            surface,
            address,
            observation,
        }
    }

    fn relation(&self, chat_text: &str) -> UtrLexicalRelation {
        if self.text != self.surface && chat_text.eq_ignore_ascii_case(self.text) {
            UtrLexicalRelation::TerminalPunctuation
        } else {
            lexical_relation(chat_text, self.surface)
        }
    }

    /// A contested lexical candidate remains inspectable, but cannot
    /// contribute a measured bound to either competing source turn.
    fn uncontested_word_timing(
        &self,
        contested: &super::ContestedTokens,
    ) -> Option<ObservedWordTiming> {
        if contested.contains(self.address.token_index) {
            return None;
        }
        self.observation.word()
    }
}

/// A selected lexical match independently proved common to every optimum.
/// Only the lexical producer constructs this; selection alone is insufficient.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(transparent)]
pub struct AdmittedUtrWordMatch {
    matched: UtrWordMatch,
    #[serde(skip)]
    token_units: std::num::NonZeroUsize,
    #[serde(skip)]
    timing: ObservedWordTiming,
}

/// Original provider-token timing, bound where correspondence is born: the
/// token's whole interval, never a boundary invented inside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ObservedWordTiming {
    pub(super) start_ms: u64,
    pub(super) end_ms: u64,
}

/// Outer provider endpoints of every candidate for an obligatory boundary
/// word. These are search limits, not an interval measured for a source word.
struct RequiredWordSearchBounds {
    preceding_floor_ms: u64,
    following_ceiling_ms: u64,
    /// The utterance the required word belongs to, for the bound's provenance.
    utterance: super::UtrUtteranceOrdinal,
}

/// What one measured utterance offers its neighbours as corridor bounds:
/// its retained bullet when it has one, else the hull of the provider tokens
/// proved to its words, each read at the token's outer edge (a bound is
/// never a boundary invented inside a token). A bullet dominates: an
/// utterance with one takes no token into its hull.
#[derive(Debug, Clone, Copy)]
enum MeasuredEdges {
    /// The transcript's own bullet.
    Bullet(ObservedWordTiming),
    /// The tokens proved to the utterance's words, which bound its edges from
    /// inside: an unproved first or last word may lie beyond them.
    TokenHull {
        /// The start of the latest proved token.
        latest_start_ms: u64,
        /// The end of the earliest proved token.
        earliest_end_ms: u64,
    },
}

impl MeasuredEdges {
    const fn of_token(timing: ObservedWordTiming) -> Self {
        Self::TokenHull {
            latest_start_ms: timing.start_ms,
            earliest_end_ms: timing.end_ms,
        }
    }

    /// The edges with one more proved token of the same utterance; a bullet
    /// absorbs it.
    fn with_token(self, timing: ObservedWordTiming) -> Self {
        match self {
            Self::Bullet(bullet) => Self::Bullet(bullet),
            Self::TokenHull {
                latest_start_ms,
                earliest_end_ms,
            } => Self::TokenHull {
                latest_start_ms: latest_start_ms.max(timing.start_ms),
                earliest_end_ms: earliest_end_ms.min(timing.end_ms),
            },
        }
    }

    /// A lower bound on where an unmarked successor can begin: the bullet's
    /// end, or the start of the latest proved token (every word of this
    /// utterance ends after that token begins).
    const fn after_end_ms(self) -> u64 {
        match self {
            Self::Bullet(bullet) => bullet.end_ms,
            Self::TokenHull {
                latest_start_ms, ..
            } => latest_start_ms,
        }
    }

    /// A lower bound on where this utterance itself begins, when its
    /// measurement gives one: a bullet's start. A token hull gives none,
    /// since an unproved first word may precede it. Carried through
    /// unmeasured turns, whose own starts can be no earlier.
    const fn at_start_ms(self) -> Option<u64> {
        match self {
            Self::Bullet(bullet) => Some(bullet.start_ms),
            Self::TokenHull { .. } => None,
        }
    }

    /// An upper bound on where an unmarked predecessor can end: the bullet's
    /// start, or the end of the earliest proved token (every word of this
    /// utterance begins before that token ends).
    const fn before_start_ms(self) -> u64 {
        match self {
            Self::Bullet(bullet) => bullet.start_ms,
            Self::TokenHull {
                earliest_end_ms, ..
            } => earliest_end_ms,
        }
    }
}

impl AdmittedUtrWordMatch {
    /// Inspect the underlying addressed correspondence without creating proof.
    #[must_use]
    pub const fn matched(&self) -> &UtrWordMatch {
        &self.matched
    }

    /// How many lexical units the matched provider token holds.
    pub(super) const fn token_units(&self) -> std::num::NonZeroUsize {
        self.token_units
    }

    /// The provider token interval bound into this proof (a segment's whole
    /// interval for a multi-unit token). A search bound, and a word anchor's
    /// interval only when the token is exactly one transcript word.
    pub(super) const fn token_timing(&self) -> ObservedWordTiming {
        self.timing
    }

    /// The same proof with its CHAT word addressed in the file's census.
    fn placed_after(self, region_start: super::UtrUtteranceOrdinal) -> Self {
        Self {
            matched: self.matched.placed_after(region_start),
            ..self
        }
    }
}

/// Nonempty producer-admitted correspondences. Interior evidence permits
/// anchors, but does not by itself authorize an utterance crop window.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct NonEmptyAdmittedUtrWordMatches {
    first: AdmittedUtrWordMatch,
    rest: Vec<AdmittedUtrWordMatch>,
}

impl NonEmptyAdmittedUtrWordMatches {
    pub(super) fn from_vec(matches: Vec<AdmittedUtrWordMatch>) -> Option<Self> {
        let mut matches = matches.into_iter();
        Some(Self {
            first: matches.next()?,
            rest: matches.collect(),
        })
    }

    /// Read-only access to admitted correspondence, never arbitrary matches.
    pub fn iter(&self) -> impl Iterator<Item = &AdmittedUtrWordMatch> {
        std::iter::once(&self.first).chain(&self.rest)
    }

    /// Every proof placed in the file's census.
    pub(super) fn placed_after(self, region_start: super::UtrUtteranceOrdinal) -> Self {
        let Self { first, rest } = self;
        Self {
            first: first.placed_after(region_start),
            rest: rest
                .into_iter()
                .map(|matched| matched.placed_after(region_start))
                .collect(),
        }
    }

    pub(super) fn token_extent(&self) -> (UtrAsrTokenOrdinal, UtrAsrTokenOrdinal) {
        let first = self.first.matched.token.token_index;
        self.rest.iter().fold((first, first), |(lo, hi), matched| {
            let token = matched.matched.token.token_index;
            (lo.min(token), hi.max(token))
        })
    }

    /// Admit utterance boundaries against the producer's lexical census.
    /// Missing interior words do not invalidate proved first/last endpoints.
    ///
    /// An endpoint is bounded when its correspondence is common to every
    /// optimum, or, failing that, when `extents` says it is matched in every
    /// optimum (it can never be missing) and gives the extent of every token
    /// it may match: the endpoint lies inside that extent whichever optimum
    /// is true, so a timing hull including it excludes none of its speech.
    /// An endpoint some optimum leaves unmatched bounds nothing.
    ///
    /// Endpoints are the utterance's first and last lexical UNITS: a word
    /// whose first character is unproved does not bound where the utterance
    /// starts, even when a later character of it is.
    pub(super) fn admit_endpoints(
        self,
        units: &super::token_text::UtrChatUnits,
        extents: EndpointExtents,
    ) -> BoundaryAdmission {
        let proved = |index: usize| {
            self.iter()
                .any(|unit| unit.matched.word.unit_index.index() == index)
        };
        let first = proved(0) || extents.first.is_some();
        let last = units
            .len()
            .checked_sub(1)
            .is_some_and(|index| proved(index) || extents.last.is_some());
        let missing = match (first, last) {
            (true, true) => {
                return BoundaryAdmission::Bound(EndpointBoundUtrWordMatches {
                    matches: self,
                    extents,
                });
            }
            (false, true) => MissingUtrEndpoints::First,
            (true, false) => MissingUtrEndpoints::Last,
            (false, false) => MissingUtrEndpoints::Both,
        };
        BoundaryAdmission::Interior {
            matches: self,
            missing,
        }
    }
}

/// Where an utterance's first and last words can lie, when the producer
/// knows: for each endpoint word matched in every optimum (never missing),
/// the extent of every provider token it may match. Absent for a word some
/// optimum leaves unmatched, or one whose candidates are not positive
/// single-word observations of its own text. Built only by the interleaving
/// producer ([`UtrLexicalStream::plan_interleaving`]), which observes every
/// optimum; the monotonic producers observe common correspondences only and
/// pass [`Self::UNOBSERVED`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct EndpointExtents {
    first: Option<ObservedWordTiming>,
    last: Option<ObservedWordTiming>,
}

impl EndpointExtents {
    /// The producer did not observe candidate sets.
    pub(super) const UNOBSERVED: Self = Self {
        first: None,
        last: None,
    };

    fn observations(&self) -> impl Iterator<Item = &ObservedWordTiming> {
        self.first.iter().chain(self.last.iter())
    }
}

/// Nonempty correspondence with both source utterance endpoints bounded:
/// proved common to every optimum, or matched in every optimum within a
/// known extent. Only census-bound admission constructs this timing
/// authority.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(transparent)]
pub struct EndpointBoundUtrWordMatches {
    matches: NonEmptyAdmittedUtrWordMatches,
    /// Extents of ambiguous endpoints; they widen the timing hull, and are
    /// recorded in it (the proposal), not as matches.
    #[serde(skip)]
    extents: EndpointExtents,
}

impl EndpointBoundUtrWordMatches {
    /// Endpoint authority survives placement: the same words, file-addressed.
    pub(super) fn placed_after(self, region_start: super::UtrUtteranceOrdinal) -> Self {
        Self {
            matches: self.matches.placed_after(region_start),
            extents: self.extents,
        }
    }

    /// Read the admitted words without discarding endpoint authority.
    pub fn iter(&self) -> impl Iterator<Item = &AdmittedUtrWordMatch> {
        self.matches.iter()
    }

    pub(super) fn token_extent(&self) -> (UtrAsrTokenOrdinal, UtrAsrTokenOrdinal) {
        self.matches.token_extent()
    }

    /// Timing remains bound to its original provider observations, and is
    /// available only after first/last correspondence has been bounded: the
    /// hull of the admitted matches and of any ambiguous endpoint's extent.
    pub(super) fn proposal(&self) -> UtrTimingProposal {
        UtrTimingProposal::from_observations(
            &self.matches.first.timing,
            self.matches
                .rest
                .iter()
                .map(|word| &word.timing)
                .chain(self.extents.observations()),
        )
    }
}

/// Which utterance endpoints lack common-to-every-optimum correspondence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MissingUtrEndpoints {
    /// The first alignable word is not proved.
    First,
    /// The last alignable word is not proved.
    Last,
    /// Neither endpoint is proved.
    Both,
}

pub(super) enum BoundaryAdmission {
    Bound(EndpointBoundUtrWordMatches),
    Interior {
        matches: NonEmptyAdmittedUtrWordMatches,
        missing: MissingUtrEndpoints,
    },
}

impl<'source> UtrLexicalStream<'source> {
    pub(super) fn from_tokens(prepared: &'source super::PreparedUtrTokens) -> Self {
        Self::project(prepared, |_, _| true)
    }

    /// The tokens an anchored region may match: onsets inside its window,
    /// projected with their original stream ordinals.
    pub(super) fn within_region(
        prepared: &'source super::PreparedUtrTokens,
        region: &super::regions::UtrRegion,
    ) -> Self {
        Self::project(prepared, |_, token| region.admits(token))
    }

    /// Each included token's lexical units, in the projection the tokens
    /// were prepared with; every unit keeps its token's address and interval.
    fn project(
        prepared: &'source super::PreparedUtrTokens,
        include: impl Fn(super::evidence::UtrAsrTokenOrdinal, &AsrTimingToken) -> bool,
    ) -> Self {
        let tokens = prepared.tokens();
        let units = prepared.units();
        let words = tokens
            .iter()
            .enumerate()
            .filter(|(index, token)| include(super::evidence::UtrAsrTokenOrdinal(*index), token))
            .flat_map(|(index, token)| project_token(units, UtrAsrTokenOrdinal(index), token))
            .collect();
        Self { tokens, words }
    }

    pub(super) fn texts(&self) -> Vec<String> {
        self.words.iter().map(|word| word.text.to_owned()).collect()
    }

    pub(super) const fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Cover every provider interval between extremal embeddings. Provider
    /// segments may bound a search but never become individual word anchors.
    /// Inverted, empty or reordered timing is not a search capability.
    pub(super) fn ordered_search(&self) -> Option<OrderedLexicalSearch<'_, 'source>> {
        let observed = self.onset_ordered_search()?;
        let mut previous = None;
        for word in &observed.0.words {
            let token = &observed.0.tokens[word.address.token_index()];
            if previous.is_some_and(|end| token.end_ms < end) {
                return None;
            }
            previous = Some(token.end_ms);
        }
        Some(OrderedLexicalSearch(self))
    }

    /// Overlapping words may have nested ends. Their onset order is sufficient
    /// for candidate-extrema corridors, but not for O(1) endpoint-only hulls.
    fn onset_ordered_search(&self) -> Option<OnsetOrderedLexicalSearch<'_, 'source>> {
        let mut previous = None;
        for word in &self.words {
            let token = &self.tokens[word.address.token_index()];
            if token.start_ms >= token.end_ms
                || previous.is_some_and(|start| token.start_ms < start)
            {
                return None;
            }
            previous = Some(token.start_ms);
        }
        Some(OnsetOrderedLexicalSearch(self))
    }

    /// Convert a matched lexical position into original provider evidence.
    pub(super) fn matched_word(
        &self,
        lexical_index: usize,
        word: UtrWordAddress,
        chat_text: &str,
    ) -> UtrWordMatch {
        let lexical = &self.words[lexical_index];
        UtrWordMatch {
            word,
            token: lexical.address,
            chat_text: chat_text.to_owned(),
            asr_text: lexical.surface.to_owned(),
            relation: lexical.relation(chat_text),
        }
    }

    /// Project the exact all-optima proof onto the original provider owners.
    pub(super) fn common_matches(
        &self,
        common: &CommonCorrespondences,
        payload: &[super::UtrPayloadWord],
    ) -> Vec<AdmittedUtrWordMatch> {
        common
            .pairs()
            .map(|(p, r)| {
                let word = &payload[p];
                self.admitted_word(r, word.address, &word.text)
            })
            .collect()
    }

    /// The earliest/latest embedding equality is the fast path's proof.
    pub(super) fn unique_embedding_matches(
        &self,
        payload: &[super::UtrPayloadWord],
        embedding: &super::UniqueEmbedding,
    ) -> Vec<AdmittedUtrWordMatch> {
        payload
            .iter()
            .zip(&embedding.indices)
            .map(|(word, &r)| self.admitted_word(r, word.address, &word.text))
            .collect()
    }

    fn admitted_word(
        &self,
        index: usize,
        word: UtrWordAddress,
        text: &str,
    ) -> AdmittedUtrWordMatch {
        let matched = self.matched_word(index, word, text);
        let observation = self.words[index].observation;
        AdmittedUtrWordMatch {
            matched,
            token_units: observation.units,
            timing: observation.envelope(),
        }
    }

    /// The lexical producer owns reference projection, joint proof and its
    /// materialization together. Consumers cannot pair a proof with another
    /// provider stream or authorize hints from the diagnostic local relaxation.
    pub(super) fn plan_interleaving<
        'c,
        C: batchalign_transform::dp_align::control::WorkControl + ?Sized,
    >(
        &self,
        searched: super::regions::SearchedCensus<'c>,
        mode: batchalign_transform::dp_align::MatchMode,
        participation: super::GlobalUtrParticipation,
        contested: &super::ContestedTokens,
        control: &C,
    ) -> Result<super::evidence::LocalRegionPlan<'c>, C::Error> {
        control.check()?;
        use batchalign_transform::dp_align::interleaving::{LocalInterleaving, SpeakerTurn};
        let source = searched.infos();
        let region = searched.span();
        let payload = source
            .iter()
            .enumerate()
            .filter(|(_, info)| !info.excluded_from(participation))
            .flat_map(|(utterance, info)| {
                super::UtrPayloadWord::of_utterance(super::UtrUtteranceOrdinal(utterance), info)
            })
            .collect::<Vec<_>>();
        let reference = self.texts();
        let turns: Vec<_> = source
            .iter()
            .map(|info| {
                let words = if info.excluded_from(participation) {
                    &[][..]
                } else {
                    info.units.texts()
                };
                if info.has_lazy_overlap || info.has_ca_overlap {
                    SpeakerTurn::overlapping_continuation(&info.speaker, words)
                } else {
                    SpeakerTurn::new(&info.speaker, words)
                }
            })
            .collect();
        let analysis =
            match LocalInterleaving::observe_controlled(&turns, &reference, mode, control)? {
                Ok(analysis) => analysis,
                Err(refusal) => {
                    use batchalign_transform::dp_align::interleaving::LocalInterleavingRefusal;
                    let admission = match refusal {
                        LocalInterleavingRefusal::Budget(budget) => {
                            let refusal = super::UtrBudgetRefusal {
                                region,
                                budget: super::UtrSearchBudget::interleaved(budget),
                            };
                            tracing::warn!(
                                region = %region.describe(),
                                budget = ?refusal.budget,
                                "joint UTR correspondence proof refused for this region; \
                                 other regions are unaffected and no monotonic fallback is taken"
                            );
                            super::CorrespondenceProof::BudgetExhausted(refusal)
                        }
                        // Not a budget: the search is wrong for this region,
                        // which an operator must see, not a bound to raise.
                        LocalInterleavingRefusal::Inconsistent(inconsistency) => {
                            tracing::error!(
                                region = %region.describe(),
                                ?inconsistency,
                                "joint UTR correspondence search contradicted its own admission \
                                 for this region and refused it; other regions are unaffected"
                            );
                            super::CorrespondenceProof::Inconsistent(
                                super::evidence::UtrSearchInconsistency {
                                    region,
                                    inconsistency,
                                },
                            )
                        }
                    };
                    let selection = super::UtrMatchSelection {
                        selected: Ok(Vec::new()),
                        admission,
                        per_utterance: searched.map(|_| super::UtteranceSelection::UNSEARCHED),
                    };
                    return Ok(super::build_alignment_plan(
                        super::UtrAlignmentStrategy::LocalInterleaving,
                        &payload,
                        self,
                        selection,
                        participation,
                    ));
                }
            };
        let mut positions = source
            .iter()
            .map(|info| vec![None; info.units.len()])
            .collect::<Vec<_>>();
        for (index, word) in payload.iter().enumerate() {
            positions[word.address.utterance_index.index()][word.address.unit_index.index()] =
                Some(index);
        }
        let selected = analysis
            .selected()
            .filter_map(|matched| {
                positions[matched.utterance_index()][matched.word_index()]
                    .map(|index| (index, matched.reference_index()))
            })
            .collect();
        let mut admitted = Vec::new();
        let mut ranges = vec![None::<ObservedWordTiming>; source.len()];
        let mut complete = vec![true; source.len()];
        let mut seen = vec![0usize; source.len()];
        let mut extents = vec![EndpointExtents::UNOBSERVED; source.len()];
        for (evidence, word) in analysis.words().zip(&payload) {
            control.check()?;
            let ordinal = word.address.utterance_index.index();
            seen[ordinal] += 1;
            // An endpoint matched in every optimum, if not to one token, is
            // still bounded: by the extent of every token it may match. A
            // contested token (claimed across an anchor by another region) is
            // withdrawn here too: it bounds nothing, so the endpoint does not
            // either, and the withdrawal cannot come back through the hull.
            let index = word.address.unit_index.index();
            let last = source[ordinal].units.len().saturating_sub(1);
            if (index == 0 || index == last) && !evidence.can_be_missing() {
                let extent = evidence.candidates().try_fold(None, |extent, matched| {
                    let lexical = &self.words[matched.reference_index()];
                    let timing = lexical.uncontested_word_timing(contested)?;
                    let usable =
                        timing.start_ms < timing.end_ms && matched.source_text() == word.text;
                    usable.then(|| {
                        Some(extent.map_or(
                            ObservedWordTiming {
                                start_ms: timing.start_ms,
                                end_ms: timing.end_ms,
                            },
                            |old: ObservedWordTiming| ObservedWordTiming {
                                start_ms: old.start_ms.min(timing.start_ms),
                                end_ms: old.end_ms.max(timing.end_ms),
                            },
                        ))
                    })
                });
                if let Some(Some(extent)) = extent {
                    if index == 0 {
                        extents[ordinal].first = Some(extent);
                    }
                    if index == last {
                        extents[ordinal].last = Some(extent);
                    }
                }
            }
            if let Some(common) = evidence.common() {
                let matched = common.matched();
                admitted.push(self.admitted_word(
                    matched.reference_index(),
                    word.address,
                    matched.source_text(),
                ));
            }
            let mut candidates = evidence.candidates().peekable();
            if evidence.can_be_missing() || candidates.peek().is_none() {
                complete[ordinal] = false;
                continue;
            }
            for matched in candidates {
                let lexical = &self.words[matched.reference_index()];
                let token = &self.tokens[lexical.address.token_index()];
                if token.start_ms >= token.end_ms || matched.source_text() != word.text {
                    complete[ordinal] = false;
                    continue;
                }
                let interval = ObservedWordTiming {
                    start_ms: token.start_ms,
                    end_ms: token.end_ms,
                };
                ranges[ordinal] =
                    Some(ranges[ordinal].map_or(interval, |old| ObservedWordTiming {
                        start_ms: old.start_ms.min(interval.start_ms),
                        end_ms: old.end_ms.max(interval.end_ms),
                    }));
            }
        }
        let admitted = super::ReconciledCommonMatches::from_proof(admitted, contested);
        use super::search::{CorridorCeiling, CorridorFloor, MeasuredBound};
        // Whether an utterance is marked as overlapping the turn before it.
        let marked = |info: &super::UtrUtteranceInfo| info.has_lazy_overlap || info.has_ca_overlap;
        // The same speaker's retained chain: a speaker cannot overlap himself,
        // so his previous retained end bounds this turn below and his next
        // retained start bounds it above. Each bound names the utterance it
        // was read from.
        let mut floors = vec![None::<MeasuredBound>; source.len()];
        let mut previous = std::collections::BTreeMap::<&str, MeasuredBound>::new();
        for (ordinal, info) in source.iter().enumerate() {
            floors[ordinal] = previous.get(info.speaker.as_str()).copied();
            if !marked(info)
                && let Some(timing) = info.retained_timing
            {
                let bound = MeasuredBound {
                    ms: timing.end_ms,
                    utterance: super::UtrUtteranceOrdinal(ordinal),
                };
                previous
                    .entry(info.speaker.as_str())
                    .and_modify(|end| *end = end.later(bound))
                    .or_insert(bound);
            }
        }
        let mut ceilings = vec![None::<MeasuredBound>; source.len()];
        let mut following = std::collections::BTreeMap::<&str, MeasuredBound>::new();
        for (ordinal, info) in source.iter().enumerate().rev() {
            ceilings[ordinal] = following.get(info.speaker.as_str()).copied();
            if !marked(info)
                && let Some(timing) = info.retained_timing
            {
                let bound = MeasuredBound {
                    ms: timing.start_ms,
                    utterance: super::UtrUtteranceOrdinal(ordinal),
                };
                following
                    .entry(info.speaker.as_str())
                    .and_modify(|start| *start = start.earlier(bound))
                    .or_insert(bound);
            }
        }
        // What each utterance's measurement offers its neighbours: its
        // retained bullet, else the hull of the provider tokens proved to its
        // words. `None` for an utterance nothing measured.
        let mut edges = vec![None::<MeasuredEdges>; source.len()];
        for (ordinal, info) in source.iter().enumerate() {
            edges[ordinal] = info.retained_timing.map(MeasuredEdges::Bullet);
        }
        for matched in admitted.retained() {
            let ordinal = matched.matched().word.utterance_index.index();
            let timing = matched.token_timing();
            edges[ordinal] = Some(edges[ordinal].map_or_else(
                || MeasuredEdges::of_token(timing),
                |measured| measured.with_token(timing),
            ));
        }
        // Document order (2026-11-03). An utterance NOT marked as overlapping
        // the turn before it begins after that turn ends, so the nearest
        // measured utterance before it bounds its start: the floor an unheard
        // acknowledgement between two heard turns used to lack, which let its
        // corridor start at 0 and exceed the engine budget. The two carried
        // bounds are lower bounds on the START of the next utterance: one for
        // an unmarked successor (after the current turn's end), one for a
        // marked successor (no earlier than the current turn's own start), so
        // the bound survives an unmeasured turn in between. For one marked
        // turn the latter holds by the marker itself (a turn that overlaps its
        // predecessor ends no earlier than the predecessor starts); for two or
        // more consecutive unmeasured marked turns it rests on CHAT's
        // start-order rule, which a measured `+<` start can violate (see the
        // start-regression raise in `orchestrate.rs`), so the bound is only as
        // good as the written order there. A marked utterance takes no
        // document-order floor of its own: its marker says it begins while
        // the previous turn is still going, and a listened case began before
        // that turn's start, so neither of the previous turn's edges may cut
        // the search.
        let mut document_floors = vec![CorridorFloor::FileStart; source.len()];
        let mut for_unmarked = CorridorFloor::FileStart;
        let mut for_marked = CorridorFloor::FileStart;
        for (ordinal, info) in source.iter().enumerate() {
            let own_start = if marked(info) {
                for_marked
            } else {
                for_unmarked
            };
            document_floors[ordinal] = if marked(info) {
                CorridorFloor::MarkedOverlapUnbounded
            } else {
                for_unmarked
            };
            let utterance = super::UtrUtteranceOrdinal(ordinal);
            match edges[ordinal] {
                Some(measured) => {
                    for_unmarked = CorridorFloor::PrecedingMeasured(MeasuredBound {
                        ms: measured.after_end_ms(),
                        utterance,
                    });
                    for_marked = match measured.at_start_ms() {
                        Some(ms) => {
                            CorridorFloor::PrecedingMeasured(MeasuredBound { ms, utterance })
                        }
                        None => own_start,
                    };
                }
                None => {
                    for_unmarked = own_start;
                    for_marked = own_start;
                }
            }
        }
        // The mirror, backwards: every utterance ends before an unmarked next
        // turn begins (its own marker speaks only of the turn before it), so
        // the nearest measured utterance after it bounds its end, unless that
        // next turn is itself marked as overlapping, which stops the chain by
        // name.
        let mut document_ceilings = vec![CorridorCeiling::FileEnd; source.len()];
        let mut carried = CorridorCeiling::FileEnd;
        for (ordinal, info) in source.iter().enumerate().rev() {
            document_ceilings[ordinal] = carried;
            let utterance = super::UtrUtteranceOrdinal(ordinal);
            carried = if marked(info) {
                CorridorCeiling::FollowingOverlaps { utterance }
            } else {
                match edges[ordinal] {
                    Some(measured) => CorridorCeiling::FollowingMeasured(MeasuredBound {
                        ms: measured.before_start_ms(),
                        utterance,
                    }),
                    None => carried,
                }
            };
        }
        let onset_ordered_search = self.onset_ordered_search();
        let envelope = |ordinal: usize, info: &super::UtrUtteranceInfo| {
            if seen[ordinal] != info.units.len()
                || info.units.is_empty()
                || info.retained_timing.is_some()
                || info.excluded_from(participation)
            {
                return None;
            }
            // The same speaker's chain is withheld from a marked overlap, as
            // it always was; the document-order floor already is, and the
            // document-order ceiling applies to every utterance.
            let (speaker_floor, speaker_ceiling) = if marked(info) {
                (None, None)
            } else {
                (floors[ordinal], ceilings[ordinal])
            };
            if !complete[ordinal] {
                // Missing source words cannot inherit the crop of adjacent
                // document-order turns: those may interleave with this one.
                // Only the joint producer knows which obligatory words
                // precede/follow this source in EVERY legal composition,
                // including preserved order on the same speaker's chain.
                let ordered = onset_ordered_search.as_ref()?;
                let corridor = analysis.search_corridor(ordinal)?;
                let candidate_bounds = |required| ordered.required_bounds(required, contested);
                // Each source may only narrow the corridor: document order is
                // the base, and the speaker's own chain and the obligatory
                // words fold onto it.
                let floor = speaker_floor
                    .into_iter()
                    .chain(
                        corridor
                            .preceding_required()
                            .filter_map(candidate_bounds)
                            .map(|bounds| MeasuredBound {
                                ms: bounds.preceding_floor_ms,
                                utterance: bounds.utterance,
                            }),
                    )
                    .fold(document_floors[ordinal], CorridorFloor::raised_to);
                let ceiling = speaker_ceiling
                    .into_iter()
                    .chain(
                        corridor
                            .following_required()
                            .filter_map(candidate_bounds)
                            .map(|bounds| MeasuredBound {
                                ms: bounds.following_ceiling_ms,
                                utterance: bounds.utterance,
                            }),
                    )
                    .fold(document_ceilings[ordinal], CorridorCeiling::lowered_to);
                return Some(super::search::FaSearchEnvelope::order_corridor(
                    info.words().to_vec(),
                    floor,
                    ceiling,
                ));
            }
            // A complete candidate hull is checked for containment against the
            // speaker's own chain only: its words were heard, and where they
            // were heard is the evidence, so another speaker's measurement
            // does not override it as it bounds an unheard search.
            let range = ranges[ordinal]?;
            super::search::FaSearchEnvelope::interleaved(
                info.words().to_vec(),
                range.start_ms,
                range.end_ms,
                speaker_floor.map_or(0, |bound| bound.ms),
                speaker_ceiling.map(|bound| bound.ms),
            )
        };
        let selection = super::UtrMatchSelection {
            selected: Ok(selected),
            admission: super::CorrespondenceProof::Complete(admitted),
            per_utterance: searched.map(|(ordinal, info)| super::UtteranceSelection {
                envelope: envelope(ordinal, info),
                endpoints: extents[ordinal],
            }),
        };
        Ok(super::build_alignment_plan(
            super::UtrAlignmentStrategy::LocalInterleaving,
            &payload,
            self,
            selection,
            participation,
        ))
    }
}

/// Producer-admitted provider ordering; each envelope lookup is constant time.
/// Validating once avoids rescanning overlapping ambiguous ranges per turn.
pub(super) struct OrderedLexicalSearch<'stream, 'source>(&'stream UtrLexicalStream<'source>);

/// Positive provider intervals in onset order, retaining legitimate nested
/// ends. Constructed only by the provider observer, not the FA consumer.
struct OnsetOrderedLexicalSearch<'stream, 'source>(&'stream UtrLexicalStream<'source>);

impl OnsetOrderedLexicalSearch<'_, '_> {
    fn required_bounds(
        &self,
        required: batchalign_transform::dp_align::interleaving::RequiredLocalWord<'_, '_>,
        contested: &super::ContestedTokens,
    ) -> Option<RequiredWordSearchBounds> {
        required
            .candidates()
            .try_fold(None::<RequiredWordSearchBounds>, |range, matched| {
                let lexical = self.0.words.get(matched.reference_index())?;
                // Losing any candidate invalidates the whole bound. Keeping
                // just the survivors could make the corridor narrower.
                let timing = lexical.uncontested_word_timing(contested)?;
                let bounds = RequiredWordSearchBounds {
                    preceding_floor_ms: timing.start_ms,
                    following_ceiling_ms: timing.end_ms,
                    utterance: super::UtrUtteranceOrdinal(matched.utterance_index()),
                };
                Some(Some(range.map_or(bounds, |old| RequiredWordSearchBounds {
                    preceding_floor_ms: old.preceding_floor_ms.min(timing.start_ms),
                    following_ceiling_ms: old.following_ceiling_ms.max(timing.end_ms),
                    utterance: old.utterance,
                })))
            })
            .flatten()
    }
}

impl OrderedLexicalSearch<'_, '_> {
    pub(super) fn interval(&self, first: usize, last: usize) -> Option<(u64, u64)> {
        if first > last {
            return None;
        }
        let start = &self.0.tokens[self.0.words.get(first)?.address.token_index()];
        let end = &self.0.tokens[self.0.words.get(last)?.address.token_index()];
        Some((start.start_ms, end.end_ms))
    }
}
