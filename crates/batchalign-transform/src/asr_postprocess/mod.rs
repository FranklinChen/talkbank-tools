//! ASR post-processing: compound merging, number expansion, retokenization,
//! disfluency marking, and retrace detection.
//!
//! This module ports the Python ASR post-processing pipeline to Rust. After
//! the Python worker returns raw ASR tokens (via `batch_infer` with task
//! `"asr"`), the Rust server applies these transformations before utterance
//! segmentation and CHAT assembly.
//!
//! # Pipeline stages
//!
//! 1. **Compound merging**: merge adjacent words that form known compounds
//! 2. **Han-script normalization**: simplified to Hong Kong traditional plus
//!    the Cantonese domain table (`yue`), or to Taiwan traditional (`nan`),
//!    once per monologue, before any splitting
//! 3. **Multi-word splitting**: split tokens containing spaces, interpolate timestamps
//! 4. **Word forms**: spell digits as number words, link letter-led
//!    alphanumerics (`b2` to `b_two`), mark reserved-marker spellings as letter
//!    strings (`www` to `www@k`); see `write_word_forms`
//! 5. **Long turn splitting**, chunk monologues >300 words
//! 6. **Retokenization**: split into utterances by punctuation
//! 7. **Disfluency replacement**: mark filled pauses ("um" → "&-um") and orthographic
//!    replacements ("'cause" → "(be)cause") from per-language wordlists
//! 8. **N-gram retrace detection**, detect repeated n-grams and wrap in `<...> [/]`
//!
//! Between stages 5 and 6 the transcribe pipeline can merge abbreviations
//! (`--merge-abbrev`): single letters spelling a known abbreviation (`F B I`)
//! become one word timed by the union of the letters' intervals. The caller
//! runs it over the speaker-attributed chunks; see [`merge_abbreviations`].
//!
//! The implementation is split by stage so callers can find preparation,
//! number-expansion, chunking, and utterance-finalization logic quickly.

mod abbreviations;
mod asr_types;
pub mod cantonese;
mod chunking;
mod cleanup;
mod compounds;
mod english_caps;
mod expand;
pub mod han_script;
pub mod lang_detect;
mod num2text;
#[cfg(test)]
mod num2text_baseline;
mod ordinal_por;
mod prepare;
mod retrace;
mod seam;
mod snapshot;
#[cfg(test)]
mod tests;
mod timing;
mod utterance;
pub mod word_segmentation;

use batchalign_types::domain::AudioPositionSeconds;
use batchalign_types::segmentation::BoundaryTerminator;
use serde::{Deserialize, Serialize};

pub use abbreviations::{AbbreviationMergeReport, merge_abbreviations};
pub use asr_types::{AsrNormalizedText, AsrRawText, ChatWordContent, ChatWordText, SpeakerIndex};
pub use chunking::{
    PrechatSplit, RetraceAnalyzedChunk, SegmentationShapeError, SegmentedChunk,
    finalize_words_to_chunks, finalize_words_to_chunks_with_snapshot,
};
pub use cleanup::DroppedAsrToken;
pub(crate) use cleanup::{InitialCapSlot, initial_cap_slot};
pub(crate) use english_caps::{InitialCapital, initial_capital};
pub use expand::write_word_forms;
pub use han_script::{AlignedNormalization, HanScriptNormalization, NormalizationChangedLength};
pub use num2text::{NoSpokenReading, expand_number};
pub use seam::{
    ResponseTokenOrdinal, RetainedWindowObservation, SeamAmbiguity, UnplacedSeams,
    WindowObservationAddress, WindowOrdinal, WindowSeamSupport, place_seam_ambiguities,
};
pub use snapshot::AsrPipelineSnapshot;
pub use timing::{
    AdmittedInterval, IntervalBound, IntervalRefusal, PositiveInterval, UntimedCause, WordTiming,
    covering_all_timed,
};
pub use utterance::{
    GroupedFlatAsr, PreparedRecognition, SeamTokenOutsideResponse, TrackedFlatAsr,
    chunk_monologues, chunk_monologues_with_snapshot, finalize_utterances, prepare_asr_chunks,
    prepare_monologue_words, prepare_monologue_words_with_revision,
    prepare_monologue_words_with_snapshot, prepare_recognition,
    prepare_recognition_from_monologues, process_raw_asr, utterances_from_prepared_chunks,
    utterances_from_segmented_chunks,
};

pub use crate::han_runs::SegmentationRefusal;
use prepare::trim_word_boundaries;
pub use prepare::{
    is_cjk_ideograph, prepare_words_pre_expansion, prepare_words_pre_expansion_with_snapshot,
};
pub(crate) use retrace::analyze_exact_retraces;
pub use word_segmentation::{PlannedSegmentation, SegmentationPlan};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// The language or languages of the ASR text being post-processed.
///
/// Most steps mark structure (compound merges, fillers, retraces,
/// capitalization) and run under [`Self::rules`]. Two steps WRITE words in a
/// language: number expansion (`25` to `twenty five`) and the percent split
/// (`80%` to `80` `percent`). For code-switched text nothing says which
/// language a numeral was spoken in, and expanding it in either would put
/// words in the transcript the speaker may not have said, so those two steps
/// keep what was recognized: digits stay digits, and `%`, which cannot reach
/// the main tier, is dropped as it is for a language with no percent word. The
/// digits then fail CHAT's word rules and are reported for human review.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsrTextLanguage<'a> {
    /// All of the text is in this one language.
    One(&'a str),
    /// Two languages, with no word's language known.
    CodeSwitched {
        /// The language structural rules run under.
        primary: &'a str,
    },
}

impl<'a> AsrTextLanguage<'a> {
    /// The language structural rules run under.
    #[must_use]
    pub const fn rules(self) -> &'a str {
        match self {
            Self::One(lang) | Self::CodeSwitched { primary: lang } => lang,
        }
    }
}

impl<'a> From<&'a str> for AsrTextLanguage<'a> {
    /// A bare language code is text in that one language.
    fn from(lang: &'a str) -> Self {
        Self::One(lang)
    }
}

/// What role a word plays in the CHAT output.
///
/// The `build_chat` module reads this to decide how to represent the word
/// in the AST. Regular words become `UtteranceContent::Word`; retrace words
/// get wrapped in `<...> [/]` bracketed groups; filled pauses are already
/// encoded in the text as `&-um` etc. and parse normally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum WordKind {
    /// Normal content word (or filled pause already in `&-um` form).
    #[default]
    Regular,
    /// This word is part of a retrace group, a repeated n-gram that
    /// should be wrapped in `<...> [/]` annotation in the CHAT output.
    Retrace,
    /// A display form for an unresolved numeric source observation.
    UnresolvedNumeric,
}

mod ancestry;
pub use ancestry::{CapturePieceAddress, PreparedTokenAddress, PreparedTokenAncestry};
mod correction;
pub use correction::{CapturedWhisperPreparation, LexicalReplayRevision};
mod numeric_review;
pub use numeric_review::RecognitionReviews;

/// A single token from ASR output, with timing information.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct AsrWord {
    /// The word text (normalized through the ASR pipeline).
    pub text: AsrNormalizedText,
    /// Start time in milliseconds (None if unknown).
    pub start_ms: Option<i64>,
    /// End time in milliseconds (None if unknown).
    pub end_ms: Option<i64>,
    /// What kind of word this is (regular, retrace, etc.).
    #[serde(default)]
    pub kind: WordKind,
    /// In-process ancestry, excluded from existing ASR artifact and cache formats.
    #[serde(skip)]
    pub ancestry: PreparedTokenAncestry,
}

impl AsrWord {
    /// Create a regular (non-retrace) word with timing.
    pub fn new(text: impl Into<String>, start_ms: Option<i64>, end_ms: Option<i64>) -> Self {
        Self {
            text: AsrNormalizedText::new(text),
            start_ms,
            end_ms,
            kind: WordKind::default(),
            ancestry: PreparedTokenAncestry::default(),
        }
    }

    /// The word's one character, when it is a regular word of exactly one
    /// character. A retrace-marked word has none: it is already structure.
    /// The question a pass over single-character words asks (Han characters
    /// for word segmentation, letters for abbreviation merging), answered once.
    #[must_use]
    pub fn sole_char(&self) -> Option<char> {
        match self.kind {
            WordKind::Regular => {
                let mut chars = self.text.as_str().chars();
                match (chars.next(), chars.next()) {
                    (Some(only), None) => Some(only),
                    (None, _) | (Some(_), Some(_)) => None,
                }
            }
            WordKind::Retrace | WordKind::UnresolvedNumeric => None,
        }
    }

    /// The word's admitted, non-empty span, when it has one. Its bounds were
    /// admitted when the words were prepared, so a refusal cannot arise here;
    /// a word without a whole, non-empty span has no time to contribute.
    #[must_use]
    pub fn timed_interval(&self) -> Option<AdmittedInterval> {
        WordTiming::from_millis(self.start_ms, self.end_ms)
            .ok()?
            .interval()
    }
}

/// Punctuation rules that precede the prepared-word fingerprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsrPreparationRevision {
    /// Schema-3 receipts produced before the scanner recognized Unicode ellipsis.
    BeforeUnicodeEllipsis,
    /// Admit Unicode ellipsis and explicit CHAT trailing off as untimed marks.
    TypedEllipsisV1,
    /// Keep an unjoined recognizer fragment on its own side of a boundary.
    LexicalHyphensV2,
    /// Preserve numeric marks and source timing when the spoken reading is unresolved.
    NumericObservationsV3,
    /// Keep a closing apostrophe after a sentence mark outside the lexical stream.
    QuotedSentenceEndV4,
    /// Retain a lone ASCII hyphen as source evidence, outside lexical timing.
    StandaloneHyphenV5,
}

impl AsrPreparationRevision {
    /// Preparation applied to fresh recognition.
    pub const CURRENT: Self = Self::StandaloneHyphenV5;

    const fn admits_numeric_observations(self) -> bool {
        matches!(
            self,
            Self::NumericObservationsV3 | Self::QuotedSentenceEndV4 | Self::StandaloneHyphenV5
        )
    }

    const fn admits_quoted_sentence_end(self) -> bool {
        matches!(self, Self::QuotedSentenceEndV4 | Self::StandaloneHyphenV5)
    }

    const fn withholds_standalone_hyphens(self) -> bool {
        matches!(self, Self::StandaloneHyphenV5)
    }

    const fn preserves_ellipsis(self) -> bool {
        !matches!(self, Self::BeforeUnicodeEllipsis)
    }
}

/// A mark that ends an utterance but that CHAT cannot write as a terminator.
/// Neither is a CHAT word either, so an utterance closed by one ends with a
/// terminator this pipeline adds ([`SynthesisCause::UnwritableMark`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnwritableEndMark {
    /// A Unicode ellipsis or a run of at least two periods, represented as `...`.
    Ellipsis,
    /// A pause, `(.)`.
    Pause,
}

impl UnwritableEndMark {
    /// Every mark, so the spelling table below is the only one.
    pub const ALL: [Self; 2] = [Self::Ellipsis, Self::Pause];

    /// The mark's canonical text, as stage 3 emits it as a token.
    #[must_use]
    pub const fn text(self) -> &'static str {
        match self {
            Self::Ellipsis => "...",
            Self::Pause => "(.)",
        }
    }

    /// Consume one complete unwritable mark from the start of the text.
    pub(super) fn split_leading(
        text: &str,
        revision: AsrPreparationRevision,
    ) -> Option<(Self, &str)> {
        if let Some(rest) = text.strip_prefix(Self::Pause.text()) {
            return Some((Self::Pause, rest));
        }
        if revision.preserves_ellipsis()
            && let Some(rest) = text.strip_prefix('…')
        {
            return Some((Self::Ellipsis, rest));
        }
        let rest = text.trim_start_matches('.');
        (text.len() - rest.len() >= 2).then_some((Self::Ellipsis, rest))
    }

    /// The mark `text` is in its entirety.
    pub(super) fn parse(text: &str) -> Option<Self> {
        let (mark, rest) =
            Self::split_leading(text, AsrPreparationRevision::BeforeUnicodeEllipsis)?;
        rest.is_empty().then_some(mark)
    }

    /// The mark at the end of `text` and the lexical text preceding it.
    pub(super) fn split_trailing(text: &str) -> Option<(&str, Self)> {
        if let Some(before) = text.strip_suffix(Self::Pause.text()) {
            return Some((before, Self::Pause));
        }
        // A run after `+` belongs to the explicit CHAT terminator.
        let before = text.trim_end_matches('.');
        (text.len() - before.len() >= 2 && !before.ends_with('+'))
            .then_some((before, Self::Ellipsis))
    }
}

/// Why this pipeline closed an utterance itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SynthesisCause {
    /// The source gave no ending punctuation (the chunk ran out of words).
    NoMark,
    /// The source ended the utterance with a mark CHAT cannot write as a
    /// terminator.
    UnwritableMark(UnwritableEndMark),
    /// The boundary model cut the chunk here and predicted this terminator,
    /// and the recognizer gave none of its own.
    ModelBoundary(BoundaryTerminator),
}

/// The CHAT terminator a predicted sentence-end kind is written as.
///
/// The one place a [`BoundaryTerminator`] becomes a [`Terminator`], for the
/// pre-CHAT pass (through [`UtteranceEnd::terminator`]) and the post-CHAT
/// split alike.
#[must_use]
pub const fn chat_terminator(
    kind: BoundaryTerminator,
    location: talkbank_model::Location,
) -> talkbank_model::model::Terminator {
    use talkbank_model::model::Terminator;
    match kind {
        BoundaryTerminator::Period => Terminator::Period { location },
        BoundaryTerminator::Question => Terminator::Question { location },
        BoundaryTerminator::Exclamation => Terminator::Exclamation { location },
    }
}

/// How an utterance ends: with the terminator its source observed, or with
/// one this pipeline added because the source gave none it could write.
///
/// A field of the utterance, never a word: a terminator is not content, and
/// a word list cannot say which of its tokens the pipeline invented. CHAT has
/// no notation for a terminator nobody heard, so a synthesized end is written
/// as `.`, or as the terminator the boundary model predicted
/// ([`Self::terminator`]), and reported beside the transcript instead.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "UtteranceEndRepr", into = "UtteranceEndRepr")]
pub enum UtteranceEnd {
    /// The recognizer's own ending punctuation, as a CHAT terminator.
    Observed(talkbank_model::model::Terminator),
    /// The source gave no ending punctuation CHAT can write, so this
    /// pipeline closed the utterance; the cause says which.
    Synthesized(SynthesisCause),
}

impl UtteranceEnd {
    /// The observed end a CHAT terminator's text states, or `None` when the
    /// text is not a CHAT terminator.
    pub fn observed(text: &str) -> Option<Self> {
        talkbank_model::model::Terminator::try_from_chat_str(
            talkbank_model::Location::Unlocated,
            text,
        )
        .map(Self::Observed)
    }

    /// The terminator CHAT is written with: the observed one, the one the
    /// boundary model predicted, or a period for an end synthesized with no
    /// prediction behind it. The one place that period is chosen.
    #[must_use]
    pub fn terminator(&self) -> talkbank_model::model::Terminator {
        match self {
            Self::Observed(terminator) => terminator.clone(),
            Self::Synthesized(SynthesisCause::ModelBoundary(kind)) => {
                chat_terminator(*kind, talkbank_model::Location::Unlocated)
            }
            Self::Synthesized(SynthesisCause::NoMark | SynthesisCause::UnwritableMark(_)) => {
                talkbank_model::model::Terminator::Period {
                    location: talkbank_model::Location::Unlocated,
                }
            }
        }
    }
}

/// The serialized form of an [`UtteranceEnd`]: the observed terminator's
/// CHAT text, or the synthesis cause (`{"synthesized": "no_mark"}`,
/// `{"synthesized": {"unwritable_mark": "ellipsis"}}`).
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum UtteranceEndRepr {
    Observed(String),
    Synthesized(SynthesisCause),
}

/// A serialized utterance end naming text that is not a CHAT terminator.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0:?} is not a CHAT terminator")]
pub struct NotATerminator(String);

impl TryFrom<UtteranceEndRepr> for UtteranceEnd {
    type Error = NotATerminator;

    fn try_from(repr: UtteranceEndRepr) -> Result<Self, Self::Error> {
        match repr {
            UtteranceEndRepr::Observed(text) => Self::observed(&text).ok_or(NotATerminator(text)),
            UtteranceEndRepr::Synthesized(cause) => Ok(Self::Synthesized(cause)),
        }
    }
}

impl From<UtteranceEnd> for UtteranceEndRepr {
    fn from(end: UtteranceEnd) -> Self {
        match end {
            UtteranceEnd::Observed(terminator) => Self::Observed(
                talkbank_model::model::WriteChat::to_chat_string(&terminator),
            ),
            UtteranceEnd::Synthesized(cause) => Self::Synthesized(cause),
        }
    }
}

/// A speaker-attributed utterance after retokenization.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Utterance {
    /// Speaker index (0-based).
    pub speaker: SpeakerIndex,
    /// The utterance's words: content only, never its terminator.
    pub words: Vec<AsrWord>,
    /// How the utterance ends.
    pub end: UtteranceEnd,
    /// Detected language for this utterance (ISO 639-3), if different from
    /// the primary language. Used for `[- lang]` code-switching precodes in CHAT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
    /// Recognizer tokens this utterance lost because no CHAT-legal prefix of
    /// them exists (the sanitizer's final pass). Carried on the utterance so
    /// the record cannot drift from the words it stood among, and written
    /// into the transcript as a `%com` tier on this line, or as an `@Comment`
    /// in its place when no word survived. Empty for almost every utterance;
    /// absent from the serialized form then, so earlier snapshots still read.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dropped_tokens: Vec<DroppedAsrToken>,
    /// Repetitions at a Whisper window seam whose kept copy lies in this
    /// utterance (see [`seam`]). Placed by [`place_seam_ambiguities`] once the
    /// utterances exist, and written as a `%com` tier on this line, by the
    /// same renderer as a dropped token. Empty for almost every utterance and
    /// absent from the serialized form then.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seam_ambiguities: Vec<SeamAmbiguity>,
}

/// One monologue's words after stages 1-4 (final CHAT word forms), before
/// they are cut into chunks.
///
/// The state between [`prepare_monologue_words`] and [`chunk_monologues`].
/// A pass over a whole monologue's words (word segmentation) runs here, so a
/// long-turn split cannot cut what it works on in two, and turn length is
/// counted in the words that pass produced. Built only by
/// [`prepare_monologue_words`]; its fields are private to this crate.
#[derive(Debug, Clone, PartialEq)]
pub struct MonologueWords {
    pub(crate) speaker: SpeakerIndex,
    pub(crate) words: Vec<AsrWord>,
}

impl MonologueWords {
    /// The monologue's words, in order.
    #[must_use]
    pub fn words(&self) -> &[AsrWord] {
        &self.words
    }
}

/// One prepared pre-CHAT chunk after ASR normalization but before utterance
/// segmentation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PreparedMonologueChunk {
    /// Speaker index (0-based).
    pub speaker: SpeakerIndex,
    /// Normalized ASR words for this chunk.
    pub words: Vec<AsrWord>,
}

/// Raw monologue from ASR output (before post-processing).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AsrMonologue {
    /// Speaker index (0-based).
    pub speaker: SpeakerIndex,
    /// Raw ASR elements.
    pub elements: Vec<AsrElement>,
}

/// What kind of raw ASR element this is.
///
/// Currently only `Text` and `Punctuation` are emitted by providers.
/// Defaults to `Text` when not specified (e.g. omitted from JSON).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum AsrElementKind {
    /// A word token.
    #[default]
    Text,
    /// A punctuation token (period, question mark, etc.).
    Punctuation,
}

/// A single element from raw ASR output.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AsrElement {
    /// Token text (raw from the ASR provider).
    pub value: AsrRawText,
    /// Where the token starts in the recording; `None` when the provider
    /// supplied no start. A real zero is `Some`, never confused with absence.
    ///
    /// On the wire this is the number or `null` it has always been, and a
    /// missing key reads as `None`. A negative or non-finite number is refused
    /// here, at deserialization, the way `AsrToken` refuses one.
    #[serde(default)]
    pub ts: Option<AudioPositionSeconds>,
    /// Where the token ends in the recording; `None` when the provider
    /// supplied no end.
    #[serde(default)]
    pub end_ts: Option<AudioPositionSeconds>,
    /// Element kind: text or punctuation.
    #[serde(default)]
    pub kind: AsrElementKind,
}

impl AsrElement {
    /// The element's admitted, non-empty span, when it has one: the same rule
    /// as [`AsrWord::timed_interval`], over the provider's positions. An
    /// element whose bounds are absent, inadmissible or zero-width has no time
    /// to contribute.
    #[must_use]
    pub fn timed_interval(&self) -> Option<AdmittedInterval> {
        WordTiming::from_positions(self.ts, self.end_ts)
            .ok()?
            .interval()
    }
}

/// Raw ASR output structure (matches Rev.AI format).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AsrOutput {
    /// Speaker monologues.
    pub monologues: Vec<AsrMonologue>,
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// CHAT-legal sentence terminators a recognizer's punctuation can be. The
/// two marks that end an utterance but are not terminators are
/// [`UnwritableEndMark`].
pub(super) const ENDING_PUNCT: &[&str] = &[
    ".", "?", "!", "+...", "+/.", "+//.", "+/?", "+!?", "+\"/.", "+\".", "+//?", "+..?", "+.",
];

/// CHAT morphological punctuation markers.
///
/// Main-tier-legal separators that are NOT words, the tree-sitter
/// word fragment parser rejects them as such. `ChatWordText`'s
/// `structural_check` uses this list as a second short-circuit
/// alongside `Terminator::is_chat_terminator` so the ASR pipeline
/// can emit separator tokens (comma at clause boundaries, vocative
/// ‡, tag „) as regular `AsrWord` entries without tripping the
/// "must be a word" gate.
pub(super) const MOR_PUNCT: &[&str] = &["‡", "„", ","];

/// RTL punctuation that needs ASCII normalization.
pub(super) const RTL_PUNCT: &[(&str, &str)] = &[("؟", "?"), ("۔", "."), ("،", ","), ("؛", ";")];

/// Maximum words per turn before splitting.
pub(super) const MAX_TURN_LEN: usize = 300;

/// Whether an item is punctuation or a sentence terminator rather than a word.
pub(super) fn is_punct_or_terminator(text: &str) -> bool {
    ENDING_PUNCT.contains(&text)
        || UnwritableEndMark::parse(text).is_some()
        || MOR_PUNCT.contains(&text)
}

/// Long silence threshold used as a fallback boundary when ASR omits sentence
/// punctuation but timing gaps strongly suggest a new utterance.
pub(super) const LONG_PAUSE_SPLIT_MS: i64 = 800;

/// Common English sentence starters worth treating as utterance starts after a
/// long pause in otherwise unpunctuated ASR output.
pub(super) const LONG_PAUSE_SENTENCE_STARTERS: &[&str] = &[
    "and", "but", "did", "do", "does", "go", "have", "has", "had", "he", "how", "i", "is", "it",
    "no", "now", "okay", "so", "then", "they", "we", "well", "what", "when", "where", "who", "why",
    "yes", "you",
];

/// Test fixtures: a provider time literal, as the position it must be.
///
/// The one place a test turns a bare `f64` into an element time, so a fixture
/// that writes an impossible time fails here, by name, rather than somewhere
/// downstream.
#[cfg(test)]
pub(crate) fn observed(seconds: f64) -> Option<AudioPositionSeconds> {
    Some(AudioPositionSeconds::try_from(seconds).expect("test: a fixture time is a valid position"))
}

#[cfg(test)]
mod integration_tests {
    use std::collections::BTreeSet;

    use super::UtteranceEnd;
    use super::{
        AsrElement, AsrElementKind, AsrMonologue, AsrOutput, AsrRawText, ChatWordText,
        SpeakerIndex, Utterance, expand_number, observed, prepare_words_pre_expansion,
        process_raw_asr,
    };

    /// Post-processed fixture utterances as transcribe admits them: nonempty.
    fn admitted(utterances: &[Utterance]) -> talkbank_model::model::NonEmptyVec<Utterance> {
        talkbank_model::model::NonEmptyVec::try_from(utterances.to_vec())
            .expect("test: post-processing kept an utterance")
    }

    /// One monologue holding one ASR element timed in seconds.
    fn single_element(value: &str, start_s: f64, end_s: f64) -> AsrOutput {
        AsrOutput {
            monologues: vec![AsrMonologue {
                speaker: SpeakerIndex(0),
                elements: vec![AsrElement {
                    value: AsrRawText::new(value),
                    ts: observed(start_s),
                    end_ts: observed(end_s),
                    kind: AsrElementKind::Text,
                }],
            }],
        }
    }

    /// Build CHAT from pipeline utterances through the real transcript gate
    /// (which validates every word for `lang`), serialize it, and assert it
    /// reparses cleanly. Returns the serialized CHAT.
    fn build_and_reparse(utterances: &[Utterance], lang: &str) -> String {
        build_and_reparse_with_speakers(utterances, lang, &["PAR".to_string()])
    }

    fn build_and_reparse_with_speakers(
        utterances: &[Utterance],
        lang: &str,
        speakers: &[String],
    ) -> String {
        let parser = talkbank_parser::TreeSitterParser::new().unwrap();
        let desc = crate::build_chat::transcript_from_asr_utterances(
            &admitted(utterances),
            speakers,
            &[lang.to_string()],
            Some(talkbank_model::model::MediaFilename::parse("clip").expect("fixture media name")),
            true,
        )
        .expect("test: transcript_from_asr_utterances should succeed")
        .description;
        let chat = crate::build_chat::build_chat(desc)
            .expect("build chat")
            .into_file();
        let serialized = chat.unvalidated_text().into_unvalidated_string();
        talkbank_parser_tests::test_error::ParseProductTestExt::expect_error_free(
            parser.parse_chat_file(&serialized),
        );
        serialized
    }

    fn texts(utterance: &Utterance) -> Vec<&str> {
        utterance.words.iter().map(|w| w.text.as_str()).collect()
    }

    /// RED FIRST: a chunk the recognizer left without ending punctuation was
    /// closed with a `.` indistinguishable from observed punctuation, and the
    /// marking that replaced it was a word kind any word could carry. The
    /// end is now the utterance's own field: synthesized here, observed for
    /// punctuation the recognizer gave, and counted where CHAT is built.
    /// Guards: An unpunctuated recognizer chunk ends synthesized and is reported as a synthesized end where CHAT is built; a punctuated one ends observed and is not reported.
    /// Kind: transcript
    /// Not a type: The end type carries the distinction, but which chunks the pipeline has to close depends on the recognized text.
    /// State: none
    /// Concurrency: none
    #[test]
    fn a_terminator_the_pipeline_adds_is_the_utterances_synthesized_end() {
        let built = |output: &AsrOutput| {
            let utterances = process_raw_asr(output, "eng")
                .expect("test: ASR post-processing must not refuse this input");
            let desc = crate::build_chat::transcript_from_asr_utterances(
                &admitted(&utterances),
                &["PAR".to_string()],
                &["eng".to_string()],
                Some(
                    talkbank_model::model::MediaFilename::parse("clip")
                        .expect("fixture media name"),
                ),
                true,
            )
            .expect("test: transcript_from_asr_utterances should succeed")
            .description;
            crate::build_chat::build_chat(desc).expect("build chat")
        };

        let unpunctuated = single_element("hello", 0.0, 1.0);
        let utterances = process_raw_asr(&unpunctuated, "eng").expect("post-processed");
        assert_eq!(
            utterances[0].end,
            UtteranceEnd::Synthesized(super::SynthesisCause::NoMark)
        );
        assert_eq!(texts(&utterances[0]), ["Hello"]);
        assert_eq!(
            built(&unpunctuated).synthesized_ends,
            vec![crate::build_chat::SynthesizedEnd {
                utterance: 1,
                speaker: "PAR".to_string(),
            }]
        );

        let punctuated = single_element("hello?", 0.0, 1.0);
        let utterances = process_raw_asr(&punctuated, "eng").expect("post-processed");
        assert_eq!(
            utterances[0].end,
            UtteranceEnd::observed("?").expect("terminator")
        );
        assert!(built(&punctuated).synthesized_ends.is_empty());
    }

    /// A Cantonese monologue of nothing but CJK punctuation yields no
    /// utterance, which transcribe then refuses as an empty transcription
    /// instead of writing a headers-only file.
    ///
    /// The words survive normalization intact (`。` is not a Han character
    /// and the tables do not touch it) and become utterance ends at
    /// tokenization: an end is not content, so each utterance holds no word
    /// and post-processing drops it. The emptiness is visible here, where the
    /// utterances are formed, and the nonempty list naming takes cannot be
    /// made from it.
    /// Guards: Recognition of nothing but CJK punctuation leaves no utterance after post-processing.
    /// Kind: policy
    /// Not a type: The nonempty list makes the refusal mandatory, but whether post-processing turns punctuation-only recognition into no utterance depends on runtime text.
    /// State: none
    /// Concurrency: none
    #[test]
    fn a_cantonese_transcript_of_only_punctuation_keeps_no_utterance() {
        let output = single_element("。。", 0.0, 1.0);
        let utterances = process_raw_asr(&output, "yue")
            .expect("test: ASR post-processing must not refuse this input");
        assert!(
            utterances.is_empty(),
            "an utterance of nothing but its end holds no content: {utterances:?}"
        );
    }

    #[test]
    fn pipeline_output_still_roundtrips_through_build_chat() {
        let output = single_element(
            "這麼搞笑?我還清了啊!我還覺得奇怪為什麼在一個三次頭的電話打工呢?",
            0.0,
            0.0,
        );
        let utterances = process_raw_asr(&output, "yue")
            .expect("test: ASR post-processing must not refuse this input");
        build_and_reparse(&utterances, "yue");
    }

    /// Dutch expansion must preserve raw-ASR punctuation, speaker and timings.
    #[test]
    fn dutch_ordinals_keep_timing_speaker_and_sentence_boundary() {
        for (token, expected) in [
            ("29e.", "negenentwintigste"),
            ("22de!", "tweeëntwintigste"),
            ("101ste?", "honderdeerste"),
            ("1000ᵉ.", "duizendste"),
        ] {
            let mut output = single_element(token, 1.0, 1.5);
            output.monologues[0].speaker = SpeakerIndex(2);
            let prepared = prepare_words_pre_expansion(&output.monologues[0].elements, "nld")
                .expect("synthetic ASR preparation");
            assert_eq!(prepared[0].text.as_str(), &token[..token.len() - 1]);
            let utterances = process_raw_asr(&output, "nld").expect("synthetic ASR pipeline");
            assert_eq!(utterances.len(), 1);
            assert_eq!(utterances[0].speaker, SpeakerIndex(2));
            let words = &utterances[0].words;
            assert_eq!(words[0].text.as_str(), expected);
            assert_eq!(
                (words[0].start_ms, words[0].end_ms),
                (Some(1000), Some(1500))
            );
            assert_eq!(words.len(), 1);
            assert_eq!(
                utterances[0].end,
                UtteranceEnd::observed(&token[token.len() - 1..]).expect("a terminator")
            );
            let chat = build_and_reparse_with_speakers(
                &utterances,
                "nld",
                &["PAR".to_string(), "INV".to_string(), "MOT".to_string()],
            );
            assert!(chat.contains(expected), "{chat}");
        }
    }

    /// Completeness of the renderer does not replace CHAT word admission.
    /// Guards: every Dutch suffix ordinal from 1 to 1000, in all four
    ///   suffix spellings, has a reading, and that reading passes BA3's
    ///   per-language word gate for Dutch, so no ordinal reaches a transcript
    ///   as digits or as a word the gate would flag.
    /// Kind: contract
    /// Not a type: Chatter's reading is admitted word text in any language;
    ///   BA3's Dutch gate is a second, per-language judgement that no type
    ///   ties to Chatter's tables.
    /// State: none
    /// Concurrency: none
    #[test]
    fn every_dutch_ordinal_is_admitted_as_a_dutch_chat_word() {
        let language = talkbank_model::model::LanguageCode::new("nld").unwrap();
        for rank in 1..=1000 {
            for suffix in ["e", "de", "ste", "ᵉ"] {
                let token = format!("{rank}{suffix}");
                let text = expand_number(&token, "nld").unwrap();
                assert!(
                    ChatWordText::try_from_lang(&text, &language).is_ok(),
                    "{token}: {text}"
                );
            }
        }
    }

    /// Unknown per-word language must not acquire a guessed Dutch reading.
    #[test]
    fn dutch_ordinal_rewrite_abstains_for_code_switching_and_keeps_missing_time() {
        let output = single_element("29e.", 1.0, 1.5);
        let utterances = process_raw_asr(
            &output,
            super::AsrTextLanguage::CodeSwitched { primary: "nld" },
        )
        .expect("synthetic code-switched input");
        assert_eq!(texts(&utterances[0]), ["29e"]);
        assert_eq!(utterances[0].speaker, SpeakerIndex(0));

        let mut untimed = single_element("29e.", 1.0, 1.5);
        untimed.monologues[0].elements[0].ts = None;
        untimed.monologues[0].elements[0].end_ts = None;
        let utterances = process_raw_asr(&untimed, "nld").expect("synthetic untimed input");
        assert_eq!(texts(&utterances[0]), ["negenentwintigste"]);
        assert!(
            utterances[0]
                .words
                .iter()
                .all(|word| word.start_ms.is_none() && word.end_ms.is_none())
        );
    }

    /// Real-data shape: a timed-word ASR provider (Rev-style) emitted the
    /// Portuguese ordinal `54ª` as one token spanning 3160-3800 ms. It must
    /// survive tokenization as one timed word, expand to gendered words that
    /// share its span, and pass the CHAT gate. The dotted spelling `54.ª`
    /// must behave identically rather than split at its abbreviation period.
    #[test]
    fn portuguese_indicator_ordinal_keeps_timing_through_prepare_and_expansion() {
        for ordinal in ["54ª", "54.ª"] {
            let output = single_element(ordinal, 3.16, 3.8);

            let prepared = prepare_words_pre_expansion(&output.monologues[0].elements, "por")
                .expect("test: ASR post-processing must not refuse this input");
            assert_eq!(prepared.len(), 1, "{ordinal}: {prepared:?}");
            assert_eq!(prepared[0].text.as_str(), ordinal);
            assert_eq!(
                (prepared[0].start_ms, prepared[0].end_ms),
                (Some(3160), Some(3800))
            );

            let utterances = process_raw_asr(&output, "por")
                .expect("test: ASR post-processing must not refuse this input");
            assert_eq!(utterances.len(), 1, "{ordinal}: {utterances:?}");
            assert_eq!(texts(&utterances[0]), ["quinquagésima", "quarta"]);
            let words = &utterances[0].words;
            assert_eq!(words[0].start_ms, Some(3160));
            assert_eq!(words[1].end_ms, Some(3800));
            assert_eq!(words[0].end_ms, words[1].start_ms);
            assert!(words[0].start_ms < words[0].end_ms);
            assert!(words[1].start_ms < words[1].end_ms);

            let chat = build_and_reparse(&utterances, "por");
            assert!(chat.contains("quinquagésima quarta ."), "{chat}");
            assert!(!chat.contains(ordinal), "unexpanded ordinal: {chat}");
        }
    }

    /// Segment-level shape: the ordinal arrives inside running text followed
    /// by a genuine sentence period. The abbreviation period stays inside the
    /// ordinal; the following period still ends the utterance.
    #[test]
    fn portuguese_ordinal_abbreviation_period_is_not_a_sentence_end() {
        let output = single_element("54.ª. então", 3.16, 3.8);
        let utterances = process_raw_asr(&output, "por")
            .expect("test: ASR post-processing must not refuse this input");
        let all: Vec<Vec<&str>> = utterances.iter().map(texts).collect();
        assert_eq!(all, [vec!["quinquagésima", "quarta"], vec!["então"]]);
        let chat = build_and_reparse(&utterances, "por");
        assert!(chat.contains("quinquagésima quarta ."), "{chat}");
    }

    /// A recognized ordinal with no rendering keeps its abbreviation period
    /// and is left unexpanded, so its digits stay visible to validation.
    /// Guards: through the real preparation stage, `1001.º.` becomes the
    ///   ordinal token `1001.º` (its abbreviation period kept) and a
    ///   separate terminating `.`, never a guessed reading.
    /// Kind: journey
    /// Not a type: which period of raw ASR text is the ordinal's and which
    ///   ends the utterance is the tokenizer's decision over bytes.
    /// State: none
    /// Concurrency: none
    #[test]
    fn portuguese_ordinal_beyond_rendered_range_passes_through_whole() {
        let output = single_element("1001.º.", 0.0, 1.0);
        let prepared = prepare_words_pre_expansion(&output.monologues[0].elements, "por")
            .expect("test: ASR post-processing must not refuse this input");
        let prepared: Vec<&str> = prepared.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(prepared, ["1001.º", "."]);
    }

    /// Every rendered ordinal word, in both genders and numbers, is a legal
    /// Portuguese CHAT word (no digits, parses as a word).
    /// Guards: every word BA3's own Portuguese ordinal table writes, for
    ///   ranks 1 to 1000 in all four indicator forms, has a reading and is
    ///   admitted by the Portuguese word gate.
    /// Kind: contract
    /// Not a type: the table is BA3's static text, read into `String`; its
    ///   entries are admitted only when this check runs them.
    /// State: none
    /// Concurrency: none
    #[test]
    fn every_rendered_portuguese_ordinal_is_a_legal_portuguese_chat_word() {
        let lang = talkbank_model::model::LanguageCode::new("por").expect("valid language code");
        let parser = talkbank_parser::TreeSitterParser::new().unwrap();
        let mut words = BTreeSet::new();
        for rank in 1..=1000 {
            for form in ["º", "ª", ".ºs", ".ªs"] {
                let input = format!("{rank}{form}");
                let expanded = expand_number(&input, "por")
                    .unwrap_or_else(|super::NoSpokenReading| panic!("{input} must expand"));
                words.extend(expanded.split_whitespace().map(str::to_owned));
            }
        }
        for word in &words {
            assert!(
                ChatWordText::try_from_lang_with_parser(word, &parser, &lang).is_ok(),
                "{word} is not a legal Portuguese CHAT word"
            );
        }
    }
}
