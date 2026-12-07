//! Worker protocol V2 response and result types.

use serde::{Deserialize, Serialize};

use crate::api::{
    AudioPositionSeconds, DurationMs, LanguageCode3, NonNegativeSeconds, ReportedEngineName,
};

use super::asr_model::AsrModelIdentityV2;
use super::requests::{
    FrameCountV2, ProtocolErrorCodeV2, SpeakerEmbeddingSpanIdV2, WorkerRequestIdV2,
};
use super::utseg_evidence::UtsegBoundaryModelEvidenceV2;
use super::whisper_windows::WhisperObservationsV2;
use crate::interval::{AdmittedInterval, IntervalRefusal, UntimedCause};

/// One ASR result built from raw Whisper chunks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct WhisperChunkResultV2 {
    /// Transcript language.
    pub lang: LanguageCode3,
    /// Legacy transcript summary. Independently decoded windows have no merged
    /// summary yet and leave this empty; consumers derive text from observations.
    pub text: String,
    /// Raw chunk spans.
    pub chunks: WhisperObservationsV2,
    /// The models that produced this result, as the runtime observed them.
    ///
    /// Required, and deliberately not defaulted: a transcript whose models are
    /// unknown cannot be stamped honestly or cached safely, and an optional
    /// field would let every producer forget to fill it while still
    /// compiling. The only route to a value is a loader that actually loaded
    /// something, so "which models produced this text" is answered by
    /// construction rather than by a downstream lookup that can miss.
    pub model: AsrModelIdentityV2,
}

/// Stable vocabulary for one monologue element returned by an ASR provider.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AsrElementKindV2 {
    /// Lexical content that should become transcript tokens.
    Text,
    /// Punctuation emitted by the provider.
    Punctuation,
}

/// When one ASR element happened, admitted once where the provider's numbers
/// were read: on the wire `{"kind": "timed", "start_ms", "end_ms"}` or
/// `{"kind": "untimed", "cause"}`.
///
/// One policy for every ASR route: a pair of bounds that is not an admissible
/// interval (inverted, or past the admissible range, as an epoch timestamp
/// would be) refuses the response the element came in, naming the element, as
/// the provider bridges refuse it; an absent bound is the provider's own
/// report and makes the element untimed with that cause.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AsrElementTimingV2 {
    /// The provider timed the element, and the interval was admitted.
    Timed {
        /// The element's span of the media, in milliseconds.
        #[serde(flatten)]
        interval: AdmittedInterval,
    },
    /// The element has no interval, for this reason.
    Untimed {
        /// Why.
        cause: UntimedCause,
    },
}

impl AsrElementTimingV2 {
    /// Admit a provider's optional bounds, in seconds; a pair that is not an
    /// interval is refused.
    pub fn admit_positions(
        start: Option<AudioPositionSeconds>,
        end: Option<AudioPositionSeconds>,
    ) -> Result<Self, IntervalRefusal> {
        let untimed = |cause| Self::Untimed { cause };
        Ok(match (start, end) {
            (Some(start), Some(end)) => Self::Timed {
                interval: AdmittedInterval::admit_positions(start, end)?,
            },
            (Some(_), None) => untimed(UntimedCause::ProviderReportedNoEnd),
            (None, Some(_)) => untimed(UntimedCause::ProviderReportedNoStart),
            (None, None) => untimed(UntimedCause::ProviderReportedNoTiming),
        })
    }

    /// The admitted interval, when the element is timed.
    #[must_use]
    pub const fn interval(self) -> Option<AdmittedInterval> {
        match self {
            Self::Timed { interval } => Some(interval),
            Self::Untimed { .. } => None,
        }
    }
}

/// One raw ASR element inside a speaker monologue.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct AsrElementV2 {
    /// Surface token or punctuation value.
    pub value: String,
    /// When the element happened, or why that is not known.
    pub timing: AsrElementTimingV2,
    /// Stable element kind selected by the worker adapter.
    pub kind: AsrElementKindV2,
    /// Optional model/provider confidence score.
    #[serde(default)]
    pub confidence: Option<f64>,
}

/// A provider's OWN label for one speaker, admitted as text that names
/// somebody.
///
/// Non-empty and free of surrounding whitespace, because a label is used to
/// tell one voice from another: an empty or blank one distinguishes nothing
/// while looking like an answer.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct ProviderSpeakerLabelV2(String);

impl ProviderSpeakerLabelV2 {
    /// The label, byte for byte as the provider spelled it.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ProviderSpeakerLabelV2 {
    type Error = InvalidProviderSpeakerLabel;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        if value.is_empty() || value.trim() != value {
            return Err(InvalidProviderSpeakerLabel { value });
        }
        Ok(Self(value))
    }
}

impl TryFrom<&str> for ProviderSpeakerLabelV2 {
    type Error = InvalidProviderSpeakerLabel;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::try_from(value.to_owned())
    }
}

impl std::fmt::Display for ProviderSpeakerLabelV2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ProviderSpeakerLabelV2 {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::try_from(raw).map_err(serde::de::Error::custom)
    }
}

impl schemars::JsonSchema for ProviderSpeakerLabelV2 {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "ProviderSpeakerLabelV2".into()
    }

    fn json_schema(_generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "string",
            "minLength": 1,
            "description": "A provider's own label for one speaker: non-empty, with no surrounding whitespace.",
        })
    }
}

/// A speaker label that names nobody.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("a provider speaker label must be non-empty and unpadded, and {value:?} is not")]
pub struct InvalidProviderSpeakerLabel {
    /// The label as the provider sent it.
    pub value: String,
}

/// Who a provider attributed one monologue to.
///
/// Two states, because there are two facts, and the wire used to have a
/// spelling for only one of them. `speaker` was a bare string, so an engine
/// that separates no speakers at all (Aliyun, `FunASR`, Whisper, Qwen) had to
/// write SOMETHING, and what it wrote was `"0"`: a label indistinguishable
/// from a provider's real first speaker. Downstream that became
/// `SpeakerIndex(0)` and a `PAR0` tier, so "nobody was diarized" and "the
/// provider said speaker zero" produced identical CHAT.
///
/// `Undiarized` is now a state of its own, and an ABSENT label where
/// separation WAS requested is a refusal rather than a track number.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpeakerAttributionV2 {
    /// The provider named a speaker; this is its own label for them.
    Attributed {
        /// The provider's label, exactly as it spelled it.
        label: ProviderSpeakerLabelV2,
    },
    /// The provider separates no speakers and named none. This is a claim
    /// about the ENGINE, not a guess about the recording.
    Undiarized,
}

/// One speaker-attributed monologue returned by a provider ASR backend.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct AsrMonologueV2 {
    /// Who the provider attributed this span to, if anyone.
    pub speaker: SpeakerAttributionV2,
    /// Ordered elements inside the monologue.
    pub elements: Vec<AsrElementV2>,
}

/// One ASR result built from provider-shaped speaker monologues.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct MonologueAsrResultV2 {
    /// Transcript language reported by the provider adapter.
    pub lang: LanguageCode3,
    /// Speaker-grouped ASR output.
    pub monologues: Vec<AsrMonologueV2>,
    /// The models that produced this result, as the runtime observed them.
    ///
    /// Required for the same reason as on [`WhisperChunkResultV2`]. For a
    /// cloud provider the composition names the service and the parameter it
    /// was called with, never an account credential: an appkey identifies who
    /// paid, not what ran.
    pub model: AsrModelIdentityV2,
}

/// One raw Whisper forced-alignment token span returned by Python.
///
/// Timing fields validated upstream by Python Pydantic models (see module docs).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct WhisperTokenTimingV2 {
    /// Surface token text returned by the FA runtime.
    pub text: String,
    /// Token onset timestamp in seconds.
    pub time_s: AudioPositionSeconds,
}

/// Forced-alignment token response returned before Rust token-to-word
/// reconciliation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct WhisperTokenTimingResultV2 {
    /// Optional durable diagnostic receipt, not used for timing projection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_capture: Option<super::WhisperAttentionCaptureReceiptV2>,
    /// Raw token timings in model order.
    pub tokens: Vec<WhisperTokenTimingV2>,
}

/// One word-level timing result.
///
/// Timing fields validated upstream by Python Pydantic models (see module docs).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct IndexedWordTimingV2 {
    /// Start time in milliseconds.
    pub start_ms: DurationMs,
    /// End time in milliseconds.
    pub end_ms: DurationMs,
    /// Optional model confidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
}

/// Forced-alignment indexed response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct IndexedWordTimingResultV2 {
    /// Indexed timing results aligned to the request words.
    pub indexed_timings: Vec<Option<IndexedWordTimingV2>>,
}

/// The Stanza model that analyzed one morphosyntax item, as reported by the
/// worker that ran it.
///
/// Carried per item rather than once per worker because one batch can span
/// language groups, and because the process that ran the item is the only
/// honest witness: a capability snapshot taken from another process (inside
/// `transcribe`, the ASR worker) describes a different runtime.
#[derive(
    Debug, Clone, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash, schemars::JsonSchema,
)]
pub struct MorphosyntaxModelIdentityV2 {
    /// Installed Stanza package version (`stanza.__version__`).
    pub stanza_version: ReportedEngineName,
    /// Language whose Stanza pipeline analyzed the item.
    pub lang: LanguageCode3,
    /// Which pipeline variant ran, so provenance does not hide a
    /// retokenizing or POS-overriding path behind the plain Stanza name.
    pub pipeline: MorphosyntaxPipelineV2,
}

closed_wire_enum! {
    /// The morphosyntax pipeline variant that analyzed an item. Closed: a new
    /// variant must be named here before a worker can report it.
    ///
    /// Each variant has ONE name, [`Self::wire_name`]. The serde form, the JSON
    /// Schema constants and the name a provenance stamp writes
    /// ([`Self::stamp_name`]) are all read from it, so they cannot drift apart.
    pub enum MorphosyntaxPipelineV2 {
        unknown = "morphosyntax pipeline",
        schema = "The morphosyntax pipeline variant that analyzed an item. Closed: a new variant must be named here before a worker can report it.",
        /// Stanza on the transcript's own tokens.
        Standard => "standard",
        /// Stanza's neural tokenizer re-segmenting Mandarin text.
        MandarinRetokenize => "mandarin_retokenize",
        /// Stanza with PyCantonese part-of-speech tags replacing Stanza's.
        CantonesePycantonesePos => "cantonese_pycantonese_pos",
    }
}

impl MorphosyntaxPipelineV2 {
    /// The name as stamp-safe text. Each arm is checked at compile time.
    #[must_use]
    pub const fn stamp_name(self) -> crate::domain::StampSafeText {
        use crate::domain::StampSafeText;
        match self {
            Self::Standard => const { StampSafeText::from_static(Self::Standard.wire_name()) },
            Self::MandarinRetokenize => {
                const { StampSafeText::from_static(Self::MandarinRetokenize.wire_name()) }
            }
            Self::CantonesePycantonesePos => {
                const { StampSafeText::from_static(Self::CantonesePycantonesePos.wire_name()) }
            }
        }
    }
}

closed_wire_enum! {
    /// Why one Universal Dependencies relation a worker received from Stanza is
    /// not the relation it applied.
    ///
    /// Closed: a rewrite a worker can make must be named here before it can be
    /// reported, so a new one cannot reach a transcript under a name nothing
    /// downstream knows. Each variant has ONE name, [`Self::wire_name`], which the
    /// serde form and the JSON Schema constants are both read from, so they cannot
    /// drift apart.
    pub enum UdRelationRepairKindV2 {
        unknown = "UD relation repair",
        schema = "Why one Universal Dependencies relation a worker received from Stanza is not the relation it applied. Closed: a worker cannot report a repair not named here.",
        /// The model emitted a padding label (`<PAD>`, `<UNK>`), which is not a
        /// relation at all. Replaced by `dep`.
        PadRelation => "pad_relation",
        /// A UD relation in the wrong case (`NSUBJ`). Lowercased.
        RelationCase => "relation_case",
        /// A known non-UD spelling of a UD relation (`iob`). Replaced by the UD
        /// relation it means (`iobj`).
        RelationAlias => "relation_alias",
        /// A label that is no UD relation and has no known equivalent. Replaced by
        /// `dep`, which is a real UD relation.
        UnknownRelation => "unknown_relation",
        /// The appended cue was root and its sole lexical child became root.
        CueRootPromotion => "cue_root_promotion",
    }
}

/// One relation rewrite a worker made inside an analysis it returned.
///
/// Carries what it takes to attribute the rewrite as well as count it: the
/// word it was made on, and both relations. The worker is the only witness,
/// because the relation Stanza produced does not survive into the analysis it
/// sends: by the time the server sees the item, the repaired relation is the
/// only one there.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct UdRelationRepairV2 {
    /// Which rewrite this is.
    pub kind: UdRelationRepairKindV2,
    /// Surface form of the word whose relation was rewritten, so a reader can
    /// find it in the transcript.
    pub word: String,
    /// The relation the model produced, verbatim.
    pub from_relation: String,
    /// The relation applied in its place, which the worker admits is a UD
    /// relation before it builds this value.
    pub to_relation: String,
}

closed_wire_enum! {
    /// Why a feature value a worker received from Stanza is absent from the
    /// analysis it returned.
    ///
    /// Closed, like [`UdRelationRepairKindV2`] and for its reason: a feature
    /// repair must be named here before a worker can report it. Each variant has
    /// ONE name, [`Self::wire_name`], read by both the serde form and the schema.
    pub enum UdFeatureRepairKindV2 {
        unknown = "UD feature repair",
        schema = "Why a Universal Dependencies feature value a worker received from Stanza is absent from the analysis it returned. Closed: a worker cannot report a feature repair not named here.",
        /// The model emitted padding (`<PAD>`, `<UNK>`) as a feature value, which
        /// is no value of any feature. The padding value was removed, and the
        /// feature with it when nothing else was left.
        PadFeatureValue => "pad_feature_value",
    }
}

/// A feature value that is model padding: an angle-bracketed placeholder
/// (`<PAD>`, `<UNK>`) a model emits for "no prediction", which is no value of
/// any Universal Dependencies feature.
///
/// [`Self::admit`] is the one test of what padding is: the worker's repair
/// ([`repair_feats`], through `batchalign_core.repair_feats`) and the
/// server's FEATS admission both reach it, so neither keeps its own copy, and
/// the worker never classifies a value itself. A reported repair carries
/// one, so a repair whose removed value is not padding is refused where the
/// response is deserialized.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct PaddingValue(String);

impl PaddingValue {
    /// Whether `value` (one comma-separated part of a feature) is padding:
    /// angle brackets around text with no line terminator, exactly what the
    /// schema's `^<.*>$` admits (a JSON Schema `.` matches no `\n`, `\r`,
    /// U+2028 or U+2029).
    fn is_padding(value: &str) -> bool {
        value.len() >= 2
            && value.starts_with('<')
            && value.ends_with('>')
            && !value.contains(['\n', '\r', '\u{2028}', '\u{2029}'])
    }

    /// `value` as padding, if it is.
    #[must_use]
    pub fn admit(value: &str) -> Option<Self> {
        Self::is_padding(value).then(|| Self(value.to_owned()))
    }

    /// The padding value, verbatim.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The value is not padding, so no feature repair may claim to remove it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("a feature repair removes padding, but {0:?} is not padding")]
pub struct NotPadding(String);

impl TryFrom<String> for PaddingValue {
    type Error = NotPadding;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        if Self::is_padding(&value) {
            Ok(Self(value))
        } else {
            Err(NotPadding(value))
        }
    }
}

impl From<PaddingValue> for String {
    fn from(value: PaddingValue) -> Self {
        value.0
    }
}

impl schemars::JsonSchema for PaddingValue {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "PaddingValue".into()
    }

    fn json_schema(_generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "description": "A feature value that is model padding: an angle-bracketed placeholder such as <PAD> or <UNK>.",
            "type": "string",
            "pattern": "^<.*>$",
        })
    }
}

/// FEATS with every padding value removed, and each value removed: what the
/// worker's repair boundary writes into the analysis and reports, decided
/// here so the worker never classifies a value itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepairedFeatures {
    /// The FEATS left, or `None` when no feature is left (as Stanza writes a
    /// word with none).
    pub feats: Option<String>,
    /// Each removed value, with its feature, in order.
    pub removed: Vec<RemovedFeatureValue>,
}

/// One padding value removed from one feature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemovedFeatureValue {
    /// The feature's name (`Case`).
    pub feature: String,
    /// The removed value.
    pub value: PaddingValue,
}

/// `feats` without padding values, and one removal per value removed.
///
/// Total, and the one place a feature value is removed. Each comma-separated
/// value is judged on its own, so `Case=Nom,<PAD>` keeps `Case=Nom`; a
/// feature left with no value is dropped, and FEATS left with no feature is
/// `None`. A pair without `=` is not a feature and passes through for the
/// server's admission to skip.
#[must_use]
pub fn repair_feats(feats: &str) -> RepairedFeatures {
    let mut pairs: Vec<String> = Vec::new();
    let mut removed = Vec::new();
    for pair in feats.split('|') {
        let Some((name, value)) = pair.split_once('=') else {
            pairs.push(pair.to_owned());
            continue;
        };
        let mut kept: Vec<&str> = Vec::new();
        for part in value.split(',') {
            match PaddingValue::admit(part) {
                Some(padding) => removed.push(RemovedFeatureValue {
                    feature: name.to_owned(),
                    value: padding,
                }),
                None => kept.push(part),
            }
        }
        if !kept.is_empty() {
            pairs.push(format!("{name}={}", kept.join(",")));
        }
    }
    let joined = pairs.join("|");
    RepairedFeatures {
        feats: (!joined.is_empty()).then_some(joined),
        removed,
    }
}

/// One feature value a worker removed from an analysis it returned.
///
/// The worker is the only witness, as for a relation repair: the removed value
/// is not in the analysis the server receives. Each removed value is its own
/// repair, so `Case=Nom,<PAD>` losing `<PAD>` is one repair and keeps `Nom`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct UdFeatureRepairV2 {
    /// Which repair this is.
    pub kind: UdFeatureRepairKindV2,
    /// Surface form of the word the value was removed from.
    pub word: String,
    /// The feature whose value it was (`Case`).
    pub feature: String,
    /// The removed value, verbatim (`<PAD>`): padding, by type.
    pub removed_value: PaddingValue,
}

closed_wire_enum! {
    /// Why a feature NAME a worker received from Stanza is not the name in the
    /// analysis it returned.
    ///
    /// Closed, like [`UdRelationRepairKindV2`] and for its reason. Each variant
    /// has ONE name, [`Self::wire_name`], read by both the serde form and the
    /// schema.
    pub enum UdFeatureNameRepairKindV2 {
        unknown = "UD feature name repair",
        schema = "Why a Universal Dependencies feature name a worker received from Stanza is not the name in the analysis it returned. Closed: a worker cannot report a feature name repair not named here.",
        /// A known misspelling of a UD feature name (`Verbform`), respelled to
        /// the UD name (`VerbForm`). The value is untouched.
        FeatureNameAlias => "feature_name_alias",
    }
}

/// One feature name a worker respelled inside an analysis it returned.
///
/// The worker is the only witness, as for every repair: the misspelled name
/// is not in the analysis the server receives. Stanza's Italian model writes
/// `Verbform=Fin`, which every consumer of `VerbForm` would read as no form
/// at all; respelling it is a rewrite of what the model said, so it is
/// reported like one.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct UdFeatureNameRepairV2 {
    /// Which repair this is.
    pub kind: UdFeatureNameRepairKindV2,
    /// Surface form of the word the feature belongs to.
    pub word: String,
    /// The name the model produced, verbatim (`Verbform`).
    pub from_name: String,
    /// The UD name applied in its place (`VerbForm`).
    pub to_name: String,
}

closed_wire_enum! {
    /// Why a lemma a worker received from Stanza is not the lemma in the
    /// analysis it returned.
    ///
    /// Closed, like [`UdRelationRepairKindV2`] and for its reason. Each variant
    /// has ONE name, [`Self::wire_name`], read by both the serde form and the
    /// schema.
    pub enum UdLemmaRepairKindV2 {
        unknown = "UD lemma repair",
        schema = "Why a lemma a worker received from Stanza is not the lemma in the analysis it returned. Closed: a worker cannot report a lemma repair not named here.",
        /// The model lemmatized a word that has letters to punctuation or
        /// symbols only (`hello` to `...`, `哎呀` to `》`), which is no lemma of
        /// that word. The surface form was applied as the lemma.
        PunctuationLemma => "punctuation_lemma",
    }
}

/// Whether `lemma` is a punctuation-only lemma for a word `text` that has
/// letters: the one test of what a punctuation lemma is, which the worker's
/// repair (`batchalign_core.is_punctuation_lemma`), the server's UD word
/// admission and the deserialization of a reported [`UdLemmaRepairV2`] all
/// reach, so no side keeps a predicate of its own. (Until this function
/// existed the worker and the server each had one, and they disagreed at
/// the edges.)
///
/// A lemma equal to the surface form, an empty lemma (a multi-word token's
/// range row) and a punctuation word lemmatized as punctuation are all
/// lemmas as the model meant them; only a lettered word with a lemma made
/// entirely of characters that are neither letters nor digits nor whitespace
/// nor controls (punctuation, symbols, marks) is the defect.
pub fn is_punctuation_lemma(text: &str, lemma: &str) -> bool {
    if text == lemma || lemma.is_empty() {
        return false;
    }
    let text_has_letters = text.chars().any(char::is_alphabetic);
    let lemma_all_punctuation = lemma
        .chars()
        .all(|c| !c.is_alphanumeric() && !c.is_whitespace() && !c.is_control());
    text_has_letters && lemma_all_punctuation
}

/// One lemma a worker replaced inside an analysis it returned, by the
/// surface form of its word.
///
/// Deserialized through [`is_punctuation_lemma`]: a reported lemma repair
/// whose lemma is not punctuation-only for its word is refused where the
/// response is read, as a feature repair of a non-padding value is. The
/// lemma applied is the word itself, so it is not carried twice.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(try_from = "UdLemmaRepairWireV2")]
pub struct UdLemmaRepairV2 {
    /// Which repair this is.
    pub kind: UdLemmaRepairKindV2,
    /// Surface form of the word, which is also the lemma applied. Private
    /// with `from_lemma`, so the pair exists only through [`Self::admit`]:
    /// a struct literal cannot mint a repair the predicate did not bear out.
    word: String,
    /// The lemma the model produced, verbatim (`...`): punctuation-only for
    /// `word`, by admission.
    from_lemma: String,
}

impl UdLemmaRepairV2 {
    /// The one constructor: a repair of `from_lemma` on `word`, admitted by
    /// [`is_punctuation_lemma`], or the refusal naming both.
    pub fn admit(
        kind: UdLemmaRepairKindV2,
        word: String,
        from_lemma: String,
    ) -> Result<Self, NotPunctuationLemma> {
        if is_punctuation_lemma(&word, &from_lemma) {
            Ok(Self {
                kind,
                word,
                from_lemma,
            })
        } else {
            Err(NotPunctuationLemma {
                word,
                lemma: from_lemma,
            })
        }
    }

    /// Surface form of the word, which is also the lemma applied.
    #[must_use]
    pub fn word(&self) -> &str {
        &self.word
    }

    /// The lemma the model produced.
    #[must_use]
    pub fn from_lemma(&self) -> &str {
        &self.from_lemma
    }
}

/// The wire form of [`UdLemmaRepairV2`] before admission. Its field docs are
/// the schema's: schemars reads the `try_from` type for the properties.
#[derive(Deserialize, schemars::JsonSchema)]
struct UdLemmaRepairWireV2 {
    /// Which repair this is.
    kind: UdLemmaRepairKindV2,
    /// Surface form of the word, which is also the lemma applied.
    word: String,
    /// The lemma the model produced, verbatim (`...`): punctuation-only for
    /// `word`, by admission.
    from_lemma: String,
}

/// The reported lemma is not punctuation-only for its word, so no lemma
/// repair may claim to have replaced it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("a lemma repair replaces a punctuation-only lemma, but {lemma:?} is not one for {word:?}")]
pub struct NotPunctuationLemma {
    /// The word the repair named.
    pub word: String,
    /// The lemma it claimed to have replaced.
    pub lemma: String,
}

impl TryFrom<UdLemmaRepairWireV2> for UdLemmaRepairV2 {
    type Error = NotPunctuationLemma;

    fn try_from(wire: UdLemmaRepairWireV2) -> Result<Self, Self::Error> {
        Self::admit(wire.kind, wire.word, wire.from_lemma)
    }
}

/// Which field of a UD word a repair rewrote: the discriminant of
/// [`UdRepairV2`], for code that must cover every kind (a fixture per kind,
/// a count per kind) without holding a payload.
///
/// Not a wire type: the `field` tag on the wire is serde's, written from
/// [`UdRepairV2`]'s variant names, so there is no second spelling of it here
/// to drift. [`UdRepairV2::kind`] is the one route from a repair to its kind,
/// and its exhaustive match is what forces a new [`UdRepairV2`] variant to be
/// named here; [`UdRepairV2::example`] forces the reverse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UdRepairKindV2 {
    /// A dependency relation was rewritten ([`UdRelationRepairV2`]).
    Relation,
    /// A feature value was removed ([`UdFeatureRepairV2`]).
    FeatureValue,
    /// A feature name was respelled ([`UdFeatureNameRepairV2`]).
    FeatureName,
    /// A lemma was replaced ([`UdLemmaRepairV2`]).
    Lemma,
}

impl UdRepairKindV2 {
    /// Every variant, in declaration order.
    pub const ALL: &'static [Self] = &[
        Self::Relation,
        Self::FeatureValue,
        Self::FeatureName,
        Self::Lemma,
    ];
}

/// One repair a worker made inside an analysis it returned: which field of
/// which word, and what changed.
///
/// The ONE list an analyzed item carries ([`MorphosyntaxItemResultV2::Analyzed`]):
/// every repair site in the worker produces a value of this type and nothing
/// else, so the provenance count that reads the list cannot miss a kind, and
/// a repair that lives in a log line only is the shape this type exists to
/// end. Tagged by the field repaired (`field`), with each variant's own
/// reason (`kind`) inside, so the tag is closed in two steps: the field here,
/// the reason in the field's own kind enum.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "field", rename_all = "snake_case")]
pub enum UdRepairV2 {
    /// A dependency relation was rewritten.
    Relation(UdRelationRepairV2),
    /// A feature value was removed.
    FeatureValue(UdFeatureRepairV2),
    /// A feature name was respelled.
    FeatureName(UdFeatureNameRepairV2),
    /// A lemma was replaced by its word's surface form.
    Lemma(UdLemmaRepairV2),
}

impl UdRepairV2 {
    /// Which field this repair rewrote.
    #[must_use]
    pub const fn kind(&self) -> UdRepairKindV2 {
        match self {
            Self::Relation(_) => UdRepairKindV2::Relation,
            Self::FeatureValue(_) => UdRepairKindV2::FeatureValue,
            Self::FeatureName(_) => UdRepairKindV2::FeatureName,
            Self::Lemma(_) => UdRepairKindV2::Lemma,
        }
    }

    /// Why the field was rewritten: the variant's own reason, by its wire
    /// name (`pad_relation`, `pad_feature_value`, `feature_name_alias`,
    /// `punctuation_lemma`, ...). What an operator-facing tally groups by.
    #[must_use]
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::Relation(repair) => repair.kind.wire_name(),
            Self::FeatureValue(repair) => repair.kind.wire_name(),
            Self::FeatureName(repair) => repair.kind.wire_name(),
            Self::Lemma(repair) => repair.kind.wire_name(),
        }
    }

    /// One repair of `kind`, as a worker would report it, for tests in this
    /// crate and its consumers (`batchalign` counts and tallies them). The
    /// exhaustive match is what makes a kind with no example a compile error
    /// rather than a fixture that forgot it.
    #[doc(hidden)]
    // Reason: the two literals below go through their validating
    // constructors (whose own tests cover the predicates) rather than around
    // them, so a refusal here would be a broken predicate, not a bad input;
    // the types allow no struct literal to skip admission.
    #[allow(clippy::unreachable)]
    #[must_use]
    pub fn example(kind: UdRepairKindV2) -> Self {
        match kind {
            UdRepairKindV2::Relation => Self::Relation(UdRelationRepairV2 {
                kind: UdRelationRepairKindV2::RelationAlias,
                word: "ne".to_owned(),
                from_relation: "iob".to_owned(),
                to_relation: "iobj".to_owned(),
            }),
            UdRepairKindV2::FeatureValue => Self::FeatureValue(UdFeatureRepairV2 {
                kind: UdFeatureRepairKindV2::PadFeatureValue,
                word: "кітап".to_owned(),
                feature: "Case".to_owned(),
                removed_value: PaddingValue::admit("<PAD>")
                    .unwrap_or_else(|| unreachable!("<PAD> is padding by the one test of padding")),
            }),
            UdRepairKindV2::FeatureName => Self::FeatureName(UdFeatureNameRepairV2 {
                kind: UdFeatureNameRepairKindV2::FeatureNameAlias,
                word: "da".to_owned(),
                from_name: "Verbform".to_owned(),
                to_name: "VerbForm".to_owned(),
            }),
            UdRepairKindV2::Lemma => Self::Lemma(
                UdLemmaRepairV2::admit(
                    UdLemmaRepairKindV2::PunctuationLemma,
                    "bonjour".to_owned(),
                    "...".to_owned(),
                )
                .unwrap_or_else(|refused| {
                    unreachable!("`...` is a punctuation lemma of `bonjour`: {refused}")
                }),
            ),
        }
    }
}

/// One morphosyntax item result returned by Python.
///
/// A tagged union, so an analysis cannot exist without the model that
/// produced it and an item cannot be both an analysis and an error.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MorphosyntaxItemResultV2 {
    /// Stanza analyzed the item.
    Analyzed {
        /// Raw Stanza `doc.to_dict()` sentence arrays.
        raw_sentences: Vec<serde_json::Value>,
        /// The model that produced them.
        model: MorphosyntaxModelIdentityV2,
        /// Every repair the worker made inside `raw_sentences`, of every
        /// kind ([`UdRepairV2`]), in the order it made them. Empty means it
        /// repaired nothing.
        ///
        /// Required, with no serde default, for the reason the model is:
        /// a default would make "this worker reports no repairs" and "this
        /// worker does not report repairs" the same value on the wire, which
        /// is the shape that let a rewrite live only in a log line.
        repairs: Vec<UdRepairV2>,
    },
    /// The item had no words, so no model ran and there is nothing to apply.
    NoWords,
    /// The item failed; the file it belongs to fails with this message.
    Failed {
        /// Operator-facing failure message.
        error: String,
    },
}

/// Batched morphosyntax response payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct MorphosyntaxResultV2 {
    /// Item results aligned to the prepared batch payload order.
    pub items: Vec<MorphosyntaxItemResultV2>,
}

/// One utseg item result: what produced the item's segmentation and what it
/// produced, or the item's failure. One variant per real state, so an item
/// cannot hold both assignments and trees, evidence without assignments, an
/// error beside a success, or nothing at all.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UtsegItemResultV2 {
    /// The boundary model segmented the item, with its per-word evidence.
    BoundaryModel {
        /// Word-group assignments, one per request word.
        assignments: Vec<usize>,
        /// Provenance-bearing classifier evidence parallel to the request
        /// words.
        boundary_model_evidence: UtsegBoundaryModelEvidenceV2,
    },
    /// The worker assigned the item without a model (one word is one
    /// utterance).
    Unattributed {
        /// Word-group assignments, one per request word.
        assignments: Vec<usize>,
    },
    /// The Stanza constituency fallback parsed the item; the server computes
    /// the assignments from the trees.
    Constituency {
        /// Raw constituency trees, one per sentence Stanza found.
        trees: Vec<String>,
    },
    /// The worker failed on the item.
    Failed {
        /// The worker's diagnosis.
        error: String,
    },
}

/// Batched utterance-segmentation response payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct UtsegResultV2 {
    /// Item results aligned to the prepared batch payload order.
    pub items: Vec<UtsegItemResultV2>,
}

validated_numeric!(
    /// An HTTP status code as a provider answered it: three digits, 100 to 599.
    ///
    /// The private field and fallible deserializer keep an out-of-range
    /// integer from crossing the worker boundary as a status.
    pub HttpStatusCodeV2(u16 = "u16"), InvalidHttpStatusCode,
    |v| (100..=599).contains(&v), "an HTTP status code is 100 to 599",
    schema(integer, "uint16", minimum 100, maximum 599,
        description "An HTTP status code as a provider answered it: 100 to 599.") [Eq]
);

impl HttpStatusCodeV2 {
    /// A status known at compile time, for policy tables: an out-of-range
    /// literal fails the build, so a table cannot name a status that the
    /// wire would refuse.
    #[must_use]
    pub const fn known(code: u16) -> Self {
        assert!(
            code >= 100 && code <= 599,
            "an HTTP status code is 100 to 599"
        );
        Self(code)
    }
}

impl std::fmt::Display for HttpStatusCodeV2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// One translation item result returned by Python.
///
/// A tagged union: a translation always names the engine that produced it,
/// and a failure says what kind it was. The worker reports and never retries:
/// whether a provider's answer is waited out is decided by the control plane
/// (`batchalign::translate::provider`), where the wait is visible to the
/// job's deadline and cancellation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TranslationItemResultV2 {
    /// The engine translated the item.
    Translated {
        /// Raw model translation.
        raw_translation: String,
        /// The translation engine that produced it.
        engine: ReportedEngineName,
    },
    /// The item's text was blank, so no engine ran.
    BlankInput,
    /// The provider answered with an HTTP status instead of a translation.
    ProviderStatus {
        /// The status the provider answered.
        status: HttpStatusCodeV2,
        /// The cooldown the provider asked for (`Retry-After`), when it named
        /// one in seconds.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        retry_after_s: Option<NonNegativeSeconds>,
        /// The provider library's own message, for the operator.
        error: String,
    },
    /// The request reached no provider answer: a transport failure before
    /// any reply.
    NoResponse {
        /// The transport error, rendered.
        error: String,
    },
    /// The engine failed the item with no provider semantics; the verdict is
    /// final and the file it belongs to fails with this message.
    Failed {
        /// Operator-facing failure message.
        error: String,
    },
}

/// Batched translation response payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct TranslationResultV2 {
    /// Item results aligned to the prepared batch payload order.
    pub items: Vec<TranslationItemResultV2>,
}

/// One structured coreference chain reference returned by Python.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct CorefChainRefV2 {
    /// Chain identifier assigned by the coreference runtime.
    pub chain_id: usize,
    /// Whether the current word starts this mention.
    pub is_start: bool,
    /// Whether the current word ends this mention.
    pub is_end: bool,
}

/// One per-sentence coreference annotation returned by Python.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct CorefAnnotationV2 {
    /// Sentence index inside the corresponding document item.
    pub sentence_idx: usize,
    /// Per-word chain references parallel to the sentence words.
    pub words: Vec<Vec<CorefChainRefV2>>,
}

/// One coreference item result returned by Python.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CorefItemResultV2 {
    /// The engine resolved the document.
    Resolved {
        /// Structured sparse annotations (empty when no chains were found).
        annotations: Vec<CorefAnnotationV2>,
        /// The coreference engine that produced them.
        engine: ReportedEngineName,
    },
    /// The document had no sentences, so no engine ran.
    NoSentences,
    /// The item failed; the file it belongs to fails with this message.
    Failed {
        /// Operator-facing failure message.
        error: String,
    },
}

/// Batched coreference response payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct CorefResultV2 {
    /// Item results aligned to the prepared batch payload order.
    pub items: Vec<CorefItemResultV2>,
}

/// One raw speaker diarization segment returned by Python.
///
/// On the wire `{"start_ms", "end_ms", "speaker"}`; the two bounds are one
/// [`AdmittedInterval`], admitted when the segment is read, so an inverted,
/// negative or out-of-range segment is refused at the boundary and no
/// consumer checks the order again.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct SpeakerSegmentV2 {
    /// The segment's span of the media, in milliseconds.
    #[serde(flatten)]
    pub interval: AdmittedInterval,
    /// Stable speaker label chosen by the model adapter.
    pub speaker: String,
}

/// Provider job identifier attached to durable raw speaker evidence.
#[derive(
    Debug, Clone, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, schemars::JsonSchema,
)]
#[serde(transparent)]
pub struct SpeakerProviderJobIdV2(String);

impl From<&str> for SpeakerProviderJobIdV2 {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl SpeakerProviderJobIdV2 {
    /// Borrow the provider's identifier.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Content evidence from the local speaker model loader's verified graph.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct SpeakerLoadedModelGraphV2 {
    /// Exact bytes of the loaded pipeline configuration before local path rewriting.
    pipeline_config_sha256: crate::evidence::Sha256Digest,
    /// Exact segmentation artifact admitted by the loader.
    segmentation_sha256: crate::evidence::Sha256Digest,
    /// Exact embedding artifact admitted by the loader.
    embedding_sha256: crate::evidence::Sha256Digest,
}

/// Raw evidence returned by one speaker-inference backend.
///
/// The variants make backend provenance structural. In particular, a
/// local backend cannot construct a pyannoteAI result without also supplying
/// the completed provider job evidence, and cloud evidence cannot masquerade
/// as a normalized-only local segment list.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpeakerInferenceEvidenceV2 {
    /// Complete successful pyannoteAI job output, before normalization.
    PyannoteAi {
        /// Provider job which produced the output.
        job_id: SpeakerProviderJobIdV2,
        /// Provider-shaped completed-job output.
        output: serde_json::Map<String, serde_json::Value>,
        /// Optional provider warning returned with the successful job.
        warning: Option<String>,
    },
    /// Normalized segments from the local pyannote runtime.
    Pyannote {
        /// Ordered speaker segments.
        segments: Vec<SpeakerSegmentV2>,
        /// Graph evidence reported by the local loader. Older replies may omit it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        loaded_graph: Option<SpeakerLoadedModelGraphV2>,
    },
}

/// Raw speaker diarization evidence returned by the model host.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct SpeakerResultV2 {
    /// Backend-specific evidence before shared normalization.
    pub evidence: SpeakerInferenceEvidenceV2,
}

/// What the embedding model had to say about one requested span.
///
/// Two variants, because "we could not measure this" and "we measured this"
/// are different facts and only one of them is a vector. Below its own minimum
/// input length the pinned model does not raise: it returns a correctly shaped
/// float array whose every component is NaN, which no type can distinguish
/// from a real embedding and which compares false against every threshold. A
/// caller handed that would report an utterance as UNMATCHED when the honest
/// answer is UNMEASURABLE. The worker refuses instead, and says how short.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpeakerEmbeddingOutcomeV2 {
    /// The model measured this span.
    Embedded {
        /// Fixed-width acoustic vector, whose width the envelope declares.
        vector: Vec<f64>,
    },
    /// The span is shorter than the model's own minimum input length.
    TooShort {
        /// How many frames the span held. The minimum it fell short of is on
        /// the envelope, which owns that fact once for the whole response.
        frame_count: FrameCountV2,
    },
}

/// One requested span's outcome, echoing the id it was requested under.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct SpeakerEmbeddingSpanResultV2 {
    /// The requested span's name, echoed verbatim.
    pub span_id: SpeakerEmbeddingSpanIdV2,
    /// What the model had to say about it.
    pub outcome: SpeakerEmbeddingOutcomeV2,
}

/// Speaker embeddings for every requested span, plus the model's own bounds.
///
/// `dimension` and `minimum_frames` are REPORTED by the worker rather than
/// assumed by the reader. They are properties of the loaded model file, so a
/// constant on this side would be a second place the truth lives and would go
/// on agreeing with a model that had moved.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct SpeakerEmbeddingResultV2 {
    /// Width of every `Embedded` vector in this response.
    pub dimension: u32,
    /// Shortest span the model will measure, in prepared-audio frames.
    pub minimum_frames: FrameCountV2,
    /// One outcome per requested span, in the order requested.
    pub spans: Vec<SpeakerEmbeddingSpanResultV2>,
}

/// Raw openSMILE output returned by the model host.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct OpenSmileResultV2 {
    /// Requested feature-set name.
    pub feature_set: String,
    /// Requested feature-level name.
    pub feature_level: String,
    /// Number of extracted feature columns.
    pub num_features: u64,
    /// Number of result rows/segments.
    pub duration_segments: u64,
    /// Source audio identifier echoed by the worker.
    pub audio_file: String,
    /// Tabular feature rows keyed by feature name.
    pub rows: Vec<std::collections::BTreeMap<String, f64>>,
    /// Whether the underlying runtime succeeded.
    pub success: bool,
    /// Optional runtime error detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Raw AVQI output returned by the model host.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct AvqiResultV2 {
    /// AVQI score.
    pub avqi: f64,
    /// Cepstral Peak Prominence Smoothed.
    pub cpps: f64,
    /// Harmonics-to-noise ratio.
    pub hnr: f64,
    /// Local shimmer percentage.
    pub shimmer_local: f64,
    /// Local shimmer in dB.
    pub shimmer_local_db: f64,
    /// LTAS slope.
    pub slope: f64,
    /// LTAS tilt.
    pub tilt: f64,
    /// Continuous-speech file label echoed by the worker.
    pub cs_file: String,
    /// Sustained-vowel file label echoed by the worker.
    pub sv_file: String,
    /// Whether the runtime succeeded.
    pub success: bool,
    /// Optional runtime error detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Batched word-segmentation response payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct WordSegmentationResultV2 {
    /// The segmenter that ran, with its version, for provenance.
    pub segmenter: ReportedEngineName,
    /// One token list per prepared run, in payload order. Each list's
    /// concatenation must re-spell its run exactly; the control plane
    /// refuses any that does not.
    pub items: Vec<Vec<String>>,
}

/// One Universal Dependencies word as the dividing model reported it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct UdPieceV2 {
    /// The piece's surface text, a contiguous run of one transcriber word.
    pub text: String,
    /// The piece's Universal POS tag as Stanza spells it (`ADP`, `NOUN`, ...).
    /// The control plane admits it into its closed UPOS set and refuses any
    /// other spelling.
    pub upos: String,
    /// The treebank-specific POS tag reported by Stanza, when available.
    /// Missing fine-grained evidence can leave a PART piece ambiguous.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xpos: Option<String>,
}

/// Batched Universal Dependencies pieces response payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct UdPiecesResultV2 {
    /// The tokenizer and tagger that ran, with its version, for provenance.
    pub tokenizer: ReportedEngineName,
    /// One flat piece list per prepared item, in payload order. The pieces
    /// of one item, concatenated, re-spell that item's words in order; the
    /// control plane regroups them under the words and refuses any item
    /// whose pieces do not.
    pub items: Vec<Vec<UdPieceV2>>,
}

/// Typed execute result payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskResultV2 {
    /// Request-bound allocation evidence, never acoustic timings.
    FaPreparation(super::FaPreparationResultV2),
    /// Whisper chunk output.
    WhisperChunkResult(WhisperChunkResultV2),
    /// Provider-shaped speaker monologue output.
    MonologueAsrResult(MonologueAsrResultV2),
    /// Raw Whisper FA token timings.
    WhisperTokenTimingResult(WhisperTokenTimingResultV2),
    /// Forced-alignment indexed timings.
    IndexedWordTimingResult(IndexedWordTimingResultV2),
    /// Batched morphosyntax result.
    MorphosyntaxResult(MorphosyntaxResultV2),
    /// Batched utterance-segmentation result.
    UtsegResult(UtsegResultV2),
    /// Batched translation result.
    TranslationResult(TranslationResultV2),
    /// Batched coreference result.
    CorefResult(CorefResultV2),
    /// Batched word-segmentation result.
    WordSegmentationResult(WordSegmentationResultV2),
    /// Batched Universal Dependencies pieces result.
    UdPiecesResult(UdPiecesResultV2),
    /// Raw speaker diarization result.
    SpeakerResult(SpeakerResultV2),
    /// Speaker embeddings for named spans of one prepared recording.
    SpeakerEmbeddingResult(SpeakerEmbeddingResultV2),
    /// Raw openSMILE result.
    OpensmileResult(OpenSmileResultV2),
    /// Raw AVQI result.
    AvqiResult(AvqiResultV2),
}

/// Top-level execute outcome.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExecuteOutcomeV2 {
    /// Request completed successfully.
    Success,
    /// Request failed at the protocol/runtime boundary.
    Error {
        /// Stable protocol error category.
        code: ProtocolErrorCodeV2,
        /// Human-readable detail for logs and tests.
        message: String,
    },
}

/// Top-level V2 execute response.
///
/// STRUCTURAL (ruled 2026-08-21): the outcome and payload are stored as ONE
/// private enum, so a success without a payload, or an error carrying one, has
/// no representation at all. The two constructors build the two legal shapes;
/// deserialization goes through a validating wire shape and refuses the
/// disagreeing pairings by name; `Serialize` and the JSON Schema still present
/// the wire's four fields. What holds Serialize to the wire shape is the
/// roundtrip test below (the schema gate never observes Serialize; it
/// regenerates from the wire struct and byte-compares the committed files).
#[derive(Debug, Clone, PartialEq)]
pub struct ExecuteResponseV2 {
    request_id: WorkerRequestIdV2,
    body: ExecuteResponseBodyV2,
    /// How long the worker spent answering the request, as it measured it.
    ///
    /// Every response is a worker's: the wire field `elapsed_s` is required,
    /// and the server never composes a response of its own. A reply that
    /// cannot answer a waiting request (one the protocol refuses, or an
    /// `op=error` line) becomes a `WorkerError` on both worker paths, not a
    /// response, so no value here stands for a measurement nobody took.
    elapsed: NonNegativeSeconds,
}

/// The validated interior: outcome and payload as one fact. Private, so the
/// pairing can neither be built nor read apart.
#[derive(Debug, Clone, PartialEq)]
enum ExecuteResponseBodyV2 {
    /// Succeeded, with the payload success promises.
    ///
    /// Boxed because the payload dwarfs the failure arm, so an unboxed enum
    /// would make every response, failures included, pay the success size.
    /// `Box` is transparent to serde, so the wire shape is unchanged.
    Success(Box<TaskResultV2>),
    /// Failed, with the code and message a failure promises, and nothing else.
    Failure {
        code: ProtocolErrorCodeV2,
        message: String,
    },
}

// The unvalidated wire shape `ExecuteResponseV2` deserializes THROUGH, and
// the single source of the published JSON Schema (schemars is renamed onto
// the public type's identity). Private: no code outside this module can hold
// the unvalidated pairing. Its DOC comments ship as the schema descriptions,
// so they must stay byte-identical to the published schema; the drift gate
// compares against the committed schema files and caught the first draft
// shipping a maintenance note as the type description.
#[derive(Deserialize, schemars::JsonSchema)]
#[schemars(rename = "ExecuteResponseV2")]
/// Top-level V2 execute response.
struct ExecuteResponseWireV2 {
    /// Correlation id for the request.
    request_id: WorkerRequestIdV2,
    /// Success or typed protocol/runtime error.
    outcome: ExecuteOutcomeV2,
    /// Typed task result when execution succeeded.
    #[serde(default)]
    result: Option<TaskResultV2>,
    /// Execution time in seconds.
    elapsed_s: NonNegativeSeconds,
}

impl<'de> Deserialize<'de> for ExecuteResponseV2 {
    /// Refuse the two pairings the type makes unrepresentable, at the only
    /// remaining door (the wire). A worker that claims success and sends
    /// nothing, or reports an error while also sending a payload, is a worker
    /// bug, and it is reported as a parse failure naming the disagreement
    /// rather than surfacing downstream as a half-read response.
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = ExecuteResponseWireV2::deserialize(deserializer)?;
        let body = match (wire.outcome, wire.result) {
            (ExecuteOutcomeV2::Success, Some(result)) => {
                ExecuteResponseBodyV2::Success(Box::new(result))
            }
            (ExecuteOutcomeV2::Success, None) => {
                return Err(serde::de::Error::custom(
                    "execute response claimed success but carried no result payload",
                ));
            }
            (ExecuteOutcomeV2::Error { code, message }, None) => {
                ExecuteResponseBodyV2::Failure { code, message }
            }
            (ExecuteOutcomeV2::Error { .. }, Some(_)) => {
                return Err(serde::de::Error::custom(
                    "execute response reported an error but also carried a result payload",
                ));
            }
        };
        Ok(Self {
            request_id: wire.request_id,
            body,
            elapsed: wire.elapsed_s,
        })
    }
}

impl Serialize for ExecuteResponseV2 {
    /// Emit the wire's four-field shape from the validated interior. The
    /// borrowed outcome mirror below must serialize identically to
    /// [`ExecuteOutcomeV2`]; the byte-stable roundtrip test in this file is
    /// what holds that equivalence (the schema drift gate cannot: it never
    /// observes Serialize). Total: every value has its wire form.
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;

        /// Borrowed serialization mirror of [`ExecuteOutcomeV2`].
        #[derive(Serialize)]
        #[serde(tag = "kind", rename_all = "snake_case")]
        enum OutcomeWireRef<'a> {
            Success,
            Error {
                code: ProtocolErrorCodeV2,
                message: &'a str,
            },
        }

        let (outcome, result) = match &self.body {
            ExecuteResponseBodyV2::Success(result) => (OutcomeWireRef::Success, Some(result)),
            ExecuteResponseBodyV2::Failure { code, message } => (
                OutcomeWireRef::Error {
                    code: *code,
                    message,
                },
                None,
            ),
        };

        let mut state = serializer.serialize_struct("ExecuteResponseV2", 4)?;
        state.serialize_field("request_id", &self.request_id)?;
        state.serialize_field("outcome", &outcome)?;
        state.serialize_field("result", &result)?;
        state.serialize_field("elapsed_s", &self.elapsed)?;
        state.end()
    }
}

impl schemars::JsonSchema for ExecuteResponseV2 {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        ExecuteResponseWireV2::schema_name()
    }

    fn schema_id() -> std::borrow::Cow<'static, str> {
        ExecuteResponseWireV2::schema_id()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        ExecuteResponseWireV2::json_schema(generator)
    }
}

/// What a response actually says, with its outcome and payload read as ONE
/// thing.
///
/// [`ExecuteResponseV2`] used to pair an [`ExecuteOutcomeV2`] with an
/// `Option<TaskResultV2>` in two public fields the wire format could not keep
/// in agreement, so every consumer checked both by hand in an order nobody
/// stated. Four got the order right and two got it wrong, which is the cost of
/// a rule that lives in a reader's head: the openSMILE and AVQI dispatch paths
/// tested the payload first, and since a failed request carries no payload,
/// every typed error response was reported as "missing a result payload" with
/// the code and message the worker actually sent thrown away.
///
/// The pairing is now enforced structurally, so this view is total: there is
/// no malformed case left for a consumer to name.
// No `Eq`: task results carry floating-point measurements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExecuteOutcomeRef<'a> {
    /// Succeeded, and the payload it produced.
    Success(&'a TaskResultV2),
    /// Failed, with the protocol category and detail the worker reported.
    Failed {
        /// Stable protocol error category.
        code: ProtocolErrorCodeV2,
        /// Human-readable detail for logs and tests.
        message: &'a str,
    },
}

impl ExecuteResponseV2 {
    /// Build the one legal success shape: `Success` WITH a payload.
    #[must_use]
    pub fn success(
        request_id: WorkerRequestIdV2,
        result: TaskResultV2,
        elapsed_s: NonNegativeSeconds,
    ) -> Self {
        Self {
            request_id,
            body: ExecuteResponseBodyV2::Success(Box::new(result)),
            elapsed: elapsed_s,
        }
    }

    /// Build the one legal failure shape: an error code and message, and no
    /// payload. Takes the code and message rather than an [`ExecuteOutcomeV2`]
    /// so `failure(Success)` has no signature to travel through.
    #[must_use]
    pub const fn failure(
        request_id: WorkerRequestIdV2,
        code: ProtocolErrorCodeV2,
        message: String,
        elapsed_s: NonNegativeSeconds,
    ) -> Self {
        Self {
            request_id,
            body: ExecuteResponseBodyV2::Failure { code, message },
            elapsed: elapsed_s,
        }
    }

    /// Correlation id for the request this response answers.
    #[must_use]
    pub const fn request_id(&self) -> &WorkerRequestIdV2 {
        &self.request_id
    }

    /// How long the worker spent answering, as it measured it.
    #[must_use]
    pub const fn elapsed(&self) -> NonNegativeSeconds {
        self.elapsed
    }

    /// Read the outcome and payload together.
    #[must_use]
    pub fn read(&self) -> ExecuteOutcomeRef<'_> {
        match &self.body {
            ExecuteResponseBodyV2::Success(result) => ExecuteOutcomeRef::Success(result),
            ExecuteResponseBodyV2::Failure { code, message } => ExecuteOutcomeRef::Failed {
                code: *code,
                message,
            },
        }
    }

    /// Take the payload out of a success, or the failure's code and message.
    ///
    /// The owned counterpart of [`Self::read`], for a consumer that moves the
    /// payload's parts into its own types instead of cloning them.
    pub fn into_outcome(self) -> Result<TaskResultV2, (ProtocolErrorCodeV2, String)> {
        match self.body {
            ExecuteResponseBodyV2::Success(result) => Ok(*result),
            ExecuteResponseBodyV2::Failure { code, message } => Err((code, message)),
        }
    }
}

/// Shutdown request sent to a V2 worker.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct ShutdownRequestV2 {
    /// Correlation id for the shutdown message.
    pub request_id: WorkerRequestIdV2,
}

#[cfg(test)]
#[allow(clippy::expect_used)] // fixture parses and refusals are the assertions themselves
mod tests {
    use super::*;

    /// RED FIRST: a repair was admitted whatever value it said it removed,
    /// so a worker could report removing a real feature value (`Nom`) as a
    /// padding repair. A repair's removed value is padding by type.
    #[test]
    fn a_feature_repair_must_remove_padding() {
        let repair = |value: &str| {
            serde_json::json!({
                "kind": "pad_feature_value",
                "word": "кітап",
                "feature": "Case",
                "removed_value": value,
            })
        };
        let admitted: UdFeatureRepairV2 =
            serde_json::from_value(repair("<PAD>")).expect("padding is a repair");
        assert_eq!(admitted.removed_value.as_str(), "<PAD>");
        assert!(serde_json::from_value::<UdFeatureRepairV2>(repair("Nom")).is_err());
        assert!(PaddingValue::is_padding("<UNK>"));
        assert!(!PaddingValue::is_padding("<"));
    }

    /// RED FIRST: the schema's `^<.*>$` refuses a line terminator inside the
    /// brackets (a JSON Schema `.` matches none) and Rust admitted one, so
    /// the two disagreed on what padding is.
    #[test]
    fn padding_admits_no_line_terminator_as_the_schema_does() {
        for text in ["<a\nb>", "<a\rb>", "<a\u{2028}b>", "<a\u{2029}b>"] {
            assert!(PaddingValue::admit(text).is_none(), "{text:?}");
        }
        assert!(PaddingValue::admit("<PAD>").is_some());
    }

    /// The worker's repair, decided in Rust: each value judged alone, an
    /// emptied feature dropped, empty FEATS `None`, a pair without `=` kept.
    #[test]
    fn repair_feats_removes_each_padding_value_alone() {
        let repaired = repair_feats("Case=Nom,<PAD>|Number=<UNK>|odd");
        assert_eq!(repaired.feats.as_deref(), Some("Case=Nom|odd"));
        assert_eq!(
            repaired
                .removed
                .iter()
                .map(|removed| (removed.feature.as_str(), removed.value.as_str()))
                .collect::<Vec<_>>(),
            [("Case", "<PAD>"), ("Number", "<UNK>")]
        );
        let emptied = repair_feats("Case=<PAD>");
        assert_eq!(emptied.feats, None);
        assert_eq!(repair_feats("Case=Nom").removed, []);
    }

    /// The one lemma predicate: a lettered word whose lemma is punctuation,
    /// symbols or marks only is the defect; the surface form itself, a real
    /// lemma, an empty lemma and punctuation lemmatized as punctuation are
    /// not. The CJK case is the one the worker's log line was written for.
    #[test]
    fn a_punctuation_lemma_is_a_symbol_only_lemma_of_a_lettered_word() {
        for (text, lemma) in [
            ("hello", "."),
            ("hello", "..."),
            ("world", ","),
            ("cat", "\u{2013}"),
            ("哎呀", "》"),
        ] {
            assert!(is_punctuation_lemma(text, lemma), "{text:?} / {lemma:?}");
        }
        for (text, lemma) in [
            ("hello", "hello"),
            ("hello", ""),
            (".", "."),
            (",", "--"),
            ("running", "run"),
            ("cats", "cat"),
            ("123", "."),
        ] {
            assert!(!is_punctuation_lemma(text, lemma), "{text:?} / {lemma:?}");
        }
    }

    /// RED FIRST: a lemma repair was a record any producer could fill. Its
    /// admission reads the one predicate, so a worker cannot report
    /// replacing a lemma that was no punctuation lemma of its word.
    #[test]
    fn a_lemma_repair_must_replace_a_punctuation_lemma() {
        let repair = |word: &str, lemma: &str| {
            serde_json::json!({
                "kind": "punctuation_lemma",
                "word": word,
                "from_lemma": lemma,
            })
        };
        let admitted: UdLemmaRepairV2 =
            serde_json::from_value(repair("bonjour", "...")).expect("a punctuation lemma");
        assert_eq!(admitted.from_lemma(), "...");
        assert!(serde_json::from_value::<UdLemmaRepairV2>(repair("bonjour", "bonjour")).is_err());
        assert!(serde_json::from_value::<UdLemmaRepairV2>(repair("bonjour", "bon")).is_err());
        // The constructor is the same gate, so no route mints an unadmitted one.
        let refused = UdLemmaRepairV2::admit(
            UdLemmaRepairKindV2::PunctuationLemma,
            "bonjour".to_owned(),
            "bon".to_owned(),
        )
        .expect_err("a real lemma is no repair");
        assert_eq!(
            (refused.word.as_str(), refused.lemma.as_str()),
            ("bonjour", "bon")
        );
    }

    /// One repair of every kind, as the worker writes each: it round-trips
    /// through its `field` tag, and `kind()`/`reason()` read the variant.
    /// `UdRepairV2::example` is exhaustive over the kinds, so a kind without
    /// an example is a compile error rather than a test that forgot it.
    #[test]
    fn one_repair_of_every_kind_round_trips_under_its_field_tag() {
        let reasons = [
            (UdRepairKindV2::Relation, "relation_alias"),
            (UdRepairKindV2::FeatureValue, "pad_feature_value"),
            (UdRepairKindV2::FeatureName, "feature_name_alias"),
            (UdRepairKindV2::Lemma, "punctuation_lemma"),
        ];
        assert_eq!(reasons.len(), UdRepairKindV2::ALL.len());
        for (kind, reason) in reasons {
            let repair = UdRepairV2::example(kind);
            assert_eq!(repair.kind(), kind);
            assert_eq!(repair.reason(), reason);
            let json = serde_json::to_value(&repair).expect("serializes");
            assert!(json["field"].is_string(), "{json}");
            assert_eq!(json["kind"], reason, "{json}");
            let back: UdRepairV2 = serde_json::from_value(json).expect("round-trips");
            assert_eq!(back, repair);
        }
        // An unknown field, and a known field with a reason of another
        // field, are refused: the union is closed in both steps.
        assert!(
            serde_json::from_value::<UdRepairV2>(serde_json::json!({
                "field": "category", "kind": "unknown_category", "word": "w"
            }))
            .is_err()
        );
        assert!(
            serde_json::from_value::<UdRepairV2>(serde_json::json!({
                "field": "lemma", "kind": "pad_relation", "word": "w", "from_lemma": "."
            }))
            .is_err()
        );
    }

    /// WIRE FORMAT: paid pyannoteAI output crosses the worker boundary before
    /// normalization, so a later normalization revision can replay it without
    /// another service call.
    #[test]
    fn speaker_result_retains_provider_shaped_evidence() {
        let result = SpeakerResultV2 {
            evidence: SpeakerInferenceEvidenceV2::PyannoteAi {
                job_id: SpeakerProviderJobIdV2::from("job-1"),
                output: serde_json::from_value(serde_json::json!({
                    "exclusiveDiarization": [
                        {"start": 0.0, "end": 0.75, "speaker": "SPEAKER_00"}
                    ]
                }))
                .expect("provider output object"),
                warning: None,
            },
        };

        let value = serde_json::to_value(result).expect("provider evidence serializes");
        assert_eq!(value["evidence"]["kind"], "pyannote_ai");
        assert_eq!(value["evidence"]["job_id"], "job-1");
        assert!(value["evidence"]["output"]["exclusiveDiarization"].is_array());
    }

    /// WIRE FORMAT: a speaker-embedding response roundtrips, and the two
    /// span outcomes stay distinguishable on the wire.
    ///
    /// This is a wire-format test rather than something a type could delete:
    /// Rust and a hand-written Pydantic model on the other side are two
    /// separate functions that have to agree, and only a roundtrip says so.
    /// What it pins beyond shape: a span the model could not measure
    /// serializes as its own tagged variant carrying the length that was too
    /// short, and never as an empty, zero or NaN-filled vector.
    #[test]
    fn speaker_embedding_result_keeps_unmeasurable_spans_distinguishable() {
        let result = SpeakerEmbeddingResultV2 {
            dimension: 3,
            minimum_frames: FrameCountV2(1680),
            spans: vec![
                SpeakerEmbeddingSpanResultV2 {
                    span_id: SpeakerEmbeddingSpanIdV2::from("enroll-INV"),
                    outcome: SpeakerEmbeddingOutcomeV2::Embedded {
                        vector: vec![0.5, -0.25, 0.125],
                    },
                },
                SpeakerEmbeddingSpanResultV2 {
                    span_id: SpeakerEmbeddingSpanIdV2::from("utt-7"),
                    outcome: SpeakerEmbeddingOutcomeV2::TooShort {
                        frame_count: FrameCountV2(400),
                    },
                },
            ],
        };

        let json = serde_json::to_string(&result).expect("embedding result serializes");
        let back: SpeakerEmbeddingResultV2 =
            serde_json::from_str(&json).expect("embedding result deserializes");
        assert_eq!(back, result);

        let value: serde_json::Value = serde_json::from_str(&json).expect("valid json");
        assert_eq!(value["spans"][0]["outcome"]["kind"], "embedded");
        assert_eq!(value["spans"][1]["outcome"]["kind"], "too_short");
        assert_eq!(value["spans"][1]["outcome"]["frame_count"], 400);
        assert!(
            value["spans"][1]["outcome"].get("vector").is_none(),
            "an unmeasurable span must not carry a vector field at all"
        );
    }

    /// WIRE FORMAT: the embedding result travels inside the shared task-result
    /// envelope under its own tag, so a reader cannot mistake it for
    /// diarization evidence.
    #[test]
    fn speaker_embedding_result_has_its_own_task_result_tag() {
        let payload = TaskResultV2::SpeakerEmbeddingResult(SpeakerEmbeddingResultV2 {
            dimension: 1,
            minimum_frames: FrameCountV2(1680),
            spans: Vec::new(),
        });
        let value = serde_json::to_value(&payload).expect("task result serializes");
        assert_eq!(value["kind"], "speaker_embedding_result");

        let back: TaskResultV2 = serde_json::from_value(value).expect("task result deserializes");
        assert_eq!(back, payload);
    }

    /// WIRE FORMAT: both legal response shapes roundtrip byte-stably through
    /// the manual `Serialize`/`Deserialize` pair, which is exactly the kind of
    /// property no type can pin (two separate functions must agree).
    #[test]
    fn legal_response_shapes_roundtrip_byte_stably() {
        let success = serde_json::json!({
            "request_id": "req-1",
            "outcome": {"kind": "success"},
            "result": {
                "kind": "speaker_result",
                "evidence": {"kind": "pyannote", "segments": []}
            },
            "elapsed_s": 0.5
        });
        let failure = serde_json::json!({
            "request_id": "req-2",
            "outcome": {"kind": "error", "code": "runtime_failure", "message": "boom"},
            "result": null,
            "elapsed_s": 0.25
        });
        for wire in [success, failure] {
            let parsed: ExecuteResponseV2 =
                serde_json::from_value(wire.clone()).expect("legal shape must parse");
            let emitted = serde_json::to_value(&parsed).expect("must serialize");
            assert_eq!(emitted, wire);
        }
    }

    /// The two pairings the structural type exists to refuse (ruled
    /// 2026-08-21): a success with no payload, and an error carrying one. Both
    /// used to deserialize and travel until a consumer noticed, or did not.
    #[test]
    fn disagreeing_pairings_are_refused_at_the_wire() {
        let success_without_result = serde_json::json!({
            "request_id": "req-3",
            "outcome": {"kind": "success"},
            "elapsed_s": 0.5
        });
        let error_with_result = serde_json::json!({
            "request_id": "req-4",
            "outcome": {"kind": "error", "code": "runtime_failure", "message": "boom"},
            "result": {
                "kind": "speaker_result",
                "evidence": {"kind": "pyannote", "segments": []}
            },
            "elapsed_s": 0.5
        });

        let error = serde_json::from_value::<ExecuteResponseV2>(success_without_result)
            .expect_err("success without a result must be refused");
        assert!(
            error.to_string().contains("carried no result payload"),
            "{error}"
        );

        let error = serde_json::from_value::<ExecuteResponseV2>(error_with_result)
            .expect_err("an error carrying a result must be refused");
        assert!(
            error.to_string().contains("also carried a result payload"),
            "{error}"
        );
    }
}
