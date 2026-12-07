//! Small public types that surface at the morphosyntax mapping API
//! boundary: language-code helpers, the typed mapping error, and the
//! two policy enums that callers (`batchalign`, CLI, `PyO3`) drive
//! the pipeline with.
//!
//! Sized to read in one sitting. The richer UD value types (UPOS,
//! `DepRel`, `VerbForm`, `UdWord`) live in [`super::ud_types`]; the
//! payload-collection types in [`super::payload`].

use std::collections::BTreeMap;

use talkbank_model::model::LanguageCode;

/// Alias for the MWT lexicon: surface form → expansion tokens.
pub type MwtDict = BTreeMap<String, Vec<String>>;

/// Context for UD-to-CHAT morphosyntax mapping and language-specific rewrites.
pub struct MappingContext {
    /// Language code used to select language-specific override rules.
    pub lang: LanguageCode,
}

/// Normalize a language code to its 2-letter form.
///
/// The pipeline passes 3-letter ISO 639-3 codes ("eng", "fra", "jpn"), but
/// some language-specific logic is keyed by 2-letter ISO 639-1 codes ("en",
/// "fr", "ja"). Unknown codes are returned unchanged.
#[must_use]
pub fn lang2(code: &str) -> &str {
    match code {
        "eng" => "en",
        "fra" | "fre" => "fr",
        "jpn" => "ja",
        "deu" | "ger" => "de",
        "ita" => "it",
        "spa" => "es",
        "por" => "pt",
        "zho" | "cmn" | "chi" => "zh",
        "heb" => "he",
        "ara" => "ar",
        "nld" | "dut" => "nl",
        "cat" => "ca",
        s if s.len() <= 2 => s,
        s => s,
    }
}

/// Structured error type for UD-to-CHAT mapping failures.
#[derive(Debug, thiserror::Error)]
pub enum MappingError {
    /// A rendered feature cannot be represented by a single flat MOR feature.
    #[error("invalid rendered MOR feature: {0}")]
    InvalidFeature(#[from] talkbank_model::model::dependent_tier::mor::FlatFeatureRefusal),

    /// Chatter refused the cleaned lemma as a `%mor` stem (a character the
    /// stem cannot hold). Reported for this word; the lemma is not rewritten.
    #[error("MOR stem refused for word={word:?}, lemma={lemma:?}: {refusal}")]
    RefusedStem {
        /// Original word form.
        word: String,
        /// The lemma as it would have been written.
        lemma: String,
        /// Why Chatter refused it.
        refusal: talkbank_model::model::dependent_tier::mor::MorStemRefusal,
    },

    /// A sentence-final mark (`.`, `!`, `?`) reached the word path. A
    /// terminator is the utterance's own field, never a `%mor` word, and
    /// `%mor` syntax has no stem for one.
    #[error("Sentence-final mark {lemma:?} analysed as a word: word={word:?}")]
    TerminatorAsWord {
        /// Original word form.
        word: String,
        /// The mark, as the model's lemma.
        lemma: String,
    },

    /// The generated %gra tier has a circular dependency.
    #[error("Circular dependency in generated %gra: {details}")]
    CircularDependency {
        /// Description of the cycle.
        details: String,
    },

    /// The generated %gra tier has an invalid head reference.
    #[error("Invalid head reference in generated %gra: {details}")]
    InvalidHeadReference {
        /// Description of the invalid reference.
        details: String,
    },

    /// The generated %gra tier has no root or multiple roots.
    #[error("Invalid root structure in generated %gra: {details}")]
    InvalidRoot {
        /// Description of the root problem.
        details: String,
    },

    /// A UD word has a deprel value that cannot produce a valid CHAT %gra relation.
    #[error("Invalid deprel in UD parse: {details}")]
    InvalidDeprel {
        /// Description of the invalid deprel.
        details: String,
    },

    /// The UD sentence is structurally malformed (a broken multi-word token,
    /// a repeated or zero id, a head that is no word of the sentence).
    #[error("malformed UD sentence: {0}")]
    Sentence(#[from] super::alignment::UdSentenceError),

    /// `assemble_mors` was called with an empty component slice.
    #[error("assemble_mors called with empty components, structural bug in caller")]
    EmptyRangeComponents,

    /// Special-form synthesis can replace one mapped chunk at a time.
    #[error("special form at MOR item {item:?} maps to {chunks} chunks; expected one")]
    SpecialFormChunkCount {
        /// The zero-based item in the mapped sentence.
        item: talkbank_model::alignment::MorItemIndex,
        /// How many chunks the model mapping assigned to it.
        chunks: usize,
    },

    /// A tag-marker separator (`‡`, `„`) arrived as a component of a
    /// multi-word token. A marker is a separator between words and cannot be
    /// a clitic of one; the generic word path cannot be given a marker at all
    /// (it takes a `Lexical`), so this is the one place a marker can still
    /// reach a `%mor` item, and it is refused by name.
    #[error(
        "tag marker {} arrived as a component of a multi-word token; a separator cannot be a clitic",
        marker.chat_text()
    )]
    TagMarkerAsClitic {
        /// The marker that arrived.
        marker: super::mor_word::TagMarker,
    },
}

/// Controls whether the morphosyntax pipeline retokenizes using Stanza's
/// neural tokenizer or preserves original CHAT word boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TokenizationMode {
    /// Preserve original CHAT tokenization.
    Preserve,
    /// Allow Stanza retokenization to rewrite CHAT words.
    StanzaRetokenize,
}

impl TokenizationMode {
    /// The model that divides an utterance in the ISO 639-3 language `code`
    /// at particles BEFORE analysis, if this mode divides it: under
    /// `StanzaRetokenize`, a language with a dividing model
    /// ([`UdPiecesModelV2::for_language`], the one table) is divided rather
    /// than retokenized by the analysis.
    ///
    /// [`UdPiecesModelV2::for_language`]: batchalign_types::worker_v2::UdPiecesModelV2::for_language
    #[must_use]
    pub fn divides(self, code: &str) -> Option<batchalign_types::worker_v2::UdPiecesModelV2> {
        match self {
            Self::Preserve => None,
            Self::StanzaRetokenize => {
                batchalign_types::worker_v2::UdPiecesModelV2::for_language(code)
            }
        }
    }

    /// The tokenization the ANALYSIS of an utterance in `code` runs under:
    /// a divided language's words were already divided, so its analysis
    /// preserves them; every other language keeps this mode. The worker
    /// request and the injection both ask this, so they cannot disagree.
    #[must_use]
    pub fn for_analysis(self, code: &str) -> Self {
        match self.divides(code) {
            Some(_) => Self::Preserve,
            None => self,
        }
    }
}

impl From<bool> for TokenizationMode {
    fn from(retokenize: bool) -> Self {
        if retokenize {
            Self::StanzaRetokenize
        } else {
            Self::Preserve
        }
    }
}

/// Controls whether utterances marked with a non-primary language are processed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MultilingualPolicy {
    /// Process all utterances regardless of `@s` language marking.
    ProcessAll,
    /// Skip utterances whose `@s` language marker differs from the primary file language.
    SkipNonPrimary,
}

impl MultilingualPolicy {
    /// Convert from the legacy boolean flag used at CLI and `PyO3` boundaries.
    #[must_use]
    pub const fn from_skip_flag(skip: bool) -> Self {
        if skip {
            Self::SkipNonPrimary
        } else {
            Self::ProcessAll
        }
    }

    /// Whether non-primary-language utterances should be skipped.
    #[must_use]
    pub const fn should_skip_non_primary(self) -> bool {
        matches!(self, Self::SkipNonPrimary)
    }
}
