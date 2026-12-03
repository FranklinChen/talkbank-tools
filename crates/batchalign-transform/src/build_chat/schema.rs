use talkbank_model::model::{
    DeclaredLanguages, DeclaredLanguagesRef, KnownMediaType, LanguageCode,
    LanguageDeclarationError, MediaFilename, MediaHeader, NonEmptyVec, StandardRole,
};

use crate::asr_postprocess;

use super::TranscriptBuildError;

/// Structured description of a transcript to be assembled into CHAT format.
///
/// Built in Rust (the ASR bridge, `NamedAsrUtterances::into_transcript`) and
/// read by [`super::build_chat`]. There is no deserializer: every field is a
/// proof built where its value is born (languages parsed, words parsed).
#[derive(Debug, Clone)]
pub struct TranscriptDescription {
    /// The transcript's languages, primary first: never empty.
    pub langs: TranscriptLanguages,
    /// Participant entries; CHAT requires at least one, and the type holds
    /// at least one.
    pub participants: NonEmptyVec<ParticipantDesc>,
    /// The recording `@Media` names, if any: its name and type together.
    pub media: Option<TranscriptMedia>,
    /// Utterances to include in the transcript; at least one, so a document
    /// of headers alone cannot be described.
    pub utterances: NonEmptyVec<UtteranceDesc>,
    /// Whether to generate `%wor` tiers when word-level timing is available.
    ///
    /// BA2 parity: transcribe omits `%wor` unless explicitly requested via
    /// `--wor`.
    pub write_wor: bool,
}

/// A transcript's languages, primary first, each a parsed CHAT code, and
/// never none: parsed once, where the raw codes enter
/// ([`Self::parse`]), so nothing downstream defaults, re-parses or checks
/// for emptiness.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptLanguages(DeclaredLanguages);

impl TranscriptLanguages {
    /// Parse raw ISO 639-3 codes, primary first.
    ///
    /// # Errors
    ///
    /// No code at all ([`TranscriptBuildError::MissingPrimaryLanguage`]), or
    /// one that is not a CHAT language code
    /// ([`TranscriptBuildError::InvalidLanguageCode`]).
    pub fn parse(raw: &[String]) -> Result<Self, TranscriptBuildError> {
        let codes = raw
            .iter()
            .map(|code| {
                LanguageCode::new(code).map_err(|source| {
                    TranscriptBuildError::InvalidLanguageCode {
                        lang: code.clone(),
                        source,
                    }
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Chatter's declaration refuses only emptiness for an owned list.
        DeclaredLanguages::new(codes)
            .map(Self)
            .map_err(|refusal| match refusal {
                LanguageDeclarationError::Empty
                | LanguageDeclarationError::Absent
                | LanguageDeclarationError::Rejected
                | LanguageDeclarationError::Repeated => {
                    TranscriptBuildError::MissingPrimaryLanguage
                }
            })
    }

    /// The primary language: `@ID` headers carry it, and it is the language
    /// in force for an utterance without a precode.
    #[must_use]
    pub fn primary(&self) -> &LanguageCode {
        self.0.as_ref().primary()
    }

    /// The declaration as Chatter reads it: the source of the membership
    /// proof that the one utterance-language writer takes.
    #[must_use]
    pub fn declared(&self) -> DeclaredLanguagesRef<'_> {
        self.0.as_ref()
    }

    /// Every language, primary first, as `@Languages` lists them.
    #[must_use]
    pub fn all(&self) -> Vec<LanguageCode> {
        self.0.iter().cloned().collect()
    }
}

/// The recording a transcript names in `@Media`.
///
/// The name and the type exist only together, so a type cannot be stated
/// without a name. The type is CHAT's closed set, so the builder has no
/// unrecognized spelling to default; it once read a string as `audio` when
/// absent or unrecognized. The ASR bridge states `audio` for every
/// recording until the media probe supplies the type. There is no status:
/// no producer states one, and the builder writes none.
#[derive(Debug, Clone)]
pub struct TranscriptMedia {
    /// The media's name as `@Media` writes it (the file stem), parsed where
    /// the name is born, before any recognition is paid for.
    pub name: MediaFilename,
    /// `audio` or `video`.
    pub media_type: KnownMediaType,
}

impl TranscriptMedia {
    /// The `@Media` header this recording writes.
    #[must_use]
    pub fn header(&self) -> MediaHeader {
        MediaHeader::new(self.name.clone(), self.media_type.into())
    }
}

/// A participant in the transcript.
#[derive(Debug, Clone)]
pub struct ParticipantDesc {
    /// Speaker code (e.g. `"PAR"`, `"INV"`, `"CHI"`).
    pub id: String,
    /// Participant name for `@Participants` header. `None` omits the name
    /// field (output: `CODE Role`). `Some(name)` adds it (output: `CODE Name Role`).
    /// The model's one-word name, admitted where the name is first known.
    pub name: Option<talkbank_model::model::ParticipantName>,
    /// Participant role, from CHAT's closed vocabulary, so the builder cannot
    /// write a role validation refuses (E532).
    pub role: StandardRole,
    /// Corpus name for `@ID` header. Empty string if unknown.
    pub corpus: String,
}

/// A CHAT speaker code with its producer index when selected by the ASR bridge.
#[derive(Debug, Clone)]
pub struct UtteranceSpeaker {
    code: String,
    source: Option<asr_postprocess::SpeakerIndex>,
}

impl UtteranceSpeaker {
    pub(super) fn from_asr(code: String, source: asr_postprocess::SpeakerIndex) -> Self {
        Self {
            code,
            source: Some(source),
        }
    }

    /// The code selected for the written CHAT main tier.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.code
    }

    pub(super) const fn source(&self) -> Option<asr_postprocess::SpeakerIndex> {
        self.source
    }
}

impl From<&str> for UtteranceSpeaker {
    fn from(code: &str) -> Self {
        Self {
            code: code.to_owned(),
            source: None,
        }
    }
}

/// An utterance in the transcript.
#[derive(Debug, Clone)]
pub struct UtteranceDesc {
    /// Speaker code for this utterance.
    pub speaker: UtteranceSpeaker,
    /// What the utterance is made of.
    pub body: UtteranceBody,
    /// Detected language for this utterance, parsed. It must be declared in
    /// [`TranscriptDescription::langs`]; a language other than the primary
    /// is written as a `[- lang]` precode, and the primary needs none.
    pub lang: Option<LanguageCode>,
    /// Recognizer tokens the utterance lost to CHAT legality, each written as
    /// a `%com` tier on its line, or as an `@Comment` in the utterance's
    /// place when it kept no word to write a line from.
    pub dropped_tokens: Vec<asr_postprocess::DroppedAsrToken>,
    /// Repetitions at a Whisper window seam whose kept copy is in this
    /// utterance, each written as a `%com` tier on its line.
    pub seam_ambiguities: Vec<asr_postprocess::SeamAmbiguity>,
}

impl UtteranceDesc {
    /// Every comment this utterance carries, in writing order: lost tokens,
    /// then seams. The same list [`asr_postprocess::Utterance::comment_texts`]
    /// gives, built from the same records.
    pub fn comment_texts(&self) -> Vec<String> {
        self.dropped_tokens
            .iter()
            .map(asr_postprocess::DroppedAsrToken::comment_text)
            .chain(
                self.seam_ambiguities
                    .iter()
                    .map(asr_postprocess::SeamAmbiguity::comment_text),
            )
            .collect()
    }
}

/// An utterance's content: word-level tokens with how the utterance ends, or
/// a CHAT utterance line.
#[derive(Debug, Clone)]
pub enum UtteranceBody {
    /// Word-level tokens with per-word timing, and the utterance's end. The
    /// end is a field, never a word: the builder writes its terminator from
    /// it, and every token in `words` is content.
    Words {
        /// The content words.
        words: Vec<WordDesc>,
        /// How the utterance ends.
        end: asr_postprocess::UtteranceEnd,
    },
    /// A full utterance line (its terminator included), parsed via
    /// tree-sitter, with utterance-level timing.
    ///
    /// For callers who pass pre-formatted CHAT text rather than word
    /// tokens. Unused by the ASR pipeline (which always provides words).
    Text {
        /// The utterance's CHAT text.
        text: String,
        /// Utterance-level timing, admitted where it is described.
        timing: DescribedTiming,
    },
}

/// A single word token with optional timing.
#[derive(Debug, Clone)]
pub struct WordDesc {
    /// The token, parsed when it was admitted.
    pub text: asr_postprocess::ChatWordText,
    /// The word's timing, admitted where it is described.
    pub timing: DescribedTiming,
    /// What role this word plays (regular, retrace, etc.).
    pub kind: asr_postprocess::WordKind,
    /// Prepared token correspondence carried from the ASR bridge.
    pub ancestry: asr_postprocess::PreparedTokenAncestry,
}

/// A described word's or utterance's timing, as the builder may use it: a
/// positive interval, or none with a named cause.
///
/// The description types carry this proof instead of two optional numbers, so
/// a generated bullet can only be built from a positive interval
/// ([`asr_postprocess::PositiveInterval::bullet`]). A zero-width, inverted or
/// out-of-range pair is admitted as untimed with its cause, never as a
/// bullet; the word itself is kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescribedTiming {
    /// The described bounds enclose a positive duration.
    Positive(asr_postprocess::PositiveInterval),
    /// No usable timing, and why.
    Untimed(asr_postprocess::UntimedCause),
}

impl DescribedTiming {
    /// Admit optional millisecond bounds, as the post-processing word type
    /// stores them. Inadmissible bounds are untimed with their cause.
    #[must_use]
    pub fn admit_millis(start_ms: Option<i64>, end_ms: Option<i64>) -> Self {
        match asr_postprocess::WordTiming::from_millis(start_ms, end_ms) {
            Ok(timing) => Self::of(timing),
            Err(_) => Self::Untimed(asr_postprocess::UntimedCause::RefusedByAdmission),
        }
    }

    /// The description of an admitted ASR word timing.
    #[must_use]
    pub fn of(timing: asr_postprocess::WordTiming) -> Self {
        match timing.positive() {
            Ok(interval) => Self::Positive(interval),
            Err(cause) => Self::Untimed(cause),
        }
    }

    /// The positive interval, when there is one.
    #[must_use]
    pub const fn positive(self) -> Option<asr_postprocess::PositiveInterval> {
        match self {
            Self::Positive(interval) => Some(interval),
            Self::Untimed(_) => None,
        }
    }
}
