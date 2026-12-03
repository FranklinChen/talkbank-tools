use talkbank_model::model::{LanguageCode, NonEmptyVec};

use crate::asr_postprocess;

use super::{
    DescribedTiming, ParticipantDesc, TranscriptDescription, TranscriptLanguages, UtteranceBody,
    UtteranceDesc, WordDesc,
};

/// Domain errors from building a `TranscriptDescription`.
///
/// Exposes structured failure information, the offending word's
/// position, text, declared language, and the full
/// `Vec<talkbank_model::ParseError>` from `ChatWordText::try_from_lang`
///, so upstream callers can render diagnostics or branch on failure
/// class without re-parsing a string.
#[derive(Debug, thiserror::Error)]
pub enum TranscriptBuildError {
    /// Explicitly requested diagnostic evidence could not be persisted.
    #[error(transparent)]
    Diagnostic(#[from] AsrDiagnosticError),
    /// Explicit participant names do not cover an observed speaker.
    #[error("no participant code supplied for ASR speaker {0:?}")]
    MissingParticipantCode(asr_postprocess::SpeakerIndex),
    /// No primary language was supplied for word admission.
    #[error("ASR transcript requires a declared primary language")]
    MissingPrimaryLanguage,
    /// A word failed CHAT-legality validation under its utterance's
    /// language. Normalization upstream in `process_raw_asr` should
    /// have rewritten reporter-class tokens (`%`, digit-hyphen compounds)
    /// before this gate; any failure surfacing here is a residual case
    /// the normalizer hasn't been taught yet.
    #[error(
        "word {word_idx} ({word_text:?}) in utterance {utt_idx} \
         (speaker *{speaker_id}:, lang {lang}) failed CHAT validation: {}",
        parse_errors.iter()
            .map(|e| format!("[{}] {}", e.code.as_str(), e.message))
            .collect::<Vec<_>>()
            .join("; ")
    )]
    WordFailedValidation {
        /// Zero-based index of the utterance containing the bad word.
        utt_idx: usize,
        /// Zero-based index of the word within its utterance.
        word_idx: usize,
        /// Speaker code for the enclosing utterance (e.g. `"PAR0"`).
        speaker_id: String,
        /// Original ASR token text (before any attempted normalization).
        word_text: String,
        /// ISO 639-3 language code the word was validated under.
        lang: String,
        /// Structured parse/validation errors from
        /// [`ChatWordText::try_from_lang`].
        parse_errors: Vec<talkbank_model::ParseError>,
    },

    /// A language code supplied to the bridge (transcript-level or
    /// per-utterance) is not a valid CHAT language code. chatter 0.3.x
    /// made [`LanguageCode`] construction fallible; the bridge parses
    /// every code at this boundary so downstream code only sees typed
    /// values. (chatter v0.3.1 re-exports the error type, so the source
    /// is typed.)
    #[error("invalid language code {lang:?}")]
    InvalidLanguageCode {
        /// The offending raw code as supplied by the caller.
        lang: String,
        /// The upstream construction error.
        #[source]
        source: talkbank_model::model::LanguageCodeError,
    },
}

/// Failure to persist explicitly requested ASR diagnostic evidence.
#[derive(Debug, thiserror::Error)]
pub enum AsrDiagnosticError {
    /// The source utterances could not be encoded.
    #[error("could not encode ASR utterance diagnostics: {0}")]
    Encode(#[from] serde_json::Error),
    /// The requested destination could not be written.
    #[error("could not write ASR utterance diagnostics to {path:?}: {source}")]
    Write {
        /// Requested destination, preserved without lossy path conversion.
        path: std::path::PathBuf,
        /// Original filesystem failure.
        #[source]
        source: std::io::Error,
    },
}

fn write_utterance_dump(
    path: &std::path::Path,
    utterances: &[asr_postprocess::Utterance],
) -> Result<(), AsrDiagnosticError> {
    let json = serde_json::to_vec_pretty(utterances)?;
    std::fs::write(path, json).map_err(|source| AsrDiagnosticError::Write {
        path: path.to_owned(),
        source,
    })?;
    tracing::warn!(path = %path.display(), "BA3_DUMP_UTTERANCES wrote post-processed utterances");
    Ok(())
}

#[cfg(test)]
mod diagnostic_tests {
    use super::*;

    #[test]
    fn diagnostic_write_reports_real_filesystem_failure() {
        let path = std::path::Path::new("");
        assert!(
            matches!(write_utterance_dump(path, &[]), Err(AsrDiagnosticError::Write { path: failed, .. }) if failed == path)
        );
    }

    #[test]
    fn diagnostic_write_success_has_readable_bytes() {
        let destination = tempfile::NamedTempFile::new().unwrap();
        write_utterance_dump(destination.path(), &[]).unwrap();
        assert_eq!(std::fs::read(destination.path()).unwrap(), b"[]");
    }
}

/// A word the language gate refused, emitted anyway for human review.
///
/// This type exists because the refusal used to go to `tracing::warn!` and
/// nowhere else. Shape C in the workspace's list, in its commonest disguise: a
/// return type too weak to hold what the stage learned sends the fact to a log
/// line, where it looks handled. `WordDesc` cannot say "this one is unproved",
/// so the fact travels beside the description instead.
///
/// Emitting the token verbatim is a deliberate POLICY for every token whose
/// CHAT form the surface does not determine: the surface is the provider's
/// observation and what it should have been is a human's call, not the
/// pipeline's. Tokens whose form the CHAT manual does determine were written
/// in it upstream (`asr_postprocess::write_word_forms`). Reporting is the
/// other half of the policy.
#[derive(Debug, Clone)]
pub struct LanguageInvalidWord {
    /// Zero-based index of the utterance the word is in.
    pub utt_idx: usize,
    /// Zero-based index of the word within its utterance.
    pub word_idx: usize,
    /// Speaker code for the enclosing utterance (e.g. `"PAR1"`).
    pub speaker_id: String,
    /// The provider's surface, verbatim, exactly as emitted.
    pub text: String,
    /// ISO 639-3 language the word was judged under.
    pub lang: String,
    /// Why the language gate refused it (E220 digits, E241 reserved
    /// untranscribed marker, and anything else `Word::validate` reports).
    pub parse_errors: Vec<talkbank_model::ParseError>,
}

/// A transcript description together with every word that reached it unproved.
///
/// `#[must_use]`, and the two fields are deliberately not collapsed into one:
/// a caller that wants only the description has to say so, in a line a reader
/// can see, rather than by never being offered the rest.
#[must_use]
#[derive(Debug, Clone)]
pub struct AsrTranscript {
    /// The pre-serialization transcript, ready for `build_chat`.
    pub description: TranscriptDescription,
    /// Words emitted despite failing language-level validation, in emission
    /// order. Empty means every word carried a full language-level proof.
    pub language_invalid: Vec<LanguageInvalidWord>,
}

struct NamedAsrUtterance<'a> {
    utterance: &'a asr_postprocess::Utterance,
    speaker_id: String,
}

/// Speaker names bound to their immutable source utterances. Numbered naming
/// allocates only for observed utterances, never for a requested count or the
/// largest numeric speaker label. Explicit names must cover every speaker.
/// The source is nonempty: post-processing refuses an empty recognition
/// where it is formed, and the proof travels here, so naming has no
/// emptiness left to check.
pub struct NamedAsrUtterances<'a> {
    source: &'a [asr_postprocess::Utterance],
    named: NonEmptyVec<NamedAsrUtterance<'a>>,
}

impl<'a> NamedAsrUtterances<'a> {
    /// Assign neutral PAR codes while preserving provider speaker indices.
    #[must_use]
    pub fn numbered(source: &'a NonEmptyVec<asr_postprocess::Utterance>) -> Self {
        let name = |utterance: &'a asr_postprocess::Utterance| NamedAsrUtterance {
            utterance,
            speaker_id: format!("PAR{}", utterance.speaker.as_usize()),
        };
        Self {
            source: source.as_slice(),
            named: NonEmptyVec::new(name(source.first()), source.rest().iter().map(name)),
        }
    }

    /// Admit explicit codes for this source; missing codes are not invented.
    pub fn with_participant_ids(
        source: &'a NonEmptyVec<asr_postprocess::Utterance>,
        ids: &[String],
    ) -> Result<Self, TranscriptBuildError> {
        let name = |utterance: &'a asr_postprocess::Utterance| -> Result<_, TranscriptBuildError> {
            let speaker_id = ids
                .get(utterance.speaker.as_usize())
                .ok_or(TranscriptBuildError::MissingParticipantCode(
                    utterance.speaker,
                ))?
                .clone();
            Ok(NamedAsrUtterance {
                utterance,
                speaker_id,
            })
        };
        let named = NonEmptyVec::try_new(name(source.first())?, source.rest().iter().map(name))?;
        Ok(Self {
            source: source.as_slice(),
            named,
        })
    }

    /// Build from the exact utterances admitted with these names.
    pub fn into_transcript(
        self,
        langs: &[String],
        media_name: Option<talkbank_model::model::MediaFilename>,
        write_wor: bool,
    ) -> Result<AsrTranscript, TranscriptBuildError> {
        build_named_asr_transcript(self, langs, media_name, write_wor)
    }
}

/// Convert post-processed ASR utterances into a pre-serialization
/// `TranscriptDescription`.
///
/// Each word's text is validated at construction via
/// [`ChatWordText::try_from_lang`][try_lang] under the utterance's declared
/// language (or the required primary language). Fails
/// with [`TranscriptBuildError`] at the first offending word. This is
/// the "loud guard" half of strategy 4c: normalization runs upstream
/// in `process_raw_asr`'s stages; this gate is the belt after the
/// braces.
///
/// A word that is structurally legal but fails the LANGUAGE-level rules is
/// still emitted verbatim, deliberately, and is now also returned in
/// [`AsrTranscript::language_invalid`] so a caller can act on it.
///
/// [try_lang]: asr_postprocess::ChatWordText::try_from_lang
pub fn transcript_from_asr_utterances(
    utterances: &NonEmptyVec<asr_postprocess::Utterance>,
    participant_ids: &[String],
    langs: &[String],
    media_name: Option<talkbank_model::model::MediaFilename>,
    write_wor: bool,
) -> Result<AsrTranscript, TranscriptBuildError> {
    NamedAsrUtterances::with_participant_ids(utterances, participant_ids)?
        .into_transcript(langs, media_name, write_wor)
}

fn build_named_asr_transcript(
    input: NamedAsrUtterances<'_>,
    langs: &[String],
    media_name: Option<talkbank_model::model::MediaFilename>,
    write_wor: bool,
) -> Result<AsrTranscript, TranscriptBuildError> {
    let utterances = input.source;
    if let Some(path) = std::env::var_os("BA3_DUMP_UTTERANCES") {
        write_utterance_dump(std::path::Path::new(&path), utterances)?;
    }

    // Every language parsed once, here: the description carries the typed
    // list, so assembly neither defaults nor re-parses one.
    let languages = TranscriptLanguages::parse(langs)?;
    // The utterances arrived nonempty, so the participants they name are
    // too, and `build_chat` has neither emptiness left to check.
    let named = input.named;
    let participants = build_asr_participants(&named);

    let mut language_invalid: Vec<LanguageInvalidWord> = Vec::new();
    let mut utt_idx = 0usize;
    let utterance_descs =
        named.try_map(|named| -> Result<UtteranceDesc, TranscriptBuildError> {
            let this_idx = utt_idx;
            utt_idx += 1;
            let utterance = named.utterance;
            let speaker_id = named.speaker_id;
            // The utterance's own language, parsed once and carried typed; its
            // words are judged under it, or under the primary when it has none.
            let declared_lang = utterance
                .lang
                .as_deref()
                .map(|raw| {
                    LanguageCode::new(raw).map_err(|source| {
                        TranscriptBuildError::InvalidLanguageCode {
                            lang: raw.to_string(),
                            source,
                        }
                    })
                })
                .transpose()?;
            let utterance_lang = declared_lang.as_ref().unwrap_or(languages.primary());

            let mut words = Vec::with_capacity(utterance.words.len());
            for (word_idx, word) in utterance.words.iter().enumerate() {
                let admitted =
                    validate_asr_word(word, &speaker_id, utterance_lang, this_idx, word_idx)?;
                // Exhaustive: a future admission outcome must state what the
                // caller owes it rather than falling through this match.
                match admitted {
                    WordAdmission::LanguageProved(desc) => words.push(desc),
                    WordAdmission::StructuralOnly { desc, refusal } => {
                        words.push(desc);
                        language_invalid.push(refusal);
                    }
                }
            }

            Ok(UtteranceDesc {
                speaker: super::UtteranceSpeaker::from_asr(speaker_id, utterance.speaker),
                // Word-level utterances take their span from their words, and
                // their end travels as the field it is.
                body: UtteranceBody::Words {
                    words,
                    end: utterance.end.clone(),
                },
                lang: declared_lang,
                dropped_tokens: utterance.dropped_tokens.clone(),
                seam_ambiguities: utterance.seam_ambiguities.clone(),
            })
        })?;

    Ok(AsrTranscript {
        description: TranscriptDescription {
            langs: languages,
            participants,
            // Every recording is stated as audio; taking the type from the
            // media probe is owed (consumer audit B33).
            media: media_name.map(|name| super::TranscriptMedia {
                name,
                media_type: talkbank_model::model::KnownMediaType::Audio,
            }),
            utterances: utterance_descs,
            write_wor,
        },
        language_invalid,
    })
}

/// One participant per observed speaker, in speaker-index order. Nonempty
/// because the utterances are; a transcript has a handful of speakers, so
/// the membership scan over them is cheap.
fn build_asr_participants(
    utterances: &NonEmptyVec<NamedAsrUtterance<'_>>,
) -> NonEmptyVec<ParticipantDesc> {
    let first = utterances.first();
    let mut speakers = NonEmptyVec::new((first.utterance.speaker, first.speaker_id.as_str()), []);
    for named in utterances.rest() {
        let speaker = named.utterance.speaker;
        if !speakers.iter().any(|(seen, _)| *seen == speaker) {
            speakers.push((speaker, named.speaker_id.as_str()));
        }
    }
    speakers.as_mut_slice().sort_by_key(|(speaker, _)| *speaker);
    speakers.map(|(_, id)| asr_participant(id))
}

/// An ASR participant. ASR knows nothing of roles. Every production code is
/// `PAR{n}`, and a role guessed from a code's letters would be a fabricated
/// fact, so every ASR participant is a Participant.
fn asr_participant(id: &str) -> ParticipantDesc {
    ParticipantDesc {
        id: id.to_owned(),
        name: None,
        role: talkbank_model::model::StandardRole::Participant,
        corpus: String::new(),
    }
}

/// How much proof one ASR token carries into the transcript.
///
/// Two admissions, and they are NOT the same value: the first is a word the
/// language rules accept, the second is a word they refuse that we emit
/// anyway. Before 2026-09-03 both arrived at the caller as a bare
/// `ChatWordText` and the difference lived only in a log line, which is why
/// two invalid tokens could reach a corpus with nothing recording that the
/// gate had already caught them.
enum WordAdmission {
    /// Passed [`ChatWordText::try_from_lang`][try_lang] under the utterance's
    /// language: structurally a word AND legal in that language.
    ///
    /// [try_lang]: asr_postprocess::ChatWordText::try_from_lang
    LanguageProved(WordDesc),
    /// Parses as a word but breaks a language-level rule (E220 digits, E241
    /// reserved untranscribed marker, ...). Emitted verbatim by policy, with
    /// the refusal attached so the caller has to decide what to do about it.
    StructuralOnly {
        /// The word as it will be emitted: the provider's surface, unchanged.
        desc: WordDesc,
        /// What the language gate refused, and why.
        refusal: LanguageInvalidWord,
    },
}

fn validate_asr_word(
    word: &asr_postprocess::AsrWord,
    speaker_id: &str,
    utterance_lang: &LanguageCode,
    utt_idx: usize,
    word_idx: usize,
) -> Result<WordAdmission, TranscriptBuildError> {
    // The word's bounds are admitted here, once: a positive interval or an
    // untimed word with its cause. Nothing downstream sees the two numbers.
    let timing = DescribedTiming::admit_millis(word.start_ms, word.end_ms);
    let describe = |text: asr_postprocess::ChatWordText| WordDesc {
        text,
        timing,
        kind: word.kind,
        ancestry: word.ancestry.clone(),
    };

    let lang_errors =
        match asr_postprocess::ChatWordText::try_from_lang(word.text.as_str(), utterance_lang) {
            Ok(text) => return Ok(WordAdmission::LanguageProved(describe(text))),
            Err(lang_errors) => lang_errors,
        };

    // Structural legality is a genuinely weaker claim, so it produces a
    // genuinely different admission rather than the same `ChatWordText` the
    // proved path returns.
    match asr_postprocess::ChatWordText::try_from(word.text.as_str()) {
        Ok(structural) => {
            // Logged AND returned. Narration for whoever is watching the run
            // is fine; it stopped being the only record of the fact.
            tracing::warn!(
                utt_idx,
                word_idx,
                speaker_id = %speaker_id,
                word_text = %word.text.as_str(),
                lang = %utterance_lang.as_str(),
                lang_errors = ?lang_errors,
                "ASR token fails language-level validation \
                 (structurally legal CHAT); emitting verbatim \
                 for downstream validator + CHECK to surface",
            );
            Ok(WordAdmission::StructuralOnly {
                desc: describe(structural),
                refusal: LanguageInvalidWord {
                    utt_idx,
                    word_idx,
                    speaker_id: speaker_id.to_owned(),
                    text: word.text.as_str().to_owned(),
                    lang: utterance_lang.as_str().to_owned(),
                    parse_errors: lang_errors,
                },
            })
        }
        Err(parse_errors) => Err(TranscriptBuildError::WordFailedValidation {
            utt_idx,
            word_idx,
            speaker_id: speaker_id.to_owned(),
            word_text: word.text.as_str().to_owned(),
            lang: utterance_lang.as_str().to_owned(),
            parse_errors,
        }),
    }
}
