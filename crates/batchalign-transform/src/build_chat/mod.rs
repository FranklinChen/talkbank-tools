//! Build a CHAT file from a structured transcript description.
//!
//! This module constructs a [`ChatFile`] AST from a typed
//! [`TranscriptDescription`] (the Rust server's transcribe orchestrator
//! builds one from ASR utterances).
//!
//! The implementation is split by responsibility so contributors can find the
//! ASR bridge, header synthesis, and utterance assembly logic without paging
//! through the full end-to-end pipeline in one file.
//!
//! # Entry point
//!
//! - [`build_chat`]: takes a typed [`TranscriptDescription`]. Its languages
//!   ([`TranscriptLanguages`]) and words (`ChatWordText`) were parsed where
//!   they were built, so assembly parses neither again.
//!
//! # Convenience
//!
//! - [`transcript_from_asr_utterances`]: converts post-processed ASR
//!   utterances into a `TranscriptDescription` for CHAT assembly.

mod bridge;
mod headers;
mod schema;
#[cfg(test)]
mod tests;
mod utterances;

use talkbank_model::model::{ChatFile, Header, Line};

pub use bridge::{
    AsrDiagnosticError, AsrTranscript, LanguageInvalidWord, NamedAsrUtterances,
    TranscriptBuildError, transcript_from_asr_utterances,
};
pub use schema::{
    DescribedTiming, ParticipantDesc, TranscriptDescription, TranscriptLanguages, TranscriptMedia,
    UtteranceBody, UtteranceDesc, UtteranceSpeaker, WordDesc,
};
pub use utterances::tag_marker_separator;

use headers::build_header_lines;
use utterances::build_utterance_lines;

/// Why building a CHAT file from a [`TranscriptDescription`] failed.
///
/// These failure modes were previously flattened into `String`, which is the
/// primitive obsession rule 6 bans: a caller could not tell an unusable media
/// name (operator input, fixable) from a parser init failure (environment,
/// not fixable) without matching on prose. `chatter`'s equivalent builder has
/// carried a typed error since v0.9.0; this is the same shape.
#[derive(Debug, thiserror::Error)]
pub enum BuildChatError {
    /// CHAT requires at least one participant.
    #[error("at least one participant is required")]
    NoParticipants,

    /// The tree-sitter parser could not be created.
    #[error("failed to create parser: {0}")]
    ParserInit(String),

    /// A dropped-token comment rendered as blank text, which an `@Comment`
    /// refuses. Unreachable by construction (the renderer always writes
    /// words), carried as the model's refusal rather than unwrapped.
    #[error("a dropped-token comment rendered blank")]
    BlankComment,

    /// A record's comment could not be written as a `%com` tier: its text
    /// holds structural CHAT syntax (a line break or a media delimiter),
    /// carried as the model's refusal rather than unwrapped.
    #[error("comment {comment:?} cannot be written as a %com tier: {reason}")]
    UnwritableComment {
        /// The rendered comment the model refused.
        comment: String,
        /// Why the model refused it.
        reason: talkbank_model::model::InvalidBulletText,
    },

    /// An utterance body could not be parsed as CHAT.
    #[error("failed to parse utterance for speaker {speaker}: {message}")]
    Utterance {
        /// The speaker whose line failed.
        speaker: String,
        /// The parser's account.
        message: String,
    },

    /// The description carried no utterances at all.
    ///
    /// A CHAT document of headers and nothing else is not a transcript of
    /// anything, and it is indistinguishable from a transcript of a silent
    /// recording. Whatever produced no utterances has to say so; assembling
    /// the empty sequence into a plausible-looking file is how a run that
    /// recognized nothing was delivered as a success.
    #[error("a transcript needs at least one utterance, and this description carried none")]
    NoUtterances,

    /// Every described utterance reduced to no CHAT content.
    ///
    /// Distinct from [`NoUtterances`] because the emptiness was produced
    /// HERE rather than upstream: words arrived and none of them was content.
    /// The shape that does this is a transcript whose every token is a
    /// terminator or a separator, which is what a Cantonese engine returns
    /// when it recognizes only punctuation.
    ///
    /// [`NoUtterances`]: BuildChatError::NoUtterances
    #[error(
        "none of the {described} described utterance(s) produced any CHAT content: \
         every one held only terminators, separators or empty text"
    )]
    NoUtteranceSurvivedBuild {
        /// How many utterances the description carried.
        described: usize,
    },

    /// An utterance's language is not one the transcript declares, so no
    /// `[- code]` precode can be written for it (CHAT refuses an undeclared
    /// one). The producer tags only declared languages; this names a
    /// producer that did not.
    #[error(
        "utterance {utterance} ({speaker}) is tagged {code}, which @Languages does not declare"
    )]
    UndeclaredUtteranceLanguage {
        /// The utterance's position among the described ones, from 1.
        utterance: usize,
        /// The utterance's speaker.
        speaker: String,
        /// The undeclared code.
        code: talkbank_model::model::LanguageCode,
    },
}

/// A built CHAT file, with every utterance whose terminator the description's
/// producer synthesized: CHAT has no notation for a terminator nobody heard,
/// so this list is where the difference survives.
///
/// `#[must_use]`: a caller that wants only the file says so, in a line a
/// reader can see ([`Self::into_file`]).
#[must_use]
#[derive(Debug)]
pub struct BuiltChat {
    /// The CHAT file.
    pub file: ChatFile,
    /// The utterances written with a synthesized terminator, in order.
    pub synthesized_ends: Vec<SynthesizedEnd>,
    /// Source mappings owned by the word emitter.
    pub ancestry: EmittedWordAncestry,
}

impl BuiltChat {
    /// The file alone, the synthesized ends deliberately set aside.
    #[must_use]
    pub fn into_file(self) -> ChatFile {
        self.file
    }
}

/// The emitter's mapping from in-memory word IDs to their producer evidence.
/// CHAT serialization does not include these IDs; consumers get coordinates
/// in the final main tiers instead.
#[derive(Debug, Default)]
pub struct EmittedWordAncestry(Vec<EmittedWordSource>);

/// Producer evidence for a surviving word, carried through later CHAT transforms.
#[derive(Debug)]
pub struct EmittedWordSource {
    tokens: crate::asr_postprocess::PreparedTokenAncestry,
    speaker: Option<crate::asr_postprocess::SpeakerIndex>,
}

impl EmittedWordSource {
    /// The original prepared token addresses.
    #[must_use]
    pub fn tokens(&self) -> &[crate::asr_postprocess::PreparedTokenAddress] {
        self.tokens.sources()
    }

    /// The actual producer speaker index used when assembling this word's tier.
    #[must_use]
    pub const fn speaker(&self) -> Option<crate::asr_postprocess::SpeakerIndex> {
        self.speaker
    }
}

impl EmittedWordAncestry {
    /// Look up the evidence for this exact emitted word, including after a
    /// transform has moved it to a different utterance.
    #[must_use]
    pub fn get(&self, word: &talkbank_model::model::Word) -> Option<&EmittedWordSource> {
        word.word_id
            .as_deref()
            .and_then(|id| id.strip_prefix("ba3-transcribe:"))
            .and_then(|ordinal| ordinal.parse::<usize>().ok())
            .and_then(|ordinal| self.0.get(ordinal))
    }
}

/// An utterance written with a terminator this pipeline added, not one its
/// source observed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthesizedEnd {
    /// Its position among the file's utterances, counting from 1.
    pub utterance: usize,
    /// Its speaker code (e.g. `"PAR1"`).
    pub speaker: String,
}

/// Build a CHAT file from a typed transcript description: the last
/// transition of transcript assembly. ASR utterances are named
/// (`NamedAsrUtterances`), admitted into a description whose languages and
/// words are parsed (`into_transcript`), and the description is consumed
/// here into the built file, so a description is built from once and never
/// re-checked.
pub fn build_chat(desc: TranscriptDescription) -> Result<BuiltChat, BuildChatError> {
    let desc = &desc;
    // An empty transcript before participants: a description with no
    // utterance also names no speaker (the ASR bridge lists only speakers it
    // observed), and "no participants" would hide what produced nothing.
    // The languages were parsed where the description was built.
    let parser = talkbank_parser::TreeSitterParser::new()
        .map_err(|e| BuildChatError::ParserInit(e.to_string()))?;
    if desc.utterances.is_empty() {
        return Err(BuildChatError::NoUtterances);
    }
    if desc.participants.is_empty() {
        return Err(BuildChatError::NoParticipants);
    }
    let mut lines = build_header_lines(desc)?;
    let utterances::BuiltUtterances {
        lines: utterances,
        synthesized_ends,
        ancestry,
    } = build_utterance_lines(desc, &parser)?;
    // The built LINES are what decides, not the described utterances: a
    // description can carry words that all reduce to nothing, and it is the
    // absence of an utterance line that makes the output an empty transcript.
    if utterances.is_empty() {
        return Err(BuildChatError::NoUtteranceSurvivedBuild {
            described: desc.utterances.len(),
        });
    }
    lines.extend(utterances);
    lines.push(Line::header(
        talkbank_model::Location::Unlocated,
        Header::End,
    ));

    Ok(BuiltChat {
        file: ChatFile::new(lines),
        synthesized_ends,
        ancestry,
    })
}
