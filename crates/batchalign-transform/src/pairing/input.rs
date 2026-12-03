//! The admission edge: lexical units, the two sides of a pairing, and the
//! binding that makes a pair of one recording.

use std::fmt::Debug;
use std::marker::PhantomData;

/// One lexical unit of a transcript or a recognition: a word, or one Han
/// character for Chinese scripts. Which projection applies is the caller's
/// decision; both sides of a job must use the same one (the book page
/// records the units the rule was qualified on).
///
/// Lowercased at construction, so a transcript and a recognition that differ
/// only in case compare equal, as in the research scorer.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LexicalUnit(String);

/// A lexical unit was empty after lowercasing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a lexical unit cannot be empty")]
pub struct EmptyLexicalUnit;

impl LexicalUnit {
    /// Admit one unit of text, lowercased.
    ///
    /// # Errors
    ///
    /// [`EmptyLexicalUnit`] when the text is empty.
    pub fn new(text: &str) -> Result<Self, EmptyLexicalUnit> {
        match text.to_lowercase() {
            lowered if lowered.is_empty() => Err(EmptyLexicalUnit),
            lowered => Ok(Self(lowered)),
        }
    }

    /// The lowercased unit.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Side marker: the transcript. Uninhabited; it only labels types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Transcript {}

/// Side marker: the recognition. Uninhabited; it only labels types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Recognition {}

/// The lexical units of one side of a pairing, in order, labelled with the
/// recording they belong to: for the transcript, the recording it is paired
/// with; for the recognition, the recording that was recognized.
#[derive(Debug, Clone)]
pub struct Words<Side, R> {
    recording: R,
    units: Vec<LexicalUnit>,
    side: PhantomData<Side>,
}

/// A transcript's units. A later step fills this from Chatter's typed model
/// of the admitted transcript; this module never parses CHAT.
pub type TranscriptWords<R> = Words<Transcript, R>;

/// The units a recognizer heard in one recording.
pub type RecognitionWords<R> = Words<Recognition, R>;

impl<Side, R> Words<Side, R> {
    /// The side's units, in order, labelled with `recording`.
    pub fn new(recording: R, units: Vec<LexicalUnit>) -> Self {
        Self {
            recording,
            units,
            side: PhantomData,
        }
    }

    /// The recording this side is labelled with.
    pub fn recording(&self) -> &R {
        &self.recording
    }

    /// The side's units, in order.
    pub fn units(&self) -> &[LexicalUnit] {
        &self.units
    }
}

/// A transcript and the recognition of the recording it is paired with.
///
/// [`Self::bind`], the only constructor, refuses two sides labelled with
/// different recordings. The label is only as good as where the caller
/// builds each side: the guarantee is strongest when the recognition side is
/// built where the recognition is produced.
#[derive(Debug, Clone)]
pub struct PairingEvidence<R> {
    recording: R,
    transcript: Vec<LexicalUnit>,
    recognition: Vec<LexicalUnit>,
}

/// The transcript and the recognition are labelled with different
/// recordings; both are handed back unchanged.
#[derive(Debug, thiserror::Error)]
#[error("the transcript is paired with {:?} but the recognition is of {:?}", .transcript.recording, .recognition.recording)]
pub struct DifferentRecordings<R: Debug> {
    /// The transcript side, as given.
    pub transcript: TranscriptWords<R>,
    /// The recognition side, as given.
    pub recognition: RecognitionWords<R>,
}

impl<R: PartialEq + Debug> PairingEvidence<R> {
    /// Bind a transcript to the recognition of its own recording.
    ///
    /// # Errors
    ///
    /// [`DifferentRecordings`] when the two sides name different recordings.
    pub fn bind(
        transcript: TranscriptWords<R>,
        recognition: RecognitionWords<R>,
    ) -> Result<Self, DifferentRecordings<R>> {
        match transcript.recording == recognition.recording {
            true => Ok(Self {
                recording: transcript.recording,
                transcript: transcript.units,
                recognition: recognition.units,
            }),
            false => Err(DifferentRecordings {
                transcript,
                recognition,
            }),
        }
    }
}

impl<R> PairingEvidence<R> {
    /// The recording both sides belong to.
    pub fn recording(&self) -> &R {
        &self.recording
    }

    /// The transcript's units, in order.
    pub(super) fn transcript(&self) -> &[LexicalUnit] {
        &self.transcript
    }

    /// The recognition's units, in order.
    pub(super) fn recognition(&self) -> &[LexicalUnit] {
        &self.recognition
    }

    pub(super) fn into_recording(self) -> R {
        self.recording
    }
}
