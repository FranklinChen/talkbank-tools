//! What a job will send to paid services, as the server counted it before any
//! file's work started.
//!
//! A job whose engines include a hosted, billed service (Rev.AI, Tencent,
//! Aliyun, pyannoteAI, Google Translate) carries a [`PaidWorkNotice`] on its
//! [`crate::api::JobInfo`]. The server writes [`PaidWorkNotice::Counting`]
//! while its pre-pass walks the pending files, then
//! [`PaidWorkNotice::Counted`] once every file has been examined, before the
//! first file's work starts. The CLI prints the counted notice once and the
//! run continues without asking. A job whose engines are all local carries
//! no notice.
//!
//! The types say what was established and how, so a reader can never take a
//! guess for a count: a stage whose saved results were looked up is
//! [`RecordingBilling::Checked`] and states how many are saved; a stage with
//! a cache this build does not look up is
//! [`RecordingBilling::SavedNotChecked`], which carries no saved count at
//! all, rather than a zero that would read as "none saved".

use serde::{Deserialize, Serialize};

use crate::api::DurationMs;

/// The paid-work notice of one job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum PaidWorkNotice {
    /// The server is examining the pending files. Shown as progress, so a
    /// long pre-pass is not silent.
    Counting(CountingProgress),
    /// Every pending file was examined. One note per paid stage.
    Counted {
        /// The stages, never empty.
        stages: PaidStageNotes,
    },
}

/// How far the pre-pass has got: `examined` of `files`. Its `Display` is
/// the one progress wording, read by the line display and the TUI alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
pub struct CountingProgress {
    /// Files examined so far.
    pub examined: u64,
    /// Pending files the pre-pass will examine. Wide enough for any list
    /// held in memory, so it is converted from a length without a fallback.
    pub files: u64,
}

impl std::fmt::Display for CountingProgress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "counting paid work {}/{}", self.examined, self.files)
    }
}

/// The notes of a counted job: at least one, since a job with no paid stage
/// carries no notice at all.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
#[serde(try_from = "Vec<PaidStageNote>", into = "Vec<PaidStageNote>")]
#[cfg_attr(feature = "server", schema(value_type = Vec<PaidStageNote>))]
pub struct PaidStageNotes(Vec<PaidStageNote>);

impl PaidStageNotes {
    /// The notes, given the first: the only constructor, so the list is
    /// never empty.
    #[must_use]
    pub fn new(first: PaidStageNote, rest: impl IntoIterator<Item = PaidStageNote>) -> Self {
        Self(std::iter::once(first).chain(rest).collect())
    }

    /// A job with one paid stage.
    #[must_use]
    pub fn one(note: PaidStageNote) -> Self {
        Self(vec![note])
    }

    /// Each stage's note, in the order the job runs them.
    pub fn iter(&self) -> impl Iterator<Item = &PaidStageNote> {
        self.0.iter()
    }
}

/// A notice that names no stage, read off the wire.
#[derive(Debug, thiserror::Error)]
#[error("a counted paid-work notice names at least one stage")]
pub struct EmptyPaidStageNotes;

impl TryFrom<Vec<PaidStageNote>> for PaidStageNotes {
    type Error = EmptyPaidStageNotes;

    fn try_from(notes: Vec<PaidStageNote>) -> Result<Self, Self::Error> {
        if notes.is_empty() {
            return Err(EmptyPaidStageNotes);
        }
        Ok(Self(notes))
    }
}

impl From<PaidStageNotes> for Vec<PaidStageNote> {
    fn from(notes: PaidStageNotes) -> Self {
        notes.0
    }
}

/// One paid stage: the service, and what it will be sent.
///
/// Audio services take recordings and translation services take text, so the
/// two are separate variants and a translation service cannot be paired with
/// a recording count, nor the reverse.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PaidStageNote {
    /// Recordings sent for recognition, timing recovery or speaker
    /// separation.
    Audio {
        /// The service that receives the audio.
        service: AudioService,
        /// How many recordings, how much audio, and how that was decided.
        recordings: RecordingsNote,
    },
    /// Utterance text sent for translation.
    Text {
        /// The service that receives the text.
        service: TranslationService,
        /// How much text.
        text: TextNote,
    },
}

/// A hosted service that receives audio and bills for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
#[serde(tag = "name", rename_all = "snake_case")]
pub enum AudioService {
    /// Rev.AI speech recognition (transcription and timing recovery alike).
    RevAi,
    /// Tencent recording recognition, billed from the resource pack of the
    /// engine the account chose.
    Tencent {
        /// The account's engine, which names the pack.
        pack: TencentPack,
    },
    /// Aliyun speech recognition.
    Aliyun,
    /// pyannoteAI speaker diarization.
    PyannoteAi,
}

/// Which Tencent resource pack a recognition request draws on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TencentPack {
    /// The engine the account chose, whose tier is the pack billed.
    Engine {
        /// The `EngineModelType`, as Tencent's console names it.
        #[cfg_attr(feature = "server", schema(value_type = String))]
        engine: crate::model_manifest::TencentEngine,
    },
    /// The server's account names no usable engine, so every Tencent request
    /// of the job is refused before it is sent.
    NotConfigured,
}

/// A hosted service that receives text and bills for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
#[serde(rename_all = "snake_case")]
pub enum TranslationService {
    /// Google Translate.
    Google,
    /// Tencent machine translation.
    Tencent,
    /// Aliyun machine translation.
    Aliyun,
}

/// The recordings one audio stage reaches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
pub struct RecordingsNote {
    /// How the recordings that can be sent will be billed.
    pub billing: RecordingBilling,
    /// Recordings the stage would reach but cannot send: not found, not
    /// convertible, or of unmeasurable length where the stage needs the
    /// length. Their files fail before any request is made.
    pub unavailable: u32,
}

/// How a stage's sendable recordings will be billed, and how that was
/// established. Each variant carries exactly the counts its method can know.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum RecordingBilling {
    /// Each recording's saved result was looked up, read only, as the run
    /// will look it up.
    ///
    /// The recordings sent are `whole + in_part`, held as the two parts so
    /// "more sent in part than sent" cannot be written.
    Checked {
        /// Recordings that will be sent whole.
        whole: u32,
        /// Recordings that will send only their untimed stretches.
        in_part: u32,
        /// Recordings whose result is already saved: they cost nothing.
        saved: u32,
        /// The audio that will be sent: the whole recording, or only its
        /// unsaved untimed stretches for a recording recovered in windows.
        sent_audio: AudioLength,
    },
    /// Rev.AI timing recovery: each recording's saved timing result was
    /// looked up, but Rev.AI's stored transcripts, which can also spare a
    /// request, were not. `saved` cost nothing; up to `up_to` are sent.
    TimingRowsChecked {
        /// Recordings that may be sent.
        up_to: u32,
        /// Recordings whose timing result is already saved.
        saved: u32,
        /// The length of the recordings that may be sent.
        audio: AudioLength,
    },
    /// The service has saved results, but this build does not look them up
    /// before the run: up to `recordings` are sent, and some may be saved.
    SavedNotChecked {
        /// Recordings that may be sent.
        recordings: u32,
        /// Their length.
        audio: AudioLength,
    },
    /// The service's results are not saved: every recording is sent.
    Uncached {
        /// Recordings that will be sent.
        recordings: u32,
        /// Their length.
        audio: AudioLength,
    },
    /// The run bypasses saved results: every recording is sent again.
    CacheBypassed {
        /// Recordings that will be sent.
        recordings: u32,
        /// Their length.
        audio: AudioLength,
    },
    /// The run replays saved results only (`--require-media-cache-tasks`):
    /// a recording with no saved result fails instead of being sent, so
    /// nothing is billed.
    ReplayOnly {
        /// Recordings the stage reaches.
        recordings: u32,
    },
}

/// A total length of audio: what was measured, and how many recordings could
/// not be measured (so the total is a lower bound when that is not zero).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
pub struct AudioLength {
    /// Audio across the measured recordings.
    #[cfg_attr(feature = "server", schema(value_type = u64))]
    pub measured_ms: DurationMs,
    /// Recordings whose length could not be measured.
    pub unmeasured: u32,
}

impl AudioLength {
    /// No audio yet.
    pub const NONE: Self = Self {
        measured_ms: DurationMs(0),
        unmeasured: 0,
    };

    /// Add one recording's measured length.
    pub fn add_measured(&mut self, length: DurationMs) {
        self.measured_ms = DurationMs(self.measured_ms.0.saturating_add(length.0));
    }

    /// Count one recording whose length could not be measured.
    pub fn add_unmeasured(&mut self) {
        self.unmeasured = self.unmeasured.saturating_add(1);
    }
}

/// The text one translation stage sends. No translation service's results
/// are saved, so every character is billed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
pub struct TextNote {
    /// Files with text to translate.
    pub files: u32,
    /// Characters of utterance text sent, as rendered for the engine.
    pub characters: u64,
    /// Files that could not be read or parsed: they fail before any request.
    pub unreadable: u32,
}

// ---------------------------------------------------------------------------
// Rendering: the words the CLI prints
// ---------------------------------------------------------------------------

impl std::fmt::Display for AudioService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RevAi => f.write_str("Rev.AI recognition"),
            Self::Tencent {
                pack: TencentPack::Engine { engine },
            } => write!(f, "Tencent recognition (pack: {engine})"),
            Self::Tencent {
                pack: TencentPack::NotConfigured,
            } => f.write_str(
                "Tencent recognition (this server's account names no usable engine, so \
                 its requests are refused before they are sent)",
            ),
            Self::Aliyun => f.write_str("Aliyun recognition"),
            Self::PyannoteAi => f.write_str("pyannoteAI speaker diarization"),
        }
    }
}

impl std::fmt::Display for TranslationService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Google => "Google translation",
            Self::Tencent => "Tencent translation",
            Self::Aliyun => "Aliyun translation",
        })
    }
}

impl std::fmt::Display for AudioLength {
    /// Hours with one decimal, or minutes under an hour, and how many
    /// recordings the total leaves out.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const MS_PER_MINUTE: u64 = 60_000;
        const MS_PER_HOUR: u64 = 60 * MS_PER_MINUTE;
        let measured = self.measured_ms.0;
        if measured >= MS_PER_HOUR {
            // Tenths of an hour, rounded, in integers: no float formatting.
            let tenths = (measured * 10 + MS_PER_HOUR / 2) / MS_PER_HOUR;
            write!(f, "{}.{} hours of audio", tenths / 10, tenths % 10)?;
        } else {
            let minutes = (measured + MS_PER_MINUTE / 2) / MS_PER_MINUTE;
            write!(f, "{minutes} minutes of audio")?;
        }
        if self.unmeasured > 0 {
            write!(f, " (and {} not measured)", recordings(self.unmeasured))?;
        }
        Ok(())
    }
}

/// A count and its noun, singular or plural: `1 recording`, `2 files`.
/// Written straight to the formatter, never through a `String`.
struct Count {
    n: u64,
    one: &'static str,
    many: &'static str,
}

impl std::fmt::Display for Count {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let noun = match self.n {
            1 => self.one,
            _ => self.many,
        };
        write!(f, "{} {noun}", self.n)
    }
}

const fn recordings(n: u32) -> Count {
    Count {
        n: n as u64,
        one: "recording",
        many: "recordings",
    }
}

const fn files(n: u32) -> Count {
    Count {
        n: n as u64,
        one: "file",
        many: "files",
    }
}

/// The verb agreeing with `n`.
const fn is_are(n: u32) -> &'static str {
    match n {
        1 => "is",
        _ => "are",
    }
}

/// The one wording of a stage that may send every recording it reaches:
/// only whether "up to" is honest, and the reason, differ.
fn every_recording(
    f: &mut std::fmt::Formatter<'_>,
    service: &AudioService,
    bound: &str,
    n: u32,
    audio: &AudioLength,
    reason: &str,
) -> std::fmt::Result {
    write!(
        f,
        "Paid: {service} for {bound}{}, {audio}. {reason}",
        recordings(n)
    )
}

impl std::fmt::Display for PaidStageNote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Audio {
                service,
                recordings: note,
            } => {
                match &note.billing {
                    RecordingBilling::Checked {
                        whole: 0,
                        in_part: 0,
                        saved: 0,
                        ..
                    } => write!(
                        f,
                        "{service}: no recording needs it; nothing will be billed."
                    )?,
                    RecordingBilling::Checked {
                        whole: 0,
                        in_part: 0,
                        saved,
                        ..
                    } => write!(
                        f,
                        "{service}: the {} it needs {} already saved and cost nothing; \
                         nothing will be billed.",
                        recordings(*saved),
                        is_are(*saved)
                    )?,
                    RecordingBilling::Checked {
                        whole,
                        in_part,
                        saved,
                        sent_audio,
                    } => {
                        let sent = whole.saturating_add(*in_part);
                        write!(
                            f,
                            "Paid: {service} for {sent} of {}, {sent_audio}.",
                            recordings(sent.saturating_add(*saved))
                        )?;
                        if *saved > 0 {
                            write!(
                                f,
                                " {saved} {} already saved and cost nothing.",
                                is_are(*saved)
                            )?;
                        }
                        match *in_part {
                            0 => {}
                            1 => write!(f, " 1 of those sent sends only its untimed stretches.")?,
                            n => {
                                write!(f, " {n} of those sent send only their untimed stretches.")?
                            }
                        }
                    }
                    RecordingBilling::TimingRowsChecked {
                        up_to,
                        saved,
                        audio,
                    } => write!(
                        f,
                        "Paid: {service} for up to {up_to} of {}, {audio}. {saved} {} already \
                         saved and cost nothing; stored Rev.AI transcripts of the rest were not \
                         checked, so some of those may cost nothing too.",
                        recordings(up_to.saturating_add(*saved)),
                        is_are(*saved)
                    )?,
                    RecordingBilling::ReplayOnly { recordings: n } => write!(
                        f,
                        "{service} would be used for {}, but this run replays saved results \
                         only: nothing will be billed.",
                        recordings(*n)
                    )?,
                    RecordingBilling::SavedNotChecked {
                        recordings: n,
                        audio,
                    } => every_recording(
                        f,
                        service,
                        "up to ",
                        *n,
                        audio,
                        "Saved results were not checked, so some may cost nothing.",
                    )?,
                    RecordingBilling::Uncached {
                        recordings: n,
                        audio,
                    } => every_recording(
                        f,
                        service,
                        "",
                        *n,
                        audio,
                        "This service's results are not saved, so every recording is billed.",
                    )?,
                    RecordingBilling::CacheBypassed {
                        recordings: n,
                        audio,
                    } => every_recording(
                        f,
                        service,
                        "",
                        *n,
                        audio,
                        "This run bypasses saved results, so every recording is billed again.",
                    )?,
                }
                if note.unavailable > 0 {
                    write!(
                        f,
                        " {} more could not be found or read and will not be sent.",
                        recordings(note.unavailable)
                    )?;
                }
                Ok(())
            }
            Self::Text { service, text } => {
                write!(
                    f,
                    "Paid: {service} for {}, {} characters. Translations are not saved, so \
                     every character is billed.",
                    files(text.files),
                    text.characters
                )?;
                if text.unreadable > 0 {
                    write!(
                        f,
                        " {} more could not be read and will not be sent.",
                        files(text.unreadable)
                    )?;
                }
                Ok(())
            }
        }
    }
}
