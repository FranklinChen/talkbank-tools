//! REST API request models, `POST /jobs` submission types.
//!
//! These are re-exported from [`super::api`] for backward compatibility.

use serde::{Deserialize, Serialize};

use super::revai_language::revai_known_broken;
use crate::options::{AsrEngineName, CommandOptions, FaEngineName, UtrEngine};
use crate::types::engines::{LanguageTable, SelectableEngine};
use crate::types::params::FaParams;

use super::domain::{DisplayPath, LanguageCode3, LanguageSpec, NumSpeakers, ReleasedCommand};

// ---------------------------------------------------------------------------
// Request models
// ---------------------------------------------------------------------------

/// A single CHAT file submitted by the client.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
pub struct FilePayload {
    /// Original filename (e.g. "`01DM_18.cha`").
    pub filename: DisplayPath,
    /// Full CHAT file text.
    pub content: String,
}

/// `POST /jobs` request body.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "server", derive(utoipa::ToSchema))]
pub struct JobSubmission {
    /// Batchalign command (align, morphotag, etc.).
    pub command: ReleasedCommand,
    /// Job language: a 3-letter ISO code, `"auto"` for ASR-driven detection,
    /// `"per-file"`, or a code-switched pair such as `"eng,spa"`.
    ///
    /// Required. A submission that omits it is refused at deserialization
    /// (serde names the missing field) rather than run as English: the field
    /// defaulted to `eng` until 2026-11-03, so a client that forgot it had its
    /// recording transcribed, or its workers selected, as English with nothing
    /// said. Every client sends one: the CLI requires `--lang` on the commands
    /// that take it and writes `per-file` for the rest
    /// (`cli::args::CommandProfile`), and the dashboard does the same
    /// (`frontend/src/components/process/jobPlan.ts`).
    pub lang: LanguageSpec,
    /// Number of speakers.
    #[serde(default = "default_num_speakers")]
    pub num_speakers: NumSpeakers,
    /// CHAT files to process.
    #[serde(default)]
    pub files: Vec<FilePayload>,
    /// Media filenames for the server to resolve from `media_roots` (transcribe only).
    #[serde(default)]
    pub media_files: Vec<String>,
    /// Key into server's `media_mappings` config (e.g. "childes-data").
    #[serde(default)]
    pub media_mapping: batchalign_types::paths::MediaMappingKey,
    /// Subdirectory under the mapped root (e.g. "Eng-NA/MacWhinney/0young-ASR").
    #[serde(default)]
    pub media_subdir: batchalign_types::paths::RepoRelativePath,
    /// Client's input directory path (for dashboard display).
    #[serde(default)]
    pub source_dir: batchalign_types::paths::ClientPath,
    /// Typed command options (engine selections, processing flags, etc.).
    #[cfg_attr(feature = "server", schema(value_type = serde_json::Value))]
    pub options: CommandOptions,

    // Paths mode: local daemon sends filesystem paths instead of content.
    /// When true, server reads/writes files directly via `source_paths/output_paths`.
    #[serde(default)]
    pub paths_mode: bool,
    /// Absolute paths to read input files from (`paths_mode` only).
    #[serde(default)]
    pub source_paths: Vec<batchalign_types::paths::ClientPath>,
    /// Absolute paths to write output files to (`paths_mode` only).
    #[serde(default)]
    pub output_paths: Vec<batchalign_types::paths::ClientPath>,
    /// Human-readable filenames for display (`paths_mode` only, optional).
    #[serde(default)]
    pub display_names: Vec<String>,

    /// When true, the server collects detailed algorithm traces for
    /// visualization (DP alignment matrices, ASR pipeline stages, FA
    /// timelines, retokenization mappings). Defaults to false, zero
    /// overhead when off.
    #[serde(default)]
    pub debug_traces: bool,

    /// Absolute paths to "before" files for incremental processing
    /// (`paths_mode` only). When non-empty, the diff engine compares each
    /// before file against its corresponding `source_path` and only
    /// reprocesses changed utterances.
    ///
    /// Must be the same length as `source_paths` when non-empty. A null entry
    /// selects fresh processing for that source only; it never shifts later priors.
    #[serde(default)]
    pub before_paths: Vec<Option<batchalign_types::paths::ClientPath>>,
}

pub(crate) const fn default_num_speakers() -> NumSpeakers {
    NumSpeakers(1)
}

/// Whether one submitted source names a CHAT transcript.
///
/// The ONE answer to that question at the submission boundary, shared with
/// [`crate::submission::materialize_submission_job`], which derives each file's
/// [`crate::store::InputKind`] from the same strings. Two spellings of this predicate can
/// disagree, and the obvious second spelling does: `Path::extension()` returns
/// `None` for a file named exactly `.cha`, where this returns `true`.
pub(crate) fn is_chat_source_name(name: &str) -> bool {
    name.to_ascii_lowercase().ends_with(".cha")
}

/// A job language that passed the command pairing: one code, detection or
/// per-file resolution. There is no pair variant. A pair is refused by
/// [`JobSubmission::validate_lang_command_pairing`], this type's only
/// constructor, so the checks that run after it cannot see a pair and cannot
/// fail open on one; the order of the checks lives in the signatures, not in a
/// comment.
#[derive(Debug, Clone, Copy)]
enum PairedLanguage<'a> {
    Resolved(&'a LanguageCode3),
    Auto,
    PerFile,
}

/// A submission that passed [`JobSubmission::validate`], carrying what
/// validation decided: how its inputs are staged, and what the Stanza registry
/// must serve for it. Its fields are private and `validate` is its only
/// constructor, so a step that needs a validated submission (the registry
/// check, [`validate_language_with_registry`], and job materialization) cannot
/// be run on one that skipped validation, and never sees a language pair.
#[derive(Debug, Clone)]
pub struct ValidatedSubmission<'a> {
    submission: &'a JobSubmission,
    staging: Staging<'a>,
    stanza: Option<StanzaAdmission<'a>>,
}

/// What the Stanza registry must serve for a submission's job-level language,
/// decided at validation without the registry. `None` for a command that takes
/// no job language, or that runs no Stanza stage it must refuse for.
#[derive(Debug, Clone)]
enum StanzaAdmission<'a> {
    /// `utseg` on its resolved route: the route is chosen here, so a language
    /// with no route at all is refused at validation, registry or not.
    Utseg {
        lang: &'a LanguageCode3,
        route: crate::utseg_route::UtsegRoute,
    },
}

impl<'a> ValidatedSubmission<'a> {
    /// The submission that was validated.
    #[must_use]
    pub const fn submission(&self) -> &'a JobSubmission {
        self.submission
    }

    /// How the job's inputs reach the server, as validation admitted them.
    #[must_use]
    pub const fn staging(&self) -> &Staging<'a> {
        &self.staging
    }
}

/// How a validated job's inputs reach the server.
#[derive(Debug, Clone)]
pub enum Staging<'a> {
    /// The client and server share a filesystem: the job reads and writes
    /// the submitted paths, one entry per file.
    Paths(Vec<PathsSource<'a>>),
    /// The client sent the content: each file is written under the job's
    /// staging directory at its admitted name, and media files are named.
    Content(Vec<StagedFile<'a>>),
}

/// One paths-mode file: what it reads, where it writes, the earlier version
/// it may be compared with, and the name the job shows. One value per file,
/// so the four can no longer disagree in length or position.
#[derive(Debug, Clone)]
pub struct PathsSource<'a> {
    /// The source the job reads.
    pub source: &'a batchalign_types::paths::ClientPath,
    /// Where its output is written (whether two files collide is decided
    /// after admission, by `PathsFiles::admit`).
    pub output: &'a batchalign_types::paths::ClientPath,
    /// The earlier version for incremental processing, when one was sent.
    pub before: Option<&'a batchalign_types::paths::ClientPath>,
    /// The name the job shows for it.
    pub display: DisplayPath,
}

/// A paths-mode source's display name when the client sent none: its path
/// relative to the submitted folder (`A/01.cha`), so files with one name in
/// different folders stay distinct; its file name when it is not under that
/// folder.
fn source_display(
    source: &batchalign_types::paths::ClientPath,
    source_dir: &batchalign_types::paths::ClientPath,
) -> Result<DisplayPath, ValidationError> {
    if !source_dir.is_empty()
        && let Ok(relative) =
            std::path::Path::new(source.as_str()).strip_prefix(source_dir.as_str())
        && relative.components().count() > 0
    {
        return Ok(DisplayPath::from(relative.to_string_lossy().into_owned()));
    }
    source_file_name(source)
}

/// A paths-mode source's file name, for one outside the submitted folder.
fn source_file_name(
    source: &batchalign_types::paths::ClientPath,
) -> Result<DisplayPath, ValidationError> {
    std::path::Path::new(source.as_str())
        .file_name()
        .filter(|name| !name.is_empty())
        .map(|name| DisplayPath::from(name.to_string_lossy().to_string()))
        .ok_or_else(|| {
            ValidationError(format!(
                "paths_mode source path has no filename component: {}",
                source.as_str()
            ))
        })
}

/// One content-mode file, admitted for staging.
#[derive(Debug, Clone, Copy)]
pub struct StagedFile<'a> {
    /// Where it is written, relative to the staging directory.
    pub name: StagedName<'a>,
    /// Its text.
    pub content: &'a str,
    /// The name the job shows for it.
    pub display: &'a DisplayPath,
}

/// A content-mode file name admitted as a path that stays inside the job's
/// staging directory: relative, and every component a plain name (no root,
/// no drive prefix, no `.` or `..`). Built only by validation, which also
/// refuses two files with one name and a name that is another's directory, so
/// joining it to the staging directory can neither escape it nor overwrite a
/// sibling.
#[derive(Debug, Clone, Copy)]
pub struct StagedName<'a>(&'a std::path::Path);

impl<'a> StagedName<'a> {
    /// The name as a path relative to the staging directory.
    #[must_use]
    pub const fn relative_path(&self) -> &'a std::path::Path {
        self.0
    }

    /// Admit one name, or say why it cannot be staged.
    fn admit(name: &'a DisplayPath) -> Result<Self, ValidationError> {
        use std::path::Component;
        let path = std::path::Path::new(name.as_ref());
        let plain = path
            .components()
            .all(|part| matches!(part, Component::Normal(_)));
        match (plain, path.components().next().is_some()) {
            (true, true) => Ok(Self(path)),
            _ => Err(ValidationError(format!(
                "file name '{name}' must be a relative path of plain names, with no root, \
                 drive, '.' or '..'"
            ))),
        }
    }
}

/// Admit every content-mode file's name: each a plain relative path, no two
/// alike, and none the directory of another.
fn admit_staged_files(files: &[FilePayload]) -> Result<Vec<StagedFile<'_>>, ValidationError> {
    let staged = files
        .iter()
        .map(|file| {
            Ok(StagedFile {
                name: StagedName::admit(&file.filename)?,
                content: &file.content,
                display: &file.filename,
            })
        })
        .collect::<Result<Vec<_>, ValidationError>>()?;
    let names: std::collections::HashSet<&std::path::Path> = staged
        .iter()
        .map(|file| file.name.relative_path())
        .collect();
    if names.len() != staged.len() {
        return Err(ValidationError(
            "two submitted files have the same name; each file needs its own".into(),
        ));
    }
    for file in &staged {
        if let Some(directory) = file
            .name
            .relative_path()
            .ancestors()
            .skip(1)
            .find(|ancestor| names.contains(ancestor))
        {
            return Err(ValidationError(format!(
                "file name '{}' needs '{}' to be a directory, but another file has that name",
                file.display,
                directory.display()
            )));
        }
    }
    Ok(staged)
}

impl JobSubmission {
    /// Validate submission constraints (`paths_mode`, command consistency),
    /// returning the proof later checks require.
    pub fn validate(&self) -> Result<ValidatedSubmission<'_>, ValidationError> {
        // Validate options command tag matches the command field.
        if self.command != self.options.command_name() {
            return Err(ValidationError(format!(
                "options command tag '{}' does not match submission command '{}'",
                self.options.command_name(),
                self.command
            )));
        }

        self.validate_cache_policy()?;

        if let CommandOptions::Align(options) = &self.options
            && let Some(root) = &options.media_dir
        {
            root.admit_absolute()
                .map_err(|error| ValidationError(error.to_string()))?;
        }

        // Refuse an engine this build cannot run, before any language or path
        // check: an unimplemented engine is wrong for every language, and a
        // language-shaped message would send the operator hunting the wrong
        // thing.
        self.validate_asr_selection()?;
        if let CommandOptions::Transcribe(options) | CommandOptions::TranscribeS(options) =
            &self.options
        {
            // The speaker plan's own admission, the same one dispatch applies
            // to a persisted job: the count must be one a speaker engine can
            // take, a dedicated diarizer is not asked to separate a recording
            // asserted to hold one speaker, and an automatic count is refused
            // only by an engine that must be given one (the recognizer alone
            // used to decide this, so `--auto-speakers` was refused for every
            // non-Rev recognizer even when only the diarizer needed the
            // count). Run here so the operator hears it before the job exists.
            let recognizer =
                crate::transcribe::AsrBackend::try_from_engine(&options.effective_asr_engine())
                    .map_err(|error| ValidationError(error.to_string()))?;
            let separation = crate::transcribe::SpeakerSeparation::from_request(
                options.diarize,
                options.common.engine_overrides.speaker,
            );
            let recognizer = Some(crate::transcribe::Recognizer::submitted(recognizer));
            match &options.speaker_roster {
                None => {
                    let count = crate::transcribe::SpeakerCount::admit(
                        options.auto_speakers,
                        self.num_speakers,
                    )
                    .map_err(|error| ValidationError(error.to_string()))?;
                    crate::transcribe::SpeakerPlan::admit(count, separation, recognizer)
                        .map_err(|error| ValidationError(error.to_string()))?;
                }
                Some(roster) => {
                    self.validate_speaker_roster(roster, options.auto_speakers)?;
                    crate::transcribe::SpeakerPlan::admit_roster(roster, separation, recognizer)
                        .map_err(|error| ValidationError(error.to_string()))?;
                }
            }
        }

        // Validate the (command, lang) pairing is a legal one. A per-file
        // command (`dispatch_language::language_source`: morphotag, translate,
        // coref, compare, convert, align) MUST submit `LanguageSpec::PerFile`;
        // every other processing command MUST NOT. This boundary check keeps
        // pipeline code from ever observing an invalid combination, and
        // makes the dashboard / job record show honest values.
        let language = self.validate_lang_command_pairing()?;

        // Reject a source whose KIND the command cannot consume, while the
        // filename is still in hand to name in the message.
        self.validate_source_kinds()?;

        // Validate language support for engines the command will use.
        self.validate_language_support(&language)?;

        // Refuse a language transcribe cannot segment, here at submission.
        self.validate_utseg_route(&language)?;

        let staging = if self.paths_mode {
            Staging::Paths(self.admit_paths_sources()?)
        } else {
            if !self.source_paths.is_empty()
                || !self.output_paths.is_empty()
                || !self.before_paths.is_empty()
                || !self.display_names.is_empty()
            {
                return Err(ValidationError(
                    "source_paths, output_paths, before_paths and display_names are for \
                     paths_mode; this submission sends file content"
                        .into(),
                ));
            }
            if self.files.is_empty() && self.media_files.is_empty() {
                return Err(ValidationError(
                    "Must provide at least one file or media_file.".into(),
                ));
            }
            // Every content-mode file is tracked by its name: a media name
            // that repeats another name would share one status.
            let mut names =
                std::collections::HashSet::with_capacity(self.files.len() + self.media_files.len());
            for name in self
                .files
                .iter()
                .map(|file| file.filename.as_ref())
                .chain(self.media_files.iter().map(String::as_str))
            {
                if !names.insert(name) {
                    return Err(ValidationError(format!(
                        "two submitted files are both named {name}; each needs its own name"
                    )));
                }
            }
            Staging::Content(admit_staged_files(&self.files)?)
        };
        let stanza = self.admit_stanza_requirement(&language)?;
        Ok(ValidatedSubmission {
            submission: self,
            staging,
            stanza,
        })
    }

    /// The ASR engine this submission will actually use, if it uses one.
    ///
    /// THE owner of that question for validation. It was written out twice,
    /// once per check that needed it; a third check would have made a third
    /// copy, and the copies are what drift when a command joins the family.
    fn selected_asr_engine(&self) -> Option<AsrEngineName> {
        match &self.options {
            CommandOptions::Transcribe(opts) | CommandOptions::TranscribeS(opts) => {
                Some(opts.effective_asr_engine())
            }
            CommandOptions::Benchmark(opts) => Some(opts.effective_asr_engine()),
            _ => None,
        }
    }

    /// Refuse an ASR engine whose NAME this build accepts and whose runtime it
    /// does not have.
    ///
    /// `whisperx` and `whisper_oai` parse, appear in `--help`, and round-trip
    /// through the wire format, and nothing in this workspace implements
    /// either `WhisperX` or the `OpenAI` Whisper API. Backend selection used to
    /// end in a catch-all arm that ran stock local Whisper for both, so such a
    /// job SUCCEEDED while running an engine nobody asked for and writing that
    /// other engine's name into provenance.
    ///
    /// The verdict comes from `AsrBackend::try_from_engine`, the same total
    /// function dispatch uses, and the alternatives are derived from it as
    /// well, so this message and the runtime cannot disagree about what works.
    ///
    /// An engine that runs is then asked for the checkpoint it reads from its
    /// override key (`AsrBackend::admit_checkpoint`, the admission the
    /// transcribe plan repeats at dispatch). Provenance records that checkpoint
    /// byte for byte, so one that is not stamp-safe text is refused here,
    /// before the job is queued, rather than failing the job after ASR ran.
    fn validate_asr_selection(&self) -> Result<(), ValidationError> {
        use crate::transcribe::AsrBackend;

        let Some(engine) = self.selected_asr_engine() else {
            return Ok(());
        };
        match AsrBackend::try_from_engine(&engine) {
            Ok(backend) => backend
                .admit_checkpoint(&self.options.common().engine_overrides.extras)
                .map(|_checkpoint| ())
                .map_err(|refusal| ValidationError(refusal.to_string())),
            Err(refusal) => {
                let alternatives: Vec<&str> = AsrBackend::implemented_engine_names().collect();
                Err(ValidationError(format!(
                    "{refusal}. Use --asr-engine with one of: {}.",
                    alternatives.join(", ")
                )))
            }
        }
    }

    /// Reject cache flag combinations that would ask one task to both reuse
    /// and replace evidence. CLI parsing already prevents these shapes; this
    /// check protects direct HTTP clients at the same admission boundary.
    fn validate_cache_policy(&self) -> Result<(), ValidationError> {
        crate::params::CacheOverrides::from_common(self.options.common())
            .map(|_| ())
            .map_err(|error| ValidationError(error.to_string()))
    }

    /// Check that the job's language is supported by all engines the command
    /// will use.
    ///
    /// Called at job submission time to fail fast with a clear diagnostic
    /// rather than letting errors surface deep in the pipeline (Rev.AI HTTP
    /// 400, Whisper wrong-language transcription, Stanza model-not-found).
    /// Reject (command, lang) combinations that would be lies.
    ///
    /// `LanguageSpec::PerFile` is the unique correct shape for the per-file
    /// commands (`dispatch_language::language_source`: morphotag, translate,
    /// coref, compare, convert and, since 2026-11-03, align); they have no
    /// `--lang` CLI flag and read language per-file from each CHAT file's
    /// `@Languages:` header. Any other shape on those commands means a
    /// placeholder is sneaking through (the 2026-05-03 morphotag incident).
    ///
    /// Conversely, every other processing command (transcribe,
    /// `transcribe_s`, benchmark, utseg, opensmile, avqi, diarize,
    /// speaker-identify) takes a concrete `--lang` (or `--lang auto` for
    /// ASR-detect). Those must never carry `PerFile`; if they do, something
    /// downstream of the CLI built a malformed `JobSubmission`.
    fn validate_lang_command_pairing(&self) -> Result<PairedLanguage<'_>, ValidationError> {
        use crate::types::domain::LanguageSpec;

        // Read from the ONE owner of this question rather than restating it.
        // This predicate used to be a `matches!` over three command names here
        // AND an `as_resolved()` check in each dispatcher, and the two
        // spellings disagreed: submission required coref to arrive as
        // `PerFile`, while coref's dispatch refused anything that was not a
        // resolved code, so every coref job was admitted and then refused.
        let is_per_file_command = crate::dispatch_language::takes_no_job_language(self.command);

        match (&self.lang, is_per_file_command) {
            (LanguageSpec::PerFile, true) => Ok(PairedLanguage::PerFile),
            (LanguageSpec::Pair(pair), _) => {
                use crate::dispatch_language::{LanguagePairSupport, language_pair_support};
                match language_pair_support(self.command) {
                    LanguagePairSupport::Withheld => {
                        Err(ValidationError(LanguagePairSupport::withheld_message(pair)))
                    }
                    LanguagePairSupport::Refused => Err(ValidationError(format!(
                        "command '{}' takes one language; a code-switched pair such as '{pair}' \
                         describes a recording and belongs to transcription, which withholds it \
                         today",
                        self.command
                    ))),
                }
            }
            (LanguageSpec::PerFile, false) => Err(ValidationError(format!(
                "command '{}' does not accept LanguageSpec::PerFile; pass --lang or --lang auto",
                self.command
            ))),
            (LanguageSpec::Auto | LanguageSpec::Resolved(_), true) => {
                Err(ValidationError(format!(
                    "command '{}' has no --lang; submission must use LanguageSpec::PerFile (per-file \
                 resolution from @Languages: header). Job-level lang sentinels are banned for \
                 this command: see the 2026-05-03 morphotag incident.",
                    self.command
                )))
            }
            (LanguageSpec::Auto, false) => Ok(PairedLanguage::Auto),
            (LanguageSpec::Resolved(code), false) => Ok(PairedLanguage::Resolved(code)),
        }
    }

    /// Every source filename this submission names, in submission order.
    ///
    /// Paths mode sends filesystem paths; content mode sends inline CHAT
    /// payloads and media filenames. Both are sources, and the distinction
    /// does not matter to the question asked below.
    fn submitted_source_names(&self) -> impl Iterator<Item = &str> {
        self.source_paths
            .iter()
            .map(|path| path.as_str())
            .chain(self.files.iter().map(|file| file.filename.as_ref()))
            .chain(self.media_files.iter().map(String::as_str))
    }

    /// Refuse a CHAT transcript submitted to a command whose sources are
    /// recordings, while the filename is still in hand to name.
    ///
    /// Benchmark is the case this was written for: its planner makes EVERY
    /// discovered input an audio work unit and derives the gold transcript
    /// beside it by replacing the extension, so a `.cha` submitted as a source
    /// became a work unit whose "audio" was a transcript and whose gold was
    /// itself. Nothing downstream noticed, and the file was handed to
    /// `ensure_wav`, which hands it to ffmpeg.
    ///
    /// Keyed on the PLANNER, and deliberately only on this one.
    ///
    /// The narrow claim is the true one: `PlannerKind::BenchmarkPairs` makes
    /// every discovered input a recording AND derives that recording's gold
    /// companion by replacing its extension. A `.cha` under that planner is
    /// therefore its own gold, which is a contradiction no other command's
    /// planner can produce. It is not keyed on "does this command take audio":
    /// `align` and `speaker_identify` are `PlannerKind::AudioInputs` yet
    /// consume CHAT (`CommandIoProfile::ResolvedAudio`), so the planner does
    /// not answer that question.
    ///
    /// A generalized version of this check, over every command whose declared
    /// I/O profile is `MediaInput`, was written and then withdrawn. It is
    /// not sound here: this repository's server tests drive `transcribe`
    /// against the test-echo worker using CHAT fixtures, in both submission
    /// modes (content-mode `files` and paths-mode `source_paths`), because
    /// test-echo echoes content. Refusing a CHAT source for every media
    /// command broke 45 tests in `cli_integration_suite`. So a `.cha` reaching
    /// `ensure_wav` through `transcribe` or the media-analysis commands
    /// (`opensmile`, `avqi`, `diarize`) is NOT closed by this check; see the
    /// benchmark developer page for what is left open and why.
    ///
    fn validate_source_kinds(&self) -> Result<(), ValidationError> {
        use crate::recipe_runner::command_spec::PlannerKind;

        if let CommandOptions::Diarize(options) = &self.options {
            for name in self.submitted_source_names() {
                if !options.output_mode.accepts_source_name(name) {
                    return Err(ValidationError(format!(
                        "diarize source {name:?} does not match its mode: use --speaker-map for timed CHAT; omit it for media-to-turns JSON"
                    )));
                }
            }
            return Ok(());
        }

        if crate::command_model::command_spec(self.command).planner != PlannerKind::BenchmarkPairs {
            return Ok(());
        }

        for name in self.submitted_source_names() {
            if is_chat_source_name(name) {
                return Err(ValidationError(format!(
                    "command '{}' takes media recordings as its sources, but {name:?} is a CHAT \
                     transcript. Submit only the recording; benchmark finds each recording's \
                     gold transcript beside it by replacing the extension, so the gold must not \
                     be passed as an input.",
                    self.command
                )));
            }
        }
        Ok(())
    }

    /// One [`PathsSource`] per submitted path: the parallel lists must agree in
    /// length and each source must name a file. Collisions between files are
    /// judged after admission, on what the paths name.
    fn admit_paths_sources(&self) -> Result<Vec<PathsSource<'_>>, ValidationError> {
        if self.source_paths.is_empty() || self.output_paths.is_empty() {
            return Err(ValidationError(
                "paths_mode requires non-empty source_paths and output_paths".into(),
            ));
        }
        if self.source_paths.len() != self.output_paths.len() {
            return Err(ValidationError(
                "source_paths and output_paths must have equal length".into(),
            ));
        }
        if !self.before_paths.is_empty() && self.before_paths.len() != self.source_paths.len() {
            return Err(ValidationError(
                "before_paths must have the same length as source_paths when non-empty".into(),
            ));
        }
        if !self.display_names.is_empty() && self.display_names.len() != self.source_paths.len() {
            return Err(ValidationError(
                "display_names must have the same length as source_paths when non-empty".into(),
            ));
        }
        if !self.files.is_empty() || !self.media_files.is_empty() {
            return Err(ValidationError(
                "paths_mode is mutually exclusive with files/media_files".into(),
            ));
        }
        // Whether two files collide (one output, one name, one file's
        // output another's input) is decided on what the paths name, after
        // admission: `PathsFiles::admit`, still before anything is created.
        self.source_paths
            .iter()
            .zip(&self.output_paths)
            .enumerate()
            .map(|(index, (source, output))| {
                let display = match self.display_names.get(index) {
                    Some(name) => DisplayPath::from(name.as_str()),
                    None => source_display(source, &self.source_dir)?,
                };
                Ok(PathsSource {
                    source,
                    output,
                    before: self.before_paths.get(index).and_then(Option::as_ref),
                    display,
                })
            })
            .collect::<Result<Vec<_>, ValidationError>>()
    }

    /// A roster and the job's recordings correspond one to one.
    ///
    /// A recording with no row would fall back to a count nobody gave for
    /// it, which is the failure a roster exists to end; a row with no
    /// recording is a roster written for a different set of files, and
    /// running it would leave the operator believing a count was applied.
    /// Both are refused with every offending path named. Rows are keyed by
    /// source path, so a roster needs paths mode: content mode sends no
    /// paths to match.
    fn validate_speaker_roster(
        &self,
        roster: &crate::options::SpeakerRoster,
        auto_speakers: bool,
    ) -> Result<(), ValidationError> {
        if !self.paths_mode {
            return Err(ValidationError(
                "a speaker roster names recordings by their paths, so it needs a server that \
                 reads the files where they are (paths mode); this submission sends file \
                 content"
                    .into(),
            ));
        }
        if auto_speakers {
            return Err(ValidationError(
                "a speaker roster gives each recording's count; it cannot be combined with \
                 auto_speakers"
                    .into(),
            ));
        }
        let sources: std::collections::BTreeSet<&batchalign_types::paths::ClientPath> =
            self.source_paths.iter().collect();
        let listed = |paths: Vec<&batchalign_types::paths::ClientPath>| {
            paths
                .iter()
                .map(|path| format!("\n  {path}"))
                .collect::<String>()
        };
        let unlisted: Vec<_> = sources
            .iter()
            .copied()
            .filter(|source| !roster.names(source))
            .collect();
        if !unlisted.is_empty() {
            return Err(ValidationError(format!(
                "{} recording(s) have no row in the speaker roster:{}",
                unlisted.len(),
                listed(unlisted)
            )));
        }
        let strangers: Vec<_> = roster
            .rows()
            .map(|(recording, _)| recording)
            .filter(|recording| !sources.contains(recording))
            .collect();
        if !strangers.is_empty() {
            return Err(ValidationError(format!(
                "{} speaker roster row(s) name no recording in this job:{}",
                strangers.len(),
                listed(strangers)
            )));
        }
        Ok(())
    }

    /// What the Stanza registry must serve for this submission's job-level
    /// language. Exhaustive over the commands with no catch-all, so a new
    /// command states whether it uses Stanza. Per-file commands (`morphotag`,
    /// `compare`, `translate`, `coref`, `convert`, `align`) carry no job
    /// language and are admitted per file. `transcribe` runs its Stanza stages
    /// only optionally and records one the registry cannot serve as not
    /// applied (`pipeline::transcribe`), so it is not refused here.
    fn admit_stanza_requirement<'a>(
        &'a self,
        language: &PairedLanguage<'a>,
    ) -> Result<Option<StanzaAdmission<'a>>, ValidationError> {
        let lang = match language {
            PairedLanguage::Resolved(code) => *code,
            PairedLanguage::Auto | PairedLanguage::PerFile => return Ok(None),
        };
        match &self.options {
            CommandOptions::Utseg(utseg) => {
                let route = crate::utseg_route::UtsegRoute::resolve(lang, utseg.utseg_fallback)
                    .map_err(|unavailable| ValidationError(unavailable.to_string()))?;
                Ok(Some(StanzaAdmission::Utseg { lang, route }))
            }
            CommandOptions::Morphotag(_)
            | CommandOptions::Compare(_)
            | CommandOptions::Coref(_)
            | CommandOptions::Align(_)
            | CommandOptions::Transcribe(_)
            | CommandOptions::TranscribeS(_)
            | CommandOptions::Translate(_)
            | CommandOptions::Benchmark(_)
            | CommandOptions::Opensmile(_)
            | CommandOptions::Avqi(_)
            | CommandOptions::Diarize(_)
            | CommandOptions::SpeakerIdentify(_)
            | CommandOptions::Convert(_)
            | CommandOptions::CheckPairing(_) => Ok(None),
        }
    }

    fn validate_utseg_route(&self, language: &PairedLanguage<'_>) -> Result<(), ValidationError> {
        let fallback = match &self.options {
            CommandOptions::Transcribe(opts) | CommandOptions::TranscribeS(opts) => {
                opts.utseg_fallback
            }
            _ => return Ok(()),
        };
        let lang = match language {
            PairedLanguage::Resolved(code) => *code,
            PairedLanguage::Auto | PairedLanguage::PerFile => return Ok(()),
        };
        crate::transcribe::segmentation::TranscribeSegmentation::resolve(lang, fallback)
            .map(|_| ())
            .map_err(|refusal| ValidationError(refusal.to_string()))
    }

    fn validate_language_support(
        &self,
        language: &PairedLanguage<'_>,
    ) -> Result<(), ValidationError> {
        // Auto-detect and per-file resolution both defer language to a later
        // stage, so submission-time engine-support checks can't run here. For
        // PerFile commands (morphotag/translate/coref) the per-file
        // `@Languages:` header is the authority; they don't use Rev.AI or
        // engine-tied processing this validator covers.
        let lang = match language {
            PairedLanguage::Auto | PairedLanguage::PerFile => return Ok(()),
            PairedLanguage::Resolved(code) => *code,
        };

        // Commands that use eager request-level ASR validation: transcribe,
        // transcribe_s, benchmark.
        //
        // Align is intentionally excluded here. Whether align needs a UTR/ASR
        // stage depends on the parsed file's timing state, so align-specific
        // backend validation is deferred to the runtime after parsing.
        let asr_engine = self.selected_asr_engine();

        // Every ASR engine names the one table that decides its languages, the
        // table its own runtime enforces, so a job the engine would fail on
        // every file is refused here with one message instead.
        if let Some(engine) = &asr_engine {
            validate_asr_language_support(lang, engine)?;
        }

        // Rev.AI known-broken (engine, language) deny-list.
        //
        // Rev.AI advertises support for a language but has been observed to
        // return output unusable for CHAT construction, see
        // `REVAI_KNOWN_BROKEN` in `types/revai_language.rs` for current entries
        // with dated provenance. Rejecting at preflight turns a late-stage
        // per-token validation failure into a clear up-front message that
        // names a working alternative.
        //
        // Rationale and escalation path (when the deny-list stops being
        // enough): book/src/batchalign/reference/revai-language-quality-strategy.md.
        if let Some(AsrEngineName::RevAi) = &asr_engine
            && let Some(entry) = revai_known_broken(lang)
        {
            return Err(ValidationError(format!(
                "Language '{}' is known to produce unusable quality on Rev.AI ASR: {}. \
                 Use --asr-engine {} instead. \
                 See book/src/batchalign/reference/revai-language-quality-strategy.md \
                 for the rationale and the list of known-broken pairs.",
                lang, entry.reason, entry.recommended_engine
            )));
        }

        // Check HK ASR engine language constraints
        if let Some(engine) = &asr_engine {
            match engine {
                // Submission cannot see which engine the account chose, so
                // it asks the catalog whether ANY Tencent engine recognizes
                // the language; the account's engine is checked at plan time.
                AsrEngineName::HkTencent
                    if !crate::model_manifest::TencentEngine::some_engine_recognizes(lang) =>
                {
                    return Err(ValidationError(format!(
                        "Language '{lang}' is not recognized by any Tencent engine. \
                         Use --asr-engine whisper or --asr-engine rev instead."
                    )));
                }
                AsrEngineName::HkAliyun if lang.as_ref() != "yue" => {
                    return Err(ValidationError(format!(
                        "Language '{}' is not supported by Aliyun ASR (Cantonese 'yue' only). \
                         Use --asr-engine whisper or --asr-engine rev instead.",
                        lang
                    )));
                }
                _ => {}
            }
        }

        Ok(())
    }
}

/// Refuse an ASR engine whose language table lacks `lang`.
///
/// The alternatives are DERIVED, as for UTR below: the implemented engines
/// whose own table lists the language, then those that answer for their
/// languages at their own boundary.
fn validate_asr_language_support(
    lang: &LanguageCode3,
    engine: &AsrEngineName,
) -> Result<(), ValidationError> {
    use crate::transcribe::AsrBackend;
    use crate::types::engines::AsrLanguageAuthority;

    match engine.language_authority() {
        AsrLanguageAuthority::EngineOwned => return Ok(()),
        AsrLanguageAuthority::Table(table) if table.admits(lang) => return Ok(()),
        AsrLanguageAuthority::Table(_) => {}
    }
    let mut covering = Vec::new();
    let mut engine_owned = Vec::new();
    for candidate in AsrBackend::implemented_engines() {
        match candidate.language_authority() {
            AsrLanguageAuthority::EngineOwned => engine_owned.push(candidate.selection_name()),
            AsrLanguageAuthority::Table(table) if table.admits(lang) => {
                covering.push(candidate.selection_name());
            }
            AsrLanguageAuthority::Table(_) => {}
        }
    }
    let covered = if covering.is_empty() {
        String::new()
    } else {
        format!(
            " Engines whose language table covers it: {}.",
            covering.join(", ")
        )
    };
    Err(ValidationError(format!(
        "ASR engine '{}' cannot be asked for language '{lang}'.{covered} Engines that \
         answer for their own languages: {} (whisper_hub needs an explicit model_id for \
         a language with no default fine-tune). Supported languages: \
         book/src/batchalign/reference/language-code-resolution.md",
        engine.selection_name(),
        engine_owned.join(", ")
    )))
}

/// Validate that one selected UTR backend can support a resolved language.
///
/// This is intended for stage-aware runtime checks inside `align`, after the
/// file has been parsed and the runtime knows whether UTR is actually needed.
pub(crate) fn validate_utr_language_support(
    lang: &LanguageCode3,
    engine: &UtrEngine,
) -> Result<(), ValidationError> {
    if utr_engine_supports_language(engine, lang) {
        return Ok(());
    }

    // The alternatives are DERIVED from the same predicate that produced the
    // rejection, not written out as prose, so the message cannot recommend an
    // engine that does not work or name a flag that has been renamed. Why this
    // matters: see `SelectableEngine`.
    let alternatives: Vec<&str> = UtrEngine::ALL
        .iter()
        .filter(|candidate| utr_engine_supports_language(candidate, lang))
        .map(UtrEngine::selection_name)
        .collect();

    let remedy = if alternatives.is_empty() {
        "No UTR engine supports this language; run with --no-utr to skip \
         utterance timing recovery."
            .to_owned()
    } else {
        format!("Use --utr-engine with one of: {}.", alternatives.join(", "))
    };

    Err(ValidationError(format!(
        "This file requires utterance timing recovery, but the selected UTR \
         engine '{}' does not support language '{lang}'. {remedy}",
        engine.selection_name()
    )))
}

/// Whether one FA engine can handle one language.
///
/// A field lookup on the engine's own row in `FA_ENGINES`, not a per-engine
/// match. This used to be three things: an ISO-code list, a `FaLanguageScope`
/// enum naming the "does this engine read the declaration at all" question,
/// and a roster match mapping every variant onto one of them, whose second
/// level carried an arm its own comment called unreachable by construction.
/// The scope WAS the shape of the list, so `LanguageSupport` is now one field
/// and the unreachable arm has nowhere to be written.
///
/// The same shape as [`utr_engine_supports_language`]: the rejection message
/// below derives its list of alternatives from this predicate, so a message
/// cannot recommend an engine that would also refuse.
fn fa_engine_supports_language(engine: FaEngineName, lang: &LanguageCode3) -> bool {
    engine.language_support().covers(lang.as_ref())
}

/// One SECONDARY `@Languages:` entry, as far as we could read it.
///
/// A sum type rather than an `Option<LanguageCode3>` because the two cases are
/// different operator actions: a supported code needs nothing, an unsupported
/// one needs a different engine, and one we cannot parse at all needs the
/// header fixed. Only a `General` engine may ignore either.
#[derive(Debug, Clone, PartialEq, Eq)]
enum DeclaredSecondary {
    /// A parseable ISO-639-3 code.
    Code(LanguageCode3),
    /// Declared, but not a code we can look up in any engine's support list.
    Unreadable(String),
}

/// Every language a file's `@Languages:` header declares, in header order.
///
/// The first is the PRIMARY; the rest are SECONDARY, and they are not
/// decoration. An utterance switches to a secondary language with a `[- deu]`
/// precode and a single word with `word@s:deu`, so a file declaring
/// `eng, deu` really does contain German words, and they travel to the aligner
/// in the same groups as the English ones under the same single label.
///
/// A distinct type from `LanguageCode3` because admission used to read
/// `languages.first()` and so ADMITTED `@Languages: eng, deu` for the Qwen3
/// aligner while REFUSING `@Languages: deu, eng` over identical content. The
/// primary alone cannot answer the question, so it is no longer what gets
/// asked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DeclaredLanguages {
    primary: LanguageCode3,
    secondary: Vec<DeclaredSecondary>,
}

/// Why a `@Languages:` header yields no primary.
///
/// Two cases and not one, because they are different operator actions: a file
/// with no header needs one written, while a file whose first entry is
/// unreadable needs that entry fixed. Rendered by the align dispatch, which is
/// the only thing that knows the filename.
///
/// There is no fallback to stand in for either. Align used to accept the
/// job's `--lang` in place of a missing or unreadable primary; align has no
/// `--lang`, its job language is `per-file`, so the only language a file can
/// be aligned under is the one it declares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HeaderLanguageError {
    /// The header's first entry is not a parseable code.
    UnreadablePrimary {
        /// The entry exactly as the file spells it.
        raw: String,
    },
    /// There is no `@Languages:` header at all.
    NoHeader,
}

/// Why a document yields no language declaration: its header is unusable,
/// or it yields no primary.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum DocumentLanguageError {
    /// The header is present but unusable (malformed, empty or repeated).
    /// Never [`talkbank_model::LanguageDeclarationError::Absent`]: an absent
    /// header is [`HeaderLanguageError::NoHeader`].
    #[error("unusable @Languages declaration: {0}")]
    Unusable(talkbank_model::LanguageDeclarationError),
    /// The header yields no primary.
    #[error("{0}")]
    Header(HeaderLanguageError),
}

impl std::fmt::Display for HeaderLanguageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnreadablePrimary { raw } => {
                write!(f, "`@Languages: {raw}` is not a parseable ISO 639-3 code")
            }
            Self::NoHeader => f.write_str("there is no `@Languages:` header"),
        }
    }
}

impl std::error::Error for HeaderLanguageError {}

impl DeclaredLanguages {
    /// Read the declaration of `document`'s `@Languages:` header: the one
    /// reading every per-file command shares, so a file's language is
    /// decided the same way whichever command reads it.
    pub(crate) fn from_document(
        document: &talkbank_model::model::ChatFile,
    ) -> Result<Self, DocumentLanguageError> {
        let header = match document.language_declaration() {
            Ok(languages) => Some(languages),
            Err(talkbank_model::LanguageDeclarationError::Absent) => None,
            Err(
                error @ (talkbank_model::LanguageDeclarationError::Empty
                | talkbank_model::LanguageDeclarationError::Rejected
                | talkbank_model::LanguageDeclarationError::Repeated),
            ) => return Err(DocumentLanguageError::Unusable(error)),
        };
        Self::from_header(
            header
                .into_iter()
                .flat_map(|languages| languages.iter())
                .map(|code| code.as_str()),
        )
        .map_err(DocumentLanguageError::Header)
    }

    /// Read a whole `@Languages:` header.
    ///
    /// THE only constructor, and it owns the resolution the align dispatch
    /// used to do at its own call site. That split is what made header ORDER
    /// decide admission: the caller resolved the primary (falling back to the
    /// job's `--lang` when the first entry would not parse) and then passed
    /// `skip(1)` of the header as the secondaries, so an unreadable FIRST
    /// entry was dropped on the floor while an unreadable SECOND one refused
    /// the file.
    ///
    /// With no job language to fall back on, an unreadable first entry is
    /// refused here by name, and every later entry stays in the declaration
    /// (readable or not) because it is something the file declares and
    /// something the engine must be shown to support.
    pub(crate) fn from_header<'a>(
        entries: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self, HeaderLanguageError> {
        let mut entries = entries.into_iter();
        let Some(first) = entries.next() else {
            return Err(HeaderLanguageError::NoHeader);
        };

        let primary =
            LanguageCode3::try_new(first).map_err(|_| HeaderLanguageError::UnreadablePrimary {
                raw: first.to_owned(),
            })?;

        Ok(Self {
            primary,
            secondary: entries
                .map(|raw| match LanguageCode3::try_new(raw) {
                    Ok(code) => DeclaredSecondary::Code(code),
                    Err(_) => DeclaredSecondary::Unreadable(raw.to_owned()),
                })
                .collect(),
        })
    }

    /// The primary language, for a caller that also needs it on its own.
    ///
    /// Read from the declaration rather than resolved a second time, so the
    /// language a file is processed under is necessarily the one that was
    /// validated.
    pub(crate) const fn primary(&self) -> &LanguageCode3 {
        &self.primary
    }
}

/// Proof that a run's forced-alignment engine was checked against every
/// language its file declares.
///
/// # Every way to obtain one, enumerated
///
/// [`validate_fa_language_support`], and nothing else. No other constructor,
/// no `Default`, no `#[cfg(test)]` shortcut, no public field: a caller holding
/// a [`FaParams`] and a [`DeclaredLanguages`] cannot assert the relation
/// between them, it has to be checked.
///
/// # What actually stops the unproven pair being used
///
/// NOT the move. [`DeclaredLanguages`] is genuinely consumed, but [`FaParams`]
/// is `Copy`, so the caller keeps a perfectly usable unvalidated copy of it and
/// always did. What protects the run is downstream: `AlignAudioTask` holds this
/// proof and NOT a `FaParams`, so the align path has no unvalidated engine to
/// read. Say what the type does, since a reader who believes the move is the
/// guarantee will not look for the thing that is.
///
/// # Why it exists
///
/// The validator returned `Result<(), _>`, so the check left no value behind
/// and the permission drifted from the run. The engine that aligned the file
/// and the language stamped into its provenance were both read from variables
/// the caller happened to still be holding, and one of them was read BEFORE
/// the check: reordering two statements would have un-validated the run with
/// nothing to notice. Reading them off this type instead makes the pair that
/// reaches the dispatch the pair that was admitted.
///
/// # What this proof does NOT cover
///
/// The engine that ends up running one GROUP. A group whose engine reports a
/// recoverable constraint is re-dispatched on that engine's declared fallback
/// target (`FaFallbackPolicy::RetryGroupOn`), and that re-dispatch does not
/// come back through this validator. It is sound because every fallback target
/// is checked at COMPILE TIME to admit every language, in the `const`
/// block beside `FA_ENGINES`, so no declared language can make it wrong. Until
/// 2026-09-07 it was sound only by accident: the target was the literal
/// `Whisper` at the call site, and nothing said a language-restricted engine
/// could not be named there.
#[derive(Debug)]
pub(crate) struct AdmittedFaParams {
    params: FaParams,
    declared: DeclaredLanguages,
}

impl AdmittedFaParams {
    /// The run parameters, whose engine is the one that was admitted.
    pub(crate) const fn params(&self) -> &FaParams {
        &self.params
    }

    /// The primary declared language, read off the declaration that was
    /// CHECKED rather than resolved a second time from the header.
    pub(crate) const fn primary_language(&self) -> &LanguageCode3 {
        self.declared.primary()
    }
}

/// Validate that the selected forced-alignment engine can support EVERY
/// language a file declares, refusing by name rather than substituting another
/// engine.
///
/// Called per file in the align dispatch, once `@Languages:` has resolved,
/// which is the first moment both facts are known. The alternative would be a
/// silent fallback to a language-general engine, and a run that quietly used a
/// different aligner than the one asked for is a run whose numbers mean
/// something other than what the operator thinks.
///
/// Returns the [`AdmittedFaParams`] proof rather than `()`: a validator that
/// leaves no value behind is a check anything downstream may forget was made.
pub(crate) fn validate_fa_language_support(
    declared: DeclaredLanguages,
    params: FaParams,
) -> Result<AdmittedFaParams, ValidationError> {
    let engine = params.engine;
    // An engine that admits every language has nothing to refuse, so the
    // per-entry walk is skipped, including an entry we cannot parse. (A
    // `ReadsLanguage` engine still depends on the worker's language; that is
    // the cache key's concern, not admission's.)
    if engine.language_support().admits_every_language() {
        return Ok(AdmittedFaParams { params, declared });
    }

    if !fa_engine_supports_language(engine, &declared.primary) {
        return Err(fa_language_refusal(engine, &declared.primary, None));
    }
    for entry in &declared.secondary {
        match entry {
            DeclaredSecondary::Code(code) if fa_engine_supports_language(engine, code) => {}
            DeclaredSecondary::Code(code) => {
                return Err(fa_language_refusal(engine, code, Some(SECONDARY_NOTE)));
            }
            DeclaredSecondary::Unreadable(raw) => {
                return Err(ValidationError(format!(
                    "The file declares `@Languages:` entry '{raw}', which is not a parseable \
                     ISO 639-3 code, so we cannot show that the selected forced-alignment \
                     engine '{}' supports it. Fix the header, or use --fa-engine with one of: \
                     {}.",
                    engine.selection_name(),
                    language_general_engine_names().join(", ")
                )));
            }
        }
    }
    Ok(AdmittedFaParams { params, declared })
}

/// Why a SECONDARY language still decides admission, said once.
const SECONDARY_NOTE: &str = " It is a secondary language in `@Languages:`, and its \
                              utterances reach the aligner in the same groups, under the \
                              same single language label, as the primary language's.";

/// The engines that would accept any language, for a remedy line.
fn language_general_engine_names() -> Vec<&'static str> {
    FaEngineName::ALL
        .iter()
        .filter(|candidate| candidate.language_support().admits_every_language())
        .map(FaEngineName::selection_name)
        .collect()
}

/// The one refusal message, so the primary and secondary cases cannot drift.
fn fa_language_refusal(
    engine: FaEngineName,
    lang: &LanguageCode3,
    note: Option<&str>,
) -> ValidationError {
    let alternatives: Vec<&str> = FaEngineName::ALL
        .iter()
        .filter(|candidate| fa_engine_supports_language(**candidate, lang))
        .map(FaEngineName::selection_name)
        .collect();

    let remedy = if alternatives.is_empty() {
        "No forced-alignment engine supports this language.".to_owned()
    } else {
        format!("Use --fa-engine with one of: {}.", alternatives.join(", "))
    };

    ValidationError(format!(
        "The selected forced-alignment engine '{}' does not support language '{lang}'.{} {remedy}",
        engine.selection_name(),
        note.unwrap_or("")
    ))
}

/// Whether one UTR engine can handle one language.
///
/// THE owner of that question. It was previously inlined into the validation
/// match, which meant the only way to ask "what else would work here" was to
/// restate the answer in an error string.
fn utr_engine_supports_language(engine: &UtrEngine, lang: &LanguageCode3) -> bool {
    match engine {
        UtrEngine::RevAi => LanguageTable::RevAi.admits(lang),
        // Any Tencent engine: which one the account chose is checked when the
        // job is planned, against the same catalog.
        UtrEngine::HkTencent => crate::model_manifest::TencentEngine::some_engine_recognizes(lang),
        // Timing recovery runs stock Whisper's decoder, so it asks the same
        // table ASR admission does.
        UtrEngine::Whisper => LanguageTable::WhisperTokens.admits(lang),
    }
}

/// Validation error for request models.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{0}")]
pub struct ValidationError(pub String);

/// Refuse at submission a job-level language that the admitted Stanza
/// registry cannot serve for the command's own requirement, listing the
/// languages it can.
///
/// The registry is the one authority; there is no static list behind it. It
/// is consulted only once admitted (a fresh server has none until its first
/// worker reports a catalog). Before that, submission accepts, and the job
/// meets the same registry after its capability probe: morphotag's per-file
/// admission refuses with a typed `AnalysisUnavailable`, and a worker asked
/// to load a language its catalog lacks refuses with
/// `UnsupportedLanguageError`.
///
/// The registry check runs only what validation decided the job needs
/// ([`StanzaAdmission`]): today, `utseg`'s route. Validation already refused a
/// language with no route; here the route's requirement meets the registry.
pub fn validate_language_with_registry(
    validated: &ValidatedSubmission<'_>,
    registry: &std::sync::Arc<crate::stanza_registry::StanzaRegistry>,
) -> Result<(), ValidationError> {
    use crate::stanza_registry::UtteranceSegmentation;
    match &validated.stanza {
        None => Ok(()),
        Some(StanzaAdmission::Utseg { lang, route }) => route
            .clone()
            .admit_by(registry)
            .map(drop)
            .map_err(|gap| stanza_refusal::<UtteranceSegmentation>(lang, &gap, registry)),
    }
}

/// The refusal for a language the registry does not serve for `R`, with the
/// languages it does serve, ten to a line.
fn stanza_refusal<R: crate::stanza_registry::Requirement>(
    lang: &LanguageCode3,
    gap: &crate::stanza_registry::StanzaGap<R>,
    registry: &crate::stanza_registry::StanzaRegistry,
) -> ValidationError {
    let available = registry
        .languages_for::<R>()
        .map(AsRef::as_ref)
        .collect::<Vec<&str>>()
        .chunks(10)
        .map(|chunk| chunk.join(", "))
        .collect::<Vec<_>>()
        .join(",\n  ");
    ValidationError(format!(
        "Language '{lang}' is not supported by Stanza on this server: {gap}. \
         Languages with a {} pipeline:\n  {available}",
        R::REQUIREMENT.purpose(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::{
        AlignOptions, CommonOptions, MorphotagOptions, TranscribeOptions, UtsegOptions,
    };

    /// Build a minimal morphotag `JobSubmission` for testing validation.
    ///
    /// Morphotag has no `--lang` flag, every legal submission carries
    /// `LanguageSpec::PerFile`. The `lang_spec` parameter exists only so
    /// regression tests can construct *invalid* submissions (e.g. with
    /// `Resolved(eng)`) and assert that `validate()` rejects them.
    /// One CHAT file, so a content-mode fixture is a submission production
    /// admits (a content-mode job with no files is refused).
    fn sample_chat_file() -> FilePayload {
        FilePayload {
            filename: "sample.cha".into(),
            content: "@UTF8\n@Begin\n@End\n".into(),
        }
    }

    fn morphotag_submission_with_lang(lang_spec: LanguageSpec) -> JobSubmission {
        JobSubmission {
            command: ReleasedCommand::Morphotag,
            lang: lang_spec,
            num_speakers: NumSpeakers(1),
            files: vec![sample_chat_file()],
            media_files: vec![],
            media_mapping: Default::default(),
            media_subdir: Default::default(),
            source_dir: Default::default(),
            options: CommandOptions::Morphotag(MorphotagOptions {
                common: CommonOptions::default(),

                ..Default::default()
            }),
            paths_mode: false,
            source_paths: vec![],
            output_paths: vec![],
            display_names: vec![],
            debug_traces: false,
            before_paths: vec![],
        }
    }

    /// Convenience for the common case: a legal morphotag submission.
    fn morphotag_submission() -> JobSubmission {
        morphotag_submission_with_lang(LanguageSpec::PerFile)
    }

    /// A `POST /jobs` body that names no language is refused when it is read,
    /// and the refusal names the field. The field defaulted to `eng` until
    /// 2026-11-03, so a client that forgot it had its job run as English with
    /// nothing said; now no `JobSubmission` exists without a language.
    #[test]
    fn a_submission_without_a_language_is_refused_by_name() {
        let mut body = serde_json::to_value(morphotag_submission()).expect("serializes");
        body.as_object_mut()
            .expect("a JSON object")
            .remove("lang")
            .expect("the serialized submission carries its language");
        let refusal = serde_json::from_value::<JobSubmission>(body)
            .expect_err("a submission without a language must not deserialize");
        assert!(
            refusal.to_string().contains("lang"),
            "the refusal must name the missing field: {refusal}"
        );
    }

    #[test]
    fn standalone_diarize_refuses_sources_outside_its_selected_mode() {
        for (mode, source, accepted) in [
            (
                crate::options::DiarizeOutputMode::TurnsJson,
                "timed.cha",
                false,
            ),
            (
                crate::options::DiarizeOutputMode::TurnsJson,
                "timed.wav",
                true,
            ),
            (
                crate::options::DiarizeOutputMode::MappedChat {
                    mapping: "PAR0=CHI".parse().unwrap(),
                },
                "timed.cha",
                true,
            ),
            (
                crate::options::DiarizeOutputMode::MappedChat {
                    mapping: "PAR0=CHI".parse().unwrap(),
                },
                "timed.wav",
                false,
            ),
        ] {
            let mut submission = morphotag_submission();
            submission.command = ReleasedCommand::Diarize;
            submission.options = CommandOptions::Diarize(crate::options::DiarizeOptions {
                common: CommonOptions::default(),
                speaker_engine: crate::options::SpeakerEngineName::Pyannote,
                expected_speakers: None,
                output_mode: mode,
            });
            submission.files = vec![FilePayload {
                filename: source.into(),
                content: String::new(),
            }];
            assert_eq!(
                submission.validate_source_kinds().is_ok(),
                accepted,
                "{source}"
            );
        }
    }

    /// A transcribe request in a language with no boundary model is refused at
    /// submission with the route's message, unless the Stanza fallback is
    /// authorized; a language with a boundary model needs no opt-in. This is
    /// the refusal the plan already made per file after the job was accepted.
    #[test]
    fn transcribe_in_an_unsegmentable_language_is_refused_at_submission() {
        let refused = transcribe_submission("spa", AsrEngineName::RevAi);
        let err = refused
            .validate()
            .expect_err("Spanish has no boundary model and no opt-in");
        assert!(err.to_string().contains("spa"), "{err}");
        assert!(err.to_string().contains("utseg_fallback"), "{err}");

        let mut authorized = transcribe_submission("spa", AsrEngineName::RevAi);
        if let CommandOptions::Transcribe(opts) = &mut authorized.options {
            opts.utseg_fallback = true.into();
        }
        authorized
            .validate()
            .expect("the opt-in makes Spanish segmentable");

        transcribe_submission("eng", AsrEngineName::RevAi)
            .validate()
            .expect("English has a boundary model");
    }

    #[test]
    fn transcribe_taiwanese_qwen_preserves_its_language() {
        transcribe_submission("nan", AsrEngineName::HkQwen)
            .validate()
            .expect("Taiwanese Qwen transcription uses native ASR boundaries");
        let error = transcribe_submission("nan", AsrEngineName::RevAi)
            .validate()
            .expect_err("native boundaries do not add Rev language support");
        assert!(error.to_string().contains("'rev'"), "{error}");
        // Taiwanese has no Stanza model: the registry refuses it for utseg.
        let registry = crate::stanza_registry::StanzaRegistry::admitting(&["eng"]).shared();
        assert!(
            validate_language_with_registry(
                &utseg_submission("nan")
                    .validate()
                    .expect("the submission validates"),
                &registry
            )
            .is_err()
        );
    }

    /// Timing recovery asks stock Whisper's token table, and the refusal
    /// derives its alternative from the engines that do support the language.
    #[test]
    fn whisper_timing_recovery_admits_exactly_the_languages_with_a_token() {
        let nan = LanguageCode3::try_new("nan").expect("language code");
        let error = validate_utr_language_support(&nan, &UtrEngine::Whisper)
            .expect_err("no Whisper token for Taiwanese");
        let message = error.to_string();
        assert!(
            message.contains(UtrEngine::HkTencent.selection_name()),
            "{message}"
        );
        for admitted in ["yue", "ell", "jav"] {
            let lang = LanguageCode3::try_new(admitted).expect("language code");
            validate_utr_language_support(&lang, &UtrEngine::Whisper).expect(admitted);
        }
    }

    /// Each ASR engine is admitted for exactly its own runtime's languages.
    ///
    /// Stock Whisper: Zulu has an ISO 639-1 code and no Whisper token (the
    /// case an ISO guess admitted), Taiwanese has neither; Greek is admitted
    /// (its registry name used to fail in the worker), as is Javanese under
    /// Whisper's own `jw`. whisper.cpp's narrower table refuses Swahili, and
    /// that refusal names the engines whose tables cover it.
    #[test]
    fn each_asr_engine_is_admitted_for_its_own_runtimes_languages() {
        let lang = |raw: &str| LanguageCode3::try_new(raw).expect("language code");
        for refused in ["zul", "nan"] {
            let error = validate_asr_language_support(&lang(refused), &AsrEngineName::Whisper)
                .expect_err(refused);
            assert!(
                error
                    .to_string()
                    .contains(AsrEngineName::HkQwen.selection_name()),
                "{error}"
            );
        }
        for admitted in ["ell", "jav", "yue", "eng"] {
            validate_asr_language_support(&lang(admitted), &AsrEngineName::Whisper)
                .expect(admitted);
        }
        validate_asr_language_support(&lang("ell"), &AsrEngineName::WhisperRs)
            .expect("Greek is in whisper.cpp's table");
        let error = validate_asr_language_support(&lang("swa"), &AsrEngineName::WhisperRs)
            .expect_err("Swahili is not in whisper.cpp's table");
        assert!(
            error.to_string().contains("covers it: rev, whisper."),
            "{error}"
        );
        validate_asr_language_support(&lang("nan"), &AsrEngineName::WhisperHub)
            .expect("a fine-tune may cover a language stock Whisper lacks");
        // The whole submission refuses through the same check.
        assert!(
            transcribe_submission("zul", AsrEngineName::Whisper)
                .validate()
                .is_err()
        );
    }

    /// The refusal text the book quotes (language-code-resolution.md), with
    /// both lists derived: Rev.AI has no Hakka, and no table lists it.
    #[test]
    fn the_asr_refusal_reads_as_the_book_quotes_it() {
        let hakka = LanguageCode3::try_new("hak").expect("language code");
        let error = validate_asr_language_support(&hakka, &AsrEngineName::RevAi)
            .expect_err("Rev.AI has no Hakka");
        assert_eq!(
            error.to_string(),
            "ASR engine 'rev' cannot be asked for language 'hak'. Engines that answer for \
             their own languages: whisper_hub, tencent, aliyun, funaudio, qwen (whisper_hub \
             needs an explicit model_id for a language with no default fine-tune). \
             Supported languages: book/src/batchalign/reference/language-code-resolution.md"
        );
    }

    fn utseg_submission(lang: &str) -> JobSubmission {
        JobSubmission {
            command: ReleasedCommand::Utseg,
            lang: LanguageSpec::Resolved(LanguageCode3::try_new(lang).expect("test lang")),
            num_speakers: NumSpeakers(1),
            files: vec![sample_chat_file()],
            media_files: vec![],
            media_mapping: Default::default(),
            media_subdir: Default::default(),
            source_dir: Default::default(),
            options: CommandOptions::Utseg(UtsegOptions {
                common: CommonOptions::default(),
                // The Stanza route, which is what the registry admits.
                utseg_fallback: crate::params::UtsegFallbackPolicy::AllowStanza,
            }),
            paths_mode: false,
            source_paths: vec![],
            output_paths: vec![],
            display_names: vec![],
            debug_traces: false,
            before_paths: vec![],
        }
    }

    /// A legal align submission: align has no `--lang`, so its language is
    /// `PerFile`. The `lang` parameter exists so a test can build the illegal
    /// job-level shape and assert that `validate()` refuses it.
    fn align_submission(lang: LanguageSpec, utr_engine: Option<UtrEngine>) -> JobSubmission {
        JobSubmission {
            command: ReleasedCommand::Align,
            lang,
            num_speakers: NumSpeakers(1),
            files: vec![],
            media_files: vec![],
            media_mapping: Default::default(),
            media_subdir: Default::default(),
            source_dir: Default::default(),
            options: CommandOptions::Align(AlignOptions {
                common: CommonOptions::default(),
                utr: crate::options::AlignUtrOptions {
                    engine: utr_engine,
                    ..Default::default()
                },
                ..AlignOptions::default()
            }),
            paths_mode: true,
            source_paths: vec!["/tmp/test.cha".into()],
            output_paths: vec!["/tmp/out.cha".into()],
            display_names: vec![],
            debug_traces: false,
            before_paths: vec![],
        }
    }

    /// Build a minimal transcribe submission parameterized by language and
    /// ASR engine. Used by the deny-list tests below to exercise the
    /// validation path without spinning up a real server.
    fn transcribe_submission(lang: &str, asr_engine: AsrEngineName) -> JobSubmission {
        JobSubmission {
            command: ReleasedCommand::Transcribe,
            lang: LanguageSpec::try_from(lang).expect("test lang"),
            num_speakers: NumSpeakers(1),
            files: vec![],
            media_files: vec![],
            media_mapping: Default::default(),
            media_subdir: Default::default(),
            source_dir: Default::default(),
            options: CommandOptions::Transcribe(TranscribeOptions {
                auto_speakers: false,
                speaker_roster: None,
                common: CommonOptions::default(),
                asr_engine,
                diarize: false,
                wor: false.into(),
                merge_abbrev: false.into(),
                utseg_fallback: false.into(),
                batch_size: 8,
            }),
            paths_mode: true,
            source_paths: vec!["/tmp/test.mp3".into()],
            output_paths: vec!["/tmp/out.cha".into()],
            display_names: vec![],
            debug_traces: false,
            before_paths: vec![],
        }
    }

    /// A benchmark submission naming `source_paths` as its inputs.
    fn benchmark_submission(source_paths: Vec<&str>) -> JobSubmission {
        JobSubmission {
            command: ReleasedCommand::Benchmark,
            lang: LanguageSpec::Resolved(LanguageCode3::eng()),
            num_speakers: NumSpeakers(1),
            files: vec![],
            media_files: vec![],
            media_mapping: Default::default(),
            media_subdir: Default::default(),
            source_dir: Default::default(),
            options: CommandOptions::Benchmark(crate::options::BenchmarkOptions {
                common: CommonOptions::default(),
                asr_engine: AsrEngineName::Whisper,
                wor: true.into(),
            }),
            paths_mode: true,
            output_paths: source_paths
                .iter()
                .map(|_| batchalign_types::paths::ClientPath::from("/tmp/out.cha"))
                .collect(),
            source_paths: source_paths.into_iter().map(Into::into).collect(),
            display_names: vec![],
            debug_traces: false,
            before_paths: vec![],
        }
    }

    /// The ordinary shape: benchmark is given recordings.
    #[test]
    fn benchmark_accepts_audio_sources() {
        benchmark_submission(vec!["/corpus/session.mp3"])
            .validate()
            .expect("benchmark takes audio sources");
    }

    /// RED FIRST: a CHAT transcript submitted to `benchmark` is refused HERE,
    /// while its name can still be quoted back.
    ///
    /// It used to be accepted. Benchmark's planner makes every discovered input
    /// a recording and derives the gold transcript beside it by replacing the
    /// extension, so a submitted `.cha` became a work unit whose audio was the
    /// transcript and whose gold was itself; the pipeline then passed the
    /// transcript to `ensure_wav`, which passes it to ffmpeg. The gold is
    /// derived, never submitted, so naming it is a category error rather than a
    /// second input.
    #[test]
    fn benchmark_refuses_a_chat_source_and_names_it() {
        let error = benchmark_submission(vec!["/corpus/session.mp3", "/corpus/session.cha"])
            .validate()
            .expect_err("a CHAT file is not a benchmark source");

        let message = error.to_string();
        assert!(
            message.contains("session.cha"),
            "the refusal must name the file that was passed: {message}"
        );
        assert!(
            message.contains("benchmark"),
            "the refusal must name the command: {message}"
        );
    }

    /// The refusal is scoped to benchmark's planner, which is the only one
    /// that derives a gold companion from the source. Every CHAT-consuming
    /// command still takes `.cha` sources, which is what stops this check from
    /// being a blanket extension rule.
    #[test]
    fn a_chat_consuming_command_still_accepts_chat_sources() {
        let mut submission = morphotag_submission();
        submission.paths_mode = true;
        submission.files.clear();
        submission.source_paths = vec!["/corpus/session.cha".into()];
        submission.output_paths = vec!["/corpus/out/session.cha".into()];
        submission
            .validate()
            .expect("morphotag consumes CHAT sources");
    }

    // --- RED: known-broken (engine, language) pair deny-list -----------------
    //
    // As of 2026-04-22, Rev.AI's Malayalam (lang=ml / iso3=mal) ASR is
    // unusable in practice. A ~1-minute Malayalam sample re-submitted
    // directly to Rev.AI with language=ml returned 55 text elements
    // comprising Korean Hangul mixed with Malayalam vowel signs
    // ('모두െ'), stray Latin words ('occurrence', 'Moo', 'Take', 'Me',
    // 'ganhar', 'segueiasm'), bare Gurmukhi/Punjabi tokens in the final
    // third of the transcript, U+FFFD replacement characters inside
    // tokens (');�', 'philan�ുടഖ഻ിറ്'), and semicolon+paren punctuation
    // as "words" (');�'). Evidence is kept in an operational workspace
    // outside this repo; see the strategy doc for the procedure.
    //
    // `RevSupported::for_iso3("mal")` maps to "ml" which Rev.AI accepts
    // but the result is cross-script garbage that no CHAT validator can
    // accept. Propagating that output produces confusing late-stage E220 /
    // E330 validation errors on arbitrary tokens; users have no way to tell
    // it was the ASR that failed, not their transcript.
    //
    // The fix is to extend `validate_language_support()` with a known-broken
    // deny-list that rejects unusable (engine, language) pairs at submission
    // time and points the user at a working alternative.
    #[test]
    fn transcribe_rev_on_malayalam_is_rejected_as_known_broken() {
        let submission = transcribe_submission("mal", AsrEngineName::RevAi);
        let err = submission
            .validate()
            .expect_err("Rev.AI + Malayalam must be rejected at preflight");
        let msg = err.to_string();
        assert!(
            msg.contains("mal") || msg.contains("Malayalam"),
            "error must name the offending language; got: {msg}"
        );
        assert!(
            msg.contains("whisper_hub"),
            "error must recommend --asr-engine whisper_hub specifically \
             (stock whisper is also empirically broken for mal; see the \
             strategy doc); got: {msg}"
        );
        // The message must explain *why* (quality / known-broken), so the
        // user understands this isn't their file.
        let low = msg.to_lowercase();
        assert!(
            low.contains("known") || low.contains("quality") || low.contains("unusable"),
            "error must explain quality / known-broken reason; got: {msg}"
        );
    }

    /// A code-switched pair is withheld from transcription at submission, in
    /// either order and on every engine, with the measured reason and what to
    /// run instead; every other command refuses a pair as not its question.
    /// Engine admission withholds a pair as well, for a job saved under an
    /// earlier build and restarted without resubmission.
    #[test]
    fn a_language_pair_is_withheld_from_transcription_and_refused_elsewhere() {
        for (pair, engine) in [
            ("eng,spa", AsrEngineName::RevAi),
            ("spa,eng", AsrEngineName::RevAi),
            ("eng,spa", AsrEngineName::Whisper),
            ("eng,fra", AsrEngineName::RevAi),
        ] {
            let mut submission = transcribe_submission(pair, engine);
            if let CommandOptions::Transcribe(opts) = &mut submission.options {
                opts.utseg_fallback = true.into();
            }
            let refusal = submission
                .validate()
                .expect_err("a pair is withheld from transcription")
                .to_string();
            assert!(refusal.contains(pair), "{refusal}");
            assert!(refusal.contains("withheld"), "{refusal}");
            assert!(
                refusal.contains("English where Spanish was spoken"),
                "{refusal}"
            );
            assert!(refusal.contains("--lang spa"), "{refusal}");
        }

        let mut utseg = utseg_submission("eng");
        utseg.lang = LanguageSpec::try_from("eng,spa").expect("a pair");
        let refused = utseg
            .validate()
            .expect_err("utseg runs under one language")
            .to_string();
        assert!(refused.contains("takes one language"), "{refused}");

        let mut morphotag = morphotag_submission();
        morphotag.lang = LanguageSpec::try_from("eng,spa").expect("a pair");
        assert!(
            morphotag.validate().is_err(),
            "per-file commands take no language"
        );
    }

    /// RED FIRST: `auto_speakers` was refused for every non-Rev recognizer,
    /// even with a dedicated diarizer that infers the count. It is admitted
    /// wherever the speaker engine takes it, and refused, by name, only by a
    /// recognizer whose integrated diarization must be given the count and
    /// that is the run's one speaker engine.
    #[test]
    fn auto_speakers_is_refused_only_where_the_speaker_engine_cannot_infer() {
        let mut submission = transcribe_submission("eng", AsrEngineName::Whisper);
        let CommandOptions::Transcribe(options) = &mut submission.options else {
            panic!("transcribe")
        };
        options.auto_speakers = true;
        options.diarize = true;
        submission
            .validate()
            .expect("a dedicated diarizer infers the count whatever the recognizer");
        let CommandOptions::Transcribe(options) = &mut submission.options else {
            panic!("transcribe")
        };
        options.asr_engine = AsrEngineName::RevAi;
        submission
            .validate()
            .expect("Rev automatic count is supported");
        let CommandOptions::Transcribe(options) = &mut submission.options else {
            panic!("transcribe")
        };
        options.asr_engine = AsrEngineName::HkTencent;
        // The speaker admission is what this test is about, so the language
        // is one Tencent's engines recognize.
        submission.lang = LanguageSpec::Resolved(LanguageCode3::yue());
        submission
            .validate()
            .expect("with a dedicated diarizer, Tencent is asked for no separation");
        let CommandOptions::Transcribe(options) = &mut submission.options else {
            panic!("transcribe")
        };
        options.diarize = false;
        let message = submission
            .validate()
            .expect_err("Tencent alone must be given the count")
            .to_string();
        assert!(message.contains("automatic speaker counts"), "{message}");
        assert!(message.contains("tencent"), "{message}");
        assert!(message.contains("--diarization enabled"), "{message}");
    }

    /// Guards: A roster must name exactly the job's recordings, come in paths mode without auto_speakers, and give each recording a count its speaker engines can take.
    /// Kind: policy
    /// Not a type: The roster's keys and the job's source list are submitted separately, and whether they match is a relation between two values no single type holds.
    /// State: none
    /// Concurrency: none
    #[test]
    fn a_speaker_roster_must_match_the_job_and_its_engines() {
        use crate::options::{RosterSpeakerCount, SpeakerRoster};
        let two = std::num::NonZeroU8::new(2).expect("two");
        let exact = RosterSpeakerCount::Exactly { count: two };
        let floor = RosterSpeakerCount::AtLeast { count: two };
        let submit = |rows: &[(&str, RosterSpeakerCount)], diarize: bool| {
            let mut submission = transcribe_submission("eng", AsrEngineName::RevAi);
            submission.source_paths = vec!["/rec/a.wav".into(), "/rec/b.wav".into()];
            submission.output_paths = vec!["/out/a.cha".into(), "/out/b.cha".into()];
            let CommandOptions::Transcribe(options) = &mut submission.options else {
                panic!("the helper builds transcribe options")
            };
            options.diarize = diarize;
            options.speaker_roster = Some(
                SpeakerRoster::new(
                    rows.iter()
                        .map(|(path, count)| ((*path).into(), *count))
                        .collect(),
                )
                .expect("test: a roster with rows"),
            );
            submission
        };
        let refusal = |submission: JobSubmission| {
            submission
                .validate()
                .expect_err("the roster is refused")
                .to_string()
        };

        submit(&[("/rec/a.wav", exact), ("/rec/b.wav", exact)], false)
            .validate()
            .expect("a roster naming every recording with an exact count");
        submit(&[("/rec/a.wav", floor), ("/rec/b.wav", exact)], true)
            .validate()
            .expect("a lower bound with a dedicated diarizer");

        let missing = refusal(submit(&[("/rec/a.wav", exact)], false));
        assert!(
            missing.contains("no row") && missing.contains("/rec/b.wav"),
            "{missing}"
        );
        let stranger = refusal(submit(
            &[
                ("/rec/a.wav", exact),
                ("/rec/b.wav", exact),
                ("/rec/c.wav", exact),
            ],
            false,
        ));
        assert!(stranger.contains("/rec/c.wav"), "{stranger}");
        // Rev.AI's own diarization takes only an exact count.
        let rev_floor = refusal(submit(
            &[("/rec/a.wav", floor), ("/rec/b.wav", exact)],
            false,
        ));
        assert!(
            rev_floor.contains("/rec/a.wav") && rev_floor.contains("at least 2"),
            "{rev_floor}"
        );
        assert!(rev_floor.contains("--diarization enabled"), "{rev_floor}");

        let mut auto = submit(&[("/rec/a.wav", exact), ("/rec/b.wav", exact)], false);
        let CommandOptions::Transcribe(options) = &mut auto.options else {
            panic!("the helper builds transcribe options")
        };
        options.auto_speakers = true;
        assert!(refusal(auto).contains("auto_speakers"));

        let mut content = submit(&[("/rec/a.wav", exact)], false);
        content.paths_mode = false;
        content.source_paths.clear();
        content.output_paths.clear();
        content.media_files = vec!["a.wav".into()];
        assert!(refusal(content).contains("paths mode"));
    }

    /// Guards: A content-mode submission with neither a file nor a media file is refused at validation, before any job exists.
    /// Kind: policy
    /// Not a type: `JobSubmission` carries both modes' input lists side by side and `paths_mode` says which one counts, so an empty content list is representable on the wire; a submission split into content and paths variants, each non-empty, is owed.
    /// State: none
    /// Concurrency: none
    #[test]
    fn a_content_mode_submission_with_no_files_is_refused() {
        let mut submission = transcribe_submission("eng", AsrEngineName::RevAi);
        submission.paths_mode = false;
        submission.source_paths.clear();
        submission.output_paths.clear();
        let message = submission
            .validate()
            .expect_err("a job with no input is refused")
            .to_string();
        assert!(message.contains("at least one file"), "{message}");
    }

    /// Diarization with a speaker count of one is refused at SUBMISSION.
    ///
    /// Policy: a diarization count is exactly N (N at
    /// least 2) or automatic. One is neither. It is refused rather than quietly
    /// read as automatic, because asking to separate speakers while asserting
    /// there is one speaker is a contradiction, and inferring the count would
    /// do something other than what was asked.
    ///
    /// What it used to do was obey. The count reached the diarizer, which
    /// returned a single track, which is why diarized runs produced one `PAR0`
    /// and the two `ml_golden` "surfaces multiple speakers" tests failed with the
    /// very count they submitted.
    #[test]
    fn diarization_with_a_count_of_one_is_refused_at_submission() {
        let mut submission = transcribe_submission("eng", AsrEngineName::Whisper);
        let CommandOptions::Transcribe(options) = &mut submission.options else {
            panic!("the helper builds transcribe options")
        };
        options.diarize = true;

        // The helper submits one speaker, which is the contradiction.
        let message = submission
            .validate()
            .expect_err("separating the speakers of a one-speaker recording is not a request")
            .to_string();
        assert!(message.contains("speaker count of 1"), "{message}");
        // Every remedy the operator actually has, named.
        assert!(message.contains("2 or more"), "{message}");
        assert!(message.contains("omit diarization"), "{message}");
        assert!(message.contains("auto_speakers"), "{message}");

        submission.num_speakers = NumSpeakers(2);
        submission
            .validate()
            .expect("two speakers is a question a diarizer can answer");

        // One speaker and no diarization is ordinary single-speaker
        // transcription, and stays legal: the refusal is about the PAIR.
        submission.num_speakers = NumSpeakers(1);
        let CommandOptions::Transcribe(options) = &mut submission.options else {
            panic!("the helper builds transcribe options")
        };
        options.diarize = false;
        submission
            .validate()
            .expect("a single-speaker transcription asks nothing of a diarizer");
    }

    /// A checkpoint the selected engine reads is recorded in provenance byte
    /// for byte, so one that is not stamp-safe text is refused when the
    /// options are parsed, before the job is queued. The same override on an
    /// engine that reads no checkpoint is not the engine's to refuse.
    #[test]
    fn submission_refuses_a_checkpoint_provenance_could_not_record() {
        use crate::types::engines::FUNAUDIO_MODEL_OVERRIDE_KEY;

        // English: the checkpoint is refused before any language check, and
        // Rev.AI (the second half) supports it.
        let mut submission = transcribe_submission("eng", AsrEngineName::HkFunaudio);
        let CommandOptions::Transcribe(options) = &mut submission.options else {
            panic!("transcribe")
        };
        options.common.engine_overrides.extras.insert(
            FUNAUDIO_MODEL_OVERRIDE_KEY.to_owned(),
            "paraformer | zh".to_owned(),
        );
        let message = submission
            .validate()
            .expect_err("unrecordable checkpoint")
            .to_string();
        assert!(message.contains(FUNAUDIO_MODEL_OVERRIDE_KEY), "{message}");

        let CommandOptions::Transcribe(options) = &mut submission.options else {
            panic!("transcribe")
        };
        options.asr_engine = AsrEngineName::RevAi;
        submission
            .validate()
            .expect("Rev reads no FunAudio checkpoint");
    }

    /// Guard rail: the deny-list must not over-reject. `eng` + Rev.AI is the
    /// default path used by every English-language job on the fleet and
    /// must keep passing validation.
    #[test]
    fn transcribe_rev_on_english_remains_valid() {
        let submission = transcribe_submission("eng", AsrEngineName::RevAi);
        submission
            .validate()
            .expect("eng + Rev.AI must remain valid; deny-list must not over-reject");
    }

    /// `whisperx` and `whisper_oai` are accepted engine NAMES with no
    /// implementation anywhere in the tree. Selecting one used to fall through
    /// a catch-all arm to stock local Whisper, so the job ran a different
    /// engine than the one asked for and said so nowhere. Submission is the
    /// boundary where that must be refused, because it is the one the operator
    /// sees before any work starts.
    #[test]
    fn submission_refuses_unimplemented_asr_engines() {
        for engine in [AsrEngineName::WhisperX, AsrEngineName::WhisperOai] {
            let wire_name = engine.as_wire_name();
            let error = transcribe_submission("eng", engine)
                .validate()
                .expect_err("an unimplemented engine must be refused at submission");
            let message = error.to_string();
            assert!(
                message.contains(wire_name),
                "the refusal must name the engine that was asked for; got: {message}"
            );
            assert!(
                message.contains("not implemented"),
                "the refusal must say the engine is missing, not merely unsupported; \
                 got: {message}"
            );
            assert!(
                message.contains("whisper_rs"),
                "the refusal must name engines that DO work, derived from the same \
                 function that refused this one; got: {message}"
            );
        }
    }

    #[test]
    fn submission_rejects_required_cache_combined_with_refresh() {
        let mut submission = transcribe_submission("eng", AsrEngineName::RevAi);
        let common = match &mut submission.options {
            CommandOptions::Transcribe(options) => &mut options.common,
            _ => panic!("helper must build transcribe options"),
        };
        common.require_media_cache = true;
        common.override_media_cache = true;

        let error = submission
            .validate()
            .expect_err("one job cannot both require and refresh media evidence");

        assert!(error.to_string().contains("mutually exclusive"));
    }

    #[test]
    fn submission_rejects_unknown_selective_cache_task() {
        let mut submission = transcribe_submission("eng", AsrEngineName::RevAi);
        let common = match &mut submission.options {
            CommandOptions::Transcribe(options) => &mut options.common,
            _ => panic!("helper must build transcribe options"),
        };
        common.override_media_cache_tasks = vec!["rev_asr_evidnce".to_owned()];

        let error = submission
            .validate()
            .expect_err("an unknown experiment cache domain must fail closed");

        assert!(error.to_string().contains("rev_asr_evidnce"));
    }

    /// Whisper is a fallback alternative for languages where the stock
    /// model still produces usable output. It must itself pass validation
    /// for Malayalam submissions so any downstream escalation from Rev.AI
    /// (or any other engine) doesn't hit a second validation failure.
    ///
    /// Caveat: empirical evaluation (2026-04-22) showed stock
    /// Whisper's Malayalam output is *also* broken, it collapses into
    /// Khmer/Gurmukhi loops and hallucinates "Thank you for watching."
    /// That is why the Rev.AI deny-list for ``mal`` now recommends
    /// ``whisper_hub``, not ``whisper``. This test remains as a *validation*
    /// guard rail (API-supported), not a quality claim.
    ///
    /// Malayalam has no `TalkBank` boundary model either, so the submission
    /// authorizes the Stanza segmentation fallback: the ASR engine is what this
    /// test is about, and without the opt-in the route, not the engine, refuses.
    #[test]
    fn transcribe_whisper_on_malayalam_passes_validation() {
        let mut submission = transcribe_submission("mal", AsrEngineName::Whisper);
        if let CommandOptions::Transcribe(opts) = &mut submission.options {
            opts.utseg_fallback = true.into();
        }
        submission
            .validate()
            .expect("whisper + mal must pass validation; quality caveats live in the book");
    }

    /// ``whisper_hub`` is the recommended alternative in the updated
    /// Rev.AI deny-list error message (see
    /// ``book/src/batchalign/reference/revai-language-quality-strategy.md``). For
    /// the recommendation to be viable, ``whisper_hub`` + ``mal`` must
    /// pass validation itself.
    #[test]
    fn transcribe_whisper_hub_on_malayalam_passes_validation() {
        let mut submission = transcribe_submission("mal", AsrEngineName::WhisperHub);
        if let CommandOptions::Transcribe(opts) = &mut submission.options {
            opts.utseg_fallback = true.into();
        }
        submission.validate().expect(
            "whisper_hub + mal must pass validation so the deny-list \
             recommendation is viable",
        );
    }

    #[test]
    fn morphotag_per_file_passes_validation() {
        // The only legal morphotag submission shape: PerFile lang.
        let submission = morphotag_submission();
        submission
            .validate()
            .expect("morphotag with LanguageSpec::PerFile must pass validation");
    }

    /// 2026-05-03 incident regression test. A morphotag job-level
    /// `Resolved(eng)` was the historical placeholder; submission-time
    /// validation must reject it so it never appears in job records or
    /// leaks into worker pre-warming.
    #[test]
    fn morphotag_resolved_lang_is_rejected() {
        let submission = morphotag_submission_with_lang(LanguageSpec::Resolved(
            LanguageCode3::try_new("eng").unwrap(),
        ));
        let err = submission
            .validate()
            .expect_err("morphotag with Resolved(eng) must be rejected");
        assert!(
            err.to_string().contains("LanguageSpec::PerFile"),
            "rejection message must point at PerFile remedy: {err}"
        );
    }

    #[test]
    fn morphotag_auto_lang_is_rejected() {
        let submission = morphotag_submission_with_lang(LanguageSpec::Auto);
        let err = submission
            .validate()
            .expect_err("morphotag with Auto must be rejected (Auto is an ASR-engine signal)");
        assert!(err.to_string().contains("LanguageSpec::PerFile"));
    }

    /// Mirror coverage: utseg DOES take an explicit `--lang`, so it must
    /// continue to reject `PerFile` (the per-file variant is reserved for
    /// morphotag, translate, coref).
    #[test]
    fn utseg_per_file_lang_is_rejected() {
        let mut submission = utseg_submission("eng");
        submission.lang = LanguageSpec::PerFile;
        let err = submission
            .validate()
            .expect_err("utseg with PerFile must be rejected");
        assert!(
            err.to_string()
                .contains("does not accept LanguageSpec::PerFile")
        );
    }

    #[test]
    fn utseg_with_unsupported_language_fails() {
        // The registry is the one authority: the request alone carries no
        // static list to refuse with.
        let submission = utseg_submission("xyz");
        submission
            .validate()
            .expect("no static Stanza list refuses a language at request validation");

        use crate::stanza_registry::StanzaProcessor::{Constituency, Pos, Tokenize};
        let registry = crate::stanza_registry::StanzaRegistry::serving(&[(
            "kaz",
            &[Tokenize, Pos, Constituency],
        )])
        .shared();
        let err = validate_language_with_registry(
            &submission.validate().expect("the submission validates"),
            &registry,
        )
        .unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("'xyz' is not supported by Stanza") && message.contains("no model"),
            "{message}"
        );
        assert!(
            message.contains("kaz"),
            "the help lists the registry's languages: {message}"
        );
        validate_language_with_registry(
            &utseg_submission("kaz")
                .validate()
                .expect("the submission validates"),
            &registry,
        )
        .expect("a language the registry admits passes");
    }

    /// RED FIRST: utseg was held to the Stanza requirement whatever its
    /// route, and a language with no segmenter at all passed submission and
    /// failed at dispatch. The requirement is now the route's: a boundary
    /// model needs no Stanza catalog entry, and a language with no route is
    /// refused by validation, before any registry, with the remedy.
    #[test]
    fn utseg_submission_is_held_to_its_routes_requirement() {
        let no_stanza = crate::stanza_registry::StanzaRegistry::admitting(&[]).shared();
        let mut english = utseg_submission("eng");
        let CommandOptions::Utseg(options) = &mut english.options else {
            unreachable!("utseg fixture")
        };
        options.utseg_fallback = crate::params::UtsegFallbackPolicy::Refuse;
        validate_language_with_registry(
            &english.validate().expect("the submission validates"),
            &no_stanza,
        )
        .expect("the boundary-model route reads no Stanza output");

        let mut spanish = utseg_submission("spa");
        let CommandOptions::Utseg(options) = &mut spanish.options else {
            unreachable!("utseg fixture")
        };
        options.utseg_fallback = crate::params::UtsegFallbackPolicy::Refuse;
        // Refused by validation itself, registry or not: the direct path and
        // a fresh server with no catalog refuse it too.
        let refusal = spanish
            .validate()
            .expect_err("no boundary model and no authorized fallback");
        assert!(
            refusal.to_string().contains("--utseg-fallback-stanza"),
            "{refusal}"
        );

        use crate::stanza_registry::StanzaProcessor::{Pos, Tokenize};
        let without_constituency =
            crate::stanza_registry::StanzaRegistry::serving(&[("spa", &[Tokenize, Pos])]).shared();
        let refusal = validate_language_with_registry(
            &utseg_submission("spa")
                .validate()
                .expect("the submission validates"),
            &without_constituency,
        )
        .expect_err("the Stanza route needs a constituency parser");
        assert!(refusal.to_string().contains("constituency"), "{refusal}");
    }

    /// RED FIRST: utseg was admitted by morphotag's requirement, so a
    /// language whose catalog entry ships constituency but no lemmatizer
    /// (Vietnamese) was refused for utseg, which never loads one.
    #[test]
    fn utseg_is_admitted_by_its_own_requirement() {
        use crate::stanza_registry::StanzaProcessor::{Constituency, Depparse, Pos, Tokenize};
        let registry = crate::stanza_registry::StanzaRegistry::serving(&[(
            "vie",
            &[Tokenize, Pos, Depparse, Constituency],
        )])
        .shared();
        validate_language_with_registry(
            &utseg_submission("vie")
                .validate()
                .expect("the submission validates"),
            &registry,
        )
        .expect("utseg needs no lemmatizer");
    }

    /// Align's UTR engine is checked against each FILE's language once that
    /// file's timing state is known, never at submission: the submission has
    /// no language to check it against.
    #[test]
    fn align_with_a_utr_engine_does_not_fail_request_validation() {
        let submission = align_submission(LanguageSpec::PerFile, Some(UtrEngine::RevAi));
        assert!(
            submission.validate().is_ok(),
            "align defers UTR language checks to each file's `@Languages:`"
        );
    }

    /// An align job carrying a job-level language is the placeholder the job
    /// record used to hold (`eng`, until 2026-11-03), and it is refused by name
    /// at the wire boundary like morphotag's.
    #[test]
    fn align_with_a_job_level_language_is_refused_by_name() {
        let submission = align_submission(LanguageSpec::Resolved(LanguageCode3::eng()), None);
        let refusal = submission
            .validate()
            .expect_err("align has no --lang; a job-level language is a placeholder");
        assert!(
            refusal.to_string().contains("'align' has no --lang"),
            "{refusal}"
        );
    }

    /// Rev.AI cannot do Cantonese, and the user is told what can.
    ///
    /// This used to pin the exact sentence `"Use --utr-engine whisper"`, which
    /// made the prose the contract: the remedy could not gain the Cantonese
    /// engine, or lose the flag name it had outlived, without a test failing
    /// for the wrong reason. It now asserts that a working engine is offered.
    /// Which engines those are, and that the list cannot disagree with the
    /// verdict, is covered in `utr_language_support_tests`.
    #[test]
    fn utr_runtime_validation_rejects_rev_for_unsupported_language() {
        let err =
            validate_utr_language_support(&LanguageCode3::yue(), &UtrEngine::RevAi).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("requires utterance timing recovery"),
            "expected stage-aware UTR error, got: {err}"
        );
        assert!(
            message.contains(UtrEngine::Whisper.selection_name()),
            "local Whisper does support yue and must be offered: {err}"
        );
    }

    #[test]
    fn utr_runtime_validation_allows_whisper_for_yue() {
        assert!(validate_utr_language_support(&LanguageCode3::yue(), &UtrEngine::Whisper).is_ok());
    }
}

#[cfg(test)]
mod fa_language_support_tests {
    use super::*;
    use crate::types::engines::LanguageSupport;

    /// Only the primary declared, the ordinary case.
    fn only(code: &str) -> DeclaredLanguages {
        DeclaredLanguages::from_header([code]).expect("a readable header")
    }

    /// Run the admission for one engine.
    ///
    /// The tests care about the engine and the declaration; the rest of
    /// [`FaParams`] is whatever the align dispatch would have built, and none
    /// of it reaches the check. Written out rather than reached for through a
    /// `Default`, which `FaParams` deliberately does not have: an engine is
    /// exactly the kind of fact a default would fabricate.
    fn admit(
        declared: DeclaredLanguages,
        engine: FaEngineName,
    ) -> Result<AdmittedFaParams, ValidationError> {
        validate_fa_language_support(
            declared,
            FaParams {
                boundaries: crate::options::AlignBoundaryOptions {
                    word_gaps: crate::chat_ops::fa::WordGapHealing::Heal,
                    existing_wor_boundaries:
                        crate::chat_ops::fa::ExistingWorBoundaryPolicy::Preserve,
                    end_overlap_policy: crate::chat_ops::fa::EndOverlapPolicy::ClampAllAdjacent,
                    main_bullets: crate::chat_ops::fa::MainBulletPolicy::DeriveFromWords,
                },
                whisper_text: crate::chat_ops::fa::WhisperTextMode::SpaceJoined,
                engine,
                cache_policy: crate::types::params::CachePolicy::UseCache,
                wor_tier: crate::types::params::WorTierPolicy::Include,
                bullet_repair: true,
                review_level: crate::chat_ops::fa::ReviewLevel::None,
            },
        )
    }

    /// An unparseable entry decides admission wherever it sits.
    ///
    /// The align dispatch used to resolve the primary itself, falling back to
    /// the job's `--lang` when the first header entry would not parse, and
    /// then hand `skip(1)` of the header over as the secondaries. The entry it
    /// could not read vanished: `@Languages: not-a-code, eng` with `--lang
    /// eng` was ADMITTED while `@Languages: eng, not-a-code` was refused, for
    /// identical content. Now an unreadable FIRST entry is refused by the
    /// header reader, by name, and an unreadable SECOND entry is refused by
    /// engine admission, by name; neither is dropped.
    #[test]
    fn an_unreadable_entry_is_refused_by_name_wherever_it_sits() {
        let Err(HeaderLanguageError::UnreadablePrimary { raw }) =
            DeclaredLanguages::from_header(["not-a-code", "eng"])
        else {
            panic!("an unreadable primary has nothing to stand in for it");
        };
        assert_eq!(raw, "not-a-code");

        let unreadable_second = DeclaredLanguages::from_header(["eng", "not-a-code"])
            .expect("the header supplies the primary");
        let second = admit(unreadable_second, FaEngineName::Qwen3)
            .expect_err("an unreadable entry cannot be shown supported wherever it sits");
        assert!(
            second.to_string().contains("not-a-code"),
            "the refusal must quote the entry it could not read: {second}"
        );
    }

    /// A missing header and an unreadable primary are different operator
    /// actions, so they are refused apart. Neither has a fallback: align has
    /// no `--lang` to stand in for the file's own declaration.
    #[test]
    fn a_missing_header_and_an_unreadable_primary_are_refused_apart() {
        assert!(matches!(
            DeclaredLanguages::from_header(Vec::<&str>::new()),
            Err(HeaderLanguageError::NoHeader)
        ));
        assert!(matches!(
            DeclaredLanguages::from_header(["not-a-code"]),
            Err(HeaderLanguageError::UnreadablePrimary { .. })
        ));
    }

    /// The Qwen3 aligner is refused for a language it has no label for, by
    /// name, and never by quietly aligning with something else.
    ///
    /// POLICY, so it stays a test: falling back to a language-general engine
    /// would produce a perfectly plausible `%wor` tier from a model the
    /// operator did not choose.
    #[test]
    fn qwen3_fa_refuses_an_unmapped_language_by_name() {
        let error = admit(only("deu"), FaEngineName::Qwen3)
            .expect_err("the Qwen3 aligner has no German label wired");
        let message = error.to_string();
        assert!(
            message.contains(FaEngineName::Qwen3.selection_name()),
            "the refusal must name the engine that refused: {message}"
        );
        assert!(
            message.contains("deu"),
            "the refusal must name the language: {message}"
        );
    }

    /// The refusal RENDERS exactly this, whitespace included.
    ///
    /// A WIRE-ish format: it is what an operator reads in a failed file's
    /// status, so it is a measurement of the rendered string rather than an
    /// invariant a type can hold. Pinned exactly because every other test here
    /// used `contains`, which is how the message shipped carrying a ten-space
    /// run before `'{lang}'`.
    #[test]
    fn the_unsupported_language_refusal_renders_exactly() {
        let message = admit(only("deu"), FaEngineName::Qwen3)
            .expect_err("German is unsupported")
            .to_string();
        assert_eq!(
            message,
            "The selected forced-alignment engine 'qwen3_fa' does not support language 'deu'. \
             Use --fa-engine with one of: wav2vec, whisper, cantonese."
        );
    }

    /// The remedy names engines that actually work for THIS language, derived
    /// from the same predicate that produced the rejection.
    #[test]
    fn a_rejection_suggests_only_engines_that_support_the_language() {
        let message = admit(only("deu"), FaEngineName::Qwen3)
            .expect_err("German is unsupported")
            .to_string();
        for engine in FaEngineName::ALL.iter().copied() {
            if engine == FaEngineName::Qwen3 {
                continue;
            }
            assert!(
                message.contains(engine.selection_name()),
                "{} supports deu and must be offered: {message}",
                engine.selection_name()
            );
        }
    }

    /// Every language the Python label map knows is admitted here.
    ///
    /// Guards: Every code the Qwen3 row lists is admitted for Qwen3, and the
    /// row is not a language-general one that would admit vacuously.
    /// Kind: policy
    /// Not a type: The two lists live in different languages and cannot be one
    /// value, so this pins our half; the Python half raises loudly on anything
    /// it cannot map, which catches a drift in the other direction.
    /// State: Authored one-language declarations pass through admission.
    /// Concurrency: The engine table is a constant read only.
    #[test]
    fn qwen3_fa_admits_every_language_its_label_map_covers() {
        let codes = match FaEngineName::Qwen3.language_support() {
            LanguageSupport::Only(codes) => codes,
            // A language-general aligner admits everything, so the loop below
            // would pass vacuously rather than pinning the label map.
            LanguageSupport::Any | LanguageSupport::ReadsLanguage => &[][..],
        };
        assert!(
            !codes.is_empty(),
            "the Qwen3 row must name the codes its Python label map covers"
        );
        for code in codes {
            assert!(
                admit(only(code), FaEngineName::Qwen3).is_ok(),
                "{code} is in the label map and must be admitted"
            );
        }
    }

    /// A SECONDARY declared language the engine cannot handle is refused too.
    ///
    /// POLICY, and the one this admission got wrong: `@Languages: eng, deu`
    /// used to be admitted because only the first entry was read, so every
    /// `[- deu]` utterance was aligned under the English label; the same
    /// content written `deu, eng` was refused.
    #[test]
    fn a_secondary_declared_language_is_admitted_on_its_own_merits() {
        let declared = DeclaredLanguages::from_header(["eng", "deu"]).expect("readable");
        let message = admit(declared, FaEngineName::Qwen3)
            .expect_err("German is unsupported wherever it is declared")
            .to_string();
        assert!(
            message.contains("deu") && message.contains("secondary"),
            "the refusal must name the secondary language and say it is one: {message}"
        );
    }

    /// Guards: The admitted align request retains the first declared language
    /// as its primary for either ordering of two supported codes.
    /// Kind: policy
    /// Not a type: The ordered header entries and the selected engine's
    /// language table decide the admission and the resulting primary language.
    /// State: Two authored headers pass through declaration and Qwen3 admission.
    /// Concurrency: The declarations are local and the engine label map is read only.
    #[test]
    fn the_proof_carries_the_headers_own_primary_in_either_order() {
        let yue_first = admit(
            DeclaredLanguages::from_header(["yue", "eng"]).expect("readable"),
            FaEngineName::Qwen3,
        )
        .expect("both codes are mapped");
        assert_eq!(yue_first.primary_language().as_ref(), "yue");

        let eng_first = admit(
            DeclaredLanguages::from_header(["eng", "yue"]).expect("readable"),
            FaEngineName::Qwen3,
        )
        .expect("both codes are mapped");
        assert_eq!(eng_first.primary_language().as_ref(), "eng");
    }

    /// The proof carries the engine that was actually checked.
    ///
    /// `params()` is what the align dispatch dispatches on, so an admission
    /// that checked one engine and handed back another would be the exact
    /// drift the proof exists to prevent, and no signature says the two are
    /// the same value.
    #[test]
    fn the_proof_carries_the_engine_that_was_checked() {
        let admitted =
            admit(only("yue"), FaEngineName::Qwen3).expect("Cantonese is in the label map");
        assert_eq!(admitted.params().engine, FaEngineName::Qwen3);

        let general = admit(only("deu"), FaEngineName::Wave2Vec)
            .expect("a language-general engine admits anything");
        assert_eq!(general.params().engine, FaEngineName::Wave2Vec);
    }

    /// Header ORDER is not what decides admission.
    #[test]
    fn header_order_does_not_decide_admission() {
        let eng_first = DeclaredLanguages::from_header(["eng", "deu"]).expect("readable");
        let deu_first = DeclaredLanguages::from_header(["deu", "eng"]).expect("readable");
        assert!(admit(eng_first, FaEngineName::Qwen3).is_err());
        assert!(admit(deu_first, FaEngineName::Qwen3).is_err());
    }

    /// A language-general engine reads no part of the declaration, so a
    /// secondary it cannot parse cannot make it wrong.
    #[test]
    fn a_language_general_engine_ignores_an_unparseable_secondary() {
        let declared = DeclaredLanguages::from_header(["eng", "not-a-code"]).expect("readable");
        assert!(admit(declared.clone(), FaEngineName::Wave2Vec).is_ok());
        let message = admit(declared, FaEngineName::Qwen3)
            .expect_err("Qwen3 needs a label for every declared language")
            .to_string();
        assert!(
            message.contains("not-a-code"),
            "the refusal must quote the entry it could not read: {message}"
        );
    }
}

#[cfg(test)]
mod utr_language_support_tests {
    use super::*;

    /// The remedy names engines that actually work for THIS language, derived
    /// from the same predicate that rejected the selected one.
    ///
    /// Behaviour a signature cannot describe, so it stays a test: the point is
    /// that the message and the verdict cannot disagree, which is a property of
    /// how they are computed rather than of their types.
    #[test]
    fn a_rejection_suggests_only_engines_that_support_the_language() {
        let error = validate_utr_language_support(&LanguageCode3::yue(), &UtrEngine::RevAi)
            .expect_err("Rev.AI does not support Cantonese");
        let message = error.to_string();
        for engine in UtrEngine::ALL.iter().cloned() {
            if engine == UtrEngine::RevAi {
                continue;
            }
            let named = message.contains(engine.selection_name());
            assert_eq!(
                named,
                utr_engine_supports_language(&engine, &LanguageCode3::yue()),
                "{} should be suggested iff it supports yue: {message}",
                engine.selection_name()
            );
        }
    }

    /// The message must not ADVERTISE the deprecated flag.
    ///
    /// `--utr-engine-custom` still exists and still works; it is hidden from
    /// help on purpose. The defect was that an error message sent users to it,
    /// which is how it stayed the documented route long after `--utr-engine`
    /// could do the job.
    #[test]
    fn a_rejection_does_not_advertise_the_deprecated_flag() {
        let error = validate_utr_language_support(&LanguageCode3::yue(), &UtrEngine::RevAi)
            .expect_err("Rev.AI does not support Cantonese");
        let message = error.to_string();
        assert!(
            !message.contains("--utr-engine-custom"),
            "the deprecated flag must not be advertised: {message}"
        );
        assert!(
            message.contains("--utr-engine"),
            "the surviving flag must be named: {message}"
        );
    }
}
