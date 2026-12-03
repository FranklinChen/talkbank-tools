//! CLI argument definitions using clap derive.
//!
//! This module defines the complete argument tree for the `batchalign3` binary:
//!
//! - [`Cli`] -- top-level parser with global options and a subcommand.
//! - [`GlobalOpts`] -- flags that apply to every command (verbosity, server
//!   URL, cache bypass, worker count, etc.). Per-command BA2 aliases (e.g.
//!   `--whisper`, `--rev`, `--diarize` on `transcribe`) live on the
//!   per-command arg structs and are marked `hide = true`; they translate to
//!   the current typed flag values. The Feb-9-BA2 *global* compatibility
//!   flags (`--memlog`, `--adaptive-workers`, `--shared-models`, `--pool`,
//!   etc.) are NOT carried forward, BA3 rejects them at parse time.
//! - [`Commands`] -- the subcommand enum (align, transcribe, morphotag, ...).
//! - Per-command arg structs ([`AlignArgs`], [`TranscribeArgs`], etc.) that
//!   embed [`CommonOpts`] for shared file I/O flags (input paths, output dir,
//!   file list, in-place mode).
//!
//! [`build_typed_options()`] converts the parsed args into a [`CommandOptions`]
//! enum variant for type-safe job submission, translating boolean flag pairs
//! (e.g. `--retokenize` / `--keeptokens`) into their canonical form.

mod commands;
mod global_opts;
mod options;

pub use commands::*;
pub use global_opts::{
    Dashboard, DashboardFlags, DryRunFlag, GlobalOpts, MediaCacheOpts, Progress, ProgressFlags,
    RequestedExecution,
};
pub use options::*;

use clap::{Args, Parser, Subcommand};

use crate::api::LanguageSpec;

/// batchalign3: process .cha and/or audio files.
#[derive(Parser, Debug)]
#[command(name = "batchalign3", version, about)]
pub struct Cli {
    /// Global flags (verbosity, server URL, cache, etc.).
    #[command(flatten)]
    pub global: GlobalOpts,
    /// Subcommand to execute.
    #[command(subcommand)]
    pub command: Commands,
}

/// Shared options for file I/O across processing commands.
#[derive(Args, Debug, Clone)]
pub struct CommonOpts {
    /// Input paths (files and/or directories).
    pub paths: Vec<std::path::PathBuf>,

    /// Output directory. Omit for in-place modification.
    #[arg(short, long)]
    pub output: Option<std::path::PathBuf>,

    /// Read input file paths from a text file (one per line).
    ///
    /// Conflicts with positional paths: the list is the whole input set, so
    /// accepting both would mean silently dropping one of them.
    #[arg(long, conflicts_with = "paths")]
    pub file_list: Option<std::path::PathBuf>,

    /// Treat all paths as inputs and modify in-place.
    #[arg(long)]
    pub in_place: bool,
}

/// Incremental-processing options supported only on selected commands.
#[derive(Args, Debug, Clone)]
pub struct IncrementalOpts {
    /// Reference "before" file or directory for incremental processing.
    ///
    /// When provided, the diff engine compares each input file against
    /// its corresponding "before" version and only reprocesses changed
    /// utterances. Unchanged utterances preserve their existing dependent
    /// tiers (%mor, %gra, timing bullets).
    ///
    /// Supported commands: morphotag, align.
    #[arg(long, value_name = "PATH")]
    pub before: Option<std::path::PathBuf>,
}

/// Top-level command enum.
#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Export recordings as new WAV or MP3 files, without loading ML models.
    Convert(ConvertArgs),
    /// Align transcripts against corresponding media files.
    Align(AlignArgs),
    /// Create a transcript from audio files.
    Transcribe(TranscribeArgs),
    /// Translate the transcript to English.
    Translate(TranslateArgs),
    /// Perform morphosyntactic analysis on transcripts.
    Morphotag(MorphotagArgs),
    /// Perform coreference analysis on transcripts.
    Coref(CorefArgs),
    /// Perform utterance segmentation.
    Utseg(UtsegArgs),
    /// Benchmark ASR word accuracy.
    Benchmark(BenchmarkArgs),
    /// Extract openSMILE audio features.
    Opensmile(OpensmileArgs),
    /// Compare transcripts against gold-standard references.
    Compare(CompareArgs),
    /// Compare two immutable, already-produced runs without a gold side.
    #[command(name = "compare-runs")]
    CompareRuns(CompareRunsArgs),
    /// Calculate AVQI from paired .cs/.sv audio files.
    Avqi(AvqiArgs),
    /// Detect speaker turns in audio (speaker diarization).
    ///
    /// Writes one speaker-turns JSON file per input, in the schema
    /// consumed by `chatter rediarize --turns`.
    Diarize(DiarizeArgs),
    /// Score each timed utterance against one or more enrolled voices.
    ///
    /// Takes a CHAT transcript plus spans known to contain a single speaker
    /// alone, and writes one `<stem>_speaker_identity.json` evidence file per
    /// transcript. The transcript itself is NOT modified: a consumer maps the
    /// verdicts onto speaker codes.
    SpeakerIdentify(SpeakerIdentifyArgs),
    /// Check that each transcript belongs to its recording.
    ///
    /// Recognizes each recording (the request `align` makes for timing
    /// recovery, cached under the same key) and scores the transcript's
    /// distinctive phrases against it, relative to the other files of the
    /// same run. Writes one `<stem>_pairing.json` per transcript with a
    /// verdict of `supported`, `unsupported` (the transcript may not match
    /// its recording) or `too_little`. Transcripts are not modified. Run it
    /// over a whole folder: a single file has nothing to be judged against.
    CheckPairing(CheckPairingArgs),
    /// Tier flagged merge placements from engine verdicts: promote
    /// verified lines to provenance notes, queue the rest for review.
    ///
    /// Offline transform over CHAT drafts; needs no daemon, audio, or
    /// models. Verdicts come from the verify engines or a replay cache.
    #[command(name = "merge-verify")]
    MergeVerify(MergeVerifyArgs),
    /// Initialize ~/.batchalign.ini (ASR defaults / Rev.ai key).
    Setup(SetupArgs),
    /// Manage the processing server.
    Serve(ServeArgs),
    /// List or inspect remote jobs.
    Jobs(JobsArgs),
    /// View, export, or clear run logs.
    Logs(LogsArgs),
    /// Emit Rust-server `OpenAPI` schema.
    Openapi(OpenapiArgs),
    /// Emit JSON Schema for Rust→Python IPC types.
    IpcSchema(IpcSchemaArgs),
    /// Print version info.
    Version,

    /// Manage the analysis and media caches.
    Cache(CacheArgs),
    /// Model training utilities (delegates to Python training runtime).
    Models(ModelsArgs),
    /// Benchmark command execution time across repeated runs.
    Bench(BenchArgs),

    /// Manage persistent worker daemons (fleet deployment only).
    #[command(hide = true)]
    Worker(WorkerArgs),

    /// Pre-flight diagnostic: validate the worker pipeline on this machine.
    ///
    /// Spawns a test worker, sends known inputs through the morphosyntax
    /// pipeline, and validates the output structure. Catches machine-specific
    /// issues (stale models, missing processors, MWT quirks) before they
    /// become production failures.
    Doctor(DoctorArgs),

    /// Replay a captured failed IPC request against a fresh worker.
    ///
    /// Takes a dump file from ~/.batchalign3/debug/ and sends the exact
    /// request to a new worker, reporting the response.
    Replay(ReplayArgs),

    /// Evaluation subcommands (e.g. `eval l2-morphotag`).
    Eval(EvalArgs),
}

/// Stable processing-command metadata derived from parsed CLI args.
///
/// It carries no command: the command is the one the typed options name
/// (`CommandOptions::command`), so the transcribe/diarize choice is made in
/// one place, `build_typed_options`, and nothing can disagree with it.
///
/// The language is the typed [`LanguageSpec`] the submission will carry, built
/// from each command's typed `--lang` (or its documented absence), never a
/// string for a later stage to parse: the parse, and the error branch beside
/// it, used to live in both submission builders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandProfile {
    /// Job-level language for this command.
    pub lang: LanguageSpec,
    /// Requested speaker count for this command.
    pub num_speakers: u32,
    /// What kind of input this command discovers.
    pub input_kind: InputKind,
}

/// What a command consumes.
///
/// A closed set of answers, not an arbitrary extension list. It WAS
/// `&'static [&'static str]`, set to one of exactly two values across eleven
/// command profiles and nine more entries in the bench harness, and every
/// media one read `["mp3", "mp4", "wav"]`.
///
/// That was narrower than what the pipeline can actually process, and silently:
/// `MediaExtensions` also accepts `m4a`, `flac`, `ogg`, `aac`, `wma` and
/// `webm`, and `ensure_wav` will transcode four of those, so pointing
/// `transcribe` at a directory of `.m4a` files found nothing and copied them
/// through untouched as non-input. Twenty hardcoded lists is also how the two
/// extension sets in `media.rs` and `runner::util` came to disagree.
///
/// [`InputKind::Media`] resolves through `MediaExtensions`, so widening what
/// batchalign can ingest widens what its commands will discover, in one edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputKind {
    /// CHAT transcripts.
    Chat,
    /// Any media the pipeline can consume.
    Media,
    /// Everything, whatever its extension.
    Any,
}

impl InputKind {
    /// Whether a lowercased, dot-free extension is an input for this command.
    #[must_use]
    pub fn accepts(self, extension: &str) -> bool {
        match self {
            Self::Chat => extension == "cha",
            Self::Media => crate::media::MediaExtensions::is_known(extension),
            Self::Any => true,
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

impl CommonOpts {
    /// Extract the stable processing profile for one command.
    #[must_use]
    pub fn command_profile(cmd: &Commands) -> CommandProfile {
        match cmd {
            Commands::Convert(_) => CommandProfile {
                lang: LanguageSpec::PerFile,
                num_speakers: 1,
                input_kind: InputKind::Media,
            },
            Commands::Align(_) => CommandProfile {
                // Align has no `--lang`. Each file's language is read from its
                // own `@Languages:` header in the FA dispatch, which admits the
                // aligner and the UTR engine against it and stamps it in the
                // provenance. The job record carried a hardcoded `eng` until
                // 2026-11-03 that nothing read and no one declared; it is now
                // the same first-class `PerFile` state as morphotag's.
                lang: LanguageSpec::PerFile,
                num_speakers: 1,
                input_kind: InputKind::Chat,
            },
            Commands::Transcribe(a) => CommandProfile {
                lang: LanguageSpec::from(&a.lang),
                num_speakers: a.num_speakers,
                input_kind: InputKind::Media,
            },
            Commands::Translate(_a) => CommandProfile {
                // Translate has no `--lang`. Source language for each file is
                // read from the file's `@Languages:` header by
                // `dispatch_translate_job`. The translation target is fixed
                // (English) and not surfaced through this field.
                //
                // `LanguageSpec::PerFile` is a first-class state distinct
                // from `Auto` and `Resolved(_)`. Job records, dashboards, and
                // worker pre-warming all see and respect it, so no English
                // placeholder is ever stored or displayed for a translate job.
                lang: LanguageSpec::PerFile,
                num_speakers: 1,
                input_kind: InputKind::Chat,
            },
            Commands::Morphotag(_a) => CommandProfile {
                // Morphotag has no `--lang`. Per-file inference and provenance
                // come from each file's `@Languages:` header, resolved in
                // `pipeline/morphosyntax.rs::stage_parse` via
                // `resolve_per_file_lang` and read through
                // the admitted morphosyntax analysis state.
                //
                // `LanguageSpec::PerFile` replaces the prior
                // English-placeholder hack that survived the 2026-05-03
                // incident only because pipeline code stopped reading it
                // the placeholder still leaked into job records and worker
                // pre-warming, where it lied about what was actually being
                // processed. `PerFile` makes the absence of a job-level
                // language a first-class type-system state.
                lang: LanguageSpec::PerFile,
                num_speakers: 1,
                input_kind: InputKind::Chat,
            },
            Commands::Coref(_a) => CommandProfile {
                // Coref is English-only and takes no `--lang`. The coref
                // pipeline reads English-ness from each file's `@Languages:`
                // header (see `coref.rs::file_has_english`) and hardcodes
                // the inference language to `LanguageCode3::eng()` for the
                // files that pass that gate.
                //
                // The job record will not carry an English placeholder.
                lang: LanguageSpec::PerFile,
                num_speakers: 1,
                input_kind: InputKind::Chat,
            },
            Commands::Compare(_a) => CommandProfile {
                // Compare has no `--lang`. Its internal morphotag of each main
                // transcript resolves the language per file from `@Languages:`,
                // exactly as `morphotag` does; the job-level code it used to
                // carry reached `CompareMorphology::morphotag_for_compare` and was
                // discarded there, so it only labelled the job record.
                lang: LanguageSpec::PerFile,
                num_speakers: 1,
                input_kind: InputKind::Chat,
            },
            Commands::Utseg(a) => CommandProfile {
                lang: LanguageSpec::from(&a.lang),
                num_speakers: a.num_speakers,
                input_kind: InputKind::Chat,
            },
            Commands::Benchmark(a) => CommandProfile {
                lang: LanguageSpec::from(&a.lang),
                num_speakers: a.num_speakers,
                input_kind: InputKind::Media,
            },
            Commands::Opensmile(a) => CommandProfile {
                lang: LanguageSpec::from(&a.lang),
                num_speakers: 1,
                input_kind: InputKind::Media,
            },
            Commands::Avqi(a) => CommandProfile {
                lang: LanguageSpec::from(&a.lang),
                num_speakers: 1,
                input_kind: InputKind::Media,
            },
            // Each file is recognized in the language it declares, as align
            // recognizes it; there is no `--lang`.
            Commands::CheckPairing(_) => CommandProfile {
                lang: LanguageSpec::PerFile,
                num_speakers: 1,
                input_kind: InputKind::Chat,
            },
            Commands::SpeakerIdentify(a) => CommandProfile {
                lang: LanguageSpec::from(&a.lang),
                // Display-only in the job record. The real speaker facts are
                // the enrolled spans, carried through the typed options.
                num_speakers: 1,
                input_kind: InputKind::Chat,
            },
            Commands::Diarize(a) => CommandProfile {
                lang: LanguageSpec::from(&a.lang),
                // Display-only in the job record; the real auto-detect
                // signal is `DiarizeOptions::expected_speakers` (None =
                // auto), carried through the typed options channel.
                //
                // The fallback is a DISPLAY placeholder for a job whose count
                // is to be detected, never an instruction to a diarizer: a
                // diarization count of one has no representation
                // (`DiarizationSpeakerCount`), and this field is not the
                // channel that reaches the backend.
                num_speakers: a.num_speakers.map_or(1, |count| count.get()),
                input_kind: if a.speaker_map.is_some() {
                    InputKind::Chat
                } else {
                    InputKind::Media
                },
            },
            // Caller-contract invariant: this method is only called
            // for processing commands (Align, Transcribe, Translate,
            // ...). Non-processing commands (Daemon, Doctor, etc.)
            // are routed by the dispatcher in `dispatch.rs` before
            // reaching here.
            #[allow(clippy::unreachable)]
            _ => unreachable!("not a processing command"),
        }
    }
}

#[cfg(test)]
mod tests;
