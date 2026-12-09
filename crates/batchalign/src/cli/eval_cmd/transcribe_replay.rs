//! Offline replay of fingerprinted projected transcribe evidence.

use serde::Serialize;
use std::collections::BTreeSet;

use crate::api::LanguageSpec;
use crate::cache::UtteranceCache;
use crate::cli::args::{
    TranscribeReplayAction, TranscribeReplayArgs, TranscribeReplayManifestArgs,
    TranscribeReplayRunArgs, TranscribeReplayUtsegPasses, TranscribeReplayUtsegPolicy,
    WhisperReprojectionArgs,
};
use crate::cli::dispatch::{WorkerLaunch, build_local_pool_config};
use crate::cli::error::CliError;
use crate::config::{RuntimeLayout, load_config_from_layout};
use crate::params::CachePolicy;
use crate::pipeline::PipelineServices;
use crate::pipeline::transcribe::run_transcribe_pipeline_with_legacy_replay;
use crate::transcribe::replay::{
    AdmittedLegacyTranscribeReplay, LegacyProjectedAsrProducer, LegacyReplayManifestRequest,
    admit_legacy_replay_manifest, file_blake3_hex, write_legacy_replay_manifest,
};
use crate::transcribe::{TranscribeCachePolicies, TranscribeOptions};
use crate::types::worker_v2::UtsegAdjacencyPolicyRevisionV2;
use crate::utseg::{TranscribeUtsegExecution, UtsegDecisionPolicy};
use crate::{RegistryDiscovery, prepare_workers};

/// Run one offline transcribe-replay action.
pub async fn run(args: &TranscribeReplayArgs) -> Result<(), CliError> {
    match &args.action {
        TranscribeReplayAction::Manifest(args) => author_manifest(args),
        TranscribeReplayAction::Run(args) => run_manifests(args).await,
        TranscribeReplayAction::ReprojectWhisper(args) => reproject_whisper(args).await,
    }
}

async fn reproject_whisper(args: &WhisperReprojectionArgs) -> Result<(), CliError> {
    use crate::cache::SqliteBackend;
    use crate::pipeline::transcribe::run_whisper_reprojection;
    use crate::transcribe::SpeakerCount;
    use crate::transcribe::whisper_reprojection::{
        ReplayFiles, ReplaySpeakerMode, WhisperReplayCandidate,
    };
    if args.output.exists() {
        return Err(CliError::InvalidArgument(
            "reprojection requires a new output directory".into(),
        ));
    }
    let count = match args.num_speakers {
        Some(count) => SpeakerCount::admit(false, crate::api::NumSpeakers(count))?,
        None => SpeakerCount::Auto,
    };
    let mode = ReplaySpeakerMode::admit(args.speaker_evidence, args.clip_terminal_speaker_turn)
        .map_err(CliError::from)?;
    let candidate = WhisperReplayCandidate::admit(ReplayFiles {
        media: args.media.clone(),
        retained_wav: args.retained_wav.as_deref(),
        chat: &args.source_chat,
        receipt: &args.source_receipt,
        response: &args.asr_response,
        correction_authority: args.correction_authority.as_deref(),
    })
    .await
    .map_err(CliError::from)?;
    let cache = UtteranceCache::from_backend(Box::new(
        SqliteBackend::open_read_only(args.speaker_cache.clone())
            .await
            .map_err(|error| CliError::InvalidArgument(format!("speaker cache: {error}")))?,
    ));
    let replay = candidate
        .with_retained_speakers(&cache, &args.speaker_witness, count, mode)
        .await
        .map_err(CliError::from)?;
    let layout = RuntimeLayout::from_env();
    let config = load_config_from_layout(&layout, None)?;
    let host = crate::host_facts::HostSnapshot::read(&config)?;
    let pool = crate::worker::pool::WorkerPool::new(build_local_pool_config(
        &config,
        &host,
        layout.state_dir(),
        WorkerLaunch::direct(),
    ));
    let output_parent = args
        .output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    std::fs::create_dir_all(output_parent)?;
    let staging = tempfile::Builder::new()
        .prefix(".ba3-whisper-reprojection-")
        .tempdir_in(output_parent)?;
    let result =
        run_whisper_reprojection(replay, PipelineServices::new(&pool, &cache), staging.path())
            .await
            .map_err(CliError::from)?;
    let (chat, shortfalls, receipt) = result.into_writer_parts();
    for shortfall in shortfalls {
        eprintln!("warning: {shortfall}");
    }
    let path = staging.path().join("reprojected.cha");
    let written =
        crate::recipe_runner::runtime::write_fingerprinted_chat(&path, &path, &chat).await?;
    receipt
        .verify_written(written)?
        .publish("reprojected.cha")?;
    // Keep staging owned until the entire pair has been published by one rename.
    std::fs::rename(staging.path(), &args.output)?;
    Ok(())
}

fn author_manifest(args: &TranscribeReplayManifestArgs) -> Result<(), CliError> {
    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    write_legacy_replay_manifest(
        LegacyReplayManifestRequest {
            recording_id: &args.recording_id,
            media_path: &args.media,
            asr_response_path: &args.asr_response,
            speaker_turns_path: args.speaker_turns.as_deref(),
            producer: LegacyProjectedAsrProducer::RevAi,
        },
        &args.output,
    )
    .map_err(replay_error)?;
    eprintln!("Wrote replay manifest {}", args.output.display());
    Ok(())
}

async fn run_manifests(args: &TranscribeReplayRunArgs) -> Result<(), CliError> {
    let utseg_execution = admit_utseg_execution(args)?;
    // Admit the entire batch before creating output or loading a model. A
    // malformed or drifted artifact cannot leave a partial comparison run.
    let admitted = args
        .manifests
        .iter()
        .map(|path| admit_legacy_replay_manifest(path).map_err(replay_error))
        .collect::<Result<Vec<_>, _>>()?;
    validate_batch(&admitted, args.diarize)?;
    // Any language a transcript can have been requested in, a pair included:
    // replay calls no provider, so no provider's language table applies.
    let lang = LanguageSpec::try_from(args.lang.as_str())
        .map_err(|error| CliError::InvalidArgument(format!("invalid --lang: {error}")))?;

    if args.output.exists() {
        return Err(CliError::InvalidArgument(format!(
            "replay output must be a new immutable directory: {} already exists",
            args.output.display()
        )));
    }
    let output_parent = args
        .output
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    std::fs::create_dir_all(output_parent)?;
    let staging = tempfile::Builder::new()
        .prefix(".ba3-transcribe-replay-")
        .tempdir_in(output_parent)?;
    if let Some(debug_dir) = &args.debug_dir {
        std::fs::create_dir_all(debug_dir)?;
    }

    let layout = RuntimeLayout::from_env();
    let config = load_config_from_layout(&layout, None)?;
    let host = std::sync::Arc::new(crate::host_facts::HostSnapshot::read(&config)?);
    let workers = prepare_workers(
        host.clone(),
        build_local_pool_config(&config, &host, layout.state_dir(), WorkerLaunch::direct()),
        RegistryDiscovery::Ignore,
    )
    .await
    .map_err(CliError::from)?;
    let cache = UtteranceCache::tiered(None, None)
        .await
        .map_err(|error| CliError::InvalidArgument(format!("cache init failed: {error}")))?;
    let executable = std::env::current_exe()?;
    let executable_blake3 = file_blake3_hex(&executable).map_err(replay_error)?;

    let mut receipts = Vec::with_capacity(admitted.len());
    for replay in admitted {
        let recording_id = replay.recording_id().to_owned();
        let manifest_blake3 = replay.manifest_blake3().to_owned();
        // The stem `@Media` writes, derived as live transcribe derives it.
        let media_name =
            crate::runner::preserved_media_name_for_chat(replay.media_path(), replay.media_path())
                .map(|name| talkbank_model::model::MediaFilename::parse(&name))
                .transpose()
                .map_err(|error| {
                    CliError::InvalidArgument(format!("replay media name: {error}"))
                })?;
        let opts = TranscribeOptions {
            plan: crate::transcribe::types::AdmittedTranscribePlan::admit(
                crate::transcribe::ReplayAsrPlan::for_legacy_replay(&lang)?,
                utseg_execution.pre_chat_policy().is_some()
                    || utseg_execution.post_chat_policy().is_some(),
                args.utseg_fallback_stanza.into(),
            )
            .map_err(|error| CliError::InvalidArgument(error.to_string()))?,
            // Replay runs no recognizer; its dedicated turns, when requested,
            // come from the manifest under the default engine's name.
            speakers: crate::transcribe::SpeakerPlan::admit(
                crate::transcribe::SpeakerCount::admit(
                    false,
                    crate::api::NumSpeakers(args.num_speakers),
                )?,
                crate::transcribe::SpeakerSeparation::from_request(args.diarize, None),
                None,
            )?,
            with_morphosyntax: false,
            // These policies are unreachable in the replay typestate. Keeping
            // them fail-closed protects against a future routing regression.
            cache_policies: TranscribeCachePolicies::uniform(CachePolicy::RequireCache),
            wor: args.wor_policy(),
            // Legacy projected evidence was recorded before transcribe merged
            // abbreviations on the recognized words, so it replays with the
            // merge off. A run that should merge is a fresh transcribe.
            merge_abbrev: crate::params::MergeAbbrevPolicy::Keep,
            media_name,
            engine_extras: Default::default(),
        };
        let debug_dir = args.debug_dir.as_ref().map(|root| root.join(&recording_id));
        if let Some(path) = &debug_dir {
            std::fs::create_dir_all(path)?;
        }
        let chat = run_transcribe_pipeline_with_legacy_replay(
            replay,
            utseg_execution,
            PipelineServices::new(workers.pool(), &cache),
            &opts,
            None,
            debug_dir.as_deref(),
        )
        .await
        .map_err(CliError::from)?;
        // Replay writes what transcription would write: a generated
        // transcript that did not pass admission is kept, and the diagnosis
        // is reported here rather than lost with the bytes.
        if let crate::pipeline::post_validate::OutputReport::Diagnosed(report) =
            crate::pipeline::post_validate::OutputReport::of(&chat.document, &chat.shortfalls)
        {
            eprintln!(
                "warning: {recording_id}: written with {} diagnostic(s): {}",
                report.findings().count(),
                report
                    .findings()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ")
            );
            for skipped in report.shortfalls() {
                eprintln!("warning: {recording_id}: {skipped}");
            }
        }
        let chat = chat.document.into_text();
        let final_output_path = args.output.join(format!("{recording_id}.cha"));
        std::fs::write(
            staging.path().join(format!("{recording_id}.cha")),
            chat.as_bytes(),
        )?;
        receipts.push(ReplayReceipt {
            recording_id,
            manifest_blake3,
            output_path: final_output_path,
            output_blake3: blake3::hash(chat.as_bytes()).to_hex().to_string(),
        });
    }

    workers.pool().shutdown().await;
    write_run_receipt(
        staging.path(),
        args,
        utseg_execution,
        &executable_blake3,
        &receipts,
    )?;
    let staging_path = staging.keep();
    std::fs::rename(&staging_path, &args.output)?;
    eprintln!(
        "Replayed {} recording(s) without provider inference into {}",
        receipts.len(),
        args.output.display()
    );
    Ok(())
}

fn validate_batch(
    admitted: &[AdmittedLegacyTranscribeReplay],
    diarize: bool,
) -> Result<(), CliError> {
    let mut ids = BTreeSet::new();
    for replay in admitted {
        if !ids.insert(replay.recording_id()) {
            return Err(CliError::InvalidArgument(format!(
                "duplicate replay recording_id {:?}",
                replay.recording_id()
            )));
        }
        if diarize && replay.speaker_segments().is_none() {
            return Err(CliError::InvalidArgument(format!(
                "replay {} requested --diarize but has no speaker-turn artifact",
                replay.recording_id()
            )));
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct ReplayReceipt {
    recording_id: String,
    manifest_blake3: String,
    output_path: std::path::PathBuf,
    output_blake3: String,
}

#[derive(Serialize)]
struct ReplayRunReceipt<'a> {
    schema_version: u32,
    batchalign_version: &'static str,
    batchalign_build: &'static str,
    executable_blake3: &'a str,
    lang: &'a str,
    diarize: bool,
    utseg: bool,
    pre_chat_utseg_policy: Option<&'static str>,
    post_chat_utseg_policy: Option<&'static str>,
    /// Serialized as a bool, as before.
    wor: crate::params::WorTierPolicy,
    outputs: &'a [ReplayReceipt],
}

fn write_run_receipt(
    output_root: &std::path::Path,
    args: &TranscribeReplayRunArgs,
    utseg_execution: TranscribeUtsegExecution,
    executable_blake3: &str,
    receipts: &[ReplayReceipt],
) -> Result<(), CliError> {
    let receipt = ReplayRunReceipt {
        // 3 since `engine_version` was removed: it only repeated the version
        // and build below under a label that named no engine.
        schema_version: 3,
        batchalign_version: env!("CARGO_PKG_VERSION"),
        batchalign_build: crate::build_hash(),
        executable_blake3,
        lang: &args.lang,
        diarize: args.diarize,
        utseg: utseg_execution.pre_chat_policy().is_some(),
        pre_chat_utseg_policy: utseg_execution.pre_chat_policy().map(policy_receipt_name),
        post_chat_utseg_policy: utseg_execution.post_chat_policy().map(policy_receipt_name),
        wor: args.wor_policy(),
        outputs: receipts,
    };
    let mut bytes = serde_json::to_vec_pretty(&receipt)?;
    bytes.push(b'\n');
    std::fs::write(output_root.join("replay-run.json"), bytes)?;
    Ok(())
}

const fn policy_receipt_name(policy: UtsegDecisionPolicy) -> &'static str {
    match policy {
        UtsegDecisionPolicy::WorkerDeclared => "worker-declared",
        UtsegDecisionPolicy::ReapplyBoundaryModel(
            UtsegAdjacencyPolicyRevisionV2::SuppressEarlierAdjacentBoundariesV1,
        ) => "suppress-earlier-adjacent-boundaries-v1",
        UtsegDecisionPolicy::ReapplyBoundaryModel(
            UtsegAdjacencyPolicyRevisionV2::SuppressEarlierAdjacentNonordinaryV1,
        ) => "suppress-earlier-adjacent-nonordinary-v1",
    }
}

const fn selected_policy(args: &TranscribeReplayRunArgs) -> UtsegDecisionPolicy {
    match args.utseg_policy {
        TranscribeReplayUtsegPolicy::WorkerDeclared => UtsegDecisionPolicy::WorkerDeclared,
        TranscribeReplayUtsegPolicy::SuppressEarlierAdjacentBoundariesV1 => {
            UtsegDecisionPolicy::ReapplyBoundaryModel(
                UtsegAdjacencyPolicyRevisionV2::SuppressEarlierAdjacentBoundariesV1,
            )
        }
    }
}

fn admit_utseg_execution(
    args: &TranscribeReplayRunArgs,
) -> Result<TranscribeUtsegExecution, CliError> {
    if args.no_utseg {
        if args.utseg_policy != TranscribeReplayUtsegPolicy::WorkerDeclared
            || args.utseg_passes != TranscribeReplayUtsegPasses::Both
        {
            return Err(CliError::InvalidArgument(
                "--no-utseg cannot be combined with --utseg-policy or --utseg-passes".into(),
            ));
        }
        return Ok(TranscribeUtsegExecution::Disabled);
    }
    let selected = selected_policy(args);
    Ok(match args.utseg_passes {
        TranscribeReplayUtsegPasses::Both => TranscribeUtsegExecution::PreAndPostChat {
            pre_chat: selected,
            post_chat: selected,
        },
        TranscribeReplayUtsegPasses::PreChatOnly => {
            TranscribeUtsegExecution::PreChatOnly { pre_chat: selected }
        }
        TranscribeReplayUtsegPasses::PolicyOnPreChatOnly => {
            TranscribeUtsegExecution::PreAndPostChat {
                pre_chat: selected,
                post_chat: UtsegDecisionPolicy::WorkerDeclared,
            }
        }
        TranscribeReplayUtsegPasses::PolicyOnPostChatOnly => {
            TranscribeUtsegExecution::PreAndPostChat {
                pre_chat: UtsegDecisionPolicy::WorkerDeclared,
                post_chat: selected,
            }
        }
    })
}

fn replay_error(error: impl std::fmt::Display) -> CliError {
    CliError::InvalidArgument(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::AudioPositionSeconds;
    use crate::transcribe::{AsrResponse, AsrToken};

    /// A fixture position; every literal in this module is a valid one.
    fn at(seconds: f64) -> Option<AudioPositionSeconds> {
        Some(AudioPositionSeconds::try_from(seconds).expect("fixture position"))
    }

    fn run_args(
        no_utseg: bool,
        utseg_policy: TranscribeReplayUtsegPolicy,
    ) -> TranscribeReplayRunArgs {
        TranscribeReplayRunArgs {
            manifests: vec!["recording.replay.json".into()],
            output: "output".into(),
            lang: "eng".into(),
            num_speakers: 2,
            diarize: false,
            no_utseg,
            utseg_policy,
            utseg_passes: TranscribeReplayUtsegPasses::Both,
            wor: false,
            utseg_fallback_stanza: false,
            debug_dir: None,
        }
    }

    fn admitted(id: &str, with_turns: bool) -> AdmittedLegacyTranscribeReplay {
        let dir = tempfile::tempdir().expect("tempdir").keep();
        let media = dir.join(format!("{id}.wav"));
        let asr = dir.join(format!("{id}_asr_response.json"));
        let turns = dir.join(format!("{id}.turns.json"));
        let manifest = dir.join(format!("{id}.replay.json"));
        std::fs::write(&media, b"media").expect("media");
        std::fs::write(
            &asr,
            serde_json::to_vec(&AsrResponse {
                seam_ambiguities: Vec::new(),
                tokens: vec![AsrToken {
                    text: "hello".into(),
                    start_s: at(0.0),
                    end_s: at(0.5),
                    speaker: Some("0".into()),
                    confidence: None,
                }],
                lang: crate::api::LanguageCode3::eng(),
                model: None,
                whisper_onsets: Vec::new(),
                source_monologues: None,
            })
            .expect("ASR JSON"),
        )
        .expect("ASR");
        if with_turns {
            std::fs::write(&turns, br#"{"source":"batchalign3:pyannote","turns":[]}"#)
                .expect("turns");
        }
        write_legacy_replay_manifest(
            LegacyReplayManifestRequest {
                recording_id: id,
                media_path: &media,
                asr_response_path: &asr,
                speaker_turns_path: with_turns.then_some(turns.as_path()),
                producer: LegacyProjectedAsrProducer::RevAi,
            },
            &manifest,
        )
        .expect("manifest");
        admit_legacy_replay_manifest(&manifest).expect("admitted")
    }

    /// Guards: Replay admission rejects two input manifests claiming the same output identity.
    /// Kind: boundary
    /// Not a type: A manifest population can contain repeated external names before admission has inspected them.
    /// State: Pure synthetic manifests carry duplicate output names.
    /// Concurrency: none
    #[test]
    fn batch_refuses_duplicate_output_identities() {
        let batch = [admitted("same", false), admitted("same", false)];
        assert!(validate_batch(&batch, false).is_err());
    }

    /// Guards: Diarized replay requires turns in every manifest and disabled diarization accepts their absence.
    /// Kind: boundary
    /// Not a type: The external manifest can omit turns regardless of the operator's chosen mode.
    /// State: Synthetic manifests and supplied command mode exercise admission directly.
    /// Concurrency: none
    #[test]
    fn diarized_run_requires_turns_in_every_admitted_manifest() {
        let batch = [admitted("one", true), admitted("two", false)];
        assert!(validate_batch(&batch, true).is_err());
        assert!(validate_batch(&batch, false).is_ok());
    }

    /// Guards: Disabled utterance segmentation refuses an explicit candidate or an explicit pass scope.
    /// Kind: policy
    /// Not a type: Independent external CLI switches can form incompatible requests before the typed execution is built.
    /// State: Pure parser-shaped arguments vary each external switch independently.
    /// Concurrency: none
    #[test]
    fn candidate_policy_cannot_exist_in_a_segmentation_disabled_run() {
        let args = run_args(
            true,
            TranscribeReplayUtsegPolicy::SuppressEarlierAdjacentBoundariesV1,
        );
        assert!(admit_utseg_execution(&args).is_err());

        let mut args = run_args(true, TranscribeReplayUtsegPolicy::WorkerDeclared);
        args.utseg_passes = TranscribeReplayUtsegPasses::PreChatOnly;
        assert!(admit_utseg_execution(&args).is_err());
    }

    /// Guards: Candidate admission chooses the exact suppress-earlier revision for the default pass scope.
    /// Kind: policy
    /// Not a type: Operator policy spelling and selected revision are values supplied at runtime.
    /// State: Pure parser-shaped candidate arguments produce a typed execution plan.
    /// Concurrency: none
    #[test]
    fn admitted_candidate_policy_preserves_its_typed_revision() {
        let args = run_args(
            false,
            TranscribeReplayUtsegPolicy::SuppressEarlierAdjacentBoundariesV1,
        );
        let execution = admit_utseg_execution(&args).expect("candidate execution");
        assert_eq!(
            execution,
            TranscribeUtsegExecution::PreAndPostChat {
                pre_chat: UtsegDecisionPolicy::ReapplyBoundaryModel(
                    UtsegAdjacencyPolicyRevisionV2::SuppressEarlierAdjacentBoundariesV1,
                ),
                post_chat: UtsegDecisionPolicy::ReapplyBoundaryModel(
                    UtsegAdjacencyPolicyRevisionV2::SuppressEarlierAdjacentBoundariesV1,
                ),
            }
        );
    }

    /// Guards: A phase-specific override preserves the worker policy on the other phase in both directions.
    /// Kind: policy
    /// Not a type: Mapping external pre-chat and post-chat choices onto stages is a semantic decision.
    /// State: Pure argument fixtures exercise both single-phase overrides.
    /// Concurrency: none
    #[test]
    fn post_only_candidate_scope_holds_the_pre_chat_policy_at_production() {
        let mut args = run_args(
            false,
            TranscribeReplayUtsegPolicy::SuppressEarlierAdjacentBoundariesV1,
        );
        args.utseg_passes = TranscribeReplayUtsegPasses::PolicyOnPostChatOnly;
        assert_eq!(
            admit_utseg_execution(&args).expect("phase-specific execution"),
            TranscribeUtsegExecution::PreAndPostChat {
                pre_chat: UtsegDecisionPolicy::WorkerDeclared,
                post_chat: UtsegDecisionPolicy::ReapplyBoundaryModel(
                    UtsegAdjacencyPolicyRevisionV2::SuppressEarlierAdjacentBoundariesV1,
                ),
            }
        );

        let mut args = run_args(
            false,
            TranscribeReplayUtsegPolicy::SuppressEarlierAdjacentBoundariesV1,
        );
        args.utseg_passes = TranscribeReplayUtsegPasses::PolicyOnPreChatOnly;
        assert_eq!(
            admit_utseg_execution(&args).expect("phase-specific execution"),
            TranscribeUtsegExecution::PreAndPostChat {
                pre_chat: UtsegDecisionPolicy::ReapplyBoundaryModel(
                    UtsegAdjacencyPolicyRevisionV2::SuppressEarlierAdjacentBoundariesV1,
                ),
                post_chat: UtsegDecisionPolicy::WorkerDeclared,
            }
        );
    }
}
