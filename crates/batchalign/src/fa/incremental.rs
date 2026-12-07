//! Incremental forced alignment processing.
//!
//! Compares a "before" file (with existing timings) against an "after" file
//! (user-edited) and only re-aligns FA groups that still need worker or cache
//! work after stable `%wor` timing is copied forward from the old file.
//!
//! Like full-file FA, this module now depends on the transport-neutral FA
//! worker adapter instead of assembling a concrete worker payload inline. That
//! keeps the incremental path and full-file path on the same migration path as
//! the worker protocol evolves from V1 payloads to V2 prepared artifacts.

use crate::chat_ops::fa::{
    BulletRepairPolicy, RecordingPresence, adopt_prior_wor, expand_bullets_for_edge_fillers,
    refresh_existing_alignment_for_utterance, strip_wor_from_monotonicity_stripped_utterances,
};
use crate::chat_ops::{ChatFile, Line, UtteranceIdx};
#[cfg(test)]
use crate::chat_ops::{Utterance, fa::FaGroup};
use crate::error::ServerError;
use crate::params::{AudioContext, FaParams};
use crate::runner::util::ProgressSender;
use crate::types::results::{FaExecutionEvidence, FaRecordingEvidence, FaResult};
use batchalign_transform::diff::UtteranceDelta;
use tracing::info;

use super::reuse::PreservedWorTimings;
use super::units::{FaDispatchInputs, resolve_group_timings};
use crate::chat_ops::fa::Grouping;

/// Completely admitted prior CHAT. Its timing may be reused only after this
/// source-admission capability has been produced, before any UTR inference.
pub struct RetainedFaPrior {
    file: Box<talkbank_model::validation::ValidChatFile>,
    digest: blake3::Hash,
}

impl RetainedFaPrior {
    pub(crate) fn admit(text: &str) -> Result<Self, ServerError> {
        let source = crate::pipeline::text_infer::admit_retained_text(
            &crate::chat_parser(),
            text,
            talkbank_model::model::TranscriptName::Anonymous,
        )?;
        Ok(Self {
            digest: blake3::hash(source.source().as_bytes()),
            file: Box::new(source.into_valid_file()),
        })
    }
}

/// A comparison and the prior tiers actually installed before finalization.
#[derive(Clone)]
pub(super) struct ComparedPriorWor {
    digest: blake3::Hash,
    adopted: std::sync::Arc<[PriorWorAdoption]>,
}

impl ComparedPriorWor {
    pub(super) const fn digest(&self) -> blake3::Hash {
        self.digest
    }

    pub(super) fn adopted_utterances(
        &self,
    ) -> impl Iterator<Item = (UtteranceIdx, UtteranceIdx)> + '_ {
        self.adopted
            .iter()
            .map(|entry| (entry.prior, entry.submitted))
    }
}

/// Keep the diff with the exact prior and the owned attempt it describes.
struct ComparedFaAttempt<'run, 'prior> {
    active: super::ActiveFaInput<'run>,
    prior: &'prior RetainedFaPrior,
    deltas: Vec<UtteranceDelta>,
}

struct AdoptedFaAttempt<'run> {
    chat_file: crate::chat_ops::fa::SourceBoundDocument,
    admission: super::input::FaAdmission,
    main_bullets: crate::chat_ops::fa::MainBulletAuthority,
    anchors: &'run crate::chat_ops::fa::AnchorIndex,
    recovery: &'run crate::provenance::UtrContribution,
    preserved: PreservedWorTimings,
}

impl<'run, 'prior> ComparedFaAttempt<'run, 'prior> {
    fn compare(prior: &'prior RetainedFaPrior, active: super::ActiveFaInput<'run>) -> Self {
        let deltas =
            batchalign_transform::diff::diff_chat(prior.file.document(), &active.chat_file);
        Self {
            active,
            prior,
            deltas,
        }
    }

    fn into_full(mut self) -> super::ActiveFaInput<'run> {
        self.active.admission = self.active.admission.with_compared_prior(ComparedPriorWor {
            digest: self.prior.digest,
            adopted: Default::default(),
        });
        self.active
    }

    fn adopt(self) -> AdoptedFaAttempt<'run> {
        // Incremental adoption mutates the submitted model and follows its
        // own tier-selection policy. It consumes the pristine attempt first.
        let super::ActiveFaInput {
            mut chat_file,
            admission,
            main_bullets,
            anchors,
            recovery,
            submitted_wor: _,
        } = self.active;
        let IncrementalWorRefresh { preserved, adopted } = reuse_stable_wor_timing_from_before(
            self.prior.file.document(),
            &mut chat_file,
            &self.deltas,
        );
        AdoptedFaAttempt {
            chat_file,
            admission: admission.with_compared_prior(ComparedPriorWor {
                digest: self.prior.digest,
                adopted: adopted.into(),
            }),
            main_bullets,
            anchors,
            recovery,
            preserved,
        }
    }
}

/// Process a CHAT file through forced alignment incrementally.
///
/// Compares an admitted prior file with timings against `after`
/// (the user-edited version) and only re-aligns FA groups that contain changed
/// utterances. Unchanged groups preserve their existing timings.
///
/// Falls back to full processing if the admitted prior has no reusable region.
/// A missing or invalid declared prior is refused by the caller before inference.
///
/// # It takes the MODEL, not a serialization of one
///
/// The caller holds the "after" document as a parsed active attempt
/// (`ActiveFaInput`, from `ActiveAlignment::attempt`). It used to serialize
/// that model, hand over the string, and this function parsed it back TWICE:
/// once for the diff (throwing the parse errors away into a `_`) and once more
/// for a mutable target, with a third parse inside the `process_fa` fallback.
/// Four parses and a serialization per incremental file, all to recover a
/// document the caller already had.
///
/// The attempt carries its source admission through UTR. A declared no-op and
/// a complete-`%wor` file never reach this entry: `AlignRoute::decide` sends
/// them to the no-recording route at admission, prior or no prior.
pub fn process_fa_incremental<'run>(
    before: &'run RetainedFaPrior,
    active: super::ActiveFaInput<'run>,
    audio: &'run AudioContext<'run>,
    worker_lang: &'run crate::api::LanguageCode3,
    services: super::FaServices<'run>,
    fa_params: &'run FaParams,
    progress: Option<&'run ProgressSender>,
) -> super::FaExecution<'run> {
    Box::pin(async move {
        use batchalign_transform::diff::DiffSummary;

        let compared = ComparedFaAttempt::compare(before, active);
        let summary = DiffSummary::from_deltas(&compared.deltas);

        info!(
            unchanged = summary.unchanged,
            words_changed = summary.words_changed,
            inserted = summary.inserted,
            deleted = summary.deleted,
            "Incremental FA diff"
        );

        // If there is no unchanged, speaker-only-changed, or timing-only region to
        // preserve from the previous file, the incremental path has nothing to
        // reuse and should fall back to the regular full-file align path.
        if summary.unchanged == 0 && summary.speaker_changed == 0 && summary.timing_only == 0 {
            // The AST entry point, not `process_fa`: the document is already
            // parsed, and `process_fa` exists only to parse a string into one.
            return super::run_fa_from_ast(
                compared.into_full(),
                audio,
                worker_lang,
                services,
                fa_params,
                progress,
            )
            .await;
        }

        // The "after" document's own model is the mutation target. It used to be a
        // third parse of its own serialization.
        let AdoptedFaAttempt {
            mut chat_file,
            admission,
            main_bullets,
            anchors,
            recovery,
            preserved,
        } = compared.adopt();
        let reusable_after_touched: Vec<_> = preserved.touched().collect();

        // The same pairing the full path makes. The "after" document is this
        // run's input, so under `--main-bullets keep` its bullets, bound at the
        // parse, are the ones that stay, whatever copying the "before" file's
        // `%wor` in and refreshing it below does to the working model.
        let projection =
            crate::chat_ops::fa::FaProjection::new(fa_params.projection_policy(), main_bullets)
                .with_boundary_evidence(services.boundary_evidence);

        expand_bullets_for_edge_fillers(&mut chat_file);

        // Resolved once, here, and used for BOTH grouping and the containment
        // checks on what the engine returns. Grouping used to take an
        // `Option<u64>` and invent its own behaviour when it was absent; there is
        // one recording and one answer.
        let recording = audio.recording()?;
        // The anchors describe the "after" document's words, which the reuse
        // above copied `%wor` onto without changing a word.
        let grouping = chat_file.group(fa_params.aggregation_target(), &recording, anchors)?;
        let mut chat_file = chat_file.into_document();
        let (admission, grouping) = admission.admit_grouping(grouping, &chat_file)?;
        let Grouping {
            groups,
            decisions: grouping_decisions,
            windows_clamped,
        } = grouping;
        if groups.is_empty() {
            // Every utterance reused by `reuse_stable_wor_timing_from_before` is
            // folded in here so `%wor` (when requested) is written after
            // monotonicity resolves, never by the refresh step itself
            // (2026-09-01 review, item 2).
            let finalized = crate::chat_ops::fa::projection_without_injection_with_touched(
                projection,
                fa_params.wor_tier.should_write(),
                reusable_after_touched,
            )
            .then_finalize(
                &mut chat_file,
                BulletRepairPolicy::from(fa_params.bullet_repair),
            )
            .map_err(super::kept_bullets_failed)?;
            if fa_params.bullet_repair {
                tracing::info!(stats = %finalized.repair_stats(), "bullet repair applied (incremental)");
            }
            strip_wor_from_monotonicity_stripped_utterances(
                &mut chat_file,
                finalized.monotonicity(),
            );
            let written = crate::chat_ops::fa::retain_decision_evidence(
                &mut chat_file,
                crate::chat_ops::fa::FaDecisions::without_injection(
                    Vec::new(),
                    grouping_decisions,
                    finalized,
                ),
            );
            return admission.finish(
                FaResult::from_execution(
                    chat_file,
                    fa_params.boundaries.word_gaps,
                    fa_params.engine.as_wire_name(),
                    // The recording was resolved even though `%wor` supplied the timing.
                    FaExecutionEvidence::recording_without_groups(
                        services.cache_namespace,
                        recovery.clone(),
                    ),
                )
                .with_written_decisions(written),
            );
        }

        info!(
            total_groups = groups.len(),
            refreshed_utterances = reusable_after_touched.len(),
            anchored_utterances = anchors.anchored_utterances(),
            // Same fact the full path reports, in the same place, so the two runs
            // stay comparable line for line.
            windows_clamped,
            "Incremental FA: selective group re-alignment with stable %wor reuse"
        );

        // The same resolution the full path runs.
        let sources = projection
            .main_bullets()
            .supplied_retry_sources(&chat_file, &recording)
            .map_err(super::kept_bullets_failed)?;
        let population = super::preparation::prepare_population(
            groups,
            sources,
            preserved,
            anchors,
            super::preparation::FaPreparationContext {
                audio,
                worker_lang,
                services,
                params: fa_params,
            },
            progress,
        )
        .await?;
        let resolved = resolve_group_timings(FaDispatchInputs {
            population,
            progress,
            context: "incremental forced alignment",
        })
        .await?;
        let super::units::InjectedFaPopulation {
            applied,
            evidence: group_evidence,
            mut fallback_events,
            retry,
        } = resolved.inject(
            &mut chat_file,
            projection,
            fa_params.wor_tier.should_write(),
        )?;

        // Injection, optional repair, then monotonicity enforcement, as ONE typed
        // transition. The sequence used
        // to be two statements plus a comment saying the second must follow the
        // first, and this path shipped without it: UTR anchor drift survived into
        // the output (APROCSA 2256_T4.cha, 2026-04-09). Consuming `FaApplied` is
        // now the only way to reach the injection records, so the comment is a
        // signature.
        let (finalized, retry_fallbacks, supplied_retries) = retry
            .finalize(
                applied.also_touched(reusable_after_touched),
                &mut chat_file,
                BulletRepairPolicy::from(fa_params.bullet_repair),
                progress,
            )
            .await?;
        fallback_events.extend(retry_fallbacks);
        if fa_params.bullet_repair {
            tracing::info!(stats = %finalized.repair_stats(), "bullet repair applied (incremental)");
        }

        // The same owner the full path uses, so the ORDER lives in one place and a
        // new source cannot reach one path only. The strip and the two guards this
        // block used to carry (one on `review_level`, one on emptiness) disappeared
        // when CHAT-tier generation was removed from the reachable API.
        //
        // `rescue` is stated EMPTY rather than omitted: this path never runs
        // narrow-bullet rescue, and until 2026-08-15 that legitimate difference was
        // hidden behind a comment claiming the two lists were the same. Saying it
        // outright is what makes the next divergence visible.
        let written_decisions = crate::chat_ops::fa::retain_decision_evidence(
            &mut chat_file,
            crate::chat_ops::fa::FaDecisions {
                rescue: Vec::new(),
                grouping: grouping_decisions,
                finalized,
            },
        );

        // The media/timing transition and post-validation run in
        // `FaAdmission::finish`, below, against what this file was ADMITTED
        // with, together with every other `Ok` return.
        admission.finish(
            FaResult::from_execution(
                chat_file,
                fa_params.boundaries.word_gaps,
                fa_params.engine.as_wire_name(),
                FaExecutionEvidence::WithRecording(FaRecordingEvidence {
                    cache_namespace: services.cache_namespace.clone(),
                    group_evidence,
                    fallback_events,
                    supplied_retries: Some(supplied_retries),
                    recovery: recovery.clone(),
                }),
            )
            .with_written_decisions(written_decisions),
        )
    })
}

/// The prior and submitted utterance coordinates of a successful adoption.
struct PriorWorAdoption {
    prior: UtteranceIdx,
    submitted: UtteranceIdx,
}

#[derive(Default)]
struct IncrementalWorRefresh {
    preserved: PreservedWorTimings,
    adopted: Vec<PriorWorAdoption>,
}

/// Admit timing for lexically stable pairs. Prefer the prior tier, then the
/// submitted tier. The caller carries touched utterances into finalization.
fn reuse_stable_wor_timing_from_before(
    before_file: &ChatFile,
    after_file: &mut ChatFile,
    deltas: &[UtteranceDelta],
) -> IncrementalWorRefresh {
    let mut refreshed = IncrementalWorRefresh::default();
    let before: Vec<_> = before_file.utterances().collect();
    let mut after: Vec<_> = after_file
        .lines_mut()
        .as_mut_slice()
        .iter_mut()
        .filter_map(|line| match line {
            Line::Utterance(utterance) => Some(&mut **utterance),
            _ => None,
        })
        .collect();

    for delta in deltas {
        let (before_idx, after_idx) = match delta {
            UtteranceDelta::Unchanged {
                before_idx,
                after_idx,
            }
            | UtteranceDelta::TimingOnly {
                before_idx,
                after_idx,
            }
            | UtteranceDelta::SpeakerChanged {
                before_idx,
                after_idx,
            } => (*before_idx, *after_idx),
            _ => continue,
        };
        // An utterance not in the recording takes no timing from anywhere,
        // the prior file's `%wor` included (input admission stripped its own).
        let Some(utterance) = after.get_mut(after_idx.raw()) else {
            continue;
        };
        if let RecordingPresence::NotInRecording(_) = RecordingPresence::of(utterance) {
            continue;
        }
        let prior = before
            .get(before_idx.raw())
            .and_then(|source| source.wor_tier());
        let slots = match prior.and_then(|tier| adopt_prior_wor(utterance, tier)) {
            Some(slots) => {
                refreshed.adopted.push(PriorWorAdoption {
                    prior: before_idx,
                    submitted: after_idx,
                });
                Some(slots)
            }
            None => refresh_existing_alignment_for_utterance(utterance),
        };
        if let Some(slots) = slots {
            refreshed.preserved.retain(after_idx, slots);
        }
    }

    refreshed
}

/// Borrow one utterance immutably by utterance ordinal.
#[cfg(test)]
fn get_utterance(chat_file: &ChatFile, idx: usize) -> Option<&Utterance> {
    let mut current = 0usize;
    for line in chat_file.lines() {
        if let Line::Utterance(utterance) = line {
            if current == idx {
                return Some(utterance);
            }
            current += 1;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_ops::fa::{FaWord, TimeSpan, WordEndPolicy, WordGapHealing, apply_fa_results};
    use crate::chat_ops::{UtteranceIdx, WordIdx};
    use batchalign_transform::diff::diff_chat;

    fn parse_chat(text: &str) -> ChatFile {
        let parser = batchalign_transform::parse::TreeSitterParser::new().unwrap();
        talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(text))
            .expect("fixture parses without errors")
            .into_document()
    }

    fn chat_with_wor(words0: &str, words1: &str) -> String {
        format!(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n@ID:\teng|test|CHI|||||Target_Child|||\n*CHI:\t{words0}\n%wor:\thello \u{15}100_500\u{15} world \u{15}600_1000\u{15} .\n*CHI:\t{words1}\n%wor:\tgoodbye \u{15}1500_2000\u{15} .\n@End\n"
        )
    }

    /// Guards: Retained timing evidence links a two-edge edit of a prior `%wor` word to the written slot, explains a drop after fit, and attributes successful recognition to the fallback beside the initial failure.
    /// Kind: journey
    /// Not a type: Prior CHAT supplies the actual measured intervals. Its written `%wor` may be regenerated, and a removed word may recover before publication.
    /// State: Admitted before and after CHAT, recording observation, cache and debug artifact.
    /// Concurrency: A private directory owns the file, cache and evidence.
    #[tokio::test]
    async fn incremental_reuse_retains_the_after_sources_recovery_evidence() {
        use crate::api::LanguageCode3;
        use crate::cache::UtteranceCache;
        use crate::chat_ops::fa::utr::AsrTimingToken;
        use crate::chat_ops::fa::{
            EndOverlapPolicy, ExistingWorBoundaryPolicy, MainBulletPolicy, ReviewLevel,
            WhisperTextMode,
        };
        use crate::params::{CachePolicy, WorTierPolicy};
        use crate::pipeline::PipelineServices;
        use crate::types::engines::FaEngineName;
        use crate::worker::pool::{GpuModelPlan, PoolConfig, WorkerPool};

        let before = chat_with_wor(
            "hello world . \u{15}100_1000\u{15}",
            "goodbye . \u{15}1500_2000\u{15}",
        )
        .replacen("*CHI:", "@Media:\ttest, audio\n*CHI:", 1)
        .replace("100_500", "100_250")
        .replace("600_1000", "260_1000")
        .replace("%wor:\tgoodbye \u{15}1500_2000\u{15} .\n", "");
        let prior = RetainedFaPrior::admit(&before).unwrap();
        let after = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n@ID:\teng|test|CHI|||||Target_Child|||\n@Media:\ttest, audio\n*CHI:\thello world . \u{15}300_900\u{15}\n*CHI:\tgoodbye .\n%wor:\tgoodbye \u{15}1550_1950\u{15} .\n@End\n";
        let working = super::super::read_fa_source_named(
            after,
            talkbank_model::model::TranscriptName::Anonymous,
            MainBulletPolicy::KeepGiven,
        )
        .unwrap();
        let tokens = vec![
            AsrTimingToken {
                text: "hello".into(),
                start_ms: 100,
                end_ms: 500,
            },
            AsrTimingToken {
                text: "world".into(),
                start_ms: 600,
                end_ms: 1000,
            },
            AsrTimingToken {
                text: "goodbye".into(),
                start_ms: 1500,
                end_ms: 2000,
            },
        ];
        let super::super::AlignRoute::NeedsAudio(alignment) = super::super::AlignRoute::decide(
            working,
            super::super::RealignmentRequest::from(CachePolicy::UseCache),
        ) else {
            panic!("the submitted source needs alignment");
        };
        let directory = tempfile::tempdir().unwrap();
        let audio_path = directory.path().join("sample.mp3");
        crate::media::probe::fixtures::write_unpadded_cbr_mp3(&audio_path);
        let identity = crate::chat_ops::fa::RecordingIdentity::stable_for_tests();
        let measured = crate::ensure_wav::MeasuredAudio::probe_fixture(&audio_path).await;
        let audio = AudioContext::new(&measured, &identity);
        let mut ready = alignment
            .bind_duration(audio.measured_recording())
            .recover_initial(&crate::options::UtrEngine::Whisper, async |_| {
                Err(ServerError::Worker(
                    crate::worker::error::WorkerError::WorkerResponse(
                        "controlled request failure".into(),
                    ),
                ))
            })
            .await
            .unwrap();
        ready
            .fallback()
            .expect("the failed request permits a retry")
            .run(async |engine, chat, _| {
                Ok(crate::runner::CompletedRecognition::synthetic(
                    crate::chat_ops::fa::utr::observe_spaced(chat, &tokens),
                    crate::provenance::UtrProducer::new(
                        engine,
                        crate::provenance::UtrModels::Unreported,
                    ),
                ))
            })
            .await
            .unwrap();
        let active = ready.attempt();
        let pool = WorkerPool::new(PoolConfig::for_tests());
        let cache = UtteranceCache::sqlite(Some(directory.path().join("cache")))
            .await
            .unwrap();
        let namespace = crate::engine_reports::FaCacheNamespace::for_test("test-fa");
        let gpu = GpuModelPlan::alignment(FaEngineName::Wave2Vec, None);
        let services = super::super::FaServices::for_tests(
            PipelineServices::new(&pool, &cache),
            &namespace,
            &gpu,
        );
        let params = FaParams {
            boundaries: crate::options::AlignBoundaryOptions {
                word_gaps: WordGapHealing::PreserveMeasured,
                existing_wor_boundaries: ExistingWorBoundaryPolicy::Preserve,
                end_overlap_policy: EndOverlapPolicy::PreserveCrossSpeaker,
                main_bullets: MainBulletPolicy::KeepGiven,
            },
            whisper_text: WhisperTextMode::SpaceJoined,
            engine: FaEngineName::Wave2Vec,
            cache_policy: CachePolicy::RequireCache,
            wor_tier: WorTierPolicy::Include,
            bullet_repair: false,
            review_level: ReviewLevel::None,
        };
        let result = process_fa_incremental(
            &prior,
            active,
            &audio,
            &LanguageCode3::eng(),
            services,
            &params,
            None,
        )
        .await
        .unwrap();
        let retained = result
            .stamp(&LanguageCode3::eng())
            .unwrap()
            .retain_evidence();
        let dumper = crate::runner::debug_dumper::DebugDumper::new(Some(directory.path()));
        dumper
            .dump_retained_fa_evidence("test.cha", &retained)
            .unwrap();
        let sidecar: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join("test_fa_evidence.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            sidecar["written_timing"]["input_chat_blake3"],
            blake3::hash(after.as_bytes()).to_hex().as_str(),
        );
        assert_eq!(
            sidecar["written_timing"]["compared_prior_chat_blake3"],
            blake3::hash(before.as_bytes()).to_hex().as_str(),
        );
        assert_eq!(
            sidecar["prior_wor_adoptions"],
            serde_json::json!({
                "schema_version": 1,
                "utterances": [{"prior_utterance": 0, "submitted_utterance": 0}],
            })
        );
        let edits = &sidecar["kept_word_edits"];
        assert_eq!(edits["schema_version"], 1);
        let phases = edits["utterances"].as_array().unwrap();
        let [first] = phases.as_slice() else {
            panic!("only the first utterance changed")
        };
        assert_eq!(first["utterance"], 0);
        assert_eq!(
            first["bound"],
            serde_json::json!({"kind": "extent", "start_ms": 300, "end_ms": 900})
        );
        let wor_edits: Vec<_> = first["trimmed"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|edit| edit["tier"] == "wor")
            .collect();
        assert_eq!(
            wor_edits,
            [
                &serde_json::json!({"tier":"wor", "word_index":1, "measured_start_ms":260, "measured_end_ms":1000, "start_ms":300, "end_ms":900, "review":{"written_wor_word_index":1}}),
            ]
        );
        let wor_drops: Vec<_> = first["dropped"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|edit| edit["tier"] == "wor")
            .collect();
        assert_eq!(
            wor_drops,
            [&serde_json::json!({"tier":"wor", "word_index":0, "start_ms":100, "end_ms":250}),]
        );
        dumper
            .dump_utr_evidence("test.cha", retained.recovery())
            .unwrap();
        let (output, _) = retained.into_parts();
        let report = serde_json::to_value(&output.shortfalls).unwrap();
        assert_eq!(report[0]["first_untimed"][0]["cause"]["kind"], "removed");
        assert_eq!(
            report[0]["first_untimed"][0]["cause"]["removals"],
            serde_json::json!([{
                "effect": {"kind":"kept_bullet_fit", "bound": {"kind":"extent", "start_ms":300, "end_ms":900}},
                "measured": [{"tier":"wor", "word_index":0, "start_ms":100, "end_ms":250}],
            }]),
        );
        assert_eq!(report[1]["pass"], "initial");
        assert_eq!(report[1]["category"], "provider_transient");
        let output = output.document.as_str();
        let stamps = crate::provenance::extract_provenance(output).unwrap();
        let stamp = &stamps[0].fields;
        assert_eq!(stamp["incremental"], "true");
        assert_eq!(stamp["main_bullets"], "keep");
        assert_eq!(stamp["fa"], sidecar["engine_version"].as_str().unwrap());
        assert_eq!(stamp["utr"], "whisper");
        assert!(output.contains("%wor:\thello world \u{15}300_900\u{15} ."));
        assert!(output.contains("%wor:\tgoodbye \u{15}1550_1950\u{15} ."));
        let persisted: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join("test_utr_evidence.json")).unwrap(),
        )
        .unwrap();
        let [pass] = persisted["completed_passes"].as_array().unwrap().as_slice() else {
            panic!("only the fallback completed recognition");
        };
        assert_eq!(pass["pass"], "fallback");
        assert_eq!(pass["tokens"], serde_json::to_value(&tokens).unwrap());
        assert_eq!(pass["result"]["alignment"]["strategy"], "global");
        pool.shutdown().await;
    }

    /// Guards: Prior admission preserves legitimate word timing and refuses broken retained tiers.
    /// Kind: transcript
    /// Not a type: Existing CHAT bytes may contain usable timing or a structurally corrupt dependent tier.
    /// State: Two synthetic prior sources reach full CHAT admission.
    /// Concurrency: No external mutable data.
    #[test]
    fn prior_admission_retains_valid_timing_and_refuses_corrupt_tiers() {
        let valid = chat_with_wor("hello world .", "goodbye .").replacen(
            "*CHI:",
            "@Media:\ttest, audio\n*CHI:",
            1,
        );
        let admitted = RetainedFaPrior::admit(&valid)
            .unwrap_or_else(|error| panic!("timed prior control must be valid: {error}"));
        let intervals: Vec<_> = admitted
            .file
            .document()
            .utterances()
            .filter_map(|utterance| utterance.wor_tier())
            .flat_map(|wor| wor.words())
            .filter_map(|word| word.inline_bullet.as_ref())
            .map(|bullet| (bullet.timing.start_ms, bullet.timing.end_ms))
            .collect();
        assert_eq!(intervals, [(100, 500), (600, 1000), (1500, 2000)]);

        for invalid in [
            valid.replace("@End", "%mor:\tnoun|goodbye noun|extra .\n@End"),
            valid.replace("hello world .", "<hello [/] world ."),
            valid.replace("@End", "@Languages:\teng\n@End"),
        ] {
            assert!(matches!(
                RetainedFaPrior::admit(&invalid),
                Err(ServerError::ChatAdmission(_))
            ));
        }
    }

    /// The incremental path copies the "before" file's `%wor` into the edited
    /// file and refreshes the bullet from it. Under `--main-bullets keep` the
    /// EDITED file's bullets are the given ones: a person narrowed the first
    /// bullet, and the refreshed `%wor` hull must not undo that.
    /// Guards: Incremental reuse preserves the edited source's given main bullets and writes its word timings.
    /// Kind: transcript
    /// Not a type: Equal lexical content can still carry different supplied timing in the two documents.
    /// State: Admitted prior and edited source with timed word material.
    /// Concurrency: The test owns the models and projection.
    #[test]
    fn incremental_reuse_keeps_the_edited_files_given_bullets() {
        use crate::chat_ops::fa::{
            BulletRepairPolicy, EndOverlapPolicy, ExistingWorBoundaryPolicy, FaProjection,
            FaProjectionPolicy, MainBulletAuthority, MainBulletPolicy,
            projection_without_injection_with_touched, retain_decision_evidence,
        };
        let before = parse_chat(&chat_with_wor(
            "hello world . \u{15}100_1000\u{15}",
            "goodbye . \u{15}1500_2000\u{15}",
        ));
        let edited = chat_with_wor(
            "hello world . \u{15}300_900\u{15}",
            "goodbye . \u{15}1500_2000\u{15}",
        );
        let given = parse_chat(&edited);
        let mut after = crate::chat_ops::fa::SourceBoundDocument::capture(crate::fixture_edit(
            &parse_chat(&edited),
        ));
        let projection = FaProjection::new(
            FaProjectionPolicy::new(
                WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
                ExistingWorBoundaryPolicy::Preserve,
                EndOverlapPolicy::PreserveCrossSpeaker,
            ),
            MainBulletAuthority::bind(MainBulletPolicy::KeepGiven, &after)
                .expect("forward bullets"),
        );

        let deltas = diff_chat(&before, &after);
        assert!(matches!(deltas[0], UtteranceDelta::TimingOnly { .. }));
        let reused = reuse_stable_wor_timing_from_before(&before, &mut after, &deltas);
        assert!(
            reused
                .preserved
                .touched()
                .any(|index| index == UtteranceIdx::new(0)),
            "a timing-only edit is reused"
        );
        let grouping = after
            .group(
                crate::types::engines::FaEngineName::Wave2Vec.aggregation_target(),
                &crate::chat_ops::fa::coordinates::Recording::of_duration(
                    crate::chat_ops::fa::coordinates::Ms(3_000),
                )
                .unwrap(),
                &crate::chat_ops::fa::AnchorIndex::not_observed(),
            )
            .unwrap();
        let windows: Vec<_> = grouping
            .groups
            .iter()
            .flat_map(|group| group.source_windows().unwrap())
            .collect();
        assert_eq!(
            windows[0].original_bullet,
            crate::types::traces::FaOriginalBulletTrace::Parsed {
                start_ms: 300,
                end_ms: 900,
            }
        );
        let finalized = projection_without_injection_with_touched(
            projection,
            true,
            reused.preserved.touched().collect(),
        )
        .then_finalize(&mut after, BulletRepairPolicy::Disabled)
        .expect("every kept bullet holds");
        let _ = retain_decision_evidence(
            &mut after,
            crate::chat_ops::fa::FaDecisions::without_injection(Vec::new(), Vec::new(), finalized),
        )
        .into_evidence();

        crate::chat_ops::fa::tests::assert_given_bullets_held(&given, &after);
        let wor = get_utterance(&after, 0)
            .and_then(|utt| utt.wor_tier().cloned())
            .expect("%wor rewritten");
        let timings: Vec<Option<(u64, u64)>> = wor
            .items
            .iter()
            .filter_map(|item| match item {
                talkbank_model::model::dependent_tier::WorItem::Word(word) => Some(
                    word.inline_bullet
                        .as_ref()
                        .map(|b| (b.timing.start_ms, b.timing.end_ms)),
                ),
                // An untranscribed stretch is not a word, so its time (if
                // any) is not among the word timings.
                talkbank_model::model::dependent_tier::WorItem::Untranscribed(_)
                | talkbank_model::model::dependent_tier::WorItem::Separator { .. } => None,
            })
            .collect();
        assert_eq!(timings, vec![Some((300, 500)), Some((600, 900))]);
    }

    /// Guards: A rejected prior tier leaves the submitted timing intact on the unchanged utterance.
    /// Kind: transcript
    /// Not a type: The real prior tier can carry a positive interval below the reuse quality floor, while the submitted tier carries usable timing.
    /// State: A before-after lexical edit and a real retained word tier.
    /// Concurrency: All source and destination models are private.
    #[test]
    fn rejected_prior_wor_does_not_replace_usable_submitted_wor() {
        let before =
            parse_chat(&chat_with_wor("hello world .", "goodbye .").replace("100_500", "100_105"));
        let mut after = parse_chat(&chat_with_wor("hello world .", "farewell ."));
        let deltas = diff_chat(&before, &after);

        let reused = reuse_stable_wor_timing_from_before(&before, &mut after, &deltas);
        let utt0 = get_utterance(&after, 0).expect("missing utterance 0");
        let first_wor = utt0.wor_tier().unwrap().words().next().unwrap();
        let interval = first_wor.inline_bullet.as_ref().unwrap().timing;
        assert_eq!((interval.start_ms, interval.end_ms), (100, 500));
        assert_eq!(
            reused.preserved.touched().collect::<Vec<_>>(),
            [UtteranceIdx::new(0)]
        );
        assert!(reused.adopted.is_empty());
    }

    // ---------------------------------------------------------------------------
    // What monotonicity enforcement DOES, which no type can hold
    // ---------------------------------------------------------------------------
    //
    // This was a regression test for the CALL BEING SKIPPED: the full FA path
    // ran `enforce_monotonicity` after `apply_fa_results` and the incremental
    // path omitted it, so backward timestamps survived. That scenario is no
    // longer writable. `apply_fa_results` returns `FaApplied`, whose records are
    // reachable by durable evidence only through `then_finalize`, so a path
    // that skips enforcement cannot obtain the records required by that sink.
    //
    // What survives here is the part a signature cannot express: that
    // enforcement strips a backward bullet and leaves the forward one alone.
    //
    // Incident (2026-04-09): 2256_T4.cha (APROCSA aphasia protocol) produced
    // •639095_640375• immediately after •731556_733418• because the global
    // Hirschberg UTR matched repeated scripted phrases to an earlier audio
    // window.  FA injected those backward timings and `enforce_monotonicity`
    // was never called to strip them.
    //
    // Fix: `process_fa_incremental` now calls `enforce_monotonicity` after
    // `apply_fa_results`, matching the full-path invariant.

    /// `enforce_monotonicity` strips a backward timestamp injected by
    /// `apply_fa_results` when FA receives out-of-order audio windows.
    ///
    /// Two consecutive INV utterances:
    ///   utt0 "alright"  → FA assigns 731556-733418 ms  (correct, forward)
    ///   utt1 "look"     → FA assigns 639095-639300 ms  (backward, earlier
    ///                      than utt0's end time of 733418 ms)
    ///
    /// After `apply_fa_results + enforce_monotonicity`, utt1's bullet must be
    /// `None` (the backward timestamp is stripped).  Without `enforce_monotonicity`
    /// the backward 639095 ms bullet persists and produces E362/E704 violations.
    ///
    /// This regression test verifies the fix added to `process_fa_incremental`.
    /// Guards: Incremental monotonicity removes a backward main timestamp and keeps forward timing.
    /// Kind: transcript
    /// Not a type: Individual valid timestamps can violate chronological ordering when adjacent in a transcript.
    /// State: One actual CHAT model with two locally plausible timing positions.
    /// Concurrency: A private model owns the projection and repair.
    #[test]
    fn test_incremental_path_enforce_monotonicity_strips_backward_timestamp() {
        let chat_text = concat!(
            "@UTF8\n",
            "@Begin\n",
            "@Languages:\teng\n",
            "@Participants:\tINV Investigator Adult_Unrelated\n",
            "@ID:\teng|test|INV||female|||Adult_Unrelated|||\n",
            "@Media:\ttest, audio\n",
            "*INV:\talright .\n",
            "*INV:\tlook .\n",
            "@End\n",
        );
        let mut chat = parse_chat(chat_text);

        // Two single-word groups: one per utterance.
        // Group 0 is forward (731556 ms); group 1 is BACKWARD (639095 < 733418).
        let groups = vec![
            FaGroup::test_fixture(
                TimeSpan::new(731000, 734000),
                vec![FaWord {
                    utterance_index: UtteranceIdx::new(0),
                    utterance_word_index: WordIdx::new(0),
                    text: "alright".into(),
                }],
                vec![UtteranceIdx::new(0)],
            ),
            FaGroup::test_fixture(
                TimeSpan::new(639000, 641000),
                vec![FaWord {
                    utterance_index: UtteranceIdx::new(1),
                    utterance_word_index: WordIdx::new(0),
                    text: "look".into(),
                }],
                vec![UtteranceIdx::new(1)],
            ),
        ];

        // Group 0: forward timing (correct).
        // Group 1: backward timing, earlier than group 0's end time (639095 < 733418).
        let timings = vec![
            vec![crate::chat_ops::fa::WordTiming::fixture(731556, 733418)],
            vec![crate::chat_ops::fa::WordTiming::fixture(639095, 639300)],
        ];

        let applied = apply_fa_results(
            &mut chat,
            &groups,
            &timings,
            WordEndPolicy::measured(WordGapHealing::Heal),
            false,
        );
        // Through the same route production takes, rather than replicating the
        // sequence by hand.
        let _finalized = applied
            .then_finalize(&mut chat, crate::chat_ops::fa::BulletRepairPolicy::Disabled)
            .expect("finalization under the default policy holds");

        let utt0 = get_utterance(&chat, 0).expect("utterance 0 must exist");
        let utt1 = get_utterance(&chat, 1).expect("utterance 1 must exist");

        // utt0 retains its forward bullet at 731556 ms.
        let b0 = utt0
            .main
            .content
            .bullet
            .as_ref()
            .and_then(talkbank_model::BulletState::as_parsed)
            .expect("utt0 must retain its forward bullet");
        assert_eq!(
            b0.timing.start_ms, 731556,
            "utt0 start must be 731556 ms after enforcement; got {}",
            b0.timing.start_ms
        );

        // utt1's backward bullet (639095 < 733418) must be stripped.
        assert!(
            utt1.main.content.bullet.is_none(),
            "backward bullet at 639095ms (< utt0 end {}ms) must be stripped by \
             enforce_monotonicity; got {:?}",
            b0.timing.end_ms,
            utt1.main.content.bullet,
        );
    }
}
