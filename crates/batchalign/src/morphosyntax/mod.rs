//! Server-side morphosyntax orchestrator.
//!
//! Owns the full CHAT lifecycle for morphotag jobs:
//! parse → clear → collect → infer → inject → serialize.
//!
//! Python workers receive only `(words, lang) → UdResponse` via the infer protocol
//! pure Stanza inference with zero CHAT awareness.
//!
//! # Call path
//!
//! `batchalign-cli`/API submission
//! → `runner::routing` (name-matched `morphotag` arm)
//! → `execution::dispatch_morphotag_job` (recipe-owned stack)
//! → `execution::worker_gateway`
//! → [`process_morphosyntax`] for single-file processing
//! → `crate::chat_ops::morphosyntax_ops::{collect_payloads, inject_results}`
//! → worker `execute_v2` (batched), via
//!   `infer_retry::dispatch_execute_v2_with_retry_and_progress`
//! → validation + serialization.
//!
//! This line said `batch_infer(task="morphosyntax")` until 2026-08-13, which
//! had stopped being true: the production path moved to `execute_v2` (see
//! `worker.rs`, "Send batch items to workers for NLP inference via batched
//! `execute_v2`"), and `batch_infer` survives only for the `PyO3` bridge and
//! the worker tests (`doctor` moved to `execute_v2` on 2026-11-18). The stale line matters because it is what a
//! reader consults to decide which seam a change belongs at.
//!
//! # Invariants for contributors
//!
//! - `line_idx`/utterance positions from payload collection must still address
//!   utterances at injection time.
//! - `TokenizationMode::StanzaRetokenize` changes main-tier token boundaries
//!   during injection; post-injection alignment checks must still pass.
//! - Workers must stay CHAT-agnostic: only structured NLP payloads/responses
//!   cross the Rust/Python boundary.

mod batch;
mod capability;
pub(crate) mod identity;
pub(crate) mod report;
mod worker;

use crate::chat_ops::morphosyntax_ops::{
    TokenizationMode, apply_pos_hint_evidence, collect_pos_hints, validate_mor_alignment,
};
use crate::error::ServerError;
use crate::params::MorphosyntaxParams;
use crate::pipeline::PipelineServices;
use crate::pipeline::morphosyntax::{
    ParsedFile, run_admitted_morphosyntax, run_morphosyntax_pipeline,
};
use crate::pipeline::post_validate::PostValidated;
use batchalign_transform::morphosyntax::{
    IncrementalMorphology, IncrementalSelection, PriorMorphologyUse, select_incremental_morphology,
};
#[cfg(test)]
use batchalign_transform::parse::is_dummy;
use report::MorphosyntaxOutput;
use tracing::{info, warn};

pub(crate) use batch::dispatch_secondary_l2;
pub use capability::{AnalysisLanguageRequirement, AnalysisUnavailable, AnalysisUnavailableReason};
pub(crate) use worker::{PreparedMorphosyntaxRequest, admit_morphosyntax_result, infer_batch};

// ---------------------------------------------------------------------------
// Per-file morphosyntax processing
// ---------------------------------------------------------------------------

/// Process a single CHAT file through the morphosyntax pipeline.
///
/// Returns the serialized CHAT text with %mor/%gra tiers injected.
///
/// Algorithm outline:
/// 1. Admit all retained CHAT, removing source-bound `%mor/%gra` only when
///    this file will be analyzed. Pass-through keeps and validates every tier.
/// 2. Consume admission into a prepared analysis.
/// 3. Collect per-utterance payloads with language/special-form metadata.
/// 4. Infer all utterances (no caching for text NLP, see
///    `batchalign3/CLAUDE.md` "Utterance Cache" for the rationale).
/// 5. Inject results.
/// 6. Validate light alignment checks.
/// 7. Run full post-validation and serialize.
pub(crate) async fn process_morphosyntax(
    chat_text: &str,
    services: PipelineServices<'_>,
    params: &MorphosyntaxParams<'_>,
) -> Result<MorphosyntaxOutput, ServerError> {
    run_morphosyntax_impl(chat_text, services, params).await
}

pub(crate) async fn run_morphosyntax_impl(
    chat_text: &str,
    services: PipelineServices<'_>,
    params: &MorphosyntaxParams<'_>,
) -> Result<MorphosyntaxOutput, ServerError> {
    run_morphosyntax_pipeline(chat_text, services, params).await
}

// ---------------------------------------------------------------------------
// Incremental morphosyntax processing
// ---------------------------------------------------------------------------

/// Process a CHAT file incrementally by diffing against a "before" version.
///
/// Compares `before_text` (previous file with existing %mor/%gra) against
/// `after_text` (user-edited version) and only reprocesses utterances whose
/// words changed or whose prior analysis is incomplete. Unchanged utterances
/// reuse a complete %mor/%gra pair from the admitted "before" version;
/// unchanged text alone is not proof that analysis can be reused.
///
/// Returns the serialized CHAT text with %mor/%gra tiers on all utterances.
///
/// # When to use
///
/// Use this when reprocessing a file the user has edited (e.g., fixing
/// words, splitting/merging utterances). The "before" is the file as it
/// was before editing (with %mor/%gra from a previous run), and "after"
/// is the edited version needing updated %mor/%gra.
///
/// Falls back to full processing if no "before" is available (first run).
pub(crate) async fn process_morphosyntax_incremental(
    before_text: &str,
    after_text: &str,
    services: PipelineServices<'_>,
    params: &MorphosyntaxParams<'_>,
) -> Result<MorphosyntaxOutput, ServerError> {
    use batchalign_transform::diff::{DiffSummary, diff_chat};

    let parser = crate::chat_parser();
    let parsed = ParsedFile::parse(
        after_text,
        params.policy.ca_policy,
        &services.pool.stanza_registry(),
    )?;
    let after = match parsed {
        ParsedFile::PassThrough(_) => {
            return run_admitted_morphosyntax(parsed, services, params).await;
        }
        ParsedFile::Analyze(after) => after,
    };
    // Every reused tier originates in this fully admitted document. The
    // after-file's MOR/GRA were physically discarded by source-bound admission;
    // all of them will be replaced by admitted prior tiers or fresh inference.
    let before = match crate::pipeline::text_infer::admit_retained_text(
        &parser,
        before_text,
        talkbank_model::model::TranscriptName::Anonymous,
    ) {
        Ok(before) => before,
        Err(ServerError::ChatAdmission(error))
            if error.fault() == crate::error::RefusalFault::InvalidInput =>
        {
            warn!(%error, "Invalid prior CHAT disables morphology reuse; analyzing current input");
            return run_admitted_morphosyntax(ParsedFile::Analyze(after), services, params).await;
        }
        Err(error) => return Err(error),
    };
    let before_file = before.document();
    let deltas = diff_chat(before_file, after.document());
    let summary = DiffSummary::from_deltas(&deltas);
    if summary.unchanged == 0 && summary.speaker_changed == 0 && summary.timing_only == 0 {
        return run_admitted_morphosyntax(ParsedFile::Analyze(after), services, params).await;
    }
    let input = after.into_incremental();
    let mut after_file = input.chat;
    let primary_lang = input.language;
    let primary_admitted = input.admitted;
    let primary_api_language = primary_admitted.language().clone();
    // The retained input already passed complete admission. Decision tiers
    // produced by an earlier run are stripped only once analysis is selected.
    batchalign_transform::decisions::strip_decision_tiers(&mut after_file);

    info!(
        unchanged = summary.unchanged,
        words_changed = summary.words_changed,
        inserted = summary.inserted,
        deleted = summary.deleted,
        timing_only = summary.timing_only,
        speaker_changed = summary.speaker_changed,
        "Incremental morphosyntax diff"
    );

    let IncrementalSelection {
        reused,
        plan,
        declined,
    } = select_incremental_morphology(
        &before,
        after_file,
        &deltas,
        &primary_lang,
        params.multilingual_policy,
    )
    .map_err(|error| {
        ServerError::Validation(format!("unusable @Languages declaration: {error}"))
    })?;
    info!(
        preserved_count = reused.as_ref().map_or(0, PriorMorphologyUse::count),
        "Preserved %mor/%gra from before file"
    );

    let retokenize = params.tokenization_mode == TokenizationMode::StanzaRetokenize;
    let (after_file, analysis) = match plan {
        IncrementalMorphology::Ready(document) if declined.is_empty() => {
            (document, IncrementalAnalysis::ReusedOnly)
        }
        // No model ran, but utterances were declined for want of a main-tier
        // terminator: this run reports them and owns their notes.
        IncrementalMorphology::Ready(document) => {
            let mut applied = identity::AppliedAnalyses::none();
            applied.primary_outcome(declined, Vec::new());
            (document, IncrementalAnalysis::Ran(applied))
        }
        IncrementalMorphology::Inference(pending) => {
            let mut applied = identity::AppliedAnalyses::none();
            applied.primary_outcome(declined, Vec::new());
            let work = pending.work();
            info!(
                total_utterances = summary.total(),
                reprocessing = work.len(),
                "Incremental morphosyntax: sending utterances requiring analysis to worker"
            );

            // Warn when Cantonese input appears to be per-character without --retokenize.
            if !retokenize && primary_api_language.as_ref() == "yue" {
                let mut total_words = 0;
                let mut per_char_count = 0;
                for word in work.iter().flat_map(|collected| collected.item().words()) {
                    total_words += 1;
                    let mut characters = word.text().chars();
                    if characters.next().is_some_and(|ch| ch > '\u{2E80}')
                        && characters.next().is_none()
                    {
                        per_char_count += 1;
                    }
                }
                if total_words > 0 && per_char_count * 100 / total_words > 80 {
                    warn!(
                        "Cantonese input appears to be per-character tokens ({per_char_count}/{total_words} single-CJK words). \
                         Consider --retokenize for word-level analysis."
                    );
                }
            }

            let pos_hint_evidence = params
                .policy
                .pos_hints
                .should_apply()
                .then(|| collect_pos_hints(pending.document()));
            let admitted = infer_batch(
                services.pool,
                work,
                &primary_admitted,
                params.mwt,
                retokenize,
                params.progress,
                params.cancellation,
            )
            .await?;
            // Only model responses admitted against this plan can edit its document.
            let (responses, reanalyzed) = identity::AppliedAnalyses::take_applied(admitted);
            applied.extend(reanalyzed);
            let (mut document, injection_result) = pending
                .inject(&parser, responses, params.tokenization_mode, params.mwt)
                .map_err(ServerError::MorphosyntaxInjection)?;
            let batchalign_transform::morphosyntax::InjectionParts {
                retokenization_traces,
                l2,
                declined,
                align_owed,
            } = injection_result.into_parts();
            applied.primary_outcome(declined, align_owed);
            let l2_deferred = if params.policy.l2.should_analyze() {
                applied.secondary_positions(l2)
            } else {
                Vec::new()
            };
            if !l2_deferred.is_empty() {
                applied.extend(
                    dispatch_secondary_l2(
                        &mut document,
                        l2_deferred,
                        &primary_admitted,
                        services,
                        "incremental",
                        params.cancellation,
                    )
                    .await?,
                );
            }
            if let Some(evidence) = pos_hint_evidence {
                let outcome =
                    apply_pos_hint_evidence(&mut document, evidence, &retokenization_traces);
                tracing::debug!(?outcome, "Applied transcriber POS hints");
            }

            let alignment_warnings = validate_mor_alignment(&document);
            for warning in &alignment_warnings {
                warn!(%warning, "Morphosyntax alignment mismatch");
            }
            (document, IncrementalAnalysis::Ran(applied))
        }
    };

    finalize_incremental_morphology(
        after_file,
        reused,
        &primary_api_language,
        analysis,
        retokenize,
    )
}

/// What an incremental run did besides reusing prior morphology.
///
/// The two cases differ in who owns the file's morphotag notes. A run that
/// analysed or declined something replaces them with its own. A run that only
/// reused prior tiers decided nothing new, so the notes already in the
/// submitted file still describe those tiers and must stay.
enum IncrementalAnalysis {
    /// Every utterance kept its prior tiers; no model ran and none was
    /// declined.
    ReusedOnly,
    /// At least one utterance went to a model or was declined; these are the
    /// results.
    Ran(identity::AppliedAnalyses),
}

/// Stamp provenance, settle the file's morphotag notes and gate the output.
///
/// Runs after the last consumer of captured line positions: the provenance
/// step edits headers, which shifts line addresses.
fn finalize_incremental_morphology(
    mut document: crate::chat_ops::ChatFile,
    reused: Option<PriorMorphologyUse<'_>>,
    language: &crate::api::LanguageCode3,
    analysis: IncrementalAnalysis,
    retokenize: bool,
) -> Result<MorphosyntaxOutput, ServerError> {
    let ran = match analysis {
        IncrementalAnalysis::ReusedOnly => None,
        IncrementalAnalysis::Ran(applied) => Some(applied),
    };
    let nothing_ran = identity::AppliedAnalyses::none();
    let applied = ran.as_ref().unwrap_or(&nothing_ran);
    // Header edits follow the last consumer of captured line positions.
    // Diagnostic notes added below are addressed by utterance ordinal.
    let provenance = crate::provenance::finish_incremental_morphotag_provenance(
        &mut document,
        reused,
        language,
        applied,
        retokenize,
    )?;
    // Only a run that analysed something owns the notes; see
    // `IncrementalAnalysis`.
    if let Some(applied) = &ran {
        applied.annotate(&mut document)?;
    }
    let document = PostValidated::gate_owned(document, crate::api::ReleasedCommand::Morphotag)
        .map_err(|failure| failure.into_server_error())?;
    let reports = ran.unwrap_or(nothing_ran).into_reports();
    Ok(MorphosyntaxOutput::new(document, reports).with_provenance(provenance))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_ops::LanguageCode;
    use crate::chat_ops::morphosyntax_ops::{
        MultilingualPolicy, collect_payloads, declared_languages,
    };
    use batchalign_transform::parse::TreeSitterParser;

    const INCREMENTAL_MAIN: &str = "@UTF8\n@Begin\n@Languages:\teng\n\
@Participants:\tCHI Target_Child\n@ID:\teng|test|CHI||female|||Target_Child|||\n\
*CHI:\tI eat cookies .\n@End\n";
    const INCREMENTAL_MOR: &str =
        "%mor:\tpron|I-Prs-Nom-S1 verb|eat-Fin-Ind-Pres-S1 noun|cookie-Plur .\n";
    const INCREMENTAL_GRA: &str = "%gra:\t1|2|NSUBJ 2|0|ROOT 3|2|OBJ 4|2|PUNCT\n";

    fn admit_prior(before_text: &str) -> batchalign_transform::AdmittedSourceChat<'_> {
        crate::pipeline::text_infer::admit_retained_text(
            &crate::chat_parser(),
            before_text,
            talkbank_model::model::TranscriptName::Anonymous,
        )
        .expect("prior fixture must be fully valid CHAT")
    }

    fn plan_revisions<'a>(
        before: &'a batchalign_transform::AdmittedSourceChat<'_>,
        after_text: &str,
    ) -> (Option<PriorMorphologyUse<'a>>, IncrementalMorphology) {
        let ParsedFile::Analyze(after) = ParsedFile::parse(
            after_text,
            crate::options::CaMorphotagPolicy::Honor,
            &Ok(crate::stanza_registry::StanzaRegistry::admitting(&["eng", "spa"]).shared()),
        )
        .expect("working fixture must pass command admission") else {
            panic!("test requires actual analysis");
        };
        let deltas = batchalign_transform::diff::diff_chat(before.document(), after.document());
        let input = after.into_incremental();
        let selection = select_incremental_morphology(
            before,
            input.chat,
            &deltas,
            &input.language,
            MultilingualPolicy::ProcessAll,
        )
        .expect("fixture language declarations admitted");
        (selection.reused, selection.plan)
    }

    fn incremental_selection(before_text: &str, after_text: &str) -> (usize, Vec<usize>, String) {
        let prior = admit_prior(before_text);
        let (reused, plan) = plan_revisions(&prior, after_text);
        let preserved = reused.as_ref().map_or(0, PriorMorphologyUse::count);
        let (chat, outstanding) = match &plan {
            IncrementalMorphology::Ready(chat) => (chat, &[][..]),
            IncrementalMorphology::Inference(plan) => (plan.document(), plan.work()),
        };
        let outstanding = outstanding.iter().map(|item| item.utt_ordinal()).collect();
        (
            preserved,
            outstanding,
            chat.unvalidated_text().into_unvalidated_string(),
        )
    }

    /// Guards: Unchanged input with absent or partial prior analysis still owes fresh inference.
    /// Kind: transcript
    /// Not a type: The actual prior CHAT may contain none or only one of the needed analysis tiers.
    /// State: Two literal prior tier populations and current text exercise real incremental selection.
    /// Concurrency: Each comparison starts from independent parsed documents.
    #[test]
    fn incremental_unchanged_missing_or_partial_analysis_remains_owed() {
        for tiers in [String::new(), INCREMENTAL_MOR.to_owned()] {
            let before = INCREMENTAL_MAIN.replace("@End", &(tiers + "@End"));
            let (preserved, pending, selected) = incremental_selection(&before, INCREMENTAL_MAIN);
            assert_eq!(preserved, 0);
            assert_eq!(pending, vec![0]);
            assert_eq!(
                selected, INCREMENTAL_MAIN,
                "partial prior must not suppress collection"
            );
        }
    }

    /// Guards: Mixed incremental reuse injects the fresh response into its collected utterance, then attaches the prior and current engines without losing a contributor comment.
    /// Kind: journey
    /// Not a type: The actual prior tiers, scripted analysis, and written provenance must agree across the two authored revisions.
    /// State: Two synthetic CHAT revisions and one admitted Stanza response drive production selection, injection and output validation without a model process.
    /// Concurrency: The test owns the prior and current models.
    #[test]
    fn incremental_mixed_reuse_keeps_missing_utterance_and_contributor_comment() {
        let before = INCREMENTAL_MAIN.replace("@End", &format!(
            "{INCREMENTAL_MOR}{INCREMENTAL_GRA}%com:\tContributor content.\n*CHI:\tYou eat cookies .\n@End",
        )).replace("*CHI:\tI", "@Comment:\t[ba3 morphotag | engine=stanza-1.10.0 | 2026-03-28T10:00:00-04:00]\n*CHI:\tI");
        let after = INCREMENTAL_MAIN.replace(
            "@End",
            "%com:\tContributor content.\n*CHI:\tYou eat cookies .\n@End",
        );
        let prior = admit_prior(&before);
        let (reused, plan) = plan_revisions(&prior, &after);
        let reused = reused.expect("the first utterance reuses a prior pair");
        assert_eq!(reused.count(), 1);
        let IncrementalMorphology::Inference(plan) = plan else {
            panic!("the utterance missing morphology still needs analysis");
        };
        let [work] = plan.work() else {
            panic!("one outstanding utterance");
        };
        assert_eq!(work.utt_ordinal(), 1);
        let response = serde_json::from_str(
            r#"{"sentences":[{"words":[
            {"id":1,"text":"You","lemma":"you","upos":"PRON","head":2,"deprel":"nsubj"},
            {"id":2,"text":"eat","lemma":"eat","upos":"VERB","head":0,"deprel":"root"},
            {"id":3,"text":"cookies","lemma":"cookie","upos":"NOUN","head":2,"deprel":"obj"},
            {"id":4,"text":".","lemma":".","upos":"PUNCT","head":2,"deprel":"punct"}
        ]}]}"#,
        )
        .expect("authored response");
        let (responses, applied) = identity::AppliedAnalyses::take_applied(vec![
            identity::AdmittedMorphosyntaxResponse::for_test(response, "9.9.9", "eng"),
        ]);
        let (document, injection) = plan
            .inject(
                &crate::chat_parser(),
                responses,
                TokenizationMode::Preserve,
                &Default::default(),
            )
            .expect("inject into the collected layout");
        assert!(injection.into_parts().declined.is_empty());
        let checked = finalize_incremental_morphology(
            document,
            Some(reused),
            &crate::api::LanguageCode3::eng(),
            IncrementalAnalysis::Ran(applied),
            false,
        )
        .expect("repeat analysis writes valid CHAT and provenance")
        .into_text();
        assert!(checked.contains("%com:\tContributor content."));
        assert!(checked.contains(INCREMENTAL_MOR));
        assert!(checked.contains("*CHI:\tYou eat cookies .\n%mor:"));
        assert!(checked.contains("stanza-1.10.0"));
        assert!(checked.contains("stanza-9.9.9"));
    }

    /// Guards: A run that reuses every prior tier and analyses nothing keeps the submitted file's morphology availability comment.
    /// Kind: journey
    /// Not a type: Whether a comment survives is a property of the written CHAT after the real provenance and gate steps.
    /// State: One authored prior with a complete pair, and the same revision carrying an availability comment.
    /// Concurrency: In-memory parse, plan and finish on one thread; nothing is shared or written to disk.
    #[test]
    fn incremental_reuse_only_keeps_the_availability_comment() {
        const AVAILABILITY: &str = "@Comment:\t[batchalign morphology availability] L2 morphology unsupported for spa: 1 word(s) in 1 span(s)\n";
        let with_comment = INCREMENTAL_MAIN.replace("*CHI:\tI", &format!("{AVAILABILITY}*CHI:\tI"));
        // The prior carries its own stamp, so its morphology is attributable.
        let before = with_comment
            .replace("@End", &format!("{INCREMENTAL_MOR}{INCREMENTAL_GRA}@End"))
            .replace(
                "*CHI:\tI",
                "@Comment:\t[ba3 morphotag | engine=stanza-1.10.0 | 2026-03-28T10:00:00-04:00]\n*CHI:\tI",
            );
        let prior = admit_prior(&before);
        let (reused, plan) = plan_revisions(&prior, &with_comment);
        let reused = reused.expect("the only utterance reuses its prior pair");
        let IncrementalMorphology::Ready(document) = plan else {
            panic!("nothing is left to analyse");
        };
        let written = finalize_incremental_morphology(
            document,
            Some(reused),
            &crate::api::LanguageCode3::eng(),
            IncrementalAnalysis::ReusedOnly,
            false,
        )
        .expect("a reuse-only run writes valid CHAT")
        .into_text();
        assert!(written.contains(AVAILABILITY.trim_end()));
        assert!(written.contains(INCREMENTAL_MOR));
    }

    /// Guards: Changed words make even a fully analyzed prior utterance ineligible for reuse.
    /// Kind: transcript
    /// Not a type: Valid before and after lines can differ in words while retaining the same position.
    /// State: A complete prior annotation pair and one changed source line.
    /// Concurrency: Independent parsed before and after models.
    #[test]
    fn incremental_changed_words_cannot_reuse_complete_prior_pair() {
        let before =
            INCREMENTAL_MAIN.replace("@End", &format!("{INCREMENTAL_MOR}{INCREMENTAL_GRA}@End"));
        let after = INCREMENTAL_MAIN.replace("I eat cookies", "You eat cookies");
        let (preserved, pending, selected) = incremental_selection(&before, &after);
        assert_eq!(preserved, 0);
        assert_eq!(pending, vec![0]);
        assert_eq!(selected, after);
    }

    /// Guards: Morphology context changes invalidate reuse even when normalized words match.
    /// Kind: transcript
    /// Not a type: Actual terminator, code-switch, hint, pause and header changes may disappear under lexical normalization.
    /// State: Eight literal edits are compared after building the same prior analysis.
    /// Concurrency: Each row runs an independent parsed comparison.
    #[test]
    fn incremental_same_cleaned_words_do_not_certify_morphology_context() {
        let main = INCREMENTAL_MAIN
            .replace("@Languages:\teng", "@Languages:\teng, spa")
            .replace("I eat cookies", "no here");
        let before = main.replace(
            "@End",
            "%mor:\tintj|no adv|here .\n%gra:\t1|0|ROOT 2|1|ADVMOD 3|1|PUNCT\n@End",
        );
        for (case, after) in [
            ("question", main.replace("no here .", "no here ?")),
            (
                "utterance language",
                main.replace("no here", "[- spa] no here"),
            ),
            ("inline language", main.replace("no here", "no@s:spa here")),
            (
                "span language",
                main.replace("no here", "<no> [@s:spa] here"),
            ),
            ("special form", main.replace("no here", "no@o here")),
            ("part-of-speech hint", main.replace("no here", "no$n here")),
            ("pause evidence", main.replace("no here", "no (.) here")),
            (
                "declared primary language",
                main.replace("@Languages:\teng, spa", "@Languages:\tspa, eng"),
            ),
        ] {
            let (preserved, pending, selected) = incremental_selection(&before, &after);
            assert_eq!(preserved, 0, "{case}");
            assert_eq!(pending, vec![0], "{case}");
            assert_eq!(selected, after, "{case}");
        }
    }

    /// Guards: Editing the selected replacement's POS hints requires fresh analysis.
    /// Kind: transcript
    /// Not a type: Actual replacement spelling and analyzer hints can differ independently of normalized input words.
    /// State: Three before and after replacement pairs with a complete prior tier pair.
    /// Concurrency: Pure per-case incremental selection.
    #[test]
    fn incremental_selected_replacement_hints_require_fresh_analysis() {
        for (before_main, after_main) in [
            ("I ate [: eat] cookies", "I ate [: eat$n] cookies"),
            ("I ate [: eat$v] cookies", "I ate [: eat$n] cookies"),
            ("I eat$v [: eat] cookies", "I eat$v [: eat$n] cookies"),
        ] {
            let before = INCREMENTAL_MAIN
                .replace("I eat cookies", before_main)
                .replace("@End", &format!("{INCREMENTAL_MOR}{INCREMENTAL_GRA}@End"));
            let after = INCREMENTAL_MAIN.replace("I eat cookies", after_main);
            let (preserved, pending, selected) = incremental_selection(&before, &after);
            assert_eq!(preserved, 0, "{after_main}");
            assert_eq!(pending, vec![0], "{after_main}");
            assert_eq!(selected, after, "{after_main}");
        }
    }

    /// Guards: Speaker-only and timing-only edits preserve compatible prior morphology and grammar.
    /// Kind: transcript
    /// Not a type: Real edits can change speaker metadata or timing without affecting analyzer context.
    /// State: Two edited CHAT lines share the same kind of complete prior analysis.
    /// Concurrency: Each comparison owns its parsed models.
    #[test]
    fn incremental_context_compatibility_preserves_speaker_and_timing_fast_paths() {
        let main = INCREMENTAL_MAIN
            .replace(
                "@Participants:\tCHI Target_Child",
                "@Participants:\tCHI Target_Child, MOT Mother",
            )
            .replace("*CHI:", "@ID:\teng|test|MOT||female|||Mother|||\n*CHI:");
        let before = main.replace("@End", &format!("{INCREMENTAL_MOR}{INCREMENTAL_GRA}@End"));
        for after in [
            main.replace("*CHI:", "*MOT:"),
            main.replace("cookies .", "cookies . \u{15}0_1000\u{15}")
                .replace("*CHI:", "@Media:\tsample, audio\n*CHI:"),
        ] {
            let (preserved, pending, selected) = incremental_selection(&before, &after);
            assert_eq!(preserved, 1);
            assert!(pending.is_empty());
            assert!(selected.contains(INCREMENTAL_MOR));
            assert!(selected.contains(INCREMENTAL_GRA));
        }
    }

    /// Guards: The language context admits the English CHAT declaration used in morphology.
    /// Kind: transcript
    /// Not a type: Actual CHAT header parsing and its declaration, independent of the resulting typed primary, can fail.
    /// State: A literal English CHAT fixture enters the actual parser and language admission.
    /// Concurrency: Pure parsing and language selection.
    #[test]
    fn test_declared_languages_via_chat_ops() {
        let parser = TreeSitterParser::new().unwrap();
        let chat = include_str!("../../../../test-fixtures/eng_hello_male.cha");
        let chat_file =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat))
                .expect("fixture parses without errors")
                .into_document();
        let primary = LanguageCode::new("eng").expect("valid test language code");
        let langs =
            declared_languages(&chat_file, &primary).expect("admitted fixture language context");
        assert_eq!(langs.as_ref().primary().as_str(), "eng");
    }

    /// Guards: The staged multilingual policy changes whether a switched utterance enters analysis.
    /// Kind: policy
    /// Not a type: The same valid bilingual document can be filtered differently under the two supported policies.
    /// State: A parsed code-switched CHAT fixture with admitted language context serves both controls.
    /// Concurrency: Only immutable inputs are shared between evaluations.
    #[test]
    fn test_collect_payloads_skip_non_primary_skips_non_primary() {
        let parser = TreeSitterParser::new().unwrap();
        // File with @Languages: eng, spa and a [- spa] code-switched utterance
        let chat = include_str!("../../../../test-fixtures/eng_spa_bilingual_code_switch.cha");
        let chat_file =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat))
                .expect("fixture parses without errors")
                .into_document();
        let primary = LanguageCode::new("eng").expect("valid test language code");
        let langs =
            declared_languages(&chat_file, &primary).expect("admitted fixture language context");

        // With SkipNonPrimary, the Spanish utterance should be skipped
        let items_skip = collect_payloads(
            &chat_file,
            &primary,
            langs.as_ref(),
            MultilingualPolicy::SkipNonPrimary,
        )
        .batch_items;
        // With ProcessAll, all utterances should be included
        let items_all = collect_payloads(
            &chat_file,
            &primary,
            langs.as_ref(),
            MultilingualPolicy::ProcessAll,
        )
        .batch_items;

        // SkipNonPrimary should produce fewer items than ProcessAll
        assert!(
            items_skip.len() < items_all.len(),
            "SkipNonPrimary should skip non-primary-language utterances: \
             got {} with SkipNonPrimary vs {} with ProcessAll",
            items_skip.len(),
            items_all.len()
        );
    }

    /// Guards: Process-all collects both utterances in the available bilingual input.
    /// Kind: policy
    /// Not a type: A valid mixed-language fixture can still lose a whole payload in policy projection.
    /// State: One parsed bilingual source and its actual admitted declared languages.
    /// Concurrency: Pure payload collection from immutable inputs.
    #[test]
    fn test_collect_payloads_process_all_includes_all() {
        let parser = TreeSitterParser::new().unwrap();
        let chat = include_str!("../../../../test-fixtures/eng_spa_bilingual_code_switch.cha");
        let chat_file =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat))
                .expect("fixture parses without errors")
                .into_document();
        let primary = LanguageCode::new("eng").expect("valid test language code");
        let langs =
            declared_languages(&chat_file, &primary).expect("admitted fixture language context");

        let items = collect_payloads(
            &chat_file,
            &primary,
            langs.as_ref(),
            MultilingualPolicy::ProcessAll,
        )
        .batch_items;
        // Both utterances should be included
        assert_eq!(items.len(), 2, "ProcessAll should include all utterances");
    }

    /// Guards: A dummy declaration can be recognized without authorizing the invalid CHAT to enter analysis.
    /// Kind: transcript
    /// Not a type: The legacy syntax can parse leniently and still fail real source admission for its exact bytes.
    /// State: Dummy and ordinary transcript fixtures exercise detection, collection and actual source admission.
    /// Concurrency: A local parser and immutable registry double supply all observations.
    #[test]
    fn legacy_dummy_detection_does_not_establish_input_admission() {
        let parser = TreeSitterParser::new().unwrap();
        let chat = include_str!("../../../../test-fixtures/eng_hello_world_dummy.cha");
        let chat_file =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat))
                .expect("fixture parses without errors")
                .into_document();
        assert!(is_dummy(&chat_file), "@Options: dummy should be detected");
        let plain = include_str!("../../../../test-fixtures/eng_hello_world.cha");
        assert!(!is_dummy(
            &talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(plain))
                .expect("fixture parses without errors")
                .into_document()
        ));

        // Legacy detection and payload collection do not certify valid input.
        let primary = LanguageCode::new("eng").expect("valid test language code");
        let langs =
            declared_languages(&chat_file, &primary).expect("admitted fixture language context");
        let items = collect_payloads(
            &chat_file,
            &primary,
            langs.as_ref(),
            MultilingualPolicy::ProcessAll,
        )
        .batch_items;
        assert!(!items.is_empty());
        assert!(
            ParsedFile::parse(
                chat,
                crate::options::CaMorphotagPolicy::Honor,
                &Ok(crate::stanza_registry::StanzaRegistry::admitting(&["eng"]).shared()),
            )
            .is_err()
        );
    }
}
