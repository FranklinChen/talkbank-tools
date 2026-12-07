//! Secondary L2 dispatch for @s words.

use std::collections::{HashMap, hash_map::Entry};

use super::identity::{AppliedAnalyses, SecondaryModelEvidence};
use super::report::{SecondaryReport, SpanAddress};
use super::worker::{BoundSecondaryReplies, RefusedSecondaryBatch, infer_secondary_batch};
use crate::api::{LanguageCode3, SecondaryMorphologyFailureKind as Failure};
use crate::chat_ops::morphosyntax_ops::{BatchWord, MorphosyntaxBatchItem, l2};
use crate::chat_ops::{ChatFile, LanguageCode};
use crate::error::ServerError;
use crate::infer_retry::Cancellation;
use crate::pipeline::PipelineServices;
use crate::stanza_registry::{Admitted, Morphosyntax};
use talkbank_model::model::NonEmptyVec;

/// A nonempty set of spans grouped by their exact target language.
struct PendingSpanBatch(NonEmptyVec<l2::L2SpanPlan>);

impl PendingSpanBatch {
    fn group(plan: l2::L2DispatchPlan) -> impl ExactSizeIterator<Item = Self> {
        let mut by_lang: HashMap<LanguageCode, NonEmptyVec<l2::L2SpanPlan>> = HashMap::new();
        for span in plan.spans {
            match by_lang.entry(span.target_lang().clone()) {
                Entry::Occupied(mut group) => group.get_mut().push(span),
                Entry::Vacant(group) => {
                    group.insert(NonEmptyVec::new(span, []));
                }
            }
        }
        by_lang.into_values().map(Self)
    }

    /// Admit the group's own language with the file's registry before building
    /// payloads. Record refused spans before discarding dispatch authority.
    fn prepare(
        self,
        primary: &Admitted<Morphosyntax>,
        report: &mut SecondaryReport,
    ) -> Option<PreparedSpanBatch> {
        let target = self.0.first().target_lang();
        let Ok(code) = LanguageCode3::try_new(target.as_ref()) else {
            tracing::warn!(
                lang = %target,
                words = self.0.iter().map(l2::L2SpanPlan::len).sum::<usize>(),
                "L2 morphotag: invalid language code; words stay L2|xxx"
            );
            for span in &self.0 {
                report.failed(
                    SpanAddress::of(span),
                    Failure::InvalidLanguage,
                    "language code cannot be dispatched",
                );
            }
            return None;
        };

        let language = match primary.sibling(&code) {
            Ok(language) => language,
            Err(gap) => {
                tracing::info!(
                    lang = %code,
                    words = self.0.iter().map(l2::L2SpanPlan::len).sum::<usize>(),
                    %gap,
                    "L2 morphotag: no Stanza pipeline for this language; words stay L2|xxx"
                );
                for span in &self.0 {
                    report.excluded(SpanAddress::of(span));
                }
                return None;
            }
        };

        let spans = self.0.map(|plan| {
            let item = MorphosyntaxBatchItem::unmergeable(
                plan.words().cloned().map(BatchWord::analysed).collect(),
                plan.terminator().clone(),
                plan.target_lang().clone(),
            );
            PreparedSpan { plan, item }
        });
        Some(PreparedSpanBatch { language, spans })
    }
}

/// Owns one admitted language together with its prepared spans in dispatch order.
/// Secondary inference can propose MWTs inside a word and preserves CHAT words.
pub(super) struct PreparedSpanBatch {
    language: Admitted<Morphosyntax>,
    spans: NonEmptyVec<PreparedSpan>,
}

pub(super) struct PreparedSpan {
    plan: l2::L2SpanPlan,
    item: MorphosyntaxBatchItem,
}

impl AsRef<MorphosyntaxBatchItem> for PreparedSpan {
    fn as_ref(&self) -> &MorphosyntaxBatchItem {
        &self.item
    }
}

impl PreparedSpanBatch {
    pub(super) fn into_dispatch(self) -> (Admitted<Morphosyntax>, NonEmptyVec<PreparedSpan>) {
        (self.language, self.spans)
    }
}

fn merge_responses(
    outcome: Result<BoundSecondaryReplies, RefusedSecondaryBatch>,
    report: &mut SecondaryReport,
    merged: &mut Vec<l2::MergedL2Span<SecondaryModelEvidence>>,
) -> Result<(), ServerError> {
    let analyzed = match outcome {
        Ok(analyzed) => analyzed,
        Err(RefusedSecondaryBatch::Cancelled) => {
            return Err(ServerError::Cancelled);
        }
        Err(RefusedSecondaryBatch::Worker { items, error }) => {
            let detail = error.to_string();
            for span in items {
                report.failed(SpanAddress::of(&span.plan), Failure::Worker, &detail);
            }
            return Ok(());
        }
    };
    for (prepared, reply) in analyzed.into_pairs() {
        match reply.merge_secondary(prepared.plan) {
            Ok(span) => merged.push(span),
            Err(refused) => refused.report(report),
        }
    }
    Ok(())
}

fn install_spans(
    chat: &mut ChatFile,
    merged: Vec<l2::MergedL2Span<SecondaryModelEvidence>>,
    applied: &mut AppliedAnalyses,
) {
    l2::splice_l2_with_evidence(chat, merged, |receipt| match receipt.into_installation() {
        Ok(written) => applied.record_secondary(written),
        Err(retained) => applied.secondary_mut().failed(
            SpanAddress::of_failed_splice(retained.target),
            Failure::Splice,
            retained.reason.report_label(),
        ),
    });
}

// ---------------------------------------------------------------------------
// Experimental: secondary L2 dispatch for @s words
// ---------------------------------------------------------------------------

/// Dispatch @s words to secondary language workers and splice results back.
/// Only an extraction with pending positions can enter this transition.
///
/// This function:
/// 1. Plans contiguous spans by target language, consuming the positions
/// 2. For each supported target language, builds one `MorphosyntaxBatchItem`
///    per span and dispatches them to a secondary Stanza worker via
///    the worker dispatcher
/// 3. Merges each span with its secondary analysis (the secondary owns the
///    words' morphology, the primary the span's attachment)
/// 4. Splices the merged spans into the `ChatFile`, replacing `L2|xxx`
///
/// Words of unsupported languages, failed dispatches and spans whose
/// secondary analysis does not merge keep `L2|xxx`, each reported.
///
/// Returns what the secondary workers reported about the analysis merged in,
/// so a caller that stamps provenance names those models beside the
/// primary-language ones and counts their repairs with the rest.
/// Cancellation is not a successful placeholder fallback: it aborts this
/// transition, so callers cannot post-validate or write a stopped analysis.
pub async fn dispatch_secondary_l2(
    chat_file: &mut ChatFile,
    deferred: NonEmptyVec<l2::L2DeferredPosition>,
    primary: &Admitted<Morphosyntax>,
    services: PipelineServices<'_>,
    filename: &str,
    cancellation: Cancellation<'_>,
) -> Result<AppliedAnalyses, ServerError> {
    cancellation
        .supervise(|| {
            Box::pin(dispatch_secondary_l2_active(
                chat_file,
                deferred,
                primary,
                services,
                filename,
                cancellation,
            ))
        })
        .await?
}

async fn dispatch_secondary_l2_active(
    chat_file: &mut ChatFile,
    deferred: NonEmptyVec<l2::L2DeferredPosition>,
    primary: &Admitted<Morphosyntax>,
    services: PipelineServices<'_>,
    filename: &str,
    cancellation: Cancellation<'_>,
) -> Result<AppliedAnalyses, ServerError> {
    let deferred_words = deferred.len();
    let dispatch_plan = l2::plan_dispatch_spans(deferred);
    let planned_spans = dispatch_plan.spans.len();

    let batches = PendingSpanBatch::group(dispatch_plan);

    tracing::info!(
        filename = %filename,
        deferred = deferred_words,
        spans = planned_spans,
        languages = batches.len(),
        "L2 morphotag: dispatching @s words to secondary workers"
    );

    let mut merged = Vec::new();
    let mut applied = AppliedAnalyses::none();

    for batch in batches {
        let Some(prepared) = batch.prepare(primary, applied.secondary_mut()) else {
            continue;
        };
        let outcome = infer_secondary_batch(services.pool, prepared, cancellation).await;
        merge_responses(outcome, applied.secondary_mut(), &mut merged)?;
    }

    install_spans(chat_file, merged, &mut applied);
    Ok(applied)
}

#[cfg(test)]
mod tests {
    use super::dispatch_secondary_l2;
    use crate::morphosyntax::worker::admit_authored_secondary_replies;
    use crate::types::worker_v2::{MorphosyntaxItemResultV2, MorphosyntaxResultV2};

    /// The file's admitted primary language, from a registry double.
    fn english() -> crate::stanza_registry::Admitted<crate::stanza_registry::Morphosyntax> {
        crate::stanza_registry::StanzaRegistry::admitting(&["eng", "spa", "fra"])
            .shared()
            .admit(&crate::api::LanguageCode3::eng())
            .expect("the double admits English")
    }

    fn deferred_fixture(
        span_words: &[(&str, &str)],
    ) -> (
        crate::chat_ops::ChatFile,
        super::NonEmptyVec<super::l2::L2DeferredPosition>,
    ) {
        use crate::chat_ops::morphosyntax_ops::*;
        let parser = crate::chat_parser();
        let source = format!(
            "@UTF8\n@Begin\n@Languages:\teng, spa, fra\n@Participants:\tPAR Participant\n@ID:\teng|test|PAR|||||Participant|||\n{}@End\n",
            span_words
                .iter()
                .map(|(word, lang)| format!("*PAR:\thello {word}@s:{lang} .\n"))
                .collect::<String>()
        );
        let mut chat =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(&source))
                .expect("fixture parses without errors")
                .into_document();
        let lang = crate::chat_ops::LanguageCode::new("eng").unwrap();
        let langs = declared_languages(&chat, &lang).expect("admitted fixture language context");
        let items = collect_payloads(&chat, &lang, langs.as_ref(), MultilingualPolicy::ProcessAll)
            .batch_items;
        let response: UdResponse = serde_json::from_str(
            r#"{"sentences":[{"words":[
            {"id":1,"text":"hello","lemma":"hello","upos":"INTJ","head":0,"deprel":"root"},
            {"id":2,"text":"xbxxx","lemma":"xbxxx","upos":"NOUN","head":1,"deprel":"obj"},
            {"id":3,"text":".","lemma":".","upos":"PUNCT","head":1,"deprel":"punct"}
        ]}]}"#,
        )
        .unwrap();
        let injection = inject_results(
            &parser,
            &mut chat,
            items,
            vec![response; span_words.len()],
            &lang,
            TokenizationMode::Preserve,
            &std::collections::BTreeMap::new(),
        )
        .unwrap();
        let deferred = super::AppliedAnalyses::none()
            .secondary_positions(injection.into_parts().l2)
            .expect("authored CHAT supplies secondary work");
        (chat, deferred)
    }

    fn planned_fixture(
        span_words: &[(&str, &str)],
    ) -> (
        crate::chat_ops::ChatFile,
        impl ExactSizeIterator<Item = super::PendingSpanBatch>,
    ) {
        let (chat, deferred) = deferred_fixture(span_words);
        let plans = super::l2::plan_dispatch_spans(deferred);
        (chat, super::PendingSpanBatch::group(plans))
    }

    /// Guards: A matched no-words or failed worker item reports its own
    ///   shortfall at the source span without manufacturing a merge.
    /// Kind: wire
    /// Not a type: The runtime producer determines which disposition was
    ///   observed, and the report must publish it at the right CHAT position.
    /// State: Authored CHAT and a V2 result go through production admission and report generation.
    /// Concurrency: Independent source and results for each response shape.
    #[test]
    fn secondary_reply_refusals_report_their_cause() {
        use super::Failure;
        use MorphosyntaxItemResultV2::{Failed, NoWords};

        let cases = [
            (NoWords, Failure::EmptyAnalysis, "no sentence"),
            (
                Failed {
                    error: "authored backend failure".to_owned(),
                },
                Failure::Worker,
                "authored backend failure",
            ),
        ];
        for (reply, cause, detail) in cases {
            let (chat, mut batches) = planned_fixture(&[("mundo", "spa")]);
            let mut report = super::SecondaryReport::default();
            let mut merged = Vec::new();
            let prepared = batches
                .next()
                .expect("Spanish group")
                .prepare(&english(), &mut report)
                .expect("admitted Spanish batch");
            let bound = admit_authored_secondary_replies(
                prepared,
                MorphosyntaxResultV2 { items: vec![reply] },
            );
            super::merge_responses(bound, &mut report, &mut merged).unwrap();
            assert!(merged.is_empty());
            let (shortfalls, exclusions) = report.into_records(&chat).unwrap();
            assert!(exclusions.is_empty());
            let crate::api::OutputShortfallRecord::SecondaryMorphologyIncomplete {
                spans,
                words,
                first_spans,
            } = &shortfalls[0]
            else {
                panic!("secondary failure");
            };
            assert_eq!((*spans, *words), (1, 1));
            assert_eq!(first_spans[0].cause, cause.into());
            assert!(first_spans[0].detail.contains(detail), "{first_spans:?}");
        }
    }

    /// Guards: Interleaved target languages receive their own ordered replies.
    ///   The final splice credits written spans and reports a refused host.
    /// Kind: transcript
    /// Not a type: Only inspecting the current CHAT at writeback reveals
    ///   which host still has its morphology pair. The receipt carries that
    ///   decision, while the stamp and report still have observable effects.
    /// State: Authored Spanish and French spans group, admit V2 analyses, and
    ///   splice with the second Spanish host's morphology withdrawn.
    /// Concurrency: All operations use one owned source in order.
    #[test]
    fn secondary_provenance_is_recorded_only_after_actual_installation() {
        use talkbank_model::model::{DependentTier, Line};

        let (mut chat, batches) =
            planned_fixture(&[("mundo", "spa"), ("salut", "fra"), ("gato", "spa")]);
        let reply = |word, lang, version| MorphosyntaxItemResultV2::Analyzed {
            raw_sentences: vec![serde_json::json!([
                {"id": 1, "text": word, "lemma": word, "upos": "NOUN", "head": 0, "deprel": "root"}
            ])],
            model: serde_json::from_value(serde_json::json!({
                "lang": lang, "stanza_version": version, "pipeline": "standard"
            }))
            .unwrap(),
            repairs: Vec::new(),
        };
        let mut applied = super::AppliedAnalyses::none();
        let mut merged = Vec::new();
        let primary = english();
        for batch in batches {
            let prepared = batch
                .prepare(&primary, applied.secondary_mut())
                .expect("authored language admitted");
            let items = match prepared.language.language().as_ref() {
                "spa" => vec![
                    reply("mundo", "spa", "9.9.9"),
                    reply("gato", "spa", "8.8.8"),
                ],
                "fra" => vec![reply("salut", "fra", "7.7.7")],
                unexpected => panic!("unexpected group: {unexpected}"),
            };
            let bound = admit_authored_secondary_replies(prepared, MorphosyntaxResultV2 { items });
            super::merge_responses(bound, applied.secondary_mut(), &mut merged).unwrap();
        }
        let utterance = chat
            .lines_mut()
            .as_mut_slice()
            .iter_mut()
            .filter_map(|line| match line {
                Line::Utterance(utterance) => Some(utterance),
                _ => None,
            })
            .nth(2)
            .expect("second Spanish utterance");
        utterance
            .edit_tiers()
            .dependent_tiers
            .retain(|entry| !matches!(entry.tier, DependentTier::Mor(_) | DependentTier::Gra(_)));
        merged.reverse();
        super::install_spans(&mut chat, merged, &mut applied);
        let names = applied.engine_names().joined().expect("installed model");
        assert_eq!(
            names.as_str(),
            "stanza-7.7.7:fra:standard+stanza-9.9.9:spa:standard"
        );
        let (shortfalls, exclusions) = applied
            .into_reports()
            .secondary
            .into_records(&chat)
            .unwrap();
        let [
            crate::api::OutputShortfallRecord::SecondaryMorphologyIncomplete {
                spans: 1,
                words: 1,
                first_spans,
            },
        ] = shortfalls.as_slice()
        else {
            panic!("one retained span: {shortfalls:?}");
        };
        let [failure] = first_spans.as_slice() else {
            panic!("one located refusal: {first_spans:?}");
        };
        assert_eq!(failure.cause, super::Failure::Splice.into());
        assert_eq!(failure.detail, "MissingMorphology");
        assert_eq!(failure.span.first_word, 2);
        let expected =
            crate::api::UtteranceLocator::of(&chat, talkbank_model::UtteranceIdx::new(2))
                .expect("second Spanish utterance locator");
        assert_eq!(failure.span.location, expected.into());
        assert!(exclusions.is_empty());
        let written = chat.unvalidated_text().into_unvalidated_string();
        assert!(written.contains("noun|mundo"), "{written}");
        assert!(written.contains("noun|salut"), "{written}");
    }

    /// Guards: A cancelled secondary transition reports cancellation and preserves the source bytes.
    /// Kind: contract
    /// Not a type: The caller may cancel after lexical work is admitted, before secondary dispatch begins.
    /// State: Authored CHAT supplies one admitted secondary span, and a stopped token aborts dispatch before the inert registry and worker pool are used.
    /// Concurrency: The token is already cancelled before dispatch is polled.
    #[tokio::test]
    async fn cancelled_secondary_transition_cannot_admit_applied_analysis() {
        use crate::cache::UtteranceCache;
        use crate::infer_retry::Cancellation;
        use crate::pipeline::PipelineServices;
        use crate::worker::pool::{PoolConfig, WorkerPool};

        let (mut chat, deferred) = deferred_fixture(&[("mundo", "spa")]);
        let before = chat.unvalidated_text().into_unvalidated_string();
        let cache = UtteranceCache::noop();
        let pool = WorkerPool::new(PoolConfig::for_tests());
        let token = tokio_util::sync::CancellationToken::new();
        token.cancel();
        let result = dispatch_secondary_l2(
            &mut chat,
            deferred,
            &english(),
            PipelineServices::new(&pool, &cache),
            "test.cha",
            Cancellation::Token(&token),
        )
        .await;
        assert!(matches!(result, Err(crate::error::ServerError::Cancelled)));
        assert_eq!(chat.unvalidated_text().into_unvalidated_string(), before);
    }
}
