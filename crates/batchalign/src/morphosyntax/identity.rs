//! What the workers reported about each morphosyntax response a run applies:
//! which Stanza model produced it, and what it repaired inside it.
//!
//! The worker reports both on every analyzed item
//! (`MorphosyntaxModelIdentityV2`: Stanza version, language, and the pipeline
//! variant that ran; `UdRepairV2`: one per repair it made, of every kind:
//! a relation rewritten, a feature value removed, a feature name respelled,
//! a lemma replaced). The
//! server admits them per item into an [`AdmittedMorphosyntaxResponse`], and
//! the provenance comment names the distinct models behind the responses that
//! were actually applied and counts the repairs inside them
//! ([`AppliedAnalyses`]).
//!
//! An item with no words carries neither: the worker ran no model for it, so
//! there is nothing to name, nothing could have been repaired, and neither is
//! invented.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use crate::api::{StampJoiner, StampSafeText};
use crate::chat_ops::nlp::UdResponse;
use crate::provenance::EngineNames;
use crate::types::worker_v2::{MorphosyntaxModelIdentityV2, UdRepairV2};
use batchalign_transform::morphosyntax::{AdmittedUdResponse, UnexpectedSentenceCount};

/// Where one admitted response came from.
///
/// Deliberately visible no wider than this module tree, which is the one that
/// receives worker results. An enum's variant fields are public to whoever can
/// name the enum, so a wider visibility would let any module in the crate mint
/// a `Worker` source carrying a model that never ran and repairs nobody made,
/// and hand it to [`AppliedAnalyses::record`]. Narrowing it is what makes
/// "these repairs came from a worker" a property of the graph rather than of
/// the care taken by callers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum MorphosyntaxResponseSource {
    /// A worker analyzed the item with this model, making these repairs on
    /// the way. The two travel together because a repair is something a
    /// model's output needed: there is no repair without a model that ran.
    Worker {
        /// The model that analyzed the item.
        model: MorphosyntaxModelIdentityV2,
        /// Everything the worker repaired in this item's analysis.
        repairs: MorphosyntaxRepairs,
    },
    /// The worker had no words to analyze for this item, so no model ran.
    NoWordsToAnalyze,
    /// The worker reported a failure for this item alone; its reason travels
    /// in the response, and no model's output was applied.
    WorkerFailed,
}

/// One morphosyntax response admitted at the worker boundary, paired with
/// where it came from. Constructed only by the dispatch code that receives the
/// worker result. Unsupported primary work cannot mint a response.
#[derive(Debug, Clone)]
pub struct AdmittedMorphosyntaxResponse {
    response: AdmittedUdResponse,
    source: MorphosyntaxResponseSource,
}

impl AdmittedMorphosyntaxResponse {
    /// A response a worker produced, with the model it reported and every
    /// repair it made. All are taken by value: they move out of the wire
    /// result, uncloned.
    pub(super) fn from_worker(
        response: UdResponse,
        model: MorphosyntaxModelIdentityV2,
        repairs: Vec<UdRepairV2>,
    ) -> Result<Self, UnexpectedSentenceCount> {
        Ok(Self {
            response: AdmittedUdResponse::try_from(response)?,
            source: MorphosyntaxResponseSource::Worker {
                model,
                repairs: MorphosyntaxRepairs(repairs),
            },
        })
    }

    /// A failure the worker reported for this one item, or an analysis that
    /// could not be admitted. It declines this item's utterance only.
    pub(crate) const fn worker_failed(reason: String) -> Self {
        Self {
            response: AdmittedUdResponse::worker_failed(reason),
            source: MorphosyntaxResponseSource::WorkerFailed,
        }
    }

    /// The empty response for an item the worker had no words to analyze.
    pub(super) const fn no_words() -> Self {
        Self {
            response: AdmittedUdResponse::empty(),
            source: MorphosyntaxResponseSource::NoWordsToAnalyze,
        }
    }

    /// The UD analysis.
    pub(crate) const fn response(&self) -> &AdmittedUdResponse {
        &self.response
    }

    /// Where the analysis came from. Scoped to this module tree with the type
    /// it returns.
    pub(super) const fn source(&self) -> &MorphosyntaxResponseSource {
        &self.source
    }

    /// A worker-produced response from the standard pipeline that repaired
    /// nothing, for tests that stub the worker.
    #[cfg(test)]
    pub(crate) fn for_test(response: UdResponse, stanza_version: &str, lang: &str) -> Self {
        Self::for_test_with_repairs(response, stanza_version, lang, Vec::new())
    }

    /// The same, carrying the repairs a worker reported, for tests about
    /// them.
    #[cfg(test)]
    pub(crate) fn for_test_with_repairs(
        response: UdResponse,
        stanza_version: &str,
        lang: &str,
        repairs: Vec<UdRepairV2>,
    ) -> Self {
        Self::from_worker(
            response,
            MorphosyntaxModelIdentityV2 {
                stanza_version: crate::api::ReportedEngineName::try_from(stanza_version)
                    .expect("test Stanza version is a valid engine name"),
                lang: crate::api::LanguageCode3::try_new(lang).expect("test language is ISO 639-3"),
                pipeline: crate::types::worker_v2::MorphosyntaxPipelineV2::Standard,
            },
            repairs,
        )
        .expect("worker test double must obey per-payload sentence cardinality")
    }
}

/// Every distinct Stanza model behind the responses one run applied.
///
/// Empty when no model analyzed anything (no items or wordless items), in
/// which case provenance names no
/// engine rather than inventing one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct MorphosyntaxEngines(BTreeSet<MorphosyntaxModelIdentityV2>);

impl MorphosyntaxEngines {
    /// The `engine=` names: one per distinct model,
    /// `stanza-<version>:<lang>:<pipeline>`.
    ///
    /// Total. The version is a reported engine name, the language a language
    /// code and the pipeline its wire name, each already stamp-safe text, and
    /// the joins between them add only `stanza-` and `:`. The pipeline's name
    /// is the one its wire form uses, so there is no second table to drift.
    fn engine_names(&self) -> EngineNames {
        self.0
            .iter()
            .map(|model| {
                let versioned = StampSafeText::join(
                    &const { StampSafeText::from_static("stanza-") },
                    [model.stanza_version.as_stamp_text()],
                    StampJoiner::Concat,
                );
                StampSafeText::join(
                    &versioned,
                    [
                        &StampSafeText::from(&model.lang),
                        &model.pipeline.stamp_name(),
                    ],
                    StampJoiner::Colon,
                )
            })
            .collect()
    }
}

/// Every UD repair a worker made inside an analysis, of every kind
/// (`UdRepairV2`: a relation rewritten, a feature value removed, a feature
/// name respelled, a lemma replaced). The same type holds one item's repairs
/// and, extended, everything one run applied.
///
/// Kept whole rather than as a running total, because a repair is meant to be
/// attributable as well as countable: the word and what changed on it are what
/// makes a count actionable, and they exist nowhere else once the analysis is
/// injected. The count is what provenance writes. One list rather than one
/// per kind, so a kind the worker reports cannot be the kind a phase forgot
/// to carry or the count forgot to add: the list is counted whole.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct MorphosyntaxRepairs(Vec<UdRepairV2>);

impl MorphosyntaxRepairs {
    /// Add `other`'s repairs after this one's.
    fn extend(&mut self, other: Self) {
        self.0.extend(other.0);
    }

    /// How many repairs were made, of every kind, or `None` when none were.
    ///
    /// `NonZeroUsize` rather than `usize`, so "some repairs" and "no repairs"
    /// are different values rather than a number a caller must remember to
    /// compare against zero. The stamp writes a field only in the first case.
    const fn count(&self) -> Option<NonZeroUsize> {
        NonZeroUsize::new(self.0.len())
    }

    /// The repairs tallied by reason, for one operator-facing line: for
    /// example `pad_feature_value=1 punctuation_lemma=1 relation_alias=2`.
    fn tally(&self) -> String {
        let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        for reason in self.0.iter().map(UdRepairV2::reason) {
            *counts.entry(reason).or_default() += 1;
        }
        counts
            .into_iter()
            .map(|(kind, count)| format!("{kind}={count}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// What the workers reported about the responses one file applied: the models
/// behind them, and the repairs made inside them.
///
/// One value rather than two travelling side by side. They are collected in
/// the same walk, from the same source, and read by the same provenance stamp,
/// so a phase that carried one and not the other would be a phase that can
/// stamp a file whose repairs nobody counted.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AppliedAnalyses {
    engines: MorphosyntaxEngines,
    repairs: MorphosyntaxRepairs,
    primary: super::report::PrimaryReport,
    secondary: super::report::SecondaryReport,
}

impl AppliedAnalyses {
    /// Nothing has been applied yet.
    pub(crate) fn none() -> Self {
        Self::default()
    }

    /// Split a batch that is applied as a whole into its UD responses and what
    /// the workers reported about them. By value: each model and each repair
    /// moves into this value (a repeated model is simply dropped), so the
    /// common path clones nothing.
    pub(crate) fn take_applied(
        responses: Vec<AdmittedMorphosyntaxResponse>,
    ) -> (Vec<AdmittedUdResponse>, Self) {
        let mut applied = Self::none();
        let responses = responses
            .into_iter()
            .map(|admitted| {
                match admitted.source {
                    MorphosyntaxResponseSource::Worker { model, repairs } => {
                        applied.engines.0.insert(model);
                        applied.repairs.extend(repairs);
                    }
                    MorphosyntaxResponseSource::NoWordsToAnalyze
                    | MorphosyntaxResponseSource::WorkerFailed => {}
                }
                admitted.response
            })
            .collect();
        (responses, applied)
    }

    /// Record what one applied response reported, while it is still borrowed.
    /// The model is cloned only when the set does not already hold it.
    ///
    /// Scoped with the source it takes: outside this module tree the only way
    /// to add to an `AppliedAnalyses` is [`Self::take_applied`] or
    /// [`Self::extend`], both of which consume values a worker produced.
    pub(super) fn record(&mut self, source: &MorphosyntaxResponseSource) {
        match source {
            MorphosyntaxResponseSource::Worker { model, repairs } => {
                if !self.engines.0.contains(model) {
                    self.engines.0.insert(model.clone());
                }
                self.repairs.extend(repairs.clone());
            }
            MorphosyntaxResponseSource::NoWordsToAnalyze
            | MorphosyntaxResponseSource::WorkerFailed => {}
        }
    }

    /// Merge in what another applied batch reported.
    pub(crate) fn extend(&mut self, other: Self) {
        self.engines.0.extend(other.engines.0);
        self.repairs.extend(other.repairs);
        self.primary.extend(other.primary);
        self.secondary.extend(other.secondary);
    }

    /// Record what an injection left owing: the utterances it declined,
    /// each left as it was, and the utterances whose rewrite removed their
    /// `%wor`, each owing align its word timing.
    pub(crate) fn primary_outcome(
        &mut self,
        declined: Vec<batchalign_transform::morphosyntax::DeclinedUtterance>,
        align_owed: Vec<batchalign_transform::morphosyntax::UtteranceAddress>,
    ) {
        self.primary.record(declined, align_owed);
    }

    /// Mark this run's localized shortfalls in `chat`: a `%xbatchalign`
    /// note on each declined utterance, and the file-level comment for
    /// secondary analysis. Called once per output, after every write.
    pub(crate) fn annotate(
        &self,
        chat: &mut crate::chat_ops::ChatFile,
    ) -> Result<(), crate::error::ServerError> {
        self.primary.annotate(chat)?;
        self.secondary.annotate(chat)?;
        Ok(())
    }

    pub(super) const fn secondary_mut(&mut self) -> &mut super::report::SecondaryReport {
        &mut self.secondary
    }

    /// The analysis reports, both domains together.
    pub(crate) fn into_reports(self) -> super::report::AnalysisReports {
        super::report::AnalysisReports {
            primary: self.primary,
            secondary: self.secondary,
        }
    }

    /// Preserve pre-dispatch extraction failures before consuming positions.
    pub(crate) fn secondary_positions(
        &mut self,
        extraction: batchalign_transform::morphosyntax::l2::L2Extraction,
    ) -> Vec<batchalign_transform::morphosyntax::l2::L2DeferredPosition> {
        self.secondary.capture_extraction(&extraction);
        extraction.into_reported_positions()
    }

    /// Whether no model analyzed anything, in which case nothing was repaired
    /// either: a repair is something a model's output needed.
    pub(crate) fn ran_no_model(&self) -> bool {
        self.engines.0.is_empty()
    }

    /// The `engine=` names of the distinct models behind the applied
    /// responses.
    pub(crate) fn engine_names(&self) -> EngineNames {
        self.engines.engine_names()
    }

    /// How many repairs were made, of every kind, or `None` when none were.
    pub(crate) const fn repair_count(&self) -> Option<NonZeroUsize> {
        self.repairs.count()
    }

    /// The repairs tallied by kind, for one operator-facing line.
    pub(crate) fn repair_tally(&self) -> String {
        self.repairs.tally()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::worker_v2::{
        MorphosyntaxPipelineV2, UdRelationRepairKindV2, UdRelationRepairV2, UdRepairKindV2,
    };
    use batchalign_transform::morphosyntax::UdAnalysis;

    fn empty() -> UdResponse {
        UdResponse {
            sentences: Vec::new(),
        }
    }

    fn repair(kind: UdRelationRepairKindV2, from: &str, to: &str) -> UdRepairV2 {
        UdRepairV2::Relation(UdRelationRepairV2 {
            kind,
            word: "ne".to_owned(),
            from_relation: from.to_owned(),
            to_relation: to.to_owned(),
        })
    }

    /// The `engine=` value the models join into.
    fn joined(applied: &AppliedAnalyses) -> Option<String> {
        applied
            .engine_names()
            .joined()
            .map(|joined| joined.as_str().to_owned())
    }

    /// Guards: Only empty or single-sentence worker replies admit a morphology item and its producer identity.
    /// Kind: wire
    /// Not a type: The worker can return more sentence entries than one item can bind to.
    /// State: Synthetic UD replies with zero through three sentences use the actual response constructor.
    /// Concurrency: Pure admission of independent result populations.
    #[test]
    fn worker_response_admission_refuses_multiple_sentences_before_identity_can_be_applied() {
        let model = MorphosyntaxModelIdentityV2 {
            stanza_version: crate::api::ReportedEngineName::try_from("test").expect("version"),
            lang: crate::api::LanguageCode3::try_new("eng").expect("language"),
            pipeline: MorphosyntaxPipelineV2::Standard,
        };
        let one: UdResponse =
            serde_json::from_str(r#"{"sentences":[{"words":[]}]}"#).expect("wire double");
        for count in [0, 1, 2, 3] {
            let raw = UdResponse {
                sentences: (0..count).map(|_| one.sentences[0].clone()).collect(),
            };
            let result = AdmittedMorphosyntaxResponse::from_worker(raw, model.clone(), Vec::new());
            if count > 1 {
                assert_eq!(
                    result
                        .expect_err("no admitted primary or secondary response")
                        .actual,
                    count
                );
            } else {
                let admitted = result.expect("empty or single analysis");
                assert_eq!(
                    matches!(admitted.response().analysis(), UdAnalysis::Sentence(_)),
                    count == 1
                );
                let (responses, applied) = AppliedAnalyses::take_applied(vec![admitted]);
                assert_eq!(responses.len(), 1);
                assert_eq!(
                    matches!(responses[0].analysis(), UdAnalysis::Sentence(_)),
                    count == 1
                );
                assert_eq!(
                    joined(&applied).as_deref(),
                    Some("stanza-test:eng:standard")
                );
            }
        }
    }

    /// Guards: Applied model names are ordered and deduplicated and no-model responses add no identity.
    /// Kind: transcript
    /// Not a type: Several valid responses can name different languages or repeat a producer in arbitrary order.
    /// State: A synthetic applied batch mixes multiple named producers and a no-work result.
    /// Concurrency: Pure accumulation in one response population.
    #[test]
    fn engines_name_distinct_worker_models_and_skip_items_no_model_ran_for() {
        let applied = vec![
            AdmittedMorphosyntaxResponse::for_test(empty(), "1.11.1", "eng"),
            AdmittedMorphosyntaxResponse::no_words(),
            AdmittedMorphosyntaxResponse::for_test(empty(), "1.11.1", "eng"),
            AdmittedMorphosyntaxResponse::for_test(empty(), "1.11.1", "deu"),
        ];
        let (responses, applied) = AppliedAnalyses::take_applied(applied);
        assert_eq!(responses.len(), 4);
        assert_eq!(
            joined(&applied).as_deref(),
            Some("stanza-1.11.1:deu:standard+stanza-1.11.1:eng:standard")
        );
    }

    /// The pipeline variant is part of the identity: the same Stanza version
    /// and language through a different pipeline is a different model. Names
    /// are joined in text order, like every engine list.
    /// Guards: Provenance names distinct Mandarin pipeline variants and suppresses repetitions.
    /// Kind: wire
    /// Not a type: The worker may report distinct pipeline variants for the same language and version.
    /// State: Three explicit model identities exercise the result naming contract.
    /// Concurrency: One local accumulator receives all reports.
    #[test]
    fn the_pipeline_variant_is_named() {
        let mut applied = AppliedAnalyses::none();
        for pipeline in [
            MorphosyntaxPipelineV2::MandarinRetokenize,
            MorphosyntaxPipelineV2::Standard,
            MorphosyntaxPipelineV2::MandarinRetokenize,
        ] {
            applied.record(&MorphosyntaxResponseSource::Worker {
                model: MorphosyntaxModelIdentityV2 {
                    stanza_version: crate::api::ReportedEngineName::try_from("1.11.1")
                        .expect("valid"),
                    lang: crate::api::LanguageCode3::try_new("cmn").expect("valid"),
                    pipeline,
                },
                repairs: MorphosyntaxRepairs::default(),
            });
        }
        assert_eq!(
            joined(&applied).as_deref(),
            Some("stanza-1.11.1:cmn:mandarin_retokenize+stanza-1.11.1:cmn:standard")
        );
    }

    /// Guards: No worker analysis contributes neither a repair count nor an engine name.
    /// Kind: policy
    /// Not a type: A successful no-work result can accidentally be counted at aggregation despite its closed variant.
    /// State: Synthetic no-work analysis and empty accumulators require no worker.
    /// Concurrency: Pure comparison over admitted observations.
    #[test]
    fn no_analysis_names_no_engine_and_repairs_nothing() {
        let (_, applied) =
            AppliedAnalyses::take_applied(vec![AdmittedMorphosyntaxResponse::no_words()]);
        assert!(applied.ran_no_model());
        assert_eq!(applied.repair_count(), None);
        assert!(AppliedAnalyses::none().ran_no_model());
        assert_eq!(AppliedAnalyses::none().repair_count(), None);
    }

    /// Repairs accumulate across the items of a batch and across batches, and
    /// they are counted, not deduplicated: the same rewrite on two words is
    /// two repairs.
    /// Guards: Primary and secondary repair evidence combines repeated and distinct repair kinds.
    /// Kind: policy
    /// Not a type: Repairs are provided per response and must sum correctly across independently applied batches.
    /// State: Two admitted producer batches and one no-work item supply literal repair evidence.
    /// Concurrency: One owned accumulator consumes the secondary batch.
    #[test]
    fn repairs_are_counted_across_items_and_batches() {
        let (_, mut applied) = AppliedAnalyses::take_applied(vec![
            AdmittedMorphosyntaxResponse::for_test_with_repairs(
                empty(),
                "1.11.1",
                "ita",
                vec![
                    repair(UdRelationRepairKindV2::RelationAlias, "iob", "iobj"),
                    repair(UdRelationRepairKindV2::RelationAlias, "iob", "iobj"),
                ],
            ),
            AdmittedMorphosyntaxResponse::no_words(),
        ]);
        let (_, secondary) = AppliedAnalyses::take_applied(vec![
            AdmittedMorphosyntaxResponse::for_test_with_repairs(
                empty(),
                "1.11.1",
                "ita",
                vec![repair(
                    UdRelationRepairKindV2::UnknownRelation,
                    "wat",
                    "dep",
                )],
            ),
        ]);
        applied.extend(secondary);
        assert_eq!(applied.repair_count().map(NonZeroUsize::get), Some(3));
        assert_eq!(
            applied.repair_tally(),
            "relation_alias=2 unknown_relation=1"
        );
    }

    /// Every kind of repair is counted into the one total the stamp writes,
    /// and tallied by its own reason: a removed feature value, a respelled
    /// feature name and a replaced lemma count exactly as a rewritten
    /// relation does. (Lemma and feature-name repairs were applied and never
    /// counted until the one list existed.)
    /// Guards: Each known repair kind contributes to the expected total and serialized tally.
    /// Kind: policy
    /// Not a type: Exhaustive repair types do not specify exact user-facing tally order or totals.
    /// State: The enumerated repair examples enter a single synthetic admitted result.
    /// Concurrency: Pure tally computation and rendering.
    #[test]
    fn one_repair_of_every_kind_is_counted_and_tallied() {
        let (_, applied) = AppliedAnalyses::take_applied(vec![
            AdmittedMorphosyntaxResponse::for_test_with_repairs(
                empty(),
                "1.15.0",
                "kaz",
                UdRepairKindV2::ALL
                    .iter()
                    .copied()
                    .map(UdRepairV2::example)
                    .collect(),
            ),
        ]);
        assert_eq!(
            applied.repair_count().map(NonZeroUsize::get),
            Some(UdRepairKindV2::ALL.len())
        );
        assert_eq!(
            applied.repair_tally(),
            "feature_name_alias=1 pad_feature_value=1 punctuation_lemma=1 relation_alias=1"
        );
    }

    /// A response no model produced cannot carry repairs: the source that
    /// holds them is the one that names a model.
    /// Guards: A no-model response contributes zero to its own repair metadata.
    /// Kind: policy
    /// Not a type: A valid no-model item still has an observable repair projection that could regress.
    /// State: A pure admitted no-work result goes through the response accessor.
    /// Concurrency: No shared cache or floating state.
    #[test]
    fn a_response_no_model_produced_carries_no_repairs() {
        assert_eq!(
            AdmittedMorphosyntaxResponse::no_words().source(),
            &MorphosyntaxResponseSource::NoWordsToAnalyze
        );
    }
}
