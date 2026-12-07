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

use super::report::{SecondaryReport, SpanAddress};
use crate::api::{SecondaryMorphologyFailureKind, StampJoiner, StampSafeText};
#[cfg(test)]
use crate::chat_ops::nlp::UdResponse;
use crate::provenance::EngineNames;
use crate::types::worker_v2::{MorphosyntaxModelIdentityV2, UdRepairV2};
use batchalign_transform::morphosyntax::{
    AdmittedUdResponse, InjectionParts, InjectionResult, PrimaryResponse, RetokenizationInfo,
    UdAnalysis, WorkerUdSentence, l2,
};
use talkbank_model::model::NonEmptyVec;

/// The reported model, admitted against the effective language of its
/// exact request item.
pub(super) struct LanguageBoundModel(MorphosyntaxModelIdentityV2);

#[derive(Debug, thiserror::Error)]
#[error("morphosyntax worker reported model language {reported} for a request in {requested}")]
pub(super) struct ModelLanguageMismatch {
    requested: talkbank_model::model::LanguageCode,
    reported: crate::api::LanguageCode3,
}

impl LanguageBoundModel {
    pub(super) fn admit(
        model: MorphosyntaxModelIdentityV2,
        requested: &talkbank_model::model::LanguageCode,
    ) -> Result<Self, ModelLanguageMismatch> {
        if !model.lang.as_ref().eq_ignore_ascii_case(requested.as_str()) {
            return Err(ModelLanguageMismatch {
                requested: requested.clone(),
                reported: model.lang,
            });
        }
        Ok(Self(model))
    }
}

/// Model and repairs reported for an admitted sentence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SentenceProducer {
    model: MorphosyntaxModelIdentityV2,
    repairs: MorphosyntaxRepairs,
}

/// One morphosyntax response admitted at the worker boundary, paired with
/// where it came from. Constructed only by the dispatch code that receives the
/// worker result. Unsupported primary work cannot mint a response.
#[derive(Debug, Clone)]
pub struct AdmittedMorphosyntaxResponse {
    response: AdmittedUdResponse<SentenceProducer>,
}

/// The original producer of a primary reply. Only admitted worker results
/// can carry this evidence into the transform's installation transition.
pub(crate) struct PrimaryModelEvidence(SentenceProducer);

/// A secondary producer's evidence while its own response is being spliced.
#[derive(Debug)]
pub(super) struct SecondaryModelEvidence(SentenceProducer);

/// A secondary reply that could not produce a mapped span.
pub(super) struct SecondaryMergeRefusal {
    address: SpanAddress,
    cause: SecondaryMergeCause,
}

enum SecondaryMergeCause {
    Empty,
    Worker(String),
    Mapping(l2::L2MergeError),
}

impl SecondaryMergeRefusal {
    pub(super) fn report(self, report: &mut SecondaryReport) {
        let Self { address, cause } = self;
        match cause {
            SecondaryMergeCause::Empty => report.failed(
                address,
                SecondaryMorphologyFailureKind::EmptyAnalysis,
                "worker returned no sentence",
            ),
            SecondaryMergeCause::Worker(reason) => {
                report.failed(address, SecondaryMorphologyFailureKind::Worker, reason);
            }
            SecondaryMergeCause::Mapping(error) => {
                report.failed(address, SecondaryMorphologyFailureKind::Merge, error);
            }
        }
    }
}

impl AdmittedMorphosyntaxResponse {
    /// A response a worker produced, with the model it reported and every
    /// repair it made. All are taken by value: they move out of the wire
    /// result, uncloned.
    pub(super) fn from_worker(
        sentence: WorkerUdSentence,
        model: LanguageBoundModel,
        repairs: Vec<UdRepairV2>,
    ) -> Self {
        Self {
            response: AdmittedUdResponse::from_worker_sentence(
                sentence,
                SentenceProducer {
                    model: model.0,
                    repairs: MorphosyntaxRepairs(repairs),
                },
            ),
        }
    }

    /// A failure the worker reported for this one item, or an analysis that
    /// could not be admitted. It declines this item's utterance only.
    pub(crate) const fn worker_failed(reason: String) -> Self {
        Self {
            response: AdmittedUdResponse::worker_failed(reason),
        }
    }

    /// The empty response for an item the worker had no words to analyze.
    pub(super) const fn no_words() -> Self {
        Self {
            response: AdmittedUdResponse::empty(),
        }
    }

    /// The UD analysis.
    pub(crate) const fn response(&self) -> &AdmittedUdResponse<SentenceProducer> {
        &self.response
    }

    /// Consume this reply to merge its own sentence and producer together.
    pub(super) fn merge_secondary(
        self,
        plan: l2::L2SpanPlan,
    ) -> Result<l2::MergedL2Span<SecondaryModelEvidence>, SecondaryMergeRefusal> {
        let (plan, cause) = match self.response.into_analysis() {
            UdAnalysis::Sentence { sentence, evidence } => {
                let result = l2::merge_planned_secondary_span_with_evidence(
                    plan,
                    &sentence,
                    SecondaryModelEvidence(evidence),
                );
                match result {
                    Ok(merged) => return Ok(merged),
                    Err(refused) => {
                        let (plan, error) = *refused;
                        (plan, SecondaryMergeCause::Mapping(error))
                    }
                }
            }
            UdAnalysis::Empty => (plan, SecondaryMergeCause::Empty),
            UdAnalysis::WorkerFailed(reason) => (plan, SecondaryMergeCause::Worker(reason)),
        };
        Err(SecondaryMergeRefusal {
            address: SpanAddress::of(&plan),
            cause,
        })
    }

    /// Transfer this answer and its producer into primary installation.
    pub(crate) fn into_primary(self) -> PrimaryResponse<PrimaryModelEvidence> {
        self.response.map_evidence(PrimaryModelEvidence)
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
        let requested = talkbank_model::model::LanguageCode::new(lang).expect("fixture language");
        let model = LanguageBoundModel::admit(fixture_model(stanza_version, lang), &requested)
            .expect("the fixture model reports the requested language");
        Self {
            response: AdmittedUdResponse::try_from(response)
                .expect("worker test double must obey per-payload sentence cardinality")
                .with_evidence(SentenceProducer {
                    model: model.0,
                    repairs: MorphosyntaxRepairs(repairs),
                }),
        }
    }
}

#[cfg(test)]
fn fixture_model(stanza_version: &str, lang: &str) -> MorphosyntaxModelIdentityV2 {
    MorphosyntaxModelIdentityV2 {
        stanza_version: crate::api::ReportedEngineName::try_from(stanza_version)
            .expect("test Stanza version is a valid engine name"),
        lang: crate::api::LanguageCode3::try_new(lang).expect("test language is ISO 639-3"),
        pipeline: crate::types::worker_v2::MorphosyntaxPipelineV2::Standard,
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

    /// Settle primary diagnostics and move producer evidence out of the
    /// analyses actually installed by the transform.
    pub(crate) fn record_primary(
        &mut self,
        result: InjectionResult<PrimaryModelEvidence>,
    ) -> (Vec<RetokenizationInfo>, l2::L2Extraction) {
        let InjectionParts {
            written,
            retokenization_traces,
            l2,
            declined,
            align_owed,
        } = result.into_parts();
        for analysis in written {
            self.record_source(analysis.into_evidence().0);
        }
        self.primary_outcome(declined, align_owed);
        (retokenization_traces, l2)
    }

    /// Record evidence for a response whose secondary splice was installed.
    pub(super) fn record_secondary(&mut self, written: l2::WrittenSplice<SecondaryModelEvidence>) {
        self.record_source(written.into_evidence().0);
    }

    fn record_source(&mut self, SentenceProducer { model, repairs }: SentenceProducer) {
        self.engines.0.insert(model);
        self.repairs.extend(repairs);
    }

    /// Supply explicit written-model evidence for a stamp/aggregation fixture.
    #[cfg(test)]
    pub(crate) fn for_test_model(
        stanza_version: &str,
        lang: &str,
        repairs: Vec<UdRepairV2>,
    ) -> Self {
        let mut result = Self::none();
        result.record_source(SentenceProducer {
            model: fixture_model(stanza_version, lang),
            repairs: MorphosyntaxRepairs(repairs),
        });
        result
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

    /// Retain the division report alongside this batch's analysis report.
    pub(crate) fn extend_primary(&mut self, division: super::report::PrimaryReport) {
        self.primary.extend(division);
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

    /// Preserve extraction failures and admit secondary work only when
    /// there are positions to dispatch.
    pub(crate) fn secondary_positions(
        &mut self,
        extraction: l2::L2Extraction,
    ) -> Option<NonEmptyVec<l2::L2DeferredPosition>> {
        self.secondary.capture_extraction(&extraction);
        NonEmptyVec::try_from(extraction.into_reported_positions()).ok()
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
            applied.record_source(SentenceProducer {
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
        let mut applied = AppliedAnalyses::for_test_model(
            "1.11.1",
            "ita",
            vec![
                repair(UdRelationRepairKindV2::RelationAlias, "iob", "iobj"),
                repair(UdRelationRepairKindV2::RelationAlias, "iob", "iobj"),
            ],
        );
        let secondary = AppliedAnalyses::for_test_model(
            "1.11.1",
            "ita",
            vec![repair(
                UdRelationRepairKindV2::UnknownRelation,
                "wat",
                "dep",
            )],
        );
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
        let applied = AppliedAnalyses::for_test_model(
            "1.15.0",
            "kaz",
            UdRepairKindV2::ALL
                .iter()
                .copied()
                .map(UdRepairV2::example)
                .collect(),
        );
        assert_eq!(
            applied.repair_count().map(NonZeroUsize::get),
            Some(UdRepairKindV2::ALL.len())
        );
        assert_eq!(
            applied.repair_tally(),
            "feature_name_alias=1 pad_feature_value=1 punctuation_lemma=1 relation_alias=1"
        );
    }
}
