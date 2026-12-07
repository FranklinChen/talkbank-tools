//! Owned phases. Only a completed phase exposes its next transition.

use super::resolve_per_file_lang;
use crate::chat_ops::morphosyntax_ops::{
    CollectedUtterance, MultilingualPolicy, MwtDict, PosHintEvidence, TokenizationMode,
    collect_payloads, collect_pos_hints, declared_languages,
    remove_empty_morphosyntax_placeholders, validate_mor_alignment,
};
use crate::chat_ops::{ChatFile, LanguageCode};
use crate::morphosyntax::identity::{
    AdmittedMorphosyntaxResponse, AppliedAnalyses, PrimaryModelEvidence,
};
use crate::morphosyntax::{infer_batch, report::PrimaryReport};
use crate::pipeline::post_validate::{DiagnosedOutput, LocalizedDiagnosis, PostValidated};
use crate::stanza_registry::{Admitted as AdmittedLanguage, Morphosyntax, StanzaRegistryLookup};
use crate::{error::ServerError, pipeline::PipelineServices};
use batchalign_transform::AdmittedSourceChat;
use batchalign_transform::diff::{DiffSummary, UtteranceDelta, diff_chat};
use batchalign_transform::morphosyntax::{
    DeclinedUtterance, IncrementalSelection, MatchedMorphosyntaxResponses, MorphologyLanguages,
    select_incremental_morphology,
};
use talkbank_model::model::{Header, TranscriptName};
use talkbank_model::validation::ValidChatFile;
use talkbank_parser::ReplacementTiers;
use tracing::warn;

/// Immutable inputs shared across transitions; job-level language is excluded.
pub(super) struct RunOptions<'a> {
    services: PipelineServices<'a>,
    tokenization: TokenizationMode,
    multilingual: MultilingualPolicy,
    mwt: &'a MwtDict,
    l2: crate::params::L2MorphotagPolicy,
    hints: crate::params::PosHintPolicy,
    progress: Option<&'a crate::execution::morphotag::progress::BackendProgressPort>,
    cancellation: crate::infer_retry::Cancellation<'a>,
}

impl<'a> RunOptions<'a> {
    pub(super) const fn new(
        services: PipelineServices<'a>,
        params: &crate::params::MorphosyntaxParams<'a>,
    ) -> Self {
        Self {
            services,
            tokenization: params.tokenization_mode,
            multilingual: params.multilingual_policy,
            mwt: params.mwt,
            l2: params.policy.l2,
            hints: params.policy.pos_hints,
            progress: params.progress,
            cancellation: params.cancellation,
        }
    }
}

/// CA pass-through never claims a language or an analysis admission.
pub enum ParsedFile {
    PassThrough(ValidChatFile),
    Analyze(Analysis<Admitted>),
}

/// A diagnosed generated document whose findings are confined to some
/// utterances, read for morphosyntax.
pub enum LocalizedParse {
    /// `@Options: CA` under a policy that honors it: morphosyntax declines
    /// the document, which is handed back unchanged.
    Declined(DiagnosedOutput),
    /// Analyzed everywhere but at the held-out utterances. Boxed: it owns
    /// the whole document.
    Analyze(Box<Analysis<Admitted, OutsideHeldOut>>),
}

/// The file's primary language, admitted: the proof every later language of
/// the file (each utterance's, each `@s` span's) is admitted from.
struct FileLanguage {
    admitted: AdmittedLanguage<Morphosyntax>,
    model: LanguageCode,
}

impl FileLanguage {
    /// Resolve the file's language and admit it for analysis against the
    /// admitted Stanza registry (or the reason there is none, which
    /// refuses).
    fn resolve(chat: &ChatFile, registry: &StanzaRegistryLookup) -> Result<Self, ServerError> {
        let api = resolve_per_file_lang(chat)?;
        let admitted = crate::morphosyntax::AnalysisUnavailable::admit(
            crate::morphosyntax::AnalysisLanguageRequirement::PrimaryHeader,
            &api,
            registry,
        )?;
        let model = LanguageCode::new(api.as_ref()).map_err(|e| {
            ServerError::Validation(format!(
                "morphotag: invalid resolved language code {:?}: {e}",
                api.as_ref()
            ))
        })?;
        Ok(Self { admitted, model })
    }
}

/// The document and per-file language survive each phase by ownership, with
/// the scope that says which utterances are analyzed and how the finished
/// document is judged.
pub struct Analysis<S, D = WholeDocument> {
    chat: ChatFile,
    language: FileLanguage,
    scope: D,
    state: S,
}

/// Which utterances an analysis edits, and how its finished document is
/// judged. The two belong together: a document analyzed outside some
/// utterances cannot pass the strict gate those utterances already failed.
pub trait AnalysisScope: Send {
    /// What judging the finished document yields.
    type Judged: Send;
    /// Whether the utterance at this ordinal (among the file's utterances)
    /// is analyzed.
    fn analyzes(&self, utterance: usize) -> bool;
    /// Judge the finished document.
    fn judge(self, chat: ChatFile) -> Result<Self::Judged, ServerError>;
}

/// An admitted document: every utterance is analyzed and the result must pass
/// the strict gate, failing the stage otherwise.
pub struct WholeDocument;

impl AnalysisScope for WholeDocument {
    type Judged = PostValidated;

    fn analyzes(&self, _utterance: usize) -> bool {
        true
    }

    fn judge(self, chat: ChatFile) -> Result<PostValidated, ServerError> {
        PostValidated::gate_owned(chat, crate::api::ReleasedCommand::Morphotag)
            .map_err(|failure| failure.into_server_error())
    }
}

/// A generated document diagnosed for findings confined to the held-out
/// utterances: every other utterance is analyzed, the held-out ones are never
/// sent to a worker and keep their form, and the result is judged by
/// [`PostValidated::produced_outside`], which refuses it only if the analysis
/// added a finding of its own.
pub struct OutsideHeldOut {
    held_out: crate::pipeline::post_validate::HeldOutUtterances,
}

impl AnalysisScope for OutsideHeldOut {
    type Judged = crate::pipeline::post_validate::ProducedOutput;

    fn analyzes(&self, utterance: usize) -> bool {
        !self.held_out.contains(utterance)
    }

    fn judge(
        self,
        chat: ChatFile,
    ) -> Result<crate::pipeline::post_validate::ProducedOutput, ServerError> {
        PostValidated::produced_outside(
            chat,
            // Morphosyntax edits utterances in place: the held-out ones are
            // where they were.
            &self.held_out.in_place(),
            crate::api::ReleasedCommand::Morphotag,
        )
        .map_err(|failure| failure.into_server_error())
    }
}

pub struct Admitted;
pub(super) struct Collected<'run> {
    options: &'run RunOptions<'run>,
    languages: MorphologyLanguages,
    items: Vec<CollectedUtterance>,
    /// Utterances the scope analyzes that collection declined before any
    /// model saw them (a main tier with no terminator). Recorded with the
    /// injection's own declines once the batch is admitted.
    declined: Vec<DeclinedUtterance>,
    hints: HintPlan,
}
/// Collected after particle division: the only phase analysis by a model is
/// reachable from, so a `--retokenize` run on a divided language cannot send
/// its words to the model undivided.
pub(super) struct Divided<'run> {
    collected: Collected<'run>,
    division: PrimaryReport,
}
pub(super) struct Inferred<'run> {
    options: &'run RunOptions<'run>,
    work: InferenceWork,
    /// Declines and timing observations already established before inference.
    primary: PrimaryReport,
}
/// Applied, carrying what every analysis that reached the document reported:
/// the models, which the provenance comment names, and the relation and
/// feature repairs made inside them, which it counts.
pub(super) struct Applied {
    applied: AppliedAnalyses,
    tokenization: TokenizationMode,
}

/// The terminal phase: the document is finished AND judged by its scope (for
/// an admitted document, the post-validation gate).
///
/// It carries the judgement rather than re-deriving it, so the bytes that
/// were validated are exactly the bytes `serialize` hands back; there is no
/// second serialization for a caller to get wrong.
pub(super) struct PostChecked<O> {
    output: O,
}

/// Captured evidence, rather than a policy flag paired with a missing value.
enum HintPlan {
    Ignored,
    Captured(PosHintEvidence),
}
enum InferenceWork {
    NoWork,
    Responses {
        batch: MatchedMorphosyntaxResponses<PrimaryModelEvidence>,
        hints: HintPlan,
    },
}

impl ParsedFile {
    pub(crate) fn parse(
        text: &str,
        policy: crate::options::CaMorphotagPolicy,
        registry: &StanzaRegistryLookup,
    ) -> Result<Self, ServerError> {
        // The planner's choice, kept to hold the admission to it.
        let mut planned = None;
        let admitted = crate::chat_parser()
            .admit_planned_tiers(text, TranscriptName::Anonymous, |headers| {
                let ca = headers.iter().any(|header| {
                    matches!(header,
                        Header::Options { options } if options.iter().any(|flag|
                            *flag == talkbank_model::model::KnownChatOptionFlag::Ca)
                    )
                });
                planned = match (policy, ca) {
                    (crate::options::CaMorphotagPolicy::Honor, true) => None,
                    (crate::options::CaMorphotagPolicy::Honor, false)
                    | (crate::options::CaMorphotagPolicy::Analyze, _) => {
                        Some(ReplacementTiers::Morphosyntax)
                    }
                };
                planned
            })
            .map_err(|failure| {
                ServerError::ChatReplacementAdmission(crate::error::SourceRefusal::in_source(
                    failure, text,
                ))
            })?;
        let selected = admitted.selection();
        let contradicted = || ServerError::ReplacementPlanContradicted {
            planned,
            admitted: selected,
        };
        if selected != planned {
            return Err(contradicted());
        }
        match selected {
            None => Ok(Self::PassThrough(admitted.into_valid_file())),
            Some(ReplacementTiers::Morphosyntax) => {
                let chat = admitted.into_valid_file().into_unchecked();
                Self::analyze(chat, registry)
            }
            // The plan above never selects word timing.
            Some(ReplacementTiers::WordTiming) => Err(contradicted()),
        }
    }

    /// Continue from admitted constructed output, never its serialization.
    ///
    /// Admitted by its type. A generating producer's diagnosed output is
    /// analyzed only through [`Self::from_localized`], outside the utterances
    /// its findings are confined to.
    pub(crate) fn from_output(
        output: crate::pipeline::post_validate::PostValidated,
        policy: crate::options::CaMorphotagPolicy,
        registry: &StanzaRegistryLookup,
    ) -> Result<Self, ServerError> {
        // Decided before the proof is released, so a declined document is
        // handed on with the admission it already has, never validated again.
        if declines_ca(output.document(), policy) {
            let admitted = output
                .into_valid_file()
                .map_err(|double| double.refusal(crate::api::ReleasedCommand::Morphotag))?;
            return Ok(Self::PassThrough(admitted));
        }
        let mut chat = output.into_judged_document();
        batchalign_transform::morphosyntax::clear_morphosyntax(&mut chat);
        Self::analyze(chat, registry)
    }

    fn analyze(chat: ChatFile, registry: &StanzaRegistryLookup) -> Result<Self, ServerError> {
        let language = FileLanguage::resolve(&chat, registry)?;
        Ok(Self::Analyze(Analysis {
            chat,
            language,
            scope: WholeDocument,
            state: Admitted,
        }))
    }

    /// Continue from a generated document diagnosed for findings confined to
    /// some utterances: those are held out, every other one is analyzed.
    ///
    /// The diagnosed model is never serialized or reparsed. The analyzed
    /// utterances' existing morphosyntax tiers are cleared as for an
    /// admitted document; the held-out ones are left exactly as they are.
    pub(crate) fn from_localized(
        localized: LocalizedDiagnosis,
        policy: crate::options::CaMorphotagPolicy,
        registry: &StanzaRegistryLookup,
    ) -> Result<LocalizedParse, ServerError> {
        if declines_ca(localized.model(), policy) {
            return Ok(LocalizedParse::Declined(localized.into_diagnosed()));
        }
        let (mut chat, held_out) = localized.into_model();
        let utterances = chat
            .lines()
            .iter()
            .filter(|line| matches!(line, talkbank_model::model::Line::Utterance(_)))
            .count();
        let analyzed: std::collections::HashSet<usize> = (0..utterances)
            .filter(|ordinal| !held_out.contains(*ordinal))
            .collect();
        batchalign_transform::morphosyntax::clear_morphosyntax_selective(&mut chat, &analyzed);
        let language = FileLanguage::resolve(&chat, registry)?;
        Ok(LocalizedParse::Analyze(Box::new(Analysis {
            chat,
            language,
            scope: OutsideHeldOut { held_out },
            state: Admitted,
        })))
    }
}

/// Whether morphosyntax declines this document: it declares `@Options: CA`
/// and the policy honors that.
fn declines_ca(chat: &ChatFile, policy: crate::options::CaMorphotagPolicy) -> bool {
    let ca = chat
        .option_flags()
        .any(|flag| *flag == talkbank_model::model::KnownChatOptionFlag::Ca);
    match policy {
        crate::options::CaMorphotagPolicy::Honor => ca,
        crate::options::CaMorphotagPolicy::Analyze => false,
    }
}

/// The current file admits a tokenization mode that the incremental
/// machinery can carry through both inference and injection.
pub(crate) struct IncrementalAdmitted {
    tokenization: TokenizationMode,
    multilingual: MultilingualPolicy,
}

impl Analysis<Admitted> {
    pub(crate) fn admit_incremental(
        self,
        tokenization: TokenizationMode,
        multilingual: MultilingualPolicy,
    ) -> Result<Analysis<IncrementalAdmitted>, ServerError> {
        if tokenization == TokenizationMode::StanzaRetokenize {
            let primary = &self.language.model;
            for line in self.chat.lines() {
                let talkbank_model::Line::Utterance(utterance) = line else {
                    continue;
                };
                let language = utterance
                    .main
                    .content
                    .language_code
                    .as_ref()
                    .map_or(primary, |precode| &precode.code);
                if multilingual.should_skip_non_primary() && language != primary {
                    continue;
                }
                if tokenization.divides(language.as_str()).is_some() {
                    return Err(ServerError::IncrementalParticleDivision {
                        language: language.clone(),
                    });
                }
            }
        }
        Ok(Analysis {
            chat: self.chat,
            language: self.language,
            scope: self.scope,
            state: IncrementalAdmitted {
                tokenization,
                multilingual,
            },
        })
    }
}

impl Analysis<IncrementalAdmitted> {
    /// Compare the two exact admitted CHAT revisions once. The deltas stay
    /// private to their comparison so callers cannot substitute either file.
    pub(crate) fn compare<'prior>(
        self,
        prior: &'prior AdmittedSourceChat<'prior>,
    ) -> ComparedIncremental<'prior> {
        let deltas = diff_chat(prior.document(), &self.chat);
        let summary = DiffSummary::from_deltas(&deltas);
        ComparedIncremental {
            current: self,
            prior,
            deltas,
            summary,
        }
    }

    /// Without a usable prior, the admitted current CHAT can run the full
    /// path without parsing or resolving the file language again.
    pub(crate) fn into_full(self) -> Analysis<Admitted> {
        Analysis {
            chat: self.chat,
            language: self.language,
            scope: self.scope,
            state: Admitted,
        }
    }
}

/// A completed diff tied to its exact revisions and the admitted policy.
pub(crate) struct ComparedIncremental<'prior> {
    current: Analysis<IncrementalAdmitted>,
    prior: &'prior AdmittedSourceChat<'prior>,
    deltas: Vec<UtteranceDelta>,
    summary: DiffSummary,
}

impl<'prior> ComparedIncremental<'prior> {
    /// Read the summary computed from this comparison.
    pub(crate) const fn summary(&self) -> &DiffSummary {
        &self.summary
    }

    /// Consume the comparison for full regeneration when prior reuse is skipped.
    pub(crate) fn into_full(self) -> Analysis<Admitted> {
        self.current.into_full()
    }

    /// Select prior pairs and fresh work using the policy admitted for this
    /// comparison's current file.
    pub(crate) fn select(self) -> Result<SelectedIncremental<'prior>, ServerError> {
        let Analysis {
            mut chat,
            language,
            state,
            ..
        } = self.current;
        batchalign_transform::decisions::strip_decision_tiers(&mut chat);
        let selection = select_incremental_morphology(
            self.prior,
            chat,
            &self.deltas,
            &language.model,
            state.multilingual,
        )
        .map_err(|error| {
            ServerError::Validation(format!("unusable @Languages declaration: {error}"))
        })?;
        Ok(SelectedIncremental {
            selection,
            language: language.admitted,
            tokenization: state.tokenization,
        })
    }
}

/// Reuse and pending inference, with the current file's admitted language
/// and the tokenization mode shared by inference and writeback.
pub(crate) struct SelectedIncremental<'prior> {
    selection: IncrementalSelection<'prior>,
    language: AdmittedLanguage<Morphosyntax>,
    tokenization: TokenizationMode,
}

impl<'prior> SelectedIncremental<'prior> {
    /// Release the work with the language and tokenization admitted for it.
    pub(crate) fn into_parts(
        self,
    ) -> (
        IncrementalSelection<'prior>,
        AdmittedLanguage<Morphosyntax>,
        TokenizationMode,
    ) {
        (self.selection, self.language, self.tokenization)
    }
}

impl<D: AnalysisScope> Analysis<Admitted, D> {
    /// Collect the payload of every utterance the scope analyzes. An
    /// utterance outside it is never sent to a worker, so it gets no
    /// analysis to inject.
    pub(super) fn collect<'run>(
        self,
        options: &'run RunOptions<'run>,
    ) -> Result<Analysis<Collected<'run>, D>, ServerError> {
        let languages = declared_languages(&self.chat, &self.language.model).map_err(|error| {
            ServerError::Validation(format!("unusable @Languages declaration: {error}"))
        })?;
        let collected = collect_payloads(
            &self.chat,
            &self.language.model,
            languages.as_ref(),
            options.multilingual,
        );
        let hints = if options.hints.should_apply() {
            HintPlan::Captured(collect_pos_hints(&self.chat))
        } else {
            HintPlan::Ignored
        };
        let items = collected
            .batch_items
            .into_iter()
            .filter(|item| self.scope.analyzes(item.utt_ordinal()))
            .collect();
        // A held-out utterance is outside this run, so is not reported as
        // declined by it either.
        let declined = collected
            .declined
            .into_iter()
            .filter(|declined| self.scope.analyzes(declined.address.utterance().raw()))
            .collect();
        Ok(Analysis {
            chat: self.chat,
            language: self.language,
            scope: self.scope,
            state: Collected {
                options,
                languages,
                items,
                declined,
                hints,
            },
        })
    }
}

impl<'run, D: AnalysisScope> Analysis<Collected<'run>, D> {
    /// Divide the words of every collected utterance whose language the
    /// run's tokenization divides (Japanese under `--retokenize`). Retain
    /// the original preparation for every unchanged utterance; only a
    /// rewritten main tier invalidates its payload.
    pub(super) async fn divide(mut self) -> Result<Analysis<Divided<'run>, D>, ServerError> {
        let options = self.state.options;
        let report = super::division::divide_collected(
            &mut self.chat,
            &self.state.items,
            options.tokenization,
            options.services.pool,
            options.progress,
            options.cancellation,
        )
        .await?;
        if !report.rewritten.is_empty() {
            let languages = self.state.languages.as_ref();
            self.state.items = self
                .state
                .items
                .into_iter()
                .map(|item| {
                    let address = item.address();
                    if report.rewritten.contains(&address) {
                        item.recollect_after_rewrite(&self.chat, languages)
                            .ok_or_else(|| {
                                ServerError::ModelOutputInvalid(format!(
                                    "particle division lost the morphology input at line {}",
                                    address.line().raw()
                                ))
                            })
                    } else {
                        Ok(item)
                    }
                })
                .collect::<Result<_, _>>()?;
            if let HintPlan::Captured(_) = self.state.hints {
                self.state.hints = HintPlan::Captured(collect_pos_hints(&self.chat));
            }
        }
        Ok(Analysis {
            chat: self.chat,
            language: self.language,
            scope: self.scope,
            state: Divided {
                collected: self.state,
                division: report.primary,
            },
        })
    }
}

impl<'run, D: AnalysisScope> Analysis<Collected<'run>, D> {
    /// Substitute responses for worker inference in fixtures. The normal
    /// division transition still runs on the fixture's own preparation.
    #[cfg(test)]
    pub(super) async fn with_responses(
        self,
        responses: Vec<AdmittedMorphosyntaxResponse>,
    ) -> Result<Analysis<Inferred<'run>, D>, ServerError> {
        self.divide().await?.finish_responses(responses)
    }
}

impl<'run, D: AnalysisScope> Analysis<Divided<'run>, D> {
    pub(super) async fn infer(self) -> Result<Analysis<Inferred<'run>, D>, ServerError> {
        let collected = &self.state.collected;
        let options = collected.options;
        let responses = if collected.items.is_empty() {
            Vec::new()
        } else {
            infer_batch(
                options.services.pool,
                &collected.items,
                &self.language.admitted,
                options.mwt,
                options.tokenization,
                options.progress,
                options.cancellation,
            )
            .await?
        };
        self.finish_responses(responses)
    }

    /// Bind responses to the prepared words after the division decision.
    /// Carry the same configuration into writeback.
    fn finish_responses(
        self,
        responses: Vec<AdmittedMorphosyntaxResponse>,
    ) -> Result<Analysis<Inferred<'run>, D>, ServerError> {
        let Divided {
            collected,
            division: mut primary,
        } = self.state;
        let responses = responses
            .into_iter()
            .map(AdmittedMorphosyntaxResponse::into_primary)
            .collect();
        let batch = MatchedMorphosyntaxResponses::from_admitted(collected.items, responses)
            .map_err(batchalign_transform::morphosyntax::InjectionError::from)?;
        // Collection's declines take the route injection's do, so the job
        // record and the `%xbatchalign` notes name them, even when no
        // utterance was left to send.
        primary.record(collected.declined, Vec::new());
        let work = if batch.is_empty() {
            InferenceWork::NoWork
        } else {
            InferenceWork::Responses {
                batch,
                hints: collected.hints,
            }
        };
        Ok(Analysis {
            chat: self.chat,
            language: self.language,
            scope: self.scope,
            state: Inferred {
                options: collected.options,
                work,
                primary,
            },
        })
    }
}

impl<D: AnalysisScope> Analysis<Inferred<'_>, D> {
    pub(super) async fn apply(mut self) -> Result<Analysis<Applied, D>, ServerError> {
        let Inferred {
            options,
            work,
            primary,
        } = self.state;
        let mut applied = AppliedAnalyses::none();
        applied.extend_primary(primary);
        match work {
            InferenceWork::NoWork => {}
            InferenceWork::Responses { batch, hints } => {
                let injection = batch
                    .inject(
                        &crate::chat_parser(),
                        &mut self.chat,
                        options.tokenization,
                        options.mwt,
                    )
                    .map_err(ServerError::MorphosyntaxInjection)?;
                // The `@s` positions come from the analysis injection mapped,
                // in the items it wrote.
                let (retokenization_traces, l2) = applied.record_primary(injection);
                let placed_hints = match hints {
                    HintPlan::Captured(evidence) => Some(evidence.place(&retokenization_traces)),
                    HintPlan::Ignored => None,
                };
                drop(retokenization_traces);
                if options.l2.should_analyze()
                    && let Some(deferred) = applied.secondary_positions(l2)
                {
                    applied.extend(
                        crate::morphosyntax::dispatch_secondary_l2(
                            &mut self.chat,
                            deferred,
                            &self.language.admitted,
                            options.services,
                            "single-file",
                            options.cancellation,
                        )
                        .await?,
                    );
                }
                if let Some(hints) = placed_hints {
                    let outcome = hints.apply(&mut self.chat);
                    tracing::debug!(?outcome, "Applied transcriber POS hints");
                }
                for warning in validate_mor_alignment(&self.chat) {
                    warn!(warning = %warning, "Morphosyntax alignment mismatch");
                }
            }
        }
        Ok(Analysis {
            chat: self.chat,
            language: self.language,
            scope: self.scope,
            state: Applied {
                applied,
                tokenization: options.tokenization,
            },
        })
    }
}

impl<D: AnalysisScope> Analysis<Applied, D> {
    #[cfg(test)]
    pub(super) fn into_chat(self) -> ChatFile {
        self.chat
    }

    /// Finish the document and gate it, fail-closed.
    ///
    /// The finishing edits (decision-tier strip, provenance, empty-placeholder
    /// removal) moved here from `serialize` so that the thing validated is the
    /// thing written. Gating before them would have proved a draft.
    ///
    /// Input admission checks all retained content. The output judgement also
    /// adds the `%mor`-item-count check that is specific to morphotag.
    pub(super) fn postcheck(
        mut self,
    ) -> Result<PostChecked<crate::morphosyntax::report::MorphosyntaxOutput<D::Judged>>, ServerError>
    {
        batchalign_transform::decisions::strip_decision_tiers(&mut self.chat);
        if let Some(count) = self.state.applied.repair_count() {
            // The file-level report no worker can make: a worker sees one
            // batch, not the document these repairs belong to. The stamp
            // below carries the count into the file itself; this line is the
            // operator's copy, and neither is the only record any more.
            warn!(
                repairs = count.get(),
                tally = %self.state.applied.repair_tally(),
                lang = %self.language.admitted.language(),
                "Stanza output repaired before injection (relations, feature values, feature names, lemmas)"
            );
        }
        let provenance = crate::provenance::morphotag_provenance(
            self.language.admitted.language(),
            crate::provenance::MorphotagEvidence::from_applied(&self.state.applied),
            self.state.tokenization,
        );
        crate::provenance::inject_provenance(&mut self.chat, &provenance)?;
        self.state.applied.annotate(&mut self.chat)?;
        remove_empty_morphosyntax_placeholders(&mut self.chat);

        let output = self.scope.judge(self.chat)?;
        Ok(PostChecked {
            output: crate::morphosyntax::report::MorphosyntaxOutput::new(
                output,
                self.state.applied.into_reports(),
            ),
        })
    }
}

impl<O> PostChecked<O> {
    /// Hand back the judged output.
    ///
    /// Nothing is serialized here: `postcheck` already produced the bytes it
    /// validated, and re-serializing would reopen the gap between what was
    /// checked and what is written.
    pub(super) fn serialize(self) -> O {
        self.output
    }
}
