//! Server-side translation orchestrator.
//!
//! Owns the full CHAT lifecycle for translate jobs:
//! parse → collect payloads → infer → inject %xtra → serialize.
//!
//! Python workers receive only the rendered source text of each item and
//! return the engine's raw translation: pure inference, with zero CHAT
//! awareness.
//!
//! # What is sent
//!
//! What was spoken: a [`TranslationSource`] per utterance, rendered once at
//! the worker boundary (see `batchalign_transform::translate`). Every word the
//! speaker produced travels, retraced words and filled pauses included, and so
//! does the terminator, so a question reaches the engine as a question.
//!
//! # Engine identity
//!
//! Every translated item names the engine that translated it, and the
//! provenance comment names the engines behind the translations that were
//! applied. Nothing is read from the worker's capability report, so a
//! translate job never fails for want of a pre-dispatch identity.
//!
//! # Empty translations
//!
//! A translation with nothing to apply is refused where it is admitted, as a
//! typed per-item failure that names the engine, so the file fails visibly
//! instead of being written with a `%xtra` tier silently missing. The verdict
//! is terminal: the same request gets the same answer from the same engine, so
//! the remedy is a different engine or different options, not a retry.
//!
//! # One request per utterance
//!
//! Items go to the worker one at a time ([`items::translate_items`]), and the
//! control plane keeps the gap between requests and waits out a provider's
//! transient answers by the engine's [`provider::ProviderPolicy`]. The worker
//! reports and never sleeps: a wait inside a worker request was invisible to
//! the job's deadline and cancellation. A failed item fails its file, so the
//! items after it are not sent.

pub(crate) mod items;
pub(crate) mod provider;

use std::collections::HashMap;

use crate::api::{InvalidStampSafeText, LanguageCode3, ReportedEngineName};
use crate::chat_ops::{ChatFile, LanguageCode};
use crate::provenance::{ResultNamedCommand, TextStamp};
use crate::types::engines::TranslateEngineName;
use crate::types::worker_v2::TranslationItemResultV2;
use crate::worker::execute_result_v2::ModelLocality;
use crate::worker::pool::WorkerPool;
use crate::worker::text_request_v2::{PreparedTextRequestIdsV2, build_translate_request_v2};
use crate::worker::text_result_v2::parse_translate_result_v2;
use batchalign_transform::translate::{
    TranslateBatchItem, TranslationSource, TranslationText, WritingSystem, apply_translate_results,
    chat_punct_chars, collect_translate_payloads,
};
use tracing::{info, warn};

use crate::error::ServerError;
use crate::infer_retry::{Cancellation, dispatch_execute_v2_with_retry};
use crate::pipeline::text_infer::{TextBatchHooks, run_admitted_text_source};
use crate::text_batch::{ItemFailure, TextBatchFileResults};

use self::items::{ItemTransport, Wait, translate_items};
use self::provider::ProviderGiveUp;

/// One immutable, checked source/target/engine route for a file's requests.
/// Neither gateway nor transport can replace just one of these choices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TranslationRoute {
    source: LanguageCode3,
    target: LanguageCode3,
    engine: TranslateEngineName,
}

impl TranslationRoute {
    pub(crate) fn for_file(
        source: LanguageCode3,
        options: &crate::options::TranslateOptions,
    ) -> Self {
        Self {
            source,
            target: options.target.clone(),
            engine: options.effective_translate_engine(),
        }
    }

    pub(crate) const fn source(&self) -> &LanguageCode3 {
        &self.source
    }
    pub(crate) const fn target(&self) -> &LanguageCode3 {
        &self.target
    }
    pub(crate) const fn engine(&self) -> &TranslateEngineName {
        &self.engine
    }

    fn request(
        &self,
        item: &TranslateBatchItem,
    ) -> Result<
        crate::types::worker_v2::ExecuteRequestV2,
        crate::worker::text_request_v2::TextRequestBuildErrorV2,
    > {
        build_translate_request_v2(
            &PreparedTextRequestIdsV2::for_task("translate"),
            self.source(),
            self.target(),
            self.engine().worker_backend(),
            item,
        )
    }
}

/// The failures translate itself defines for one item.
///
/// Translate's own type, so utseg, coref and morphotag cannot represent them:
/// their per-item failure is [`crate::text_batch::EngineItemFailure`], whose
/// command-specific variant is uninhabited. Every variant is final for the
/// file: the control plane's retry (`ProviderTerminal`) is not asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TranslateFailure {
    /// The engine answered, with nothing that can be written.
    EmptyTranslation {
        /// The engine that produced the empty translation, as the worker
        /// REPORTED it on the result (the identity provenance records), which
        /// is not the SELECTED engine `Provider` names below: one is a fact
        /// about the answer, the other about the job.
        engine: ReportedEngineName,
    },
    /// The provider answered something other than a translation, and the
    /// engine's policy gave up on it (at once, or after its cooldowns).
    Provider {
        /// The engine whose provider answered.
        engine: TranslateEngineName,
        /// Why the policy stopped.
        give_up: ProviderGiveUp,
        /// The provider library's own message.
        error: String,
    },
    /// Not sent: the batch stopped at an earlier item's failure.
    NotAttempted {
        /// The item whose failure stopped the batch.
        after_item: usize,
    },
}

impl std::fmt::Display for TranslateFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyTranslation { engine } => write!(
                f,
                "{engine} returned an empty translation; try a different --translate-engine \
                 or options and run the file again"
            ),
            Self::Provider {
                engine,
                give_up,
                error,
            } => write!(
                f,
                "translate engine {} {give_up}; the item was not translated (use \
                 --translate-engine nllb for a local model, or try later): {error}",
                engine.as_wire_name()
            ),
            Self::NotAttempted { after_item } => write!(
                f,
                "not attempted: the file stopped at item {after_item}, which failed"
            ),
        }
    }
}

/// What one translate item can fail with.
pub(crate) type TranslateItemFailure = ItemFailure<TranslateFailure>;

/// One translation item admitted at the worker boundary.
///
/// A translated item holds a [`TranslationText`], which exists only when there
/// is something to apply, so no later stage has to ask whether a translation
/// is usable.
#[derive(Debug, Clone)]
pub(crate) enum AdmittedTranslation {
    /// Translated, by the engine the worker named on the result.
    Translated {
        /// The postprocessed translation.
        text: TranslationText,
        /// The engine that produced it.
        engine: ReportedEngineName,
    },
    /// The input was blank, so nothing was translated and no engine ran.
    BlankInput,
}

impl AdmittedTranslation {
    /// The translation to apply, if there is one.
    const fn translation(&self) -> Option<&TranslationText> {
        match self {
            Self::Translated { text, .. } => Some(text),
            Self::BlankInput => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Admitted single-source translation
// ---------------------------------------------------------------------------

/// Translate the exact admitted CHAT model that selected the route.
///
/// One file, by signature: the per-item loop stops a file at its first failed
/// utterance and reports the rest as not attempted by their index in that
/// file. The shared collection and response path receives one source.
///
/// Returns `(filename, Ok(output) | Err(error))` for the file.
pub(crate) async fn process_translate_file(
    submission: crate::execution::text_io::TranslateSubmission<'_>,
    pool: &WorkerPool,
) -> TextBatchFileResults {
    let (file, route, cancellation) = submission.into_parts();
    run_admitted_text_source(
        file,
        route.source(),
        TextBatchHooks {
            command: crate::api::ReleasedCommand::Translate,
            collect: collect_translate_payloads,
            apply: crate::pipeline::text_infer::TextBatchApply::InPlace(apply_translate_file),
            provenance: translation_provenance,
        },
        async |items| infer_batch(pool, items, &route, cancellation).await,
    )
    .await
}

/// The translate stamp, named by the engines of the translations applied.
/// Never `Err`: each engine is a reported engine name, already stamp-safe; the
/// `Result` is the shape every text command's provenance hook shares.
fn translation_provenance(
    lang: &LanguageCode3,
    responses: &[AdmittedTranslation],
) -> Result<TextStamp, InvalidStampSafeText> {
    Ok(crate::provenance::result_named_provenance(
        ResultNamedCommand::Translate,
        lang,
        responses.iter().filter_map(|response| match response {
            AdmittedTranslation::Translated { engine, .. } => Some(engine),
            AdmittedTranslation::BlankInput => None,
        }),
    ))
}

/// Apply translate responses for one file. A blank input has nothing to apply;
/// a translation that had nothing to apply never reached this point, because
/// admission refused it.
fn apply_translate_file(
    chat_file: &mut ChatFile,
    items: &[(usize, TranslationSource)],
    responses: &[AdmittedTranslation],
) -> Result<(), ServerError> {
    let translation_map: HashMap<usize, TranslationText> = items
        .iter()
        .zip(responses)
        .filter_map(|((line_idx, _item), response)| {
            response
                .translation()
                .map(|translation| (*line_idx, translation.clone()))
        })
        .collect();
    if !translation_map.is_empty() {
        apply_translate_results(chat_file, &translation_map);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Render what was spoken, in the writing system `lang` uses: the text a
/// translator is sent. The one place source text is built, read by the
/// requests and by the paid-work count alike.
fn render_sources<'a>(
    lang: &LanguageCode3,
    sources: impl Iterator<Item = &'a TranslationSource> + 'a,
) -> Result<impl Iterator<Item = TranslateBatchItem> + 'a, ServerError> {
    // Fallible in chatter 0.3.0; stringified error (`LanguageCodeError` not
    // re-exported upstream).
    let src_lang_code = LanguageCode::new(lang.as_ref()).map_err(|e| {
        ServerError::Validation(format!(
            "translate: invalid source language code {:?}: {e}",
            lang.as_ref()
        ))
    })?;
    let script = WritingSystem::of_language(&src_lang_code);
    Ok(sources.map(move |source| source.render(script)))
}

/// The characters a translate run sends for one admitted transcript on its
/// route: every item it collects, rendered for the route's source language
/// as the translator receives it, summed as they are rendered. Translation
/// results are not saved, so every character is billed by a hosted
/// translator.
pub(crate) fn billed_characters(
    chat_file: &ChatFile,
    route: &TranslationRoute,
) -> Result<u64, ServerError> {
    let payloads = collect_translate_payloads(chat_file);
    Ok(
        render_sources(route.source(), payloads.iter().map(|(_, source)| source))?
            .map(|item| item.text.chars().count() as u64)
            .sum(),
    )
}

/// Translate one batch of items, one worker request per item.
///
/// Renders each [`TranslationSource`] for the source language's script (the
/// one place source text is built), then hands the rendered items to
/// [`translate_items`], which paces, retries and stops by the engine's
/// provider policy. Each request carries one item, so its transport deadline
/// is the per-request floor and never includes a wait, and each wait here is
/// raced against the job's cancellation.
async fn infer_batch(
    pool: &WorkerPool,
    items: &[(usize, TranslationSource)],
    route: &TranslationRoute,
    cancellation: Cancellation<'_>,
) -> Result<Vec<Result<AdmittedTranslation, TranslateItemFailure>>, ServerError> {
    let lang = route.source();
    let engine = route.engine();
    let rendered: Vec<TranslateBatchItem> =
        render_sources(lang, items.iter().map(|(_, source)| source))?.collect();
    let punct_strings = chat_punct_chars();
    let punct_refs: Vec<&str> = punct_strings.iter().map(|s| s.as_str()).collect();

    info!(
        num_items = items.len(),
        lang = %lang,
        target = %route.target(),
        engine = %engine.as_wire_name(),
        "Dispatching translate execute_v2 requests, one per item"
    );

    let mut transport = WorkerTransport {
        pool,
        route,
        cancellation,
    };
    let outcome = translate_items(&rendered, engine, &punct_refs, &mut transport).await?;
    if outcome.echoed > 0 {
        warn!(
            echoed = outcome.echoed,
            total = rendered.len(),
            engine = %engine.as_wire_name(),
            "translations identical to their source text; an engine that echoes its input \
             is not refused, but this many is worth a look"
        );
    }
    Ok(outcome.results)
}

/// The production [`ItemTransport`]: one request per item to the worker
/// pool, with the item carried inline in the request envelope (no prepared
/// artifact touches the filesystem), and waits raced against the job's
/// cancellation.
struct WorkerTransport<'a> {
    pool: &'a WorkerPool,
    route: &'a TranslationRoute,
    cancellation: Cancellation<'a>,
}

impl ItemTransport for WorkerTransport<'_> {
    async fn send(
        &mut self,
        item: &TranslateBatchItem,
    ) -> Result<TranslationItemResultV2, ServerError> {
        let request = self.route.request(item).map_err(|error| {
            ServerError::Validation(format!(
                "failed to build translate V2 worker request: {error}"
            ))
        })?;
        let response = dispatch_execute_v2_with_retry(
            self.pool,
            self.route.source(),
            request,
            self.cancellation,
        )
        .await?;
        let result = parse_translate_result_v2(response).map_err(|refusal| {
            refusal.into_server_error(ModelLocality::of_translate(
                self.route.engine().worker_backend(),
            ))
        })?;
        single_item(result.items)
    }

    async fn pause(&mut self, wait: Wait) -> Result<(), ServerError> {
        self.cancellation.sleep(wait.duration()).await
    }
}

/// The one item result of a one-item request.
///
/// A count other than one is a protocol bug in the batch, not a per-item
/// failure, so it is the outer `Err(ServerError)`.
fn single_item(
    items: Vec<TranslationItemResultV2>,
) -> Result<TranslationItemResultV2, ServerError> {
    <[TranslationItemResultV2; 1]>::try_from(items)
        .map(|[item]| item)
        .map_err(|items| {
            ServerError::Validation(format!(
                "translate V2 returned {} items for 1 request",
                items.len()
            ))
        })
}

#[cfg(test)]
#[allow(clippy::panic, clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// Guards: Translation route arguments serialize the exact source, target and selected engine in the worker packet.
    /// Kind: wire
    /// Not a type: Valid language and engine types can still be assigned to the wrong outbound fields.
    /// State: A literal Spanish-to-French route and one text request query the actual packet builder.
    /// Concurrency: Pure request creation, with no network.
    #[test]
    fn translate_route_binds_the_exact_request_languages_and_engine() {
        let options = crate::options::TranslateOptions {
            target: LanguageCode3::fra(),
            translate_engine: TranslateEngineName::Nllb,
            ..Default::default()
        };
        let route = TranslationRoute::for_file(LanguageCode3::spa(), &options);
        let request = route
            .request(&TranslateBatchItem {
                text: "hola .".into(),
            })
            .unwrap();
        let crate::types::worker_v2::TaskRequestV2::Translate(payload) = request.payload else {
            panic!("translate request")
        };
        assert_eq!(payload.source_lang, LanguageCode3::spa());
        assert_eq!(payload.target_lang, LanguageCode3::fra());
        assert_eq!(payload.engine, TranslateEngineName::Nllb.worker_backend());
    }

    fn engine() -> ReportedEngineName {
        ReportedEngineName::try_from("googletrans-v1").expect("valid engine name")
    }

    fn admitted(text: &str) -> AdmittedTranslation {
        AdmittedTranslation::Translated {
            text: TranslationText::admit(text).expect("test translation has content"),
            engine: engine(),
        }
    }

    /// Guards: An exact one-item worker envelope retains its item variant.
    /// Kind: wire
    /// Not a type: The actual runtime array can have the one admitted element required by the request.
    /// State: A synthetic singleton worker response enters cardinality admission.
    /// Concurrency: Pure in-memory request correspondence.
    #[test]
    fn a_one_item_request_yields_its_one_item() {
        let item = single_item(vec![TranslationItemResultV2::BlankInput]).expect("one item");
        assert!(matches!(item, TranslationItemResultV2::BlankInput));
    }

    /// Guards: Zero or two reply items cause a translation protocol refusal naming the received count.
    /// Kind: wire
    /// Not a type: A worker can return zero or multiple values for one input despite using the correct envelope.
    /// State: Two explicit invalid response populations feed the actual cardinality check.
    /// Concurrency: Pure in-memory request correspondence.
    #[test]
    fn a_count_other_than_one_is_a_protocol_error_not_an_item_failure() {
        for items in [
            Vec::new(),
            vec![
                TranslationItemResultV2::BlankInput,
                TranslationItemResultV2::BlankInput,
            ],
        ] {
            let count = items.len();
            let err = single_item(items).expect_err("wrong count");
            assert!(
                err.to_string()
                    .contains(&format!("returned {count} items for 1 request")),
                "{err}"
            );
        }
    }

    /// The empty-translation failure names the engine and the remedy, and the
    /// file's verdict is terminal: the same request gets the same answer, so
    /// the control plane must not be told to expect a different one.
    /// Guards: Empty translated text carries a terminal provider verdict and named engine guidance.
    /// Kind: policy
    /// Not a type: Command error policy and rendered operator guidance are selected independently of the variant's shape.
    /// State: A synthetic empty-translation failure enters actual report construction.
    /// Concurrency: One direct error render with no effects.
    #[test]
    fn an_empty_translation_fails_the_file_terminally() {
        let failure = crate::text_batch::TextWorkflowFileError::item_errors(
            "translate",
            crate::text_batch::ItemFailures::of_one(crate::text_batch::ItemError {
                item_index: 0,
                failure: ItemFailure::Command(TranslateFailure::EmptyTranslation {
                    engine: engine(),
                }),
            }),
        );
        assert_eq!(
            failure.category(),
            crate::scheduling::FailureCategory::ProviderTerminal
        );
        let rendered = failure.to_string();
        assert!(rendered.contains("googletrans-v1"), "{rendered}");
        assert!(rendered.contains("--translate-engine"), "{rendered}");
    }

    /// Guards: An unattempted item diagnostic identifies the actual earlier failed index.
    /// Kind: wire
    /// Not a type: An arbitrary item index passes through user-visible rendering where the wrong index can be substituted.
    /// State: One explicit not-attempted receipt with stop index three.
    /// Concurrency: Pure in-memory error rendering.
    #[test]
    fn a_not_attempted_item_names_the_item_that_stopped_the_file() {
        let rendered = TranslateFailure::NotAttempted { after_item: 3 }.to_string();
        assert_eq!(
            rendered,
            "not attempted: the file stopped at item 3, which failed"
        );
    }

    /// A blank input is admitted as its own outcome: nothing to apply, and no
    /// engine to name.
    /// Guards: A blank input produces no translation and does not stamp producer provenance.
    /// Kind: transcript
    /// Not a type: A valid no-text response must propagate through transcript stamping as its actual absence.
    /// State: One typed blank input result uses the content and provenance projections.
    /// Concurrency: No file, worker or cache effect.
    #[test]
    fn blank_input_translates_nothing_and_names_no_engine() {
        let applied = vec![AdmittedTranslation::BlankInput];
        assert!(applied[0].translation().is_none());
        assert!(matches!(
            translation_provenance(&LanguageCode3::eng(), &applied).expect("valid fields"),
            TextStamp::NotStamped(crate::provenance::NoStampReason::NothingApplied)
        ));
    }

    /// The translate stamp names the engine the translations named.
    /// Guards: Applied translation stamps name the reported engine and correct source language.
    /// Kind: transcript
    /// Not a type: A successful result can name an engine distinct from configuration and the exact output is textual.
    /// State: One synthetic admitted translation exercises the real provenance formatter.
    /// Concurrency: Pure Chat stamp formatting without a worker.
    #[test]
    fn translation_provenance_names_the_engine_of_the_applied_results() {
        let applied = vec![admitted("Hello .")];
        let TextStamp::Stamped(comment) =
            translation_provenance(&LanguageCode3::eng(), &applied).expect("valid fields")
        else {
            panic!("a translation names its engine");
        };
        let stamp = comment.format();
        assert!(
            stamp.starts_with(&format!(
                "{}engine=googletrans-v1 ; lang=eng | ",
                crate::provenance::written_stamp_opening("translate")
            )),
            "{stamp}"
        );
    }
}
