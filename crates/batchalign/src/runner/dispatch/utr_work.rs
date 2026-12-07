//! Owned UTR computation: recognition observes a private candidate and never
//! replaces the source document.

use batchalign_transform::dp_align::control::WorkControl;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use crate::chat_ops::fa::SourceBoundUtrInput;
#[cfg(test)]
use crate::chat_ops::fa::utr::AsrTimingToken;
use crate::chat_ops::fa::utr::{PreparedUtrTokens, UtrCancelled, UtrObservation, UtrStrategy};
use crate::error::ServerError;
use crate::provenance::{UtrModels, UtrProducer, UtrRecognitionEvidence};
use crate::runner::util::{FileStage, ProgressSender, ProgressUpdate};

/// Tokens and retained responses prepared together for one correspondence search.
pub struct PreparedRecognition {
    tokens: PreparedUtrTokens,
    producer: UtrProducer,
    inputs: UtrRecognitionEvidence,
}

/// A completed search and the recognition inputs it actually consumed.
#[derive(Debug)]
pub struct CompletedRecognition {
    observation: UtrObservation,
    producer: UtrProducer,
    inputs: UtrRecognitionEvidence,
}

impl PreparedRecognition {
    /// The whole recording's recognition, in the order the provider gave it.
    pub(super) fn full(
        conversion: super::ProjectedRecognitionWindow,
        recognition: super::UtrRecognition<'_>,
        route: super::UtrFullRoute,
    ) -> Result<Self, ServerError> {
        let (bound_tokens, response) = conversion.into_addressed(0);
        let models = UtrModels::of(response.response());
        let abandoned = match route {
            super::UtrFullRoute::Direct => None,
            super::UtrFullRoute::AfterPartial(abandoned) => Some(abandoned),
        };
        let (tokens, token_sources) = prepare_projection(bound_tokens, recognition.lang)?;
        Ok(Self {
            tokens,
            producer: UtrProducer::new(recognition.recognizer.engine(), models),
            inputs: UtrRecognitionEvidence::whole(response, abandoned, token_sources),
        })
    }

    pub(super) fn partial(
        completed: super::partial::CompletedPartialRecognition<'_>,
    ) -> Result<Self, ServerError> {
        let (first, remaining, language, engine, region_retry) = completed.into_parts();
        let (first_tokens, first) = first.into_addressed(0);
        let mut bound_tokens: Vec<_> = first_tokens.collect();
        let mut models = UtrModels::of(first.response());
        let mut windows = Vec::with_capacity(remaining.len());
        for conversion in remaining {
            let (tokens, response) = conversion.into_addressed(1 + windows.len());
            bound_tokens.extend(tokens);
            models = models.and(response.response());
            windows.push(response);
        }
        bound_tokens.sort_by_key(|token| token.timing.start_ms);
        let (tokens, token_sources) = prepare_projection(bound_tokens, language)?;
        Ok(Self {
            tokens,
            producer: UtrProducer::new(engine, models),
            inputs: UtrRecognitionEvidence::partial(first, windows, token_sources, region_retry),
        })
    }

    pub(super) const fn tokens(&self) -> &PreparedUtrTokens {
        &self.tokens
    }

    pub(crate) async fn run(
        self,
        source: &SourceBoundUtrInput<'_>,
        strategy: Box<dyn UtrStrategy>,
        progress: Option<&ProgressSender>,
    ) -> Result<CompletedRecognition, ServerError> {
        let observation = PendingUtr::new(source, strategy, self.tokens)
            .run(progress)
            .await?;
        Ok(CompletedRecognition {
            observation,
            producer: self.producer,
            inputs: self.inputs,
        })
    }
}

/// Unzip only after response order and timing order have been fixed. Script
/// preparation then changes token text in place and preserves this order.
fn prepare_projection(
    tokens: impl IntoIterator<Item = super::BoundTimingToken>,
    language: &crate::api::LanguageCode3,
) -> Result<
    (
        PreparedUtrTokens,
        Vec<crate::provenance::UtrTimingTokenSource>,
    ),
    ServerError,
> {
    let (timing, sources) = tokens
        .into_iter()
        .map(|token| (token.timing, token.source))
        .unzip();
    Ok((super::normalize_utr_tokens(timing, language)?, sources))
}

impl CompletedRecognition {
    pub(super) const fn observation(&self) -> &UtrObservation {
        &self.observation
    }

    pub(crate) fn into_parts(self) -> (UtrObservation, UtrProducer, UtrRecognitionEvidence) {
        (self.observation, self.producer, self.inputs)
    }

    #[cfg(test)]
    pub(crate) const fn synthetic(observation: UtrObservation, producer: UtrProducer) -> Self {
        Self {
            observation,
            producer,
            inputs: UtrRecognitionEvidence::Synthetic,
        }
    }
}

#[derive(Clone)]
struct Stop(Arc<AtomicBool>);

struct CancelOnDrop(Stop);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.0.store(true, Ordering::Relaxed);
    }
}

impl WorkControl for Stop {
    type Error = UtrCancelled;
    fn check(&self) -> Result<(), UtrCancelled> {
        if self.0.load(Ordering::Relaxed) {
            Err(UtrCancelled)
        } else {
            Ok(())
        }
    }
    fn packed_search_cost(
        &self,
        cost: &batchalign_transform::dp_align::interleaving::PackedSearchCost,
    ) {
        tracing::debug!(
            status = cost.status().name(),
            last_stage = cost.last_stage().name(),
            source_words = cost.source_words(),
            reference_words = cost.reference_words(),
            graph_nodes = cost.graph_nodes(),
            work = ?cost.used(),
            score_units = cost.reserved_score_units(),
            "UTR packed correspondence search finished"
        );
    }
}

/// The shared borrow prevents source edits while work is pending. The blocking
/// worker receives a private candidate, never a document it can publish.
pub(super) struct PendingUtr<'source, 'document> {
    source: &'source SourceBoundUtrInput<'document>,
    strategy: Box<dyn UtrStrategy>,
    tokens: PreparedUtrTokens,
}

impl<'source, 'document> PendingUtr<'source, 'document> {
    pub(super) fn new(
        source: &'source SourceBoundUtrInput<'document>,
        strategy: Box<dyn UtrStrategy>,
        tokens: PreparedUtrTokens,
    ) -> Self {
        Self {
            source,
            strategy,
            tokens,
        }
    }

    pub(super) async fn run(
        self,
        progress: Option<&ProgressSender>,
    ) -> Result<UtrObservation, ServerError> {
        // ASR-window counts describe completed provider work, not progress
        // through this CPU proof. Clear them at the consuming search boundary.
        if let Some(progress) = progress {
            let _ = progress.send(ProgressUpdate::new(
                FileStage::RecoveringUtteranceTiming,
                None,
                None,
            ));
        }
        let cancellation = Stop(Arc::new(AtomicBool::new(false)));
        // Dropping the awaiting future (job cancellation or task abort) stops
        // queued work at entry and started work at its next checkpoint.
        let _cancel_on_drop = CancelOnDrop(cancellation.clone());
        let candidate = crate::chat_ops::fa::utr::UtrCandidate::from_source(self.source);
        let task =
            tokio_util::task::AbortOnDropHandle::new(crate::blocking::spawn_in_span(move || {
                let control = cancellation;
                control.check()?;
                let observation = crate::chat_ops::fa::utr::observe_controlled(
                    self.strategy.as_ref(),
                    candidate,
                    self.tokens,
                    &control,
                )?;
                control.check()?;
                Ok::<_, UtrCancelled>(observation)
            }));
        let completed = task
            .await
            .map_err(ServerError::UtrTask)?
            .map_err(|UtrCancelled| ServerError::Cancelled)?;
        Ok(completed)
    }
}

#[cfg(test)]
#[path = "utr_work/tests.rs"]
mod tests;
