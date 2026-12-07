//! UTR attempt accounting and the single-use permission for fallback recovery.
//!
//! A provider failure is recorded before FA may continue. Successful earlier
//! recovery and failed later attempts are independent evidence; neither erases
//! the other. Cancellation and failure to retain requested evidence stop the
//! file rather than becoming shortfalls.
//!
//! A pass that ran records its PRODUCER: the engine and the models every ASR
//! response it used reported ([`UtrModels`]), which the align stamp writes as
//! `utr=` and `utr_model=`. The models come from the responses themselves,
//! fresh or replayed from the cache, never from the plan that asked for them,
//! for the reason `AsrIdentity::asr_model` gives for transcribe's
//! `asr_model=`: a stamp records what produced the timings, not what was
//! requested.

use crate::api::{OutputShortfallRecord, StampJoiner, StampSafeText, UtrPass};
use crate::error::ServerError;
use crate::options::UtrEngine;
use crate::scheduling::FailureCategory;
use crate::types::worker_v2::AsrModelIdentityV2;

/// Zero-based position in the raw response, before timing admission.
#[derive(Debug, Clone, Copy, serde::Serialize)]
#[serde(transparent)]
pub(crate) struct UtrResponseTokenIndex(pub(crate) usize);

/// Address of a prepared timing token's source in this pass's responses.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct UtrTimingTokenSource {
    pub(crate) response_index: usize,
    pub(crate) response_token_index: UtrResponseTokenIndex,
}

/// One refused response token, addressed within its own retained response.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct UtrTokenRejection {
    pub(crate) index: UtrResponseTokenIndex,
    pub(crate) reason: UtrTokenRejectionReason,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UtrTokenRejectionReason {
    Untimed,
    NoExtent,
    InvertedInterval,
    InvertedSpan,
    NotFinite,
    Negative,
    OutOfRange,
    OffsetOverflow,
    OutsideWindow { overshoot_ms: u64 },
}

/// Evidence for searching from an observed onset. The decode limit has no
/// lexical authority and this state has no conversion to a word interval.
#[derive(Debug, serde::Serialize)]
struct UtrObservedWordOnset {
    response_token: batchalign_transform::asr_postprocess::ResponseTokenOrdinal,
    onset_ms: crate::time::FileMs,
    decode_limit_ms: crate::time::FileMs,
}

impl UtrObservedWordOnset {
    fn project(
        observation: &crate::transcribe::RetainedWhisperOnset,
        window: crate::chat_ops::fa::coordinates::FaWindow,
        engine: &crate::chat_ops::fa::origin::EngineId,
    ) -> Option<Self> {
        use crate::time::WindowMs;

        let onset = WindowMs::reported((observation.onset_s.get() * 1000.0).round() as u64);
        let limit = WindowMs::reported(observation.window_limit_s.whole_millis());
        let onset_ms = window.to_file(onset, engine).ok()?.at();
        let decode_limit_ms = window.to_file(limit, engine).ok()?.at();
        if onset_ms >= decode_limit_ms {
            return None;
        }
        Some(Self {
            response_token: observation.source.response_token(),
            onset_ms,
            decode_limit_ms,
        })
    }
}

/// A response and the admitted audio window it described.
#[derive(Debug)]
pub struct UtrRecognitionWindow {
    window: crate::chat_ops::fa::coordinates::FaWindow,
    response: crate::transcribe::AsrResponse,
    rejections: Vec<UtrTokenRejection>,
    observed_word_onsets: Vec<UtrObservedWordOnset>,
}

impl UtrRecognitionWindow {
    pub(crate) fn retaining(
        window: crate::chat_ops::fa::coordinates::FaWindow,
        response: crate::transcribe::AsrResponse,
        rejections: Vec<UtrTokenRejection>,
        engine: &crate::chat_ops::fa::origin::EngineId,
    ) -> Self {
        let observed_word_onsets = response
            .whisper_onsets
            .iter()
            .filter(|onset| onset.source.response_token().as_usize() < response.tokens.len())
            .filter_map(|onset| UtrObservedWordOnset::project(onset, window, engine))
            .collect();
        Self {
            window,
            response,
            rejections,
            observed_word_onsets,
        }
    }

    pub(crate) const fn response(&self) -> &crate::transcribe::AsrResponse {
        &self.response
    }

    pub(crate) fn rejections(&self) -> &[UtrTokenRejection] {
        &self.rejections
    }
}

impl serde::Serialize for UtrRecognitionWindow {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let has_onsets = !self.observed_word_onsets.is_empty();
        let mut state =
            serializer.serialize_struct("UtrRecognitionWindow", 4 + usize::from(has_onsets))?;
        state.serialize_field("start_ms", &self.window.audio_start().get())?;
        state.serialize_field("end_ms", &self.window.end().get())?;
        state.serialize_field("response", &self.response)?;
        state.serialize_field("rejections", &self.rejections)?;
        if has_onsets {
            state.serialize_field("observed_word_onsets", &self.observed_word_onsets)?;
        }
        state.end()
    }
}

/// A completed recognizer pass always has at least one source response.
#[derive(Debug, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UtrRecognitionEvidence {
    Observed {
        #[serde(flatten)]
        windows: ObservedUtrWindows,
    },
    #[cfg(test)]
    Synthetic,
}

/// The only two possible response populations of observed recognition.
/// The wire format exposes their common fields without separating the route
/// from its response population in memory.
#[derive(Debug)]
pub struct ObservedUtrWindows {
    first: Box<UtrRecognitionWindow>,
    rest: ObservedUtrRest,
    token_sources: Vec<UtrTimingTokenSource>,
}

#[derive(Debug)]
enum ObservedUtrRest {
    WholeRecording(Option<std::sync::Arc<crate::runner::AbandonedPartialAttempt>>),
    Windows {
        remaining: Vec<UtrRecognitionWindow>,
        region_retry: Option<crate::runner::UtrRegionRetryEvidence>,
    },
}

impl UtrRecognitionEvidence {
    pub(crate) fn whole(
        first: UtrRecognitionWindow,
        abandoned: Option<std::sync::Arc<crate::runner::AbandonedPartialAttempt>>,
        token_sources: Vec<UtrTimingTokenSource>,
    ) -> Self {
        Self::Observed {
            windows: ObservedUtrWindows {
                first: Box::new(first),
                rest: ObservedUtrRest::WholeRecording(abandoned),
                token_sources,
            },
        }
    }

    pub(crate) fn partial(
        first: UtrRecognitionWindow,
        remaining: Vec<UtrRecognitionWindow>,
        token_sources: Vec<UtrTimingTokenSource>,
        region_retry: Option<crate::runner::UtrRegionRetryEvidence>,
    ) -> Self {
        Self::Observed {
            windows: ObservedUtrWindows {
                first: Box::new(first),
                rest: ObservedUtrRest::Windows {
                    remaining,
                    region_retry,
                },
                token_sources,
            },
        }
    }
}

impl serde::Serialize for ObservedUtrWindows {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        #[derive(serde::Serialize)]
        #[serde(tag = "kind", rename_all = "snake_case")]
        enum Route<'a> {
            Full,
            Partial,
            FullAfterPartial {
                abandoned: &'a crate::runner::AbandonedPartialAttempt,
            },
        }
        let (remaining, route, region_retry) = match &self.rest {
            ObservedUtrRest::WholeRecording(None) => (&[][..], Route::Full, None),
            ObservedUtrRest::WholeRecording(Some(abandoned)) => {
                (&[][..], Route::FullAfterPartial { abandoned }, None)
            }
            ObservedUtrRest::Windows {
                remaining,
                region_retry,
            } => (remaining.as_slice(), Route::Partial, region_retry.as_ref()),
        };
        let mut state = serializer.serialize_struct(
            "ObservedUtrWindows",
            4 + usize::from(region_retry.is_some()),
        )?;
        state.serialize_field("first", &self.first)?;
        state.serialize_field("remaining", remaining)?;
        state.serialize_field("route", &route)?;
        state.serialize_field("token_sources", &self.token_sources)?;
        if let Some(region_retry) = region_retry {
            state.serialize_field("region_retry", region_retry)?;
        }
        state.end()
    }
}

/// A completed recognizer pass after its observation is bound to the source.
#[derive(Debug)]
pub(crate) struct RetainedUtrPass {
    observation: crate::chat_ops::fa::utr::UtrObservation,
    producer: UtrProducer,
    inputs: UtrRecognitionEvidence,
}

impl RetainedUtrPass {
    pub(crate) fn admit(
        completed: crate::runner::CompletedRecognition,
        source: &crate::chat_ops::fa::SourceIdentity,
    ) -> Result<Self, ServerError> {
        let (observation, producer, inputs) = completed.into_parts();
        if !observation.belongs_to(source) {
            return Err(
                crate::error::AlignmentSourceBindingFailure::UtrEvidenceFromDifferentSource.into(),
            );
        }
        Ok(Self {
            observation,
            producer,
            inputs,
        })
    }

    pub(crate) fn anchors(&self) -> crate::chat_ops::fa::AnchorIndex {
        self.observation.anchors()
    }

    pub(crate) const fn observation(&self) -> &crate::chat_ops::fa::utr::UtrObservation {
        &self.observation
    }

    /// Only an ordinary completed partial pass can scope a subsequent retry.
    pub(crate) fn initial_windows(
        &self,
    ) -> Option<impl Iterator<Item = crate::chat_ops::fa::coordinates::FaWindow> + '_> {
        match &self.inputs {
            UtrRecognitionEvidence::Observed { windows } => match &windows.rest {
                ObservedUtrRest::Windows {
                    remaining,
                    region_retry: None,
                } => Some(
                    std::iter::once(windows.first.window)
                        .chain(remaining.iter().map(|window| window.window)),
                ),
                _ => None,
            },
            #[cfg(test)]
            UtrRecognitionEvidence::Synthetic => None,
        }
    }
}

struct LabelledUtrPass<'a> {
    role: UtrPass,
    pass: &'a RetainedUtrPass,
}

impl serde::Serialize for LabelledUtrPass<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use crate::options::EngineBackend;
        use serde::ser::SerializeStruct;
        let pass = self.pass;
        let mut state = serializer.serialize_struct("RetainedUtrPass", 7)?;
        state.serialize_field("pass", &self.role)?;
        state.serialize_field("engine", pass.producer.engine().wire_name())?;
        state.serialize_field("models", pass.producer.models())?;
        state.serialize_field("lexical_units", &pass.observation.tokens().units())?;
        state.serialize_field("tokens", pass.observation.tokens().tokens())?;
        state.serialize_field("result", pass.observation.result())?;
        state.serialize_field("inputs", &pass.inputs)?;
        state.end()
    }
}

/// Recognition can leave the source alone or retain its admitted result.
#[derive(Debug)]
pub(crate) enum UtrPassReport {
    NothingUntimed,
    Recovered(UtrSuccess),
}

impl UtrPassReport {
    pub(crate) fn retaining(pass: RetainedUtrPass) -> Self {
        Self::Recovered(UtrSuccess::Observed(std::sync::Arc::new(pass)))
    }

    #[cfg(test)]
    const fn reported_for_test(unmatched: usize, producer: UtrProducer) -> Self {
        Self::Recovered(UtrSuccess::ReportedOnly {
            unmatched,
            producer,
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) enum UtrSuccess {
    Observed(std::sync::Arc<RetainedUtrPass>),
    #[cfg(test)]
    ReportedOnly {
        unmatched: usize,
        producer: UtrProducer,
    },
}

impl UtrSuccess {
    fn unmatched(&self) -> usize {
        match self {
            Self::Observed(pass) => pass.observation.result().unmatched(),
            #[cfg(test)]
            Self::ReportedOnly { unmatched, .. } => *unmatched,
        }
    }

    fn producer(&self) -> &UtrProducer {
        match self {
            Self::Observed(pass) => &pass.producer,
            #[cfg(test)]
            Self::ReportedOnly { producer, .. } => producer,
        }
    }

    fn labelled(&self, role: UtrPass) -> Option<LabelledUtrPass<'_>> {
        match self {
            Self::Observed(pass) => Some(LabelledUtrPass { role, pass }),
            #[cfg(test)]
            Self::ReportedOnly { .. } => None,
        }
    }
}

/// The models the ASR responses of one recovery pass reported.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "status", content = "identity", rename_all = "snake_case")]
pub enum UtrModels {
    /// Every response reported these models. Boxed: an identity is large and
    /// the other states carry nothing.
    Reported(Box<AsrModelIdentityV2>),
    /// Some response reported none (a cached projection from before model
    /// reporting), so the pass cannot name what produced all its timings.
    Unreported,
    /// Responses reported different models. A pinned plan admits every
    /// response against one pin, so this can arise only from an unpinned
    /// one; no single name would be true, so none is written.
    Disagreeing,
}

impl UtrModels {
    /// The models one response reported.
    pub(crate) fn of(response: &crate::transcribe::AsrResponse) -> Self {
        match &response.model {
            Some(model) => Self::Reported(Box::new(model.clone())),
            None => Self::Unreported,
        }
    }

    /// These models together with one more response's, compared in place.
    #[must_use]
    pub(crate) fn and(self, response: &crate::transcribe::AsrResponse) -> Self {
        match (self, response.model.as_ref()) {
            (Self::Reported(seen), Some(next)) if *seen == *next => Self::Reported(seen),
            (Self::Reported(_), Some(_)) => Self::Disagreeing,
            (Self::Disagreeing, Some(_) | None) => Self::Disagreeing,
            (Self::Unreported, Some(_) | None) | (Self::Reported(_), None) => Self::Unreported,
        }
    }

    /// The `utr_model=` value, when the models can be named.
    fn stamp_value(&self) -> Option<StampSafeText> {
        match self {
            Self::Reported(model) => Some(model.stamp_value()),
            Self::Unreported | Self::Disagreeing => None,
        }
    }
}

/// The engine that recovered a file's timing and the models it reported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UtrProducer {
    engine: UtrEngine,
    models: UtrModels,
}

impl UtrProducer {
    pub(crate) fn new(engine: &UtrEngine, models: UtrModels) -> Self {
        Self {
            engine: engine.clone(),
            models,
        }
    }

    /// The engine, written as `utr=`.
    pub(crate) const fn engine(&self) -> &UtrEngine {
        &self.engine
    }

    pub(crate) const fn models(&self) -> &UtrModels {
        &self.models
    }

    /// The models, written as `utr_model=` when they can be named.
    pub(crate) fn model_stamp(&self) -> Option<StampSafeText> {
        self.models.stamp_value()
    }
}

/// One file's report and its fallback permission have one owner. A pending
/// fallback borrows this report, so it cannot be recorded on another file's
/// report or race a second recovery transition.
pub struct UtrRecovery {
    contribution: UtrContribution,
    fallback: Option<UtrFallbackPermit>,
}

pub struct PendingUtrFallback<'a> {
    initial: &'a ObservedUtrPass,
    outcome: &'a mut Option<ObservedUtrPass>,
    permit: UtrFallbackPermit,
}

#[derive(Debug)]
pub enum UtrRecoveryStop {
    Cancelled,
    Failed(UtrRecoveryFailure),
}

/// Internal recovery faults cannot become provider shortfalls. Callers handle
/// this family as one terminal system failure, preserving its typed cause.
#[derive(Debug, thiserror::Error)]
pub enum UtrRecoveryFailure {
    #[error(transparent)]
    EvidenceRetention(crate::error::UtrEvidenceRetentionFailure),
    #[error(transparent)]
    SourceBinding(crate::error::AlignmentSourceBindingFailure),
}

impl UtrRecovery {
    pub(crate) const fn not_run() -> Self {
        Self {
            contribution: UtrContribution::NotRun,
            fallback: None,
        }
    }

    pub(crate) fn from_initial(
        engine: &UtrEngine,
        result: Result<UtrPassReport, ServerError>,
    ) -> Result<Self, UtrRecoveryStop> {
        let Some(initial) = ObservedUtrPass::admit(engine, result)? else {
            return Ok(Self::not_run());
        };
        let fallback = match initial.recovery_need() {
            RecoveryNeed::Satisfied => None,
            RecoveryNeed::Withheld(reason) => {
                use crate::options::EngineBackend;
                tracing::info!(
                    engine = engine.wire_name(),
                    %reason,
                    "same-engine UTR fallback withheld"
                );
                None
            }
            RecoveryNeed::Remaining => Some(UtrFallbackPermit {
                engine: engine.clone(),
            }),
        };
        Ok(Self {
            contribution: UtrContribution::Observed(UtrHistory {
                initial,
                fallback: None,
            }),
            fallback,
        })
    }

    pub(crate) const fn contribution(&self) -> &UtrContribution {
        &self.contribution
    }

    pub(crate) fn fallback(&mut self) -> Option<PendingUtrFallback<'_>> {
        let UtrContribution::Observed(history) = &mut self.contribution else {
            return None;
        };
        Some(PendingUtrFallback {
            initial: &history.initial,
            outcome: &mut history.fallback,
            permit: self.fallback.take()?,
        })
    }
}

impl PendingUtrFallback<'_> {
    pub(crate) const fn engine(&self) -> &UtrEngine {
        &self.permit.engine
    }

    pub(crate) fn prior(&self) -> Option<&RetainedUtrPass> {
        let ObservedUtrPass::Recovered(UtrSuccess::Observed(pass)) = self.initial else {
            return None;
        };
        Some(pass)
    }

    pub(crate) fn record(
        self,
        result: Result<UtrPassReport, ServerError>,
    ) -> Result<(), UtrRecoveryStop> {
        *self.outcome = ObservedUtrPass::admit(&self.permit.engine, result)?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub enum UtrContribution {
    NotRun,
    Observed(UtrHistory),
}

/// An observation always starts with an initial pass. Only its pending
/// fallback permit can fill the second slot.
#[derive(Debug, Clone)]
pub struct UtrHistory {
    initial: ObservedUtrPass,
    fallback: Option<ObservedUtrPass>,
}

#[derive(Debug, Clone)]
enum ObservedUtrPass {
    Recovered(UtrSuccess),
    Unavailable(UtrFailure),
}

impl ObservedUtrPass {
    fn admit(
        engine: &UtrEngine,
        result: Result<UtrPassReport, ServerError>,
    ) -> Result<Option<Self>, UtrRecoveryStop> {
        Ok(Some(match result {
            Ok(UtrPassReport::NothingUntimed) => return Ok(None),
            Ok(UtrPassReport::Recovered(success)) => Self::Recovered(success),
            Err(ServerError::Cancelled) => return Err(UtrRecoveryStop::Cancelled),
            Err(ServerError::UtrEvidenceRetention(failure)) => {
                return Err(UtrRecoveryStop::Failed(
                    UtrRecoveryFailure::EvidenceRetention(failure),
                ));
            }
            Err(ServerError::AlignmentSourceBinding(failure)) => {
                return Err(UtrRecoveryStop::Failed(UtrRecoveryFailure::SourceBinding(
                    failure,
                )));
            }
            Err(error) => Self::Unavailable(UtrFailure {
                engine: engine.clone(),
                category: crate::runner::util::classify_server_error(&error),
                detail: error.to_string().chars().take(500).collect(),
            }),
        }))
    }

    fn recovery_need(&self) -> RecoveryNeed {
        match self {
            Self::Recovered(success) if success.unmatched() == 0 => RecoveryNeed::Satisfied,
            Self::Recovered(_) => RecoveryNeed::Remaining,
            Self::Unavailable(failure) => fallback_after(failure.category),
        }
    }

    fn producer(&self) -> Option<&UtrProducer> {
        match self {
            Self::Recovered(success) => Some(success.producer()),
            Self::Unavailable(_) => None,
        }
    }

    const fn failure(&self) -> Option<&UtrFailure> {
        match self {
            Self::Unavailable(failure) => Some(failure),
            Self::Recovered(_) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct UtrFailure {
    engine: UtrEngine,
    category: FailureCategory,
    detail: String,
}

impl UtrFailure {
    fn stamp(&self, pass: UtrPass) -> StampSafeText {
        StampSafeText::join(
            &StampSafeText::from_static(pass.name()),
            [
                &self.engine.stamp_name(),
                &StampSafeText::from_static(self.category.as_str()),
            ],
            StampJoiner::Colon,
        )
    }
}

/// Only an incomplete or failed initial pass can grant a fallback.
/// Recording consumes the permission, including on cancellation.
struct UtrFallbackPermit {
    engine: UtrEngine,
}

enum RecoveryNeed {
    Satisfied,
    Remaining,
    /// The failure is one no request to the same engine can get past, so
    /// this attempt grants no fallback permission.
    Withheld(FallbackWithheld),
}

/// Why a failed UTR pass withholds the same-engine fallback.
///
/// The fallback is the SAME engine over a different request (narrower
/// windows), so it is worth running exactly when the failure belonged to the
/// request. These are the failures that belong to the engine or the machine
/// instead, where retrying cannot succeed and would only spend a second
/// paid call or a second model load to report the same thing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FallbackWithheld {
    /// The provider account's quota is exhausted until an account holder
    /// restores it.
    QuotaExhausted,
    /// The provider refuses the account itself (key, permission, credit);
    /// the fallback is sent from the same account.
    AccountRefused,
    /// This machine is refused the engine's pinned model (a gated repository,
    /// a missing token); the fallback asks for the same model.
    ModelAccessDenied,
    /// The engine's worker cannot start: a model that will not load, a
    /// catalog that will not download, a runtime or model identity that
    /// disagrees with the server's. Deterministic across retries, and the
    /// fallback is dispatched to that same worker key.
    WorkerBootstrap,
}

impl std::fmt::Display for FallbackWithheld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::QuotaExhausted => "the provider will not bill this account",
            Self::AccountRefused => "the provider refuses the account",
            Self::ModelAccessDenied => "this machine is refused the engine's model",
            Self::WorkerBootstrap => "the engine's worker cannot start",
        })
    }
}

/// The fallback policy, stated once as one exhaustive match over the
/// failure's category, so a new category must decide here whether it
/// belongs to the request (fallback permitted) or to the engine (withheld).
const fn fallback_after(category: FailureCategory) -> RecoveryNeed {
    match category {
        FailureCategory::ProviderQuotaExhausted => {
            RecoveryNeed::Withheld(FallbackWithheld::QuotaExhausted)
        }
        FailureCategory::ProviderAccountRefused => {
            RecoveryNeed::Withheld(FallbackWithheld::AccountRefused)
        }
        FailureCategory::ModelAccessDenied => {
            RecoveryNeed::Withheld(FallbackWithheld::ModelAccessDenied)
        }
        FailureCategory::WorkerBootstrap => {
            RecoveryNeed::Withheld(FallbackWithheld::WorkerBootstrap)
        }
        // A failure of THIS request says nothing about the fallback's
        // different one: a terminal provider failure (a 4xx, a failed job,
        // an undecodable response, invalid intervals), a refused or
        // malformed exchange, a crash, a timeout, memory pressure (narrower
        // windows need less), a transient fault.
        FailureCategory::ProviderTerminal
        | FailureCategory::ModelOutputInvalid
        | FailureCategory::Validation
        | FailureCategory::ParseError
        | FailureCategory::InputMissing
        | FailureCategory::EvidenceUnavailable
        | FailureCategory::AnalysisUnavailable
        | FailureCategory::WorkerCrash
        | FailureCategory::WorkerTimeout
        | FailureCategory::WorkerProtocol
        | FailureCategory::ProviderTransient
        | FailureCategory::LocalRuntime
        | FailureCategory::MemoryPressure
        | FailureCategory::Cancelled
        | FailureCategory::System => RecoveryNeed::Remaining,
    }
}

impl UtrContribution {
    /// The pass that recovered timing, when one did.
    pub(crate) fn completed(&self) -> Option<&UtrProducer> {
        let Self::Observed(history) = self else {
            return None;
        };
        history
            .fallback
            .as_ref()
            .and_then(ObservedUtrPass::producer)
            .or_else(|| history.initial.producer())
    }

    fn passes(&self) -> impl Iterator<Item = (UtrPass, &ObservedUtrPass)> {
        let Self::Observed(history) = self else {
            return None.into_iter().chain(None);
        };
        Some((UtrPass::Initial, &history.initial))
            .into_iter()
            .chain(
                history
                    .fallback
                    .as_ref()
                    .map(|pass| (UtrPass::Fallback, pass)),
            )
    }

    fn failures(&self) -> impl Iterator<Item = (UtrPass, &UtrFailure)> {
        self.passes()
            .filter_map(|(role, pass)| pass.failure().map(|failure| (role, failure)))
    }

    pub(crate) fn completed_passes(&self) -> impl serde::Serialize + '_ {
        struct CompletedPasses<'a>(&'a UtrContribution);

        impl serde::Serialize for CompletedPasses<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_seq(self.0.passes().filter_map(|(role, pass)| match pass {
                    ObservedUtrPass::Recovered(success) => success.labelled(role),
                    ObservedUtrPass::Unavailable(_) => None,
                }))
            }
        }

        CompletedPasses(self)
    }

    /// No provider-controlled error text enters CHAT stamp syntax. Engine,
    /// pass and cause are all closed vocabularies, joined by the shared codec.
    pub(super) fn unavailable_stamp(&self) -> Option<StampSafeText> {
        let mut failures = self.failures().map(|(pass, failure)| failure.stamp(pass));
        Some(StampSafeText::join(
            &failures.next()?,
            failures.next().as_ref(),
            StampJoiner::Plus,
        ))
    }

    pub(crate) fn shortfalls(&self) -> Vec<OutputShortfallRecord> {
        use crate::options::EngineBackend;
        self.failures()
            .map(|(pass, failure)| OutputShortfallRecord::UtrUnavailable {
                engine: failure.engine.wire_name().to_owned(),
                pass,
                category: failure.category,
                detail: failure.detail.clone(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
