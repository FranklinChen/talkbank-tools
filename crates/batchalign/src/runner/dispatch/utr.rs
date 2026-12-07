//! UTR (untimed utterance timing recovery) orchestration.
//!
//! This module keeps the full CHAT-level timing-recovery algorithm in Rust:
//! parse CHAT, decide between partial-window and full-file recovery, fetch raw
//! timed tokens from the selected backend, and inject timing bullets back into
//! the AST. Python is only used for the worker-hosted ASR path.

#[cfg(test)]
use crate::revai::FetchedRevAsrEvidence;

use std::path::Path;

use super::options::ResolvedUtrStrategy;
use crate::api::LanguageCode3;
use crate::cache::{
    InferenceLease, UtrAsrCacheEligibility, UtrAsrCacheNamespace, UtteranceCache, tasks,
};
use crate::chat_ops::CacheKey;
use crate::chat_ops::fa::coordinates::{FaWindow, Recording, WindowMs};
use crate::chat_ops::fa::origin::EngineId;
use crate::chat_ops::fa::timing::{SpanRejections, WordSpan};
use crate::chat_ops::fa::utr::{LocalUtrWindows, LocalWindowRefusal, PlannedUtrWindows};
use crate::options::UtrEngine;
use crate::params::CachePolicy;
use crate::provenance::{
    RetainedUtrPass, UtrRecognitionWindow, UtrResponseTokenIndex, UtrTimingTokenSource,
    UtrTokenRejection, UtrTokenRejectionReason,
};
use crate::runner::debug_dumper::DebugDumper;
use crate::transcribe::{AsrWorkerMode, NonRevAsrBackend};
use crate::types::worker_v2::DecodeBudgetSeconds;
use batchalign_types::interval::AdmittedInterval;
use tracing::{info, warn};

#[path = "utr_full.rs"]
mod full;
#[path = "utr_partial.rs"]
mod partial;
#[path = "utr_work.rs"]
mod work;
pub use work::CompletedRecognition;

/// One cached replacement inside an anchored region of the initial pass.
#[derive(Debug, serde::Serialize)]
pub struct UtrRegionRetryEvidence {
    region: crate::chat_ops::fa::utr::UtrRegionSpan,
    replaced_response_index: usize,
    initial_window: UtrWindowBounds,
    retry_window: UtrWindowBounds,
}
#[derive(Clone)]
enum UtrFullRoute {
    Direct,
    AfterPartial(std::sync::Arc<AbandonedPartialAttempt>),
}

#[derive(Debug, serde::Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum AbandonedPartialAttempt {
    PlanRefused {
        reason: PartialPlanRefusal,
    },
    ExecutionStopped {
        planned_windows: Vec<UtrWindowBounds>,
        completed_windows: Vec<ProjectedRecognitionWindow>,
        reason: PartialExecutionStop,
    },
}

/// Accepted timing from one exact response and its bounded window. An
/// abandoned attempt can retain this state without treating it as a match.
#[derive(Debug, serde::Serialize)]
pub struct ProjectedRecognitionWindow {
    accepted_tokens: Vec<ProjectedResponseToken>,
    evidence: UtrRecognitionWindow,
}

/// Conversion filters timing without discarding the response token's address.
#[derive(Debug, serde::Serialize)]
struct ProjectedResponseToken {
    #[serde(flatten)]
    timing: crate::chat_ops::fa::utr::AsrTimingToken,
    response_token_index: UtrResponseTokenIndex,
}

/// A token and its address in the population of responses for one pass.
struct BoundTimingToken {
    timing: crate::chat_ops::fa::utr::AsrTimingToken,
    source: UtrTimingTokenSource,
}

impl ProjectedRecognitionWindow {
    fn into_addressed(
        self,
        response_index: usize,
    ) -> (
        impl ExactSizeIterator<Item = BoundTimingToken>,
        UtrRecognitionWindow,
    ) {
        let tokens = self
            .accepted_tokens
            .into_iter()
            .map(move |token| BoundTimingToken {
                timing: token.timing,
                source: UtrTimingTokenSource {
                    response_index,
                    response_token_index: token.response_token_index,
                },
            });
        (tokens, self.evidence)
    }
}

#[derive(Debug, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PartialPlanRefusal {
    WindowPlanning { error: String },
}

#[derive(Debug, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PartialExecutionStop {
    NoWindows,
    SegmentExtraction {
        window: UtrWindowBounds,
        error: String,
    },
    Recognition {
        window: UtrWindowBounds,
        error: String,
    },
    /// A required media cache had no recognition for the window, and the
    /// engine may not recognize it: the full-recording route may still
    /// replay a whole-recording row.
    RequiredCacheMiss {
        window: UtrWindowBounds,
        missing: crate::error::MissingUtrAsrEvidence,
    },
}

#[derive(Debug)]
pub struct UtrWindowBounds(FaWindow);

impl From<FaWindow> for UtrWindowBounds {
    fn from(window: FaWindow) -> Self {
        Self(window)
    }
}

impl serde::Serialize for UtrWindowBounds {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut state = serializer.serialize_struct("UtrWindowBounds", 2)?;
        state.serialize_field("start_ms", &self.0.audio_start().get())?;
        state.serialize_field("end_ms", &self.0.end().get())?;
        state.end()
    }
}

/// What one recognition of the recording needs: the engine and its input,
/// the language, the services that route and cache the request, the measured
/// recording, the cache policy, the name to log under and the debug writer.
///
/// Split from [`UtrPassContext`] because a whole-recording recognition reads
/// nothing else: the recovery strategy, the FA aggregation preference and the
/// pass label belong to injecting timing into a
/// transcript. The transcript/recording pairing check recognizes without
/// recovering, so it builds this alone and never has to invent the others.
#[derive(Clone, Copy)]
pub(in crate::runner) struct UtrRecognition<'a> {
    /// The engine and the input it reads, derived together.
    pub recognizer: UtrRecognizer<'a>,
    /// CHAT language for ASR/UTR normalization.
    pub lang: &'a LanguageCode3,
    /// Worker pool and cache, plus the job's GPU model plan, by which
    /// worker-hosted UTR requests are routed.
    pub services: crate::fa::UtrServices<'a>,
    /// The measured alignment timeline and its cache identity. A provider may
    /// read the original encoding through the separate inference path.
    pub audio: crate::params::AudioContext<'a>,
    /// Cache policy selected for the current job.
    pub cache_policy: crate::params::UtrCachePolicies,
    /// Display filename for logging.
    pub filename: &'a str,
    /// Debug artifact writer: raw provider evidence is retained through it.
    pub dumper: &'a DebugDumper,
}

/// Immutable runtime inputs for one UTR execution: a recognition, and what
/// injecting its timing into the transcript needs besides.
#[derive(Clone, Copy)]
pub(in crate::runner) struct UtrPassContext<'a> {
    /// Which source recovery transition owns this attempt.
    pub pass: crate::api::UtrPass,
    /// The recognition this pass requests.
    pub recognition: UtrRecognition<'a>,
    /// FA aggregation preference. Used by the two-pass UTR
    /// strategy to compare FA grouping outcomes and detect the wider-window
    /// regression on non-English files.
    pub aggregation_target: Option<crate::types::engines::FaAggregationTarget>,
    /// Resolved strategy and its submitted tuning, shared by both recovery paths.
    pub strategy: &'a ResolvedUtrStrategy,
}

/// A UTR engine together with what it reads, derived from the engine once.
///
/// Rev.AI uploads the recording as found (its paid evidence is keyed by the
/// uploaded bytes, so every pass must hand it the same file); a worker-hosted
/// engine reads the prepared WAV, or windows cut from it. The fields are
/// private and [`Self::new`] derives the input from the engine, so a context
/// cannot pair an engine with the other engine's input, and no route needs
/// to ask the engine again which file to read.
#[derive(Clone, Copy)]
pub(in crate::runner) struct UtrRecognizer<'a> {
    engine: &'a UtrEngine,
    input: UtrInput<'a>,
}

#[derive(Clone, Copy)]
enum UtrInput<'a> {
    /// Rev.AI: the whole recording as found, never windows.
    RevAi(super::fa_pipeline::OriginalRecording<'a>),
    /// A worker-hosted engine: the prepared WAV in the pass's `audio`, or
    /// windows cut from it.
    Worker(crate::transcribe::NonRevAsrBackend),
}

impl<'a> UtrRecognizer<'a> {
    /// `engine`, reading what it reads of this recording.
    pub(in crate::runner) fn new(
        engine: &'a UtrEngine,
        original: super::fa_pipeline::OriginalRecording<'a>,
    ) -> Self {
        let input = match UtrEngineInput::of(engine) {
            UtrEngineInput::RevAi => UtrInput::RevAi(original),
            UtrEngineInput::Worker(backend) => UtrInput::Worker(backend),
        };
        Self { engine, input }
    }

    /// The selected engine, for keys, provenance and logs.
    pub(in crate::runner) const fn engine(&self) -> &'a UtrEngine {
        self.engine
    }

    /// Build the source-bound geometry once for execution and paid accounting.
    fn reach(
        &self,
        source: &crate::chat_ops::fa::SourceBoundUtrInput<'_>,
        recording: &Recording,
    ) -> PlannedReach {
        match self.input {
            UtrInput::Worker(LOCAL_UTR_BACKEND) => {
                match source.plan_local_windows(recording, WINDOW_PADDING_MS) {
                    Ok(windows) => PlannedReach::Windowed(WindowedUtrPlan::Local(windows)),
                    Err(LocalWindowRefusal::InvalidWindow(why)) => {
                        PlannedReach::WholeAfterWindowPlanning(WholeRecordingReason::Refused(why))
                    }
                    Err(reason) => {
                        tracing::debug!(?reason, "UTR gap geometry requires whole recording");
                        PlannedReach::Whole
                    }
                }
            }
            UtrInput::Worker(backend) => plan_provider_reach(source, recording, backend),
            UtrInput::RevAi(_) => PlannedReach::Whole,
        }
    }
}

const LOCAL_UTR_BACKEND: NonRevAsrBackend = NonRevAsrBackend::Worker(AsrWorkerMode::LocalWhisperV2);
const WINDOW_PADDING_MS: u64 = 500;

/// Why a windowed pass recognizes the whole recording instead.
enum WholeRecordingReason {
    /// A window would not lie inside the recording.
    Refused(crate::chat_ops::fa::coordinates::WindowFault),
    /// The untimed stretches yielded no usable recording window.
    NoWindows,
}

impl WholeRecordingReason {
    /// The full-recording route, recording the abandoned partial attempt in
    /// the shape it has always been recorded in.
    fn route(&self) -> UtrFullRoute {
        let abandoned = match self {
            Self::Refused(why) => AbandonedPartialAttempt::PlanRefused {
                reason: PartialPlanRefusal::WindowPlanning {
                    error: why.to_string(),
                },
            },
            Self::NoWindows => AbandonedPartialAttempt::ExecutionStopped {
                planned_windows: Vec::new(),
                completed_windows: Vec::new(),
                reason: PartialExecutionStop::NoWindows,
            },
        };
        UtrFullRoute::AfterPartial(std::sync::Arc::new(abandoned))
    }
}

/// Keep the existing Tencent work and cache geometry used for paid admission.
fn plan_provider_reach(
    source: &crate::chat_ops::fa::SourceBoundUtrInput<'_>,
    recording: &Recording,
    backend: crate::transcribe::NonRevAsrBackend,
) -> PlannedReach {
    use crate::chat_ops::fa::utr::UtrWindowPlan;

    const WINDOWED_ABOVE_MS: u64 = 60_000;
    let (timed, untimed) = source.timing_counts();
    if timed <= untimed.get() || recording.duration().get() <= WINDOWED_ABOVE_MS {
        return PlannedReach::Whole;
    }
    match source.plan_windows(recording, WINDOW_PADDING_MS) {
        Err(why) => PlannedReach::WholeAfterWindowPlanning(WholeRecordingReason::Refused(why)),
        Ok(UtrWindowPlan::Windows(windows)) => {
            PlannedReach::Windowed(WindowedUtrPlan::Provider { backend, windows })
        }
        Ok(UtrWindowPlan::NoUsableWindows) => {
            PlannedReach::WholeAfterWindowPlanning(WholeRecordingReason::NoWindows)
        }
    }
}

/// A measured request plan for a specific source and recognition input.
/// Counting and recovery executions borrow the same window schedule.
pub(super) struct PreparedUtrPlan {
    source: crate::chat_ops::fa::SourceIdentity,
    audio: crate::chat_ops::fa::RecordingId,
    engine: UtrEngine,
    language: LanguageCode3,
    recording: Recording,
    reach: PlannedReach,
}

enum PlannedReach {
    Whole,
    WholeAfterWindowPlanning(WholeRecordingReason),
    Windowed(WindowedUtrPlan),
}

/// The backend and its independently admitted window policy travel together.
enum WindowedUtrPlan {
    Local(LocalUtrWindows),
    Provider {
        backend: NonRevAsrBackend,
        windows: PlannedUtrWindows,
    },
}

impl WindowedUtrPlan {
    fn requests(&self) -> (NonRevAsrBackend, FaWindow, &[FaWindow]) {
        let (backend, (first, rest)) = match self {
            Self::Local(windows) => (LOCAL_UTR_BACKEND, windows.bounds()),
            Self::Provider { backend, windows } => (*backend, windows.bounds()),
        };
        (backend, first, rest)
    }
}

pub(super) enum UtrRequestGeometry<'a> {
    Whole(Recording),
    Windows {
        first: FaWindow,
        rest: &'a [FaWindow],
    },
}

impl PreparedUtrPlan {
    pub(super) fn prepare(
        source: &crate::chat_ops::fa::SourceBoundUtrInput<'_>,
        recognizer: UtrRecognizer<'_>,
        audio: crate::params::AudioContext<'_>,
        language: &LanguageCode3,
    ) -> Result<Self, crate::error::RecordingDurationError> {
        let recording = audio.measured_recording()?;
        let reach = recognizer.reach(source, &recording);
        Ok(Self {
            source: source.identity().clone(),
            audio: audio.identity().recording_id(),
            engine: recognizer.engine().clone(),
            language: language.clone(),
            recording,
            reach,
        })
    }

    pub(super) const fn language(&self) -> &LanguageCode3 {
        &self.language
    }

    pub(super) fn geometry(&self) -> UtrRequestGeometry<'_> {
        match &self.reach {
            PlannedReach::Whole | PlannedReach::WholeAfterWindowPlanning(_) => {
                UtrRequestGeometry::Whole(self.recording)
            }
            PlannedReach::Windowed(windows) => {
                let (_, first, rest) = windows.requests();
                UtrRequestGeometry::Windows { first, rest }
            }
        }
    }

    /// Borrow the admitted requests for one pass. Initial recovery and the
    /// consuming FA fallback permit each open an independent execution here.
    /// The boxed future owns only this pass's cache and inference state.
    pub(super) fn run<'run>(
        &'run self,
        source: &'run crate::chat_ops::fa::SourceBoundUtrInput<'run>,
        context: UtrPassContext<'run>,
        prior: Option<&'run RetainedUtrPass>,
        progress: Option<&'run super::super::util::ProgressSender>,
    ) -> futures::future::BoxFuture<'run, Result<CompletedRecognition, crate::error::ServerError>>
    {
        Box::pin(async move {
            if !self.source.same_source(source.identity())
                || self.audio != context.recognition.audio.identity().recording_id()
                || self.engine != *context.recognition.recognizer.engine()
                || self.language != *context.recognition.lang
            {
                return Err(
                    crate::error::AlignmentSourceBindingFailure::UtrPlanFromDifferentInput.into(),
                );
            }
            run_prepared_utr_pass(self, source, context, prior, progress).await
        })
    }
}

/// What a UTR engine reads, before any recording is known: the one place an
/// engine is classified as Rev.AI or worker-hosted. [`UtrRecognizer::new`]
/// pairs it with the recording; the cache and spend rules read it bare.
#[derive(Clone, Copy)]
pub(in crate::runner) enum UtrEngineInput {
    /// Rev.AI, uploading the recording as found.
    RevAi,
    /// A worker-hosted engine, reading the prepared WAV or windows of it.
    Worker(crate::transcribe::NonRevAsrBackend),
}

impl UtrEngineInput {
    /// What `engine` reads.
    pub(in crate::runner) fn of(engine: &UtrEngine) -> Self {
        match crate::transcribe::AsrBackend::from(engine).as_non_rev() {
            None => Self::RevAi,
            Some(backend) => Self::Worker(backend),
        }
    }
}

/// How Rev.AI's normalized timing rows are read. Rev.AI has no replay-only
/// access: under a required cache its row is still rebuilt from the
/// separately retained raw transcript, whose own required-cache gate refuses
/// a provider call on a raw miss.
#[derive(Clone, Copy)]
enum RevRowAccess {
    Use,
    Refresh,
}

impl RevRowAccess {
    const fn of(policy: CachePolicy) -> Self {
        match policy {
            CachePolicy::UseCache | CachePolicy::RequireCache => Self::Use,
            CachePolicy::SkipCache => Self::Refresh,
        }
    }
}

/// What a job's timing-recovery requests cost under its cache policies,
/// before any row is read: the run's own rules ([`UtrCacheAccess`] for the
/// timing rows, the Rev.AI evidence policy for Rev.AI's stored transcripts),
/// read by the paid-work count so the count and the run cannot disagree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::runner) enum UtrSpendRule {
    /// A saved timing row is replayed; a missing one is requested.
    RequestMissing,
    /// Rev.AI: a saved timing row is replayed; a missing one is rebuilt from
    /// a stored Rev.AI transcript when there is one, and requested otherwise.
    RequestMissingUnlessTranscriptStored,
    /// Timing rows are not read: every recording is requested.
    RequestAll,
    /// Rev.AI with timing rows refreshed: a stored Rev.AI transcript is
    /// still reused, so a recording is requested only when none is stored.
    RequestUnlessTranscriptStored,
    /// Nothing is requested: a missing result fails the file.
    ReplayOnly,
}

impl UtrSpendRule {
    /// The rule for `engine` under `policies`.
    pub(in crate::runner) fn of(
        policies: crate::params::UtrCachePolicies,
        engine: &UtrEngine,
    ) -> Self {
        match UtrEngineInput::of(engine) {
            input @ UtrEngineInput::Worker(_) => {
                match UtrCacheAccess::of_engine_input(policies.response(), input) {
                    UtrCacheAccess::Use => Self::RequestMissing,
                    UtrCacheAccess::Refresh => Self::RequestAll,
                    UtrCacheAccess::ReplayOnly => Self::ReplayOnly,
                }
            }
            UtrEngineInput::RevAi => match (
                RevRowAccess::of(policies.response()),
                policies.rev_evidence(),
            ) {
                // A required Rev.AI transcript is never requested: a miss
                // fails the file.
                (_, CachePolicy::RequireCache) => Self::ReplayOnly,
                (RevRowAccess::Use, CachePolicy::UseCache) => {
                    Self::RequestMissingUnlessTranscriptStored
                }
                (RevRowAccess::Use, CachePolicy::SkipCache) => Self::RequestMissing,
                (RevRowAccess::Refresh, CachePolicy::UseCache) => {
                    Self::RequestUnlessTranscriptStored
                }
                (RevRowAccess::Refresh, CachePolicy::SkipCache) => Self::RequestAll,
            },
        }
    }
}

/// Immutable recognition preparation shared by one pass's cache probes,
/// window requests, and any whole-recording fallback. Cache rows themselves
/// are still observed at lookup time.
struct RecognitionRun<'a> {
    input: UtrRecognition<'a>,
    recording: Recording,
    decode: UtrDecodePlan,
    access: UtrCacheAccess,
}

impl<'a> RecognitionRun<'a> {
    fn new(input: UtrRecognition<'a>, recording: Recording) -> Self {
        let decode = UtrDecodePlan::resolve(
            input.recognizer.engine(),
            input.lang,
            input.services.pipeline.pool.tencent_engine(),
            input.filename,
        );
        Self {
            input,
            recording,
            decode,
            access: UtrCacheAccess::for_recognition(input),
        }
    }

    async fn lookup(
        &self,
        key: crate::chat_ops::fa::RecordingKey,
    ) -> Result<UtrAsrCacheLookup<'a>, crate::error::ServerError> {
        lookup_utr_asr_cache(
            self.input.services.recording_cache,
            key,
            &self.decode.eligibility,
            self.access,
        )
        .await
    }

    /// An optional cache probe never acquires a lease or grants inference.
    async fn replay_cached(
        &self,
        key: crate::chat_ops::fa::RecordingKey,
    ) -> Result<Option<crate::transcribe::AsrResponse>, crate::error::ServerError> {
        if self.access == UtrCacheAccess::Refresh {
            return Ok(None);
        }
        let Some(cache) = self.input.services.recording_cache.keyed() else {
            return Ok(None);
        };
        let UtrAsrCacheEligibility::Pinned(namespace) = &self.decode.eligibility else {
            return Ok(None);
        };
        read_or_carry_utr_asr(cache, &key, namespace).await
    }

    fn convert(
        &self,
        response: crate::transcribe::AsrResponse,
        window: FaWindow,
    ) -> ProjectedRecognitionWindow {
        let conversion = asr_response_to_utr_tokens(
            response,
            window,
            &EngineId::new(self.input.recognizer.engine().as_wire_name()),
        );
        conversion.warn_if_lossy(&self.input);
        conversion
    }
}

/// The language UTR requests recognition in, for a transcript in `lang`.
fn utr_asr_language(lang: &LanguageCode3) -> crate::transcribe::SingleAsrLanguage {
    crate::transcribe::SingleAsrLanguage::One(lang.clone())
}

/// Instantiate the already-resolved strategy with this recording's grouping
/// limits. Auto has been resolved to global at option extraction; two-pass
/// carries the submitted configuration instead of constructing defaults here.
///
/// Takes the recording the pass already derived rather than deriving another
/// from the context, so the grouping comparison and the token bounds are
/// checked against one value.
fn resolve_strategy(
    context: &UtrPassContext<'_>,
    recording: Recording,
) -> Box<dyn crate::chat_ops::fa::UtrStrategy> {
    let grouping_context =
        context
            .aggregation_target
            .map(|aggregation_target| crate::chat_ops::fa::GroupingContext {
                recording,
                aggregation_target,
            });

    match context.strategy {
        ResolvedUtrStrategy::Global => Box::new(crate::chat_ops::fa::GlobalUtr),
        ResolvedUtrStrategy::TwoPass(config) => Box::new(crate::chat_ops::fa::TwoPassOverlapUtr {
            grouping_context,
            config: config.clone(),
        }),
    }
}

async fn run_prepared_utr_pass(
    plan: &PreparedUtrPlan,
    source: &crate::chat_ops::fa::SourceBoundUtrInput<'_>,
    context: UtrPassContext<'_>,
    prior: Option<&RetainedUtrPass>,
    progress: Option<&super::super::util::ProgressSender>,
) -> Result<CompletedRecognition, crate::error::ServerError> {
    let (timed, untimed) = source.timing_counts();
    let untimed = untimed.get();

    info!(
        context.recognition.filename,
        timed,
        untimed,
        engine = context.recognition.recognizer.engine().as_wire_name(),
        "UTR pass: running timing recovery"
    );

    let recognition = RecognitionRun::new(context.recognition, plan.recording);
    let windows = match &plan.reach {
        PlannedReach::Whole => {
            report_whole_start(progress);
            return run_utr_pass_full(
                source,
                context,
                &recognition,
                progress,
                UtrFullRoute::Direct,
            )
            .await;
        }
        PlannedReach::WholeAfterWindowPlanning(reason) => {
            match reason {
                WholeRecordingReason::Refused(why) => warn!(
                    context.recognition.filename,
                    error = %why,
                    "Partial UTR window is not inside the recording, falling back to full-file recovery"
                ),
                WholeRecordingReason::NoWindows => {
                    info!(
                        context.recognition.filename,
                        "Partial UTR: no windows found, falling back to full-file recovery"
                    );
                    report_whole_start(progress);
                }
            }
            return run_utr_pass_full(source, context, &recognition, progress, reason.route())
                .await;
        }
        PlannedReach::Windowed(windows) => windows,
    };

    if let WindowedUtrPlan::Local(_) = windows
        && let Some(conversion) = full::replay_cached_whole(&recognition).await?
    {
        report_whole_start(progress);
        let prepared =
            work::PreparedRecognition::full(conversion, recognition.input, UtrFullRoute::Direct)?;
        return complete_utr_observation(
            source,
            context,
            recognition.recording,
            progress,
            prepared,
        )
        .await;
    }

    let regional = match (context.pass, windows, prior) {
        (crate::api::UtrPass::Fallback, WindowedUtrPlan::Local(local), Some(prior))
            if recognition.access != UtrCacheAccess::Refresh =>
        {
            partial::RegionRetry::plan(local, source, prior, recognition.recording)
        }
        _ => None,
    };
    let replay = match regional {
        Some(retry) => retry.replay(&recognition).await?,
        None => None,
    };
    let completed = match replay {
        Some(completed) => completed,
        None => match partial::PartialRecognitionAttempt::new(windows, &recognition)
            .run(progress)
            .await?
        {
            partial::PartialRecognitionOutcome::Abandoned(route) => {
                return run_utr_pass_full(source, context, &recognition, progress, route).await;
            }
            partial::PartialRecognitionOutcome::Completed(completed) => completed,
        },
    };
    let prepared = work::PreparedRecognition::partial(completed)?;

    complete_utr_observation(source, context, recognition.recording, progress, prepared).await
}

fn report_whole_start(progress: Option<&super::super::util::ProgressSender>) {
    if let Some(tx) = progress {
        use super::super::util::{FileStage, ProgressUpdate};
        let _ = tx.send(ProgressUpdate::new(
            FileStage::RecoveringUtteranceTiming,
            Some(0),
            Some(1),
        ));
    }
}

/// The whole recording as timing recovery recognizes it, prepared for the
/// transcript language of `recognition`.
///
/// The same request, cache key and normalization as `align`'s full-file
/// route ([`full::recognize_whole`]), so recognizing a recording here and
/// aligning it later pays for the recognition once. Nothing is recovered and
/// no transcript is read: the transcript/recording pairing check compares
/// these tokens with the transcript itself.
pub(in crate::runner) async fn recognize_whole_recording(
    recognition: UtrRecognition<'_>,
) -> Result<crate::chat_ops::fa::utr::PreparedUtrTokens, crate::error::ServerError> {
    let recording = recognition.audio.recording()?;
    let projection = full::recognize_whole(&RecognitionRun::new(recognition, recording)).await?;
    let tokens = projection
        .accepted_tokens
        .into_iter()
        .map(|token| token.timing)
        .collect();
    normalize_utr_tokens(tokens, recognition.lang)
}

/// Run the full-file UTR path with cache reuse.
async fn run_utr_pass_full(
    source: &crate::chat_ops::fa::SourceBoundUtrInput<'_>,
    context: UtrPassContext<'_>,
    recognition: &RecognitionRun<'_>,
    progress: Option<&super::super::util::ProgressSender>,
    route: UtrFullRoute,
) -> Result<CompletedRecognition, crate::error::ServerError> {
    let result =
        run_utr_pass_full_inner(source, context, recognition, progress, route.clone()).await;
    match (result, route) {
        (Err(cause), UtrFullRoute::AfterPartial(abandoned)) => {
            match context.recognition.dumper.dump_utr_failed_fallback(
                context.recognition.filename,
                context.pass,
                context.recognition.recognizer.engine(),
                &abandoned,
                &cause,
            ) {
                Ok(_) => Err(cause),
                Err(failure) => Err(crate::error::UtrEvidenceRetentionFailure::new(
                    cause,
                    failure.to_string(),
                )
                .into()),
            }
        }
        (result, _) => result,
    }
}

async fn run_utr_pass_full_inner(
    source: &crate::chat_ops::fa::SourceBoundUtrInput<'_>,
    context: UtrPassContext<'_>,
    recognition: &RecognitionRun<'_>,
    progress: Option<&super::super::util::ProgressSender>,
    route: UtrFullRoute,
) -> Result<CompletedRecognition, crate::error::ServerError> {
    let conversion = full::recognize_whole(recognition).await?;
    let prepared = work::PreparedRecognition::full(conversion, recognition.input, route)?;
    complete_utr_observation(source, context, recognition.recording, progress, prepared).await
}

async fn complete_utr_observation(
    source: &crate::chat_ops::fa::SourceBoundUtrInput<'_>,
    context: UtrPassContext<'_>,
    recording: Recording,
    progress: Option<&super::super::util::ProgressSender>,
    prepared: work::PreparedRecognition,
) -> Result<CompletedRecognition, crate::error::ServerError> {
    if context.recognition.dumper.is_enabled() {
        let text = source
            .document()
            .unvalidated_text()
            .into_unvalidated_string();
        context
            .recognition
            .dumper
            .dump_utr_input(context.recognition.filename, &text);
    }
    context
        .recognition
        .dumper
        .dump_utr_tokens(context.recognition.filename, prepared.tokens().tokens());

    let strategy = resolve_strategy(&context, recording);
    let completed = prepared.run(source, strategy, progress).await?;
    let utr_result = completed.observation().result();

    info!(
        context.recognition.filename,
        candidate_injected = utr_result.injected(),
        skipped = utr_result.skipped(),
        unmatched = utr_result.unmatched(),
        "UTR observation complete"
    );

    if context.recognition.dumper.is_enabled() {
        context
            .recognition
            .dumper
            .dump_utr_observation(context.recognition.filename, utr_result);
    }
    Ok(completed)
}

/// Recognize the whole recording with the pass's engine, reading what that
/// engine reads: Rev.AI uploads the recording as found, a worker-hosted
/// engine the prepared WAV.
fn infer_whole_recording<'run>(
    decode_budget: Option<DecodeBudgetSeconds>,
    run: &'run RecognitionRun<'_>,
) -> futures::future::BoxFuture<
    'run,
    Result<crate::transcribe::AsrResponse, crate::error::ServerError>,
> {
    Box::pin(async move {
        let recognition = run.input;
        match recognition.recognizer.input {
            UtrInput::RevAi(original) => {
                let audio_path = original.path();
                let lang = crate::types::revai_language::RevLanguage::admit(
                    &crate::api::AsrLanguageRequest::One(recognition.lang.clone()),
                )
                .map_err(|refusal| crate::error::ServerError::Validation(refusal.to_string()))?;
                let provider_media =
                    crate::revai::PreparedRevProviderMedia::from_source(audio_path)
                        .await
                        .map_err(|error| {
                            crate::error::ServerError::Persistence(error.to_string())
                        })?;
                let request = crate::revai::RevAsrEvidenceRequest::new(
                    provider_media,
                    &lang,
                    // One speaker: UTR recovers timing for a transcript whose
                    // speakers are already known, and asks Rev.AI to separate none.
                    crate::transcribe::SpeakerCount::Known(std::num::NonZeroU8::MIN),
                    &crate::revai::RevAsrModelRevision::current(),
                )
                .map_err(|error| crate::error::ServerError::Persistence(error.to_string()))?;
                let service = crate::revai::RevAsrService::new();
                let evidence_identity =
                    rev_utr_evidence_identity(recognition.filename, request.cache_key());
                resolve_rev_utr_asr_response(
                    &request,
                    recognition.services.pipeline.cache,
                    recognition.cache_policy.rev_evidence(),
                    &service,
                    recognition.dumper,
                    &evidence_identity,
                )
                .await
            }
            UtrInput::Worker(backend) => {
                infer_worker_utr(backend, recognition.audio.audio_path(), decode_budget, run).await
            }
        }
    })
}

/// Recognize `audio_path` (the prepared WAV, or one window cut from it) with
/// a worker-hosted backend. Taking the backend proven not to be Rev.AI is
/// what keeps segments and the prepared WAV away from Rev.AI.
fn infer_worker_utr<'run>(
    backend: crate::transcribe::NonRevAsrBackend,
    audio_path: &'run Path,
    decode_budget: Option<DecodeBudgetSeconds>,
    run: &'run RecognitionRun<'_>,
) -> futures::future::BoxFuture<
    'run,
    Result<crate::transcribe::AsrResponse, crate::error::ServerError>,
> {
    Box::pin(async move {
        let recognition = run.input;
        // UTR runs each engine's default configuration: no extras.
        // `GpuModelPlan::alignment` plans the same, and the route check
        // refuses a UTR request whose extras differ from the plan's.
        let no_extras = std::collections::BTreeMap::new();
        crate::transcribe::infer_asr(
            recognition.services.pipeline.pool,
            &crate::transcribe::AsrInferParams {
                backend,
                audio_path,
                lang: &run.decode.language,
                // UTR never asks a provider to separate speakers: the
                // count of one it used to pass meant exactly this.
                diarization: crate::types::worker_v2::ProviderDiarizationV2::NotRequested,
                extras: &no_extras,
                gpu: recognition.services.gpu,
                decode_budget,
                audio_evidence: crate::transcribe::donor::AudioEvidencePolicy::Skip,
            },
        )
        .await
        .map(|inferred| inferred.response)
    })
}

/// What one UTR cache lookup may lead to, decided once from the pass's
/// cache policy and its engine.
///
/// A closed set rather than the policy alone: a required cache means
/// different things for the two kinds of engine, and the lookup is the one
/// place that must know which, before it takes a lease or cuts a window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::runner) enum UtrCacheAccess {
    /// Replay a stored row, or infer on a miss.
    Use,
    /// Infer even when a row is stored (a forced refresh), except that a
    /// result another request committed while this one waited is replayed.
    Refresh,
    /// Replay a stored row; a miss is refused, never inferred. A required
    /// cache with a worker-hosted engine.
    ReplayOnly,
}

impl UtrCacheAccess {
    /// Rev.AI under a required cache is `Use`: its normalized row is derived,
    /// and is rebuilt from the separately retained raw transcript, whose own
    /// required-cache gate still refuses a provider call on a raw miss.
    fn of(policy: CachePolicy, input: UtrInput<'_>) -> Self {
        Self::of_engine_input(
            policy,
            match input {
                UtrInput::RevAi(_) => UtrEngineInput::RevAi,
                UtrInput::Worker(backend) => UtrEngineInput::Worker(backend),
            },
        )
    }

    /// The one table, before any recording is known.
    pub(in crate::runner) const fn of_engine_input(
        policy: CachePolicy,
        input: UtrEngineInput,
    ) -> Self {
        match input {
            UtrEngineInput::RevAi => match RevRowAccess::of(policy) {
                RevRowAccess::Use => Self::Use,
                RevRowAccess::Refresh => Self::Refresh,
            },
            UtrEngineInput::Worker(_) => match policy {
                CachePolicy::UseCache => Self::Use,
                CachePolicy::SkipCache => Self::Refresh,
                CachePolicy::RequireCache => Self::ReplayOnly,
            },
        }
    }

    fn for_recognition(recognition: UtrRecognition<'_>) -> Self {
        Self::of(
            recognition.cache_policy.response(),
            recognition.recognizer.input,
        )
    }
}

/// A normalized UTR cache read has three safe outcomes: replay a valid
/// response, authorize inference, or (under [`UtrCacheAccess::ReplayOnly`])
/// refuse with the missing evidence. Storage errors and malformed values are
/// none of these, so they fail closed instead of silently becoming paid work.
#[derive(Debug)]
enum UtrAsrCacheLookup<'c> {
    /// Boxed: a stored response dwarfs the miss arm, so an unboxed enum would
    /// make every cache miss pay the size of a hit it did not get.
    Hit(Box<crate::transcribe::AsrResponse>),
    Miss(UtrAsrCacheMiss<'c>),
    /// No row, and the access forbids inference. No lease was taken.
    Refused(crate::error::MissingUtrAsrEvidence),
}

/// Proof that the normalized UTR cache was safely absent or explicitly
/// bypassed. Consuming it is the only route to inference, and inference is the
/// only route to [`UtrAsrInferred`], whose commit is the only write.
#[derive(Debug)]
struct UtrAsrCacheMiss<'c> {
    /// The key the lookup missed. The miss carries it to the inferred
    /// response, whose commit stores under it, so the row cannot be written
    /// under a key other than the one that was read.
    key: CacheKey,
    /// Whether, and how, the result may be stored and shared.
    authority: UtrAsrWriteAuthority<'c>,
}

/// What a miss is allowed to do with the response it produces.
///
/// A sum rather than an `Option<namespace>`: the two arms are different facts
/// about the run, and the store path must say which one it is in.
enum UtrAsrWriteAuthority<'c> {
    /// Every model is pinned: the response is stored under `namespace`, and
    /// `lease` makes this the ONE inference for the cache key in this process.
    /// A concurrent identical request waits on the lease and then replays
    /// what this one stores, rather than running the same inference again.
    Shared {
        /// The cache the lookup opened for this recording; the store writes
        /// to it and to nothing else.
        cache: &'c UtteranceCache,
        namespace: UtrAsrCacheNamespace,
        lease: InferenceLease,
    },
    /// A floating plan or an unidentified recording: nothing is stored,
    /// because no later run could prove a stored row came from the same
    /// weights, or from the same version of the file.
    Unshared,
}

/// The cache handle has no `Debug`; the namespace and lease say which
/// authority this is.
impl std::fmt::Debug for UtrAsrWriteAuthority<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shared {
                namespace, lease, ..
            } => f
                .debug_struct("Shared")
                .field("namespace", namespace)
                .field("lease", lease)
                .finish_non_exhaustive(),
            Self::Unshared => f.write_str("Unshared"),
        }
    }
}

impl<'c> UtrAsrCacheMiss<'c> {
    /// Recognize the whole recording under this miss's authority.
    async fn infer_whole(
        self,
        decode_budget: Option<DecodeBudgetSeconds>,
        recognition: &RecognitionRun<'_>,
    ) -> Result<UtrAsrInferred<'c>, crate::error::ServerError> {
        self.run(infer_whole_recording(decode_budget, recognition))
            .await
    }

    /// Recognize one window, already cut from the prepared WAV, with the
    /// worker-hosted backend the partial route was admitted with.
    async fn infer_segment(
        self,
        backend: crate::transcribe::NonRevAsrBackend,
        segment: &Path,
        decode_budget: Option<DecodeBudgetSeconds>,
        recognition: &RecognitionRun<'_>,
    ) -> Result<UtrAsrInferred<'c>, crate::error::ServerError> {
        self.run(infer_worker_utr(
            backend,
            segment,
            decode_budget,
            recognition,
        ))
        .await
    }

    /// Run one inference under this miss's authority.
    ///
    /// The inference is a parameter so the typestate (miss, then inferred,
    /// then committed) is the same whichever backend produced the response.
    async fn run(
        self,
        inference: impl Future<
            Output = Result<crate::transcribe::AsrResponse, crate::error::ServerError>,
        >,
    ) -> Result<UtrAsrInferred<'c>, crate::error::ServerError> {
        let response = inference.await?;
        Ok(UtrAsrInferred {
            response,
            key: self.key,
            authority: self.authority,
        })
    }
}

/// A response produced under a miss's authority, not yet stored.
#[derive(Debug)]
struct UtrAsrInferred<'c> {
    response: crate::transcribe::AsrResponse,
    /// The key the miss was looked up under; the only key the commit uses.
    key: CacheKey,
    authority: UtrAsrWriteAuthority<'c>,
}

impl UtrAsrInferred<'_> {
    /// Store the response (when the plan is pinned) and hand it back.
    ///
    /// The one write both recovery paths use. A failed write (or a response
    /// that does not serialize) is logged and otherwise ignored: the response
    /// is still used for this run, and a later run recomputes what was not
    /// stored.
    async fn commit(self, filename: &str) -> crate::transcribe::AsrResponse {
        match self.authority {
            // Nothing is written for a floating plan or an unidentified
            // recording: no later run could prove the row came from the same
            // weights, or from the same version of the file.
            UtrAsrWriteAuthority::Unshared => {}
            UtrAsrWriteAuthority::Shared {
                cache,
                namespace,
                lease,
            } => {
                let stored = match serde_json::to_value(&self.response) {
                    Ok(value) => cache
                        .put(self.key.as_str(), tasks::UTR_ASR, &namespace, &value)
                        .await
                        .map_err(|error| error.to_string()),
                    Err(error) => Err(error.to_string()),
                };
                match stored {
                    // Waiters re-read the cache after this lease drops; the
                    // mark lets a forced refresh replay this fresh result.
                    Ok(()) => lease.mark_committed(),
                    // A waiter then finds no row and runs its own inference:
                    // the failure costs a repeat, never a wrong answer.
                    Err(error) => {
                        warn!(filename, %error, "Failed to cache UTR ASR response (non-fatal)");
                    }
                }
            }
        }
        self.response
    }
}

/// The paid-work pre-pass resolves the same namespace recognition uses,
/// before any recognition context exists.
pub(in crate::runner) fn utr_cache_eligibility_for(
    engine: &UtrEngine,
    lang: &LanguageCode3,
    tencent: &crate::model_manifest::TencentEngineSetting,
    filename: &str,
) -> UtrAsrCacheEligibility {
    UtrDecodePlan::resolve(engine, lang, tencent, filename).eligibility
}

/// The request language and its cache producer identity share one origin.
struct UtrDecodePlan {
    language: crate::transcribe::SingleAsrLanguage,
    eligibility: UtrAsrCacheEligibility,
}

impl UtrDecodePlan {
    fn resolve(
        engine: &UtrEngine,
        lang: &LanguageCode3,
        tencent: &crate::model_manifest::TencentEngineSetting,
        filename: &str,
    ) -> Self {
        let language = utr_asr_language(lang);
        let eligibility = match crate::model_manifest::utr_pinned_models(engine, lang, tencent) {
            Ok(models) => match UtrAsrCacheNamespace::for_pinned_plan(engine, &models, &language) {
                Ok(eligibility) => eligibility,
                Err(error) => {
                    warn!(
                        filename,
                        engine = engine.as_wire_name(),
                        %error,
                        "UTR ASR producer could not be named; running without cache reuse"
                    );
                    UtrAsrCacheEligibility::Floating
                }
            },
            Err(error) => {
                warn!(
                    filename,
                    engine = engine.as_wire_name(),
                    %error,
                    "UTR ASR models could not be resolved; running without cache reuse"
                );
                UtrAsrCacheEligibility::Floating
            }
        };
        Self {
            language,
            eligibility,
        }
    }
}

/// Look up one UTR ASR response, or take the single right to infer it.
///
/// For a pinned plan the lookup runs under an [`InferenceLease`] keyed by the
/// same cache key the row is stored under (the key string already names the
/// engine, the audio and the language, which determine the namespace). A
/// second identical request therefore waits for the first to commit and then
/// replays its row, instead of each running the same inference.
///
/// An unidentified recording is treated as a floating plan: its key could
/// match an earlier version of the file, so nothing is read or stored.
///
/// A lookup that may replay also carries forward a row the same request
/// stored under the recording's earlier metadata identity
/// ([`read_or_carry_utr_asr`]); a forced refresh carries nothing, since it
/// replays nothing that was stored before it started.
async fn lookup_utr_asr_cache<'c>(
    recording_cache: crate::fa::RecordingCache<'c>,
    key: crate::chat_ops::fa::RecordingKey,
    eligibility: &UtrAsrCacheEligibility,
    access: UtrCacheAccess,
) -> Result<UtrAsrCacheLookup<'c>, crate::error::ServerError> {
    // Nothing can be read, and a miss could store nothing.
    let unshared = |key: CacheKey| match access {
        UtrCacheAccess::ReplayOnly => UtrAsrCacheLookup::Refused(
            crate::error::MissingUtrAsrEvidence::new(key, crate::error::UtrAsrAbsence::Uncacheable),
        ),
        UtrCacheAccess::Use | UtrCacheAccess::Refresh => UtrAsrCacheLookup::Miss(UtrAsrCacheMiss {
            key,
            authority: UtrAsrWriteAuthority::Unshared,
        }),
    };
    let Some(cache) = recording_cache.keyed() else {
        return Ok(unshared(key.into_current()));
    };
    let namespace = match eligibility {
        // A floating plan cannot promise a stored row came from the same
        // weights, so there is nothing safe to read and nothing to share.
        UtrAsrCacheEligibility::Floating => return Ok(unshared(key.into_current())),
        UtrAsrCacheEligibility::Pinned(namespace) => namespace,
    };
    // A warm row needs no lease: hits stay lock-free, and only a miss that
    // may infer pays for single flight (then reads again under the lease).
    match access {
        UtrCacheAccess::Use | UtrCacheAccess::ReplayOnly => {
            if let Some(response) = read_or_carry_utr_asr(cache, &key, namespace).await? {
                return Ok(UtrAsrCacheLookup::Hit(Box::new(response)));
            }
        }
        UtrCacheAccess::Refresh => {}
    }
    let cache_key = key.into_current();
    match access {
        // Replay only: what is stored now is the answer. No lease, no second
        // read, and no window is cut for an inference that may not run.
        UtrCacheAccess::ReplayOnly => {
            return Ok(UtrAsrCacheLookup::Refused(
                crate::error::MissingUtrAsrEvidence::new(
                    cache_key,
                    crate::error::UtrAsrAbsence::NotStored,
                ),
            ));
        }
        UtrCacheAccess::Use | UtrCacheAccess::Refresh => {}
    }
    let lease = InferenceLease::acquire(&cache_key, cache).await;
    // A forced refresh still replays a result another request committed
    // while this one waited: that result is exactly as fresh.
    if (access == UtrCacheAccess::Use || lease.observed_commit_while_waiting())
        && let Some(response) = read_utr_asr_cache(cache, &cache_key, namespace).await?
    {
        return Ok(UtrAsrCacheLookup::Hit(Box::new(response)));
    }
    Ok(UtrAsrCacheLookup::Miss(UtrAsrCacheMiss {
        key: cache_key,
        authority: UtrAsrWriteAuthority::Shared {
            cache,
            namespace: namespace.clone(),
            lease,
        },
    }))
}

/// Read the response stored under `key`'s current key or, when there is none,
/// carry forward the one the same request stored under the recording's
/// earlier metadata identity.
///
/// A carried row is admitted exactly as a current one (a malformed row fails
/// closed), then its stored value is written unchanged under the current key,
/// so later lookups, at this path or any copy of the same bytes, find it
/// directly. The write is best effort: if it fails, this run still uses the
/// response and the next run carries it again.
async fn read_or_carry_utr_asr(
    cache: &UtteranceCache,
    key: &crate::chat_ops::fa::RecordingKey,
    namespace: &UtrAsrCacheNamespace,
) -> Result<Option<crate::transcribe::AsrResponse>, crate::error::ServerError> {
    if let Some(response) = read_utr_asr_cache(cache, key.current(), namespace).await? {
        return Ok(Some(response));
    }
    let Some(carried) = key.carried() else {
        return Ok(None);
    };
    let Some(stored) = read_utr_asr_row(cache, carried.stored(), namespace).await? else {
        return Ok(None);
    };
    let response = admit_utr_asr_row(&stored, carried.stored())?;
    match cache
        .put(
            carried.current().as_str(),
            tasks::UTR_ASR,
            namespace,
            &stored,
        )
        .await
    {
        Ok(()) => info!(
            from = %carried.stored(),
            to = %carried.current(),
            "UTR ASR row carried forward from the recording's metadata identity"
        ),
        Err(error) => warn!(%error, "UTR ASR row could not be carried forward (non-fatal)"),
    }
    Ok(Some(response))
}

/// Read one stored UTR ASR response. A malformed row fails closed.
async fn read_utr_asr_cache(
    cache: &UtteranceCache,
    cache_key: &CacheKey,
    namespace: &UtrAsrCacheNamespace,
) -> Result<Option<crate::transcribe::AsrResponse>, crate::error::ServerError> {
    read_utr_asr_row(cache, cache_key, namespace)
        .await?
        .map(|stored| admit_utr_asr_row(&stored, cache_key))
        .transpose()
}

/// The stored value of one UTR ASR row, unparsed.
async fn read_utr_asr_row(
    cache: &UtteranceCache,
    cache_key: &CacheKey,
    namespace: &UtrAsrCacheNamespace,
) -> Result<Option<serde_json::Value>, crate::error::ServerError> {
    cache
        .get(cache_key.as_str(), tasks::UTR_ASR, namespace)
        .await
        .map_err(|error| crate::error::ServerError::Persistence(error.to_string()))
}

/// Parse a stored UTR ASR row; a malformed one fails closed.
fn admit_utr_asr_row(
    stored: &serde_json::Value,
    cache_key: &CacheKey,
) -> Result<crate::transcribe::AsrResponse, crate::error::ServerError> {
    <crate::transcribe::AsrResponse as serde::Deserialize>::deserialize(stored).map_err(|error| {
        crate::error::ServerError::Persistence(format!(
            "invalid cached UTR ASR response for key {cache_key}: {error}"
        ))
    })
}

async fn resolve_rev_utr_asr_response<I: crate::revai::RevAsrEvidenceInference>(
    request: &crate::revai::RevAsrEvidenceRequest,
    cache: &UtteranceCache,
    policy: CachePolicy,
    inference: &I,
    dumper: &DebugDumper,
    evidence_identity: &str,
) -> Result<crate::transcribe::AsrResponse, crate::error::ServerError> {
    let resolution = crate::revai::resolve_rev_asr_evidence(request, cache, policy, inference)
        .await
        .map_err(crate::revai::rev_asr_resolution_error_to_server_error)?;
    if dumper.is_enabled() {
        let trace = resolution.trace(crate::revai::RevAsrProjectionRevision::UtrAsrResponseV1);
        dumper
            .dump_rev_evidence(evidence_identity, &trace)
            .map_err(|error| crate::error::ServerError::Persistence(error.to_string()))?;
    }
    let evidence = resolution.into_evidence();
    Ok(crate::revai::rev_evidence_to_utr_asr_response(&evidence))
}

fn rev_utr_evidence_identity(filename: &str, cache_key: &CacheKey) -> String {
    let stem = Path::new(filename)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("unknown");
    let key_prefix = cache_key.as_str().get(..12).unwrap_or(cache_key.as_str());
    format!("{filename}/{stem}-utr-rev-{key_prefix}")
}

impl ProjectedRecognitionWindow {
    fn summary(&self) -> (usize, SpanRejections) {
        let mut untimed = 0;
        let mut rejected = SpanRejections::default();
        for refusal in self.evidence.rejections() {
            match refusal.reason {
                UtrTokenRejectionReason::Untimed => untimed += 1,
                UtrTokenRejectionReason::NoExtent => rejected.no_extent += 1,
                UtrTokenRejectionReason::InvertedInterval
                | UtrTokenRejectionReason::InvertedSpan => rejected.inverted += 1,
                UtrTokenRejectionReason::NotFinite
                | UtrTokenRejectionReason::Negative
                | UtrTokenRejectionReason::OutOfRange
                | UtrTokenRejectionReason::OffsetOverflow => rejected.inadmissible += 1,
                UtrTokenRejectionReason::OutsideWindow { overshoot_ms } => {
                    rejected.outside_window += 1;
                    rejected.worst_overshoot = rejected
                        .worst_overshoot
                        .max(crate::chat_ops::fa::coordinates::Ms(overshoot_ms));
                }
            }
        }
        (untimed, rejected)
    }

    /// Log at most one line describing what was discarded.
    fn warn_if_lossy(&self, recognition: &UtrRecognition<'_>) {
        // Nothing discarded is the common case and deserves no log line.
        // Written as a total over the three counts rather than a three-way
        // pattern: the question is "was anything lost", and summing says that
        // once instead of enumerating the ways it could be false.
        let (dropped_untimed, rejected) = self.summary();
        let discarded = dropped_untimed + rejected.total();
        if discarded == 0 {
            return;
        }
        // Field names match the FA path's line, so "how many out-of-window
        // rejections did this file have" is one query rather than two.
        tracing::warn!(
            filename = recognition.filename,
            engine = recognition.recognizer.engine().as_wire_name(),
            total = self.accepted_tokens.len() + discarded,
            dropped_untimed,
            no_extent = rejected.no_extent,
            inverted = rejected.inverted,
            outside_window = rejected.outside_window,
            inadmissible = rejected.inadmissible,
            worst_overshoot_ms = rejected.worst_overshoot.0,
            "ASR tokens discarded before UTR"
        );
    }
}

/// Convert an ASR response over one extracted audio segment into the timing
/// tokens the UTR injector consumes, moving them from SEGMENT coordinates into
/// FILE coordinates.
///
/// # Why this takes a window rather than an offset
///
/// It took a bare `offset_ms: u64` until 2026-08-15, added it to the engine's
/// reported times, and validated only that the result's end exceeded its start.
/// That is a relation among the engine's own numbers and says nothing about the
/// audio: an engine that loses alignment on a short segment reports positions
/// past the end of the slice it was handed, and the offset then places them
/// past the end of the whole recording. Six of 226 screened sessions carried
/// timings up to 28.2 seconds beyond their own media because of it, and nothing
/// in the pipeline was in a position to notice, because the segment's length
/// was never passed in.
///
/// Taking the window makes the containment question askable, and
/// [`FaWindow::to_file`] makes it unskippable: it is the only route from
/// [`WindowMs`] to a file-coordinate instant.
///
/// Zero-duration tokens are still dropped. Whisper's DTW timestamp extraction
/// works at 20ms resolution and can assign `start == end` to very short words
/// (single-frame backchannels like "mhm", "yeah"). Such tokens carry no useful
/// interval information and, if allowed through, cause UTR to create `•T_T•`
/// utterance bullets that the FA postprocess then perpetuates indefinitely
/// (see OCSC bug, 2026-04-08).
fn asr_response_to_utr_tokens(
    asr_response: crate::transcribe::AsrResponse,
    window: FaWindow,
    engine: &EngineId,
) -> ProjectedRecognitionWindow {
    let mut accepted_tokens = Vec::with_capacity(asr_response.tokens.len());
    let mut rejections = Vec::new();
    for (index, token) in asr_response.tokens.iter().enumerate() {
        let index = UtrResponseTokenIndex(index);
        let (Some(start_s), Some(end_s)) = (token.start_s, token.end_s) else {
            // The engine reported no span for this token. Distinct from a span
            // it reported as empty: that is a measurement, this is a silence.
            rejections.push(UtrTokenRejection {
                index,
                reason: UtrTokenRejectionReason::Untimed,
            });
            continue;
        };
        // The pair is admitted once as an interval: rounded to the nearest
        // millisecond, ordered, and within the admissible range (a bound
        // past it, as an epoch timestamp is, used to saturate into a number).
        let interval = match AdmittedInterval::admit_positions(start_s, end_s) {
            Ok(interval) => interval,
            Err(refusal) => {
                let reason = match refusal {
                    batchalign_types::interval::IntervalRefusal::Inverted { .. } => {
                        UtrTokenRejectionReason::InvertedInterval
                    }
                    batchalign_types::interval::IntervalRefusal::NotFinite { .. } => {
                        UtrTokenRejectionReason::NotFinite
                    }
                    batchalign_types::interval::IntervalRefusal::Negative { .. } => {
                        UtrTokenRejectionReason::Negative
                    }
                    batchalign_types::interval::IntervalRefusal::OutOfRange { .. } => {
                        UtrTokenRejectionReason::OutOfRange
                    }
                    batchalign_types::interval::IntervalRefusal::OffsetOverflow { .. } => {
                        UtrTokenRejectionReason::OffsetOverflow
                    }
                };
                rejections.push(UtrTokenRejection { index, reason });
                continue;
            }
        };
        // Milliseconds relative to the extracted segment. Naming the space is
        // the point: these cannot be written to a transcript without
        // conversion, because a transcript's timings are not measured from a
        // segment.
        let reported_start = WindowMs::reported(interval.start_millis());
        let reported_end = WindowMs::reported(interval.end_millis());

        match (
            window.to_file(reported_start, engine),
            window.to_file(reported_end, engine),
        ) {
            // Built through `WordSpan` rather than by comparing the two ends
            // here. A bare `end > start` is a bool over exactly the relation
            // `SpanFault` splits into `NoExtent` and `Inverted`, so testing it
            // by hand both re-implements the constructor and throws away which
            // of the two happened, leaving this path's counters incomparable
            // with the FA path's for the same engine failure.
            (Ok(start), Ok(end)) => match WordSpan::measured(start, end) {
                Ok(span) => accepted_tokens.push(ProjectedResponseToken {
                    timing: crate::chat_ops::fa::utr::AsrTimingToken {
                        text: token.text.clone(),
                        start_ms: span.start().at().get(),
                        end_ms: span.end().at().get(),
                    },
                    response_token_index: index,
                }),
                Err(fault) => {
                    let reason = match fault {
                        crate::chat_ops::fa::timing::SpanFault::NoExtent { .. } => {
                            UtrTokenRejectionReason::NoExtent
                        }
                        crate::chat_ops::fa::timing::SpanFault::Inverted { .. } => {
                            UtrTokenRejectionReason::InvertedSpan
                        }
                    };
                    rejections.push(UtrTokenRejection { index, reason });
                }
            },
            // Either end past the segment condemns the token: half of a span is
            // not a span, and keeping the surviving end would invent the other.
            (Err(fault), _) | (Ok(_), Err(fault)) => {
                let crate::chat_ops::fa::coordinates::OutsideWindow::BeyondWindowEnd {
                    exceeds_by,
                    ..
                } = fault;
                rejections.push(UtrTokenRejection {
                    index,
                    reason: UtrTokenRejectionReason::OutsideWindow {
                        overshoot_ms: exceeds_by.0,
                    },
                });
            }
        }
    }
    ProjectedRecognitionWindow {
        accepted_tokens,
        evidence: UtrRecognitionWindow::retaining(window, asr_response, rejections, engine),
    }
}

/// Prepare recovered tokens for the job's language: its script, once over
/// the whole run, and the lexical units both sides are matched in.
///
/// UTR matches ASR text against the transcript's OWN words, so a Cantonese
/// transcript (HK traditional) or a Taiwanese one (Taiwan traditional) and a
/// provider's simplified output would miss each other word for word. This
/// happens here, once, for every engine, through
/// [`PreparedUtrTokens::prepare`](crate::chat_ops::fa::utr::PreparedUtrTokens::prepare);
/// a normalization that changed the character count refuses rather than
/// re-cutting the tokens away from their timings.
fn normalize_utr_tokens(
    tokens: Vec<crate::chat_ops::fa::utr::AsrTimingToken>,
    lang: &LanguageCode3,
) -> Result<crate::chat_ops::fa::utr::PreparedUtrTokens, crate::error::ServerError> {
    crate::chat_ops::fa::utr::PreparedUtrTokens::prepare(tokens, lang).map_err(|refusal| {
        crate::error::ServerError::Validation(format!(
            "UTR could not normalize its tokens: {refusal}"
        ))
    })
}

#[cfg(test)]
mod utr_token_conversion_tests {
    use super::*;
    use crate::api::AudioPositionSeconds;
    use crate::chat_ops::fa::coordinates::{FileMs, Ms};
    use crate::transcribe::{AsrResponse, AsrToken};

    fn response(tokens: Vec<AsrToken>) -> AsrResponse {
        AsrResponse {
            seam_ambiguities: Vec::new(),
            tokens,
            lang: LanguageCode3::eng(),
            model: None,
            whisper_onsets: Vec::new(),
            source_monologues: None,
        }
    }

    /// Taiwanese provider tokens arrive simplified; UTR compares them with a
    /// traditional-script transcript, so they are converted, each token
    /// keeping its own interval. A language without a normalization is left
    /// exactly as recognized.
    /// Guards: UTR normalizes Traditional Chinese text without changing recognition intervals.
    /// Kind: transcript
    /// Not a type: Real provider token spelling and timing can change independently during normalization.
    /// State: Synthetic recognized tokens in Taiwanese and English language modes.
    /// Concurrency: The token populations are owned and transformation is pure.
    #[test]
    fn utr_tokens_take_the_transcript_script_and_keep_their_timing() {
        let timed = |text: &str, start_ms: u64| crate::chat_ops::fa::utr::AsrTimingToken {
            text: text.to_owned(),
            start_ms,
            end_ms: start_ms + 100,
        };
        let nan = LanguageCode3::try_new("nan").expect("nan is a language code");
        let converted = normalize_utr_tokens(vec![timed("这个", 0), timed("来", 200)], &nan)
            .expect("conversion preserves character counts");
        let summary: Vec<_> = converted
            .tokens()
            .iter()
            .map(|t| (t.text.as_str(), t.start_ms, t.end_ms))
            .collect();
        assert_eq!(summary, [("這個", 0, 100), ("來", 200, 300)]);

        let untouched = normalize_utr_tokens(vec![timed("这个", 0)], &LanguageCode3::eng())
            .expect("no normalization to refuse");
        assert_eq!(untouched.tokens()[0].text, "这个");
    }

    fn token(text: &str, start_s: Option<f64>, end_s: Option<f64>) -> AsrToken {
        AsrToken {
            text: text.to_owned(),
            start_s: start_s.map(|s| AudioPositionSeconds::try_from(s).expect("fixture position")),
            end_s: end_s.map(|s| AudioPositionSeconds::try_from(s).expect("fixture position")),
            speaker: None,
            confidence: None,
        }
    }

    /// The distinction this type exists for.
    ///
    /// Both discards used to produce a shorter vector and nothing else, so an
    /// engine reporting no word timings and an engine whose timings collapsed
    /// were indistinguishable at the call site: each left UTR with nothing to
    /// inject and no way to say which had happened.
    /// A recording long enough that the windows below sit comfortably inside
    /// it, so these tests exercise conversion rather than containment.
    fn wide_window(start_ms: u64, end_ms: u64) -> (Recording, FaWindow) {
        let recording = Recording::of_duration(Ms(600_000)).expect("non-zero");
        let window = FaWindow::within(&recording, FileMs::new(start_ms), FileMs::new(end_ms))
            .expect("window inside the recording");
        (recording, window)
    }

    fn test_engine() -> EngineId {
        EngineId::new("test-asr")
    }

    /// Guards: Missing, degenerate and inverted recognition spans retain distinct evidence reasons.
    /// Kind: wire
    /// Not a type: Provider token coordinates can omit ends or disagree in several distinct ways.
    /// State: Synthetic recognized token list and exact retained JSON reasons.
    /// Concurrency: No external provider is called.
    #[test]
    fn untimed_and_degenerate_discards_are_counted_apart() {
        let (_rec, window) = wide_window(0, 60_000);
        let converted = asr_response_to_utr_tokens(
            response(vec![
                token("kept", Some(1.0), Some(1.5)),
                token("no start", None, Some(2.0)),
                token("no end", Some(2.0), None),
                token("empty span", Some(3.0), Some(3.0)),
                token("inverted", Some(5.0), Some(4.0)),
            ]),
            window,
            &test_engine(),
        );

        assert_eq!(converted.accepted_tokens.len(), 1);
        assert_eq!(converted.accepted_tokens[0].timing.text, "kept");
        let (untimed, rejected) = converted.summary();
        assert_eq!(untimed, 2);
        // These two were one counter (`dropped_degenerate == 2`) until
        // 2026-08-15, when this path started building spans through
        // `WordSpan::measured` instead of testing `end > start` by hand. The
        // expectation changed because the CONFLATION was the defect: an empty
        // span is a model that found nothing, an inverted one is a model whose
        // two answers contradict each other, and the FA path had always kept
        // them apart. One number for both made the two paths' logs
        // incomparable for the same engine failure.
        assert_eq!(rejected.no_extent, 1);
        assert_eq!(rejected.inverted, 1);
        assert_eq!(rejected.outside_window, 0);
        let evidence = serde_json::to_value(converted.evidence).unwrap();
        assert_eq!(evidence["response"]["tokens"][1]["text"], "no start");
        assert_eq!(evidence["response"]["tokens"][3]["text"], "empty span");
        assert_eq!(evidence["rejections"][0]["index"], 1);
        assert_eq!(evidence["rejections"][0]["reason"]["kind"], "untimed");
        assert_eq!(evidence["rejections"][2]["index"], 3);
        assert_eq!(evidence["rejections"][2]["reason"]["kind"], "no_extent");
        assert_eq!(evidence["rejections"][3]["index"], 4);
        assert_eq!(
            evidence["rejections"][3]["reason"]["kind"],
            "inverted_interval"
        );
    }

    /// A token whose ends lie past the admissible range (an epoch timestamp
    /// in seconds) is refused as an interval and counted as inadmissible. Its
    /// ends used to saturate into millisecond counts and be counted as a
    /// report outside the window.
    /// Guards: Epoch-like token positions refuse before classification as window overshoot.
    /// Kind: wire
    /// Not a type: A provider can report locally parseable seconds that exceed the interval domain.
    /// State: Synthetic coordinate reports and a measured test window.
    /// Concurrency: Each value is local to the test.
    #[test]
    fn a_token_past_the_admissible_range_is_inadmissible() {
        let (_rec, window) = wide_window(0, 60_000);
        let epoch = 1_700_000_000.0;
        let converted = asr_response_to_utr_tokens(
            response(vec![
                token("kept", Some(1.0), Some(1.5)),
                token("epoch", Some(epoch), Some(epoch + 0.5)),
            ]),
            window,
            &test_engine(),
        );
        assert_eq!(converted.accepted_tokens.len(), 1);
        let (_, rejected) = converted.summary();
        assert_eq!(rejected.inadmissible, 1);
        assert_eq!(rejected.outside_window, 0);
    }

    /// Guards: Clean window-relative tokens offset both ends and report no losses.
    /// Kind: wire
    /// Not a type: Valid provider token spans still require coordinate conversion and honest loss counters.
    /// State: Two raw tokens over a nonzero-start window.
    /// Concurrency: Pure projection from test-owned coordinates.
    #[test]
    fn a_clean_response_reports_no_losses() {
        let (_rec, window) = wide_window(10_000, 70_000);
        let converted = asr_response_to_utr_tokens(
            response(vec![
                token("one", Some(0.0), Some(0.5)),
                token("two", Some(0.5), Some(1.0)),
            ]),
            window,
            &test_engine(),
        );
        assert_eq!(converted.accepted_tokens.len(), 2);
        assert_eq!(
            (
                converted.accepted_tokens[0].timing.start_ms,
                converted.accepted_tokens[0].timing.end_ms
            ),
            (10_000, 10_500)
        );
        assert_eq!(
            (
                converted.accepted_tokens[1].timing.start_ms,
                converted.accepted_tokens[1].timing.end_ms
            ),
            (10_500, 11_000)
        );
        let (untimed, rejected) = converted.summary();
        assert_eq!(untimed, 0);
        assert_eq!(rejected.no_extent, 0);
        assert_eq!(rejected.outside_window, 0);
    }

    /// The defect this signature change exists to prevent.
    ///
    /// UTR extracts a physical audio slice and asks an engine about it. An
    /// engine that loses alignment on a short slice reports positions past the
    /// end of the audio it was handed; the old signature took a bare offset,
    /// added it, checked only that end exceeded start, and wrote the result
    /// out. That is how six of 226 screened sessions came to carry timings up
    /// to 28.2 seconds past the end of their own media.
    ///
    /// The numbers here are the real ones: a 4.803 second window at the very
    /// end of a 1259.968 second recording, and an engine reporting 33.02
    /// seconds into it.
    /// Guards: An overshooting recognition cannot be offset into the transcript.
    /// Kind: wire
    /// Not a type: A real engine may return plausible offsets beyond the particular extracted segment.
    /// State: Exact failing final-window coordinates and valid observations from another span.
    /// Concurrency: Each recorded token retains its test window.
    #[test]
    fn a_token_past_the_end_of_its_own_segment_is_refused_not_offset() {
        let recording = Recording::of_duration(Ms(1_259_968)).expect("non-zero");
        let window = FaWindow::within(&recording, FileMs::new(1_255_165), FileMs::new(1_259_968))
            .expect("window inside the recording");

        let converted = asr_response_to_utr_tokens(
            response(vec![
                token("real", Some(1.0), Some(2.0)),
                token("hallucinated", Some(33.02), Some(33.5)),
            ]),
            window,
            &test_engine(),
        );

        // The plausible token survives; the impossible one is discarded and
        // COUNTED, rather than being written out as a measurement.
        assert_eq!(converted.accepted_tokens.len(), 1);
        assert_eq!(converted.accepted_tokens[0].timing.text, "real");
        let (_, rejected) = converted.summary();
        assert_eq!(rejected.outside_window, 1);
        assert_eq!(rejected.worst_overshoot, Ms(28_217));

        // The property that actually matters, stated directly: nothing this
        // conversion emits can name a moment the recording does not contain.
        for kept in &converted.accepted_tokens {
            assert!(kept.timing.end_ms <= recording.duration().get());
        }
    }
}

#[cfg(test)]
mod utr_evidence_cache_tests {
    use super::*;
    use crate::cache::UtteranceCache;
    use crate::chat_ops::CacheKey;
    use crate::error::ServerError;
    use crate::revai::{
        AuthorizedRevEvidenceRun, RevAsrEvidenceInference, RevAsrEvidenceRequest,
        RevAsrModelRevision,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Guards: Local UTR can choose a short file's bounded gap even with
    /// mostly untimed text, and skips partial recognition when padding
    /// would cover all audio or a source run lacks a usable bound.
    /// Kind: policy
    /// Not a type: The source's actual bullet and overlap observations must
    /// be compared with each independently measured recording.
    /// State: Authored CHAT goes through the normal source and route owners.
    /// Concurrency: Inputs and measured geometry are test-owned.
    #[test]
    fn local_utr_admits_a_partial_schedule_by_recorded_audio_coverage() {
        use crate::chat_ops::fa::coordinates::Ms;
        use talkbank_parser::TreeSitterParser;
        use talkbank_parser_tests::test_error::ParseProductTestExt;

        let engine = UtrEngine::Whisper;
        let recognizer = UtrRecognizer::new(
            &engine,
            super::super::fa_pipeline::OriginalRecording::for_tests(Path::new("sample.wav")),
        );
        let plan = |utterances: &str, duration| {
            let chat = TreeSitterParser::new()
                .expect("parser")
                .parse_chat_file(&format!(
                    "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tSPK Speaker, INV Investigator\n\
                     @ID:\teng|test|SPK|||||Speaker|||\n@ID:\teng|test|INV|||||Investigator|||\n{utterances}@End\n"
                ))
                .expect_error_free()
                .into_document();
            recognizer.reach(
                &crate::chat_ops::fa::SourceBoundUtrInput::for_test(&chat),
                &Recording::of_duration(Ms(duration)).expect("recording"),
            )
        };
        let short = "*SPK:\tfirst . \u{15}0_14000\u{15}\n*SPK:\tmissing .\n\
                     *SPK:\tmore .\n*SPK:\talso .\n*SPK:\tlast . \u{15}26000_40000\u{15}\n";
        let PlannedReach::Windowed(WindowedUtrPlan::Local(windows)) = plan(short, 40_000) else {
            panic!("one bounded gap omits 27 seconds regardless of line counts");
        };
        let (first, rest) = windows.bounds();
        assert_eq!(
            (first.audio_start().get(), first.end().get()),
            (13_500, 26_500)
        );
        assert!(rest.is_empty());

        let full = "*SPK:\tfirst . \u{15}0_200\u{15}\n*SPK:\tsecond . \u{15}200_400\u{15}\n\
                    *SPK:\tmissing .\n*SPK:\tlast . \u{15}99700_100000\u{15}\n";
        assert!(matches!(plan(full, 100_000), PlannedReach::Whole));

        let overlap = short.replace("*SPK:\tmissing", "*INV:\t+< missing");
        assert!(matches!(plan(&overlap, 40_000), PlannedReach::Whole));

        let following_overlap = short.replace("*SPK:\tlast", "*INV:\t+< last");
        assert!(matches!(
            plan(&following_overlap, 40_000),
            PlannedReach::Whole
        ));

        let ca_overlap = short.replace("*SPK:\tmissing", "*INV:\t⌈missing⌉");
        assert!(matches!(plan(&ca_overlap, 40_000), PlannedReach::Whole));

        let bad_order = short.replace("26000_40000", "13700_40000");
        assert!(matches!(plan(&bad_order, 40_000), PlannedReach::Whole));
    }

    enum FullFallbackCase {
        DirectSuccess,
        DirectUnprobeable,
        PartialRetry(WiderCache),
        PreferWholeCache,
        CacheMiss,
        CacheMissUnwritableEvidence,
    }

    enum WiderCache {
        Absent,
        Available,
        Malformed,
    }

    async fn exercise_utr_cache_route(case: FullFallbackCase) {
        use crate::api::AudioPositionSeconds;
        use crate::chat_ops::fa::coordinates::FileMs;
        use crate::engine_reports::FaCacheNamespace;
        use crate::pipeline::PipelineServices;
        use crate::types::engines::FaEngineName;
        use crate::worker::pool::{GpuModelPlan, PoolConfig, WorkerPool};
        use talkbank_parser::TreeSitterParser;
        use talkbank_parser_tests::test_error::ParseProductTestExt;

        let directory = tempfile::tempdir().unwrap();
        let audio_path = directory.path().join("recording.mp3");
        crate::media::probe::fixtures::write_unpadded_cbr_mp3(&audio_path);
        let measured = crate::ensure_wav::MeasuredAudio::probe_fixture(&audio_path).await;
        let duration = measured.duration().expect("fixture has a proven duration");
        std::fs::remove_file(&audio_path).unwrap();
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tSPK Speaker\n\
                 @ID:\teng|test|SPK|||||Speaker|||\n@Media:\trecording, audio\n\
                 *SPK:\tone . \u{15}0_5000\u{15}\n\
                 *SPK:\thello .\n\
                 *SPK:\ttwo . \u{15}15000_20000\u{15}\n\
                 *SPK:\tworld .\n\
                 *SPK:\tthree . \u{15}40000_45000\u{15}\n@End\n";
        let recording = Recording::of_audio(duration);
        let windows = [
            FaWindow::within(&recording, FileMs::new(4500), FileMs::new(15500)).unwrap(),
            FaWindow::within(&recording, FileMs::new(19500), FileMs::new(40500)).unwrap(),
        ];
        let token = |text: &str, start: f64, end: f64| crate::transcribe::AsrToken {
            text: text.into(),
            start_s: Some(AudioPositionSeconds::try_from(start).unwrap()),
            end_s: Some(AudioPositionSeconds::try_from(end).unwrap()),
            speaker: None,
            confidence: None,
        };
        let response = |tokens| crate::transcribe::AsrResponse {
            tokens,
            lang: LanguageCode3::eng(),
            seam_ambiguities: Vec::new(),
            whisper_onsets: Vec::new(),
            source_monologues: None,
            model: None,
        };
        let mut partial = response(vec![
            token("hello", 0.6, 0.7),
            crate::transcribe::AsrToken {
                text: "untimed".into(),
                start_s: None,
                end_s: None,
                speaker: None,
                confidence: None,
            },
        ]);
        let model = crate::worker::asr_result_v2::test_fixtures::test_identity();
        if matches!(case, FullFallbackCase::PartialRetry(_)) {
            partial.model = Some(model.clone());
            // Its raw response order differs from the combined timing order.
            partial.tokens.push(token("aside", 0.05, 0.09));
        }
        let full = response(vec![token("hello", 6.0, 6.1), token("world", 25.0, 25.1)]);
        let cache = UtteranceCache::sqlite(Some(directory.path().join("cache")))
            .await
            .unwrap();
        let engine = UtrEngine::Whisper;
        let language = LanguageCode3::eng();
        let identity = crate::chat_ops::fa::RecordingIdentity::stable_for_tests();
        let UtrAsrCacheEligibility::Pinned(namespace) = test_eligibility(&engine) else {
            panic!("test requires pinned cache")
        };
        let first = windows[0];
        let segment_key = identity
            .utr_window_key(&engine, &first, &language)
            .into_current();
        let full_key = identity.utr_whole_key(&engine, &language).into_current();
        cache
            .put(
                segment_key.as_str(),
                tasks::UTR_ASR,
                &namespace,
                &serde_json::to_value(&partial).unwrap(),
            )
            .await
            .unwrap();
        let second_key = identity
            .utr_window_key(&engine, &windows[1], &language)
            .into_current();
        if matches!(case, FullFallbackCase::PartialRetry(_)) {
            cache
                .put(
                    second_key.as_str(),
                    tasks::UTR_ASR,
                    &namespace,
                    &serde_json::to_value(response(vec![token("irrelevant", 0.3, 0.4)])).unwrap(),
                )
                .await
                .unwrap();
        }
        if matches!(
            case,
            FullFallbackCase::PreferWholeCache | FullFallbackCase::DirectSuccess
        ) {
            cache
                .put(
                    full_key.as_str(),
                    tasks::UTR_ASR,
                    &namespace,
                    &serde_json::to_value(full).unwrap(),
                )
                .await
                .unwrap();
        }
        if matches!(case, FullFallbackCase::DirectUnprobeable) {
            cache
                .put(
                    full_key.as_str(),
                    tasks::UTR_ASR,
                    &namespace,
                    &serde_json::json!({"not": "an ASR response"}),
                )
                .await
                .unwrap();
        }
        let pool = WorkerPool::new(PoolConfig::for_tests());
        let fa_namespace = FaCacheNamespace::for_test("test-fa");
        let gpu = GpuModelPlan::alignment(FaEngineName::Wave2Vec, None);
        let debug_path = directory.path().join("debug");
        if matches!(case, FullFallbackCase::CacheMissUnwritableEvidence) {
            std::fs::write(&debug_path, b"not a directory").unwrap();
        }
        let dumper = DebugDumper::new(Some(&debug_path));
        let strategy = ResolvedUtrStrategy::Global;
        // Under a required cache a window miss is refused at lookup before extraction.
        // The whole-cache preference also exercises the ordinary cache policy,
        // where a missed window could otherwise reach extraction.
        let overrides =
            crate::params::CacheOverrides::from_common(&crate::options::CommonOptions {
                require_media_cache: !matches!(case, FullFallbackCase::PreferWholeCache),
                ..Default::default()
            })
            .unwrap();
        let failed_measurement;
        let prepared = if matches!(case, FullFallbackCase::DirectUnprobeable) {
            failed_measurement = crate::ensure_wav::MeasuredAudio::probe_fixture(&audio_path).await;
            crate::media::probe::fixtures::write_pcm_wav(&audio_path, 1);
            &failed_measurement
        } else {
            &measured
        };
        let context = UtrPassContext {
            pass: crate::api::UtrPass::Initial,
            recognition: UtrRecognition {
                recognizer: UtrRecognizer::new(
                    &engine,
                    super::super::fa_pipeline::OriginalRecording::for_tests(&audio_path),
                ),
                lang: &language,
                services: crate::fa::FaServices::for_tests(
                    PipelineServices::new(&pool, &cache),
                    &fa_namespace,
                    &gpu,
                )
                .utr(),
                audio: crate::params::AudioContext::new(prepared, &identity),
                cache_policy: crate::params::UtrCachePolicies::from_overrides(&overrides),
                filename: "sample.cha",
                dumper: &dumper,
            },
            aggregation_target: None,
            strategy: &strategy,
        };
        if let FullFallbackCase::PartialRetry(wider_cache) = case {
            use crate::runner::util::{FileStage, ProgressUpdate};

            let crate::fa::AlignRoute::NeedsAudio(alignment) = crate::fa::AlignRoute::decide(
                crate::fa::read_fa_source(chat_text).unwrap(),
                crate::fa::RealignmentRequest::NotRequested,
            ) else {
                panic!("the submitted transcript needs recording-backed alignment");
            };
            let alignment = alignment.bind_duration(context.recognition.audio.measured_recording());
            let plan = PreparedUtrPlan::prepare(
                &alignment.recovery_input().unwrap(),
                context.recognition.recognizer,
                context.recognition.audio,
                context.recognition.lang,
            )
            .unwrap();
            let (progress, mut updates) = tokio::sync::mpsc::unbounded_channel();
            let mut ready = alignment
                .recover_initial(&engine, async |source| {
                    plan.run(source, context, None, Some(&progress)).await
                })
                .await
                .unwrap();
            for current in [1, 2] {
                assert_eq!(
                    updates.try_recv().unwrap(),
                    ProgressUpdate::new(
                        FileStage::RecoveringUtteranceTiming,
                        Some(current),
                        Some(2)
                    )
                );
            }
            assert_eq!(
                updates.try_recv().unwrap(),
                ProgressUpdate::new(FileStage::RecoveringUtteranceTiming, None, None)
            );
            assert!(updates.try_recv().is_err());

            let regional = matches!(wider_cache, WiderCache::Available);
            if matches!(wider_cache, WiderCache::Malformed) {
                let wider =
                    FaWindow::within(&recording, FileMs::new(15_500), FileMs::new(45_000)).unwrap();
                let wider_key = identity
                    .utr_window_key(&engine, &wider, &language)
                    .into_current();
                cache
                    .put(
                        wider_key.as_str(),
                        tasks::UTR_ASR,
                        &namespace,
                        &serde_json::json!({"not": "an ASR response"}),
                    )
                    .await
                    .unwrap();
            }
            if regional {
                partial.tokens[0].confidence = Some(0.9);
                cache
                    .put(
                        segment_key.as_str(),
                        tasks::UTR_ASR,
                        &namespace,
                        &serde_json::to_value(&partial).unwrap(),
                    )
                    .await
                    .unwrap();
            }
            let retry_start = if regional { 15_500 } else { 19_500 };
            let retry_end = if regional { 45_000 } else { 40_500 };
            let (world_start, world_end) = if regional { (9.5, 9.6) } else { (0.5, 0.6) };
            let retry_window =
                FaWindow::within(&recording, FileMs::new(retry_start), FileMs::new(retry_end))
                    .unwrap();
            let retry_key = identity
                .utr_window_key(&engine, &retry_window, &language)
                .into_current();
            let mut corrected = response(vec![
                crate::transcribe::AsrToken {
                    text: "untimed replacement prefix".into(),
                    start_s: None,
                    end_s: None,
                    speaker: None,
                    confidence: None,
                },
                token("world", world_start, world_end),
            ]);
            corrected.model = Some(model);
            cache
                .put(
                    retry_key.as_str(),
                    tasks::UTR_ASR,
                    &namespace,
                    &serde_json::to_value(corrected).unwrap(),
                )
                .await
                .unwrap();
            let fallback = UtrPassContext {
                pass: crate::api::UtrPass::Fallback,
                ..context
            };
            ready
                .fallback()
                .expect("the unmatched word grants one fallback")
                .run(async |_, source, prior| plan.run(source, fallback, prior, None).await)
                .await
                .unwrap();

            let history = ready.recovery_report();
            dumper.dump_utr_evidence("sample.cha", history).unwrap();
            let artifact: serde_json::Value = serde_json::from_slice(
                &std::fs::read(debug_path.join("sample_utr_evidence.json")).unwrap(),
            )
            .unwrap();
            let [initial, retried] = artifact["completed_passes"].as_array().unwrap().as_slice()
            else {
                panic!("both passes must be retained separately");
            };
            assert_eq!(artifact["schema_version"], 3);
            if regional {
                assert_eq!(
                    retried["inputs"]["region_retry"]["replaced_response_index"],
                    1
                );
                assert_eq!(retried["inputs"]["remaining"][0]["end_ms"], retry_end);
                assert!(
                    initial["inputs"]["first"]["response"]["tokens"][0]["confidence"].is_null()
                );
                assert_eq!(
                    retried["inputs"]["first"]["response"]["tokens"][0]["confidence"],
                    0.9
                );
            } else {
                assert!(retried["inputs"].get("region_retry").is_none());
                assert_eq!(initial["inputs"]["first"], retried["inputs"]["first"]);
            }
            for pass in [initial, retried] {
                assert_eq!(pass["engine"], "whisper_utr");
                assert_eq!(pass["result"]["alignment"]["strategy"], "global");
                let inputs = &pass["inputs"];
                assert_eq!(inputs["kind"], "observed");
                assert_eq!(inputs["route"]["kind"], "partial");
                assert_eq!(inputs["first"]["start_ms"], windows[0].audio_start().get());
                assert_eq!(inputs["first"]["response"]["tokens"][0]["text"], "hello");
                assert_eq!(inputs["first"]["rejections"][0]["index"], 1);
                assert_eq!(
                    inputs["first"]["rejections"][0]["reason"]["kind"],
                    "untimed"
                );
                assert_eq!(pass["tokens"][0]["text"], "aside");
                assert_eq!(pass["tokens"][1]["text"], "hello");
            }
            assert_eq!(initial["pass"], "initial");
            assert_eq!(retried["pass"], "fallback");
            assert_eq!(initial["inputs"]["remaining"][0]["start_ms"], 19_500);
            assert_eq!(retried["inputs"]["remaining"][0]["start_ms"], retry_start);
            let hello_proposal = |pass: &serde_json::Value| {
                pass["result"]["alignment"]["plan"]["utterances"][1]["proposal"].clone()
            };
            assert_eq!(hello_proposal(initial)["start_ms"], 5_100);
            assert_eq!(hello_proposal(initial), hello_proposal(retried));
            assert_eq!(initial["models"]["status"], "unreported");
            assert_eq!(retried["models"]["status"], "reported");
            let published_producer = ready.recovery_report().completed().unwrap();
            assert_eq!(
                serde_json::to_value(published_producer.models()).unwrap(),
                retried["models"]
            );
            assert_eq!(initial["tokens"][2]["text"], "irrelevant");
            assert_eq!(retried["tokens"][2]["text"], "world");
            for (pass, raw_word_index) in [(initial, 0), (retried, 1)] {
                assert_eq!(
                    pass["inputs"]["token_sources"],
                    serde_json::json!([
                        {"response_index": 0, "response_token_index": 2},
                        {"response_index": 0, "response_token_index": 0},
                        {"response_index": 1, "response_token_index": raw_word_index}
                    ])
                );
            }
            let matched = &retried["result"]["alignment"]["plan"]["utterances"][3]["admitted_matches"]
                ["first"];
            assert_eq!(matched["chat_text"], "world");
            let token_index = matched["token"]["token_index"].as_u64().unwrap() as usize;
            let input = &retried["inputs"];
            let source = &input["token_sources"][token_index];
            let response_index = source["response_index"].as_u64().unwrap() as usize;
            let response_token_index = source["response_token_index"].as_u64().unwrap() as usize;
            assert_eq!(
                input["remaining"][response_index - 1]["response"]["tokens"][response_token_index]
                    ["text"],
                "world"
            );
            assert_eq!(
                retried["tokens"][2]["start_ms"],
                if regional { 25_000 } else { 20_000 }
            );
            assert_eq!(retried["result"]["unmatched"], 0);

            let not_directory = directory.path().join("not-directory");
            std::fs::write(&not_directory, b"file occupying destination").unwrap();
            let blocked = DebugDumper::new(Some(&not_directory));
            assert!(blocked.dump_utr_evidence("sample.cha", history).is_err());
            return;
        }
        if matches!(case, FullFallbackCase::PreferWholeCache) {
            let crate::fa::AlignRoute::NeedsAudio(alignment) = crate::fa::AlignRoute::decide(
                crate::fa::read_fa_source(chat_text).unwrap(),
                crate::fa::RealignmentRequest::NotRequested,
            ) else {
                panic!("the untimed transcript requires the recording route");
            };
            let ready = alignment
                .bind_duration(context.recognition.audio.measured_recording())
                .recover_initial(&engine, async |source| {
                    let plan = PreparedUtrPlan::prepare(
                        source,
                        context.recognition.recognizer,
                        context.recognition.audio,
                        context.recognition.lang,
                    )
                    .map_err(ServerError::RecordingDuration)?;
                    assert!(matches!(
                        plan.reach,
                        PlannedReach::Windowed(WindowedUtrPlan::Local(_))
                    ));
                    plan.run(source, context, None, None).await
                })
                .await
                .unwrap();
            dumper
                .dump_utr_evidence("sample.cha", ready.recovery_report())
                .unwrap();
            let artifact: serde_json::Value = serde_json::from_slice(
                &std::fs::read(debug_path.join("sample_utr_evidence.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(artifact["schema_version"], 3);
            let pass = &artifact["completed_passes"][0];
            let route = &pass["inputs"]["route"];
            assert_eq!(route["kind"], "full");
            assert_eq!(pass["inputs"]["remaining"], serde_json::json!([]));
            let tokens = pass["tokens"].as_array().unwrap();
            assert_eq!(tokens.len(), 2);
            assert_eq!(tokens[0]["start_ms"], 6000);
            assert_eq!(tokens[1]["text"], "world");
            return;
        }
        let chat_text = if matches!(case, FullFallbackCase::DirectSuccess) {
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tSPK Speaker\n\
                     @ID:\teng|test|SPK|||||Speaker|||\n@Media:\trecording, audio\n\
                     *SPK:\thello .\n*SPK:\tworld .\n@End\n"
        } else {
            chat_text
        };
        let chat = TreeSitterParser::new()
            .unwrap()
            .parse_chat_file(chat_text)
            .expect_error_free()
            .into_document();
        let source = crate::chat_ops::fa::SourceBoundUtrInput::for_test(&chat);
        let plan = PreparedUtrPlan::prepare(
            &source,
            context.recognition.recognizer,
            context.recognition.audio,
            context.recognition.lang,
        );
        if matches!(case, FullFallbackCase::DirectUnprobeable) {
            let Err(crate::error::RecordingDurationError(replayed)) = plan else {
                panic!("the retained failure must reach UTR before any cache lookup");
            };
            assert!(std::sync::Arc::ptr_eq(
                &replayed,
                prepared.duration().unwrap_err()
            ));
            return;
        }
        let plan = plan.expect("the recording can be planned");
        if matches!(case, FullFallbackCase::DirectSuccess) {
            let other = crate::chat_ops::fa::SourceBoundUtrInput::for_test(&chat);
            let result = plan.run(&other, context, None, None).await;
            assert!(matches!(
                result,
                Err(crate::error::ServerError::AlignmentSourceBinding(
                    crate::error::AlignmentSourceBindingFailure::UtrPlanFromDifferentInput
                ))
            ));
        }
        let result = plan.run(&source, context, None, None).await;
        if matches!(case, FullFallbackCase::CacheMissUnwritableEvidence) {
            let Err(ServerError::UtrEvidenceRetention(failure)) = result else {
                panic!("requested evidence failure must be fatal")
            };
            let text = failure.to_string();
            assert!(text.contains("no cached recognition of this recording"));
            assert!(text.contains("could not retain failed UTR evidence"));
            return;
        }
        if matches!(case, FullFallbackCase::CacheMiss) {
            let Err(ServerError::RequiredEvidenceUnavailable(
                crate::error::MissingRequiredEvidence::UtrAsr(missing),
            )) = result
            else {
                panic!("expected original cache-only failure")
            };
            // The refusal names the whole-recording key the full route looked
            // up, not the window key the abandoned partial pass missed.
            assert_eq!(missing.cache_key(), &full_key);
            assert_eq!(missing.absence(), crate::error::UtrAsrAbsence::NotStored);
            let cause = missing.to_string();
            let artifact: serde_json::Value = serde_json::from_slice(
                &std::fs::read(debug_path.join("sample_utr_initial_failed_evidence.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(artifact["failure_category"], "evidence_unavailable");
            assert!(artifact["failure"].as_str().unwrap().contains(&cause));
            let partial = &artifact["abandoned_partial"];
            // Refused at the lookup, before any window is cut.
            assert_eq!(partial["reason"]["kind"], "required_cache_miss");
            assert_eq!(partial["reason"]["missing"]["absence"], "not_stored");
            let retained = &partial["completed_windows"][0];
            assert_eq!(retained["accepted_tokens"][0]["text"], "hello");
            assert_eq!(retained["accepted_tokens"][0]["response_token_index"], 0);
            let evidence = &retained["evidence"];
            assert_eq!(evidence["response"]["tokens"][1]["text"], "untimed");
            assert_eq!(evidence["rejections"][0]["index"], 1);
            assert_eq!(evidence["rejections"][0]["reason"]["kind"], "untimed");
            return;
        }
        let completed = result.expect("full recovery");
        let (observation, _, inputs) = completed.into_parts();
        let evidence = serde_json::to_value(inputs).unwrap();
        assert_eq!(evidence["route"]["kind"], "full");
        assert_eq!(
            evidence["token_sources"],
            serde_json::json!([
                {"response_index": 0, "response_token_index": 0},
                {"response_index": 0, "response_token_index": 1}
            ])
        );
        assert_eq!(evidence["first"]["start_ms"], 0);
        assert_eq!(
            evidence["first"]["end_ms"],
            Recording::of_audio(duration).duration().get()
        );
        assert_eq!(evidence["first"]["response"]["tokens"][0]["text"], "hello");
        assert_eq!(evidence["first"]["response"]["tokens"][1]["text"], "world");
        assert_eq!(observation.tokens().tokens()[0].start_ms, 6000);
        assert_eq!(evidence["remaining"], serde_json::json!([]));
    }

    /// Guards: The full plan refuses another source with identical CHAT.
    /// A cache hit retains the response and window used by the projection.
    /// Kind: journey
    /// Not a type: A saved response's extent and correspondence with
    /// independently admitted source evidence must hold at the cache boundary.
    /// State: Private cache, measured synthetic media and admitted full-route CHAT.
    /// Concurrency: All files and cache operations belong to the case.
    #[tokio::test]
    async fn full_cached_request_owns_its_response_and_recording_window() {
        exercise_utr_cache_route(FullFallbackCase::DirectSuccess).await;
    }

    /// Guards: Full UTR returns the original duration refusal before consulting cache even after media appears.
    /// Kind: contract
    /// Not a type: A real filesystem repair can make a second probe succeed while the already prepared attempt failed.
    /// State: A retained failed probe, replacement WAV and a private UTR context.
    /// Concurrency: Replacement comes before UTR; error identity must still be shared.
    #[tokio::test]
    async fn full_request_requires_recording_before_reading_cache() {
        exercise_utr_cache_route(FullFallbackCase::DirectUnprobeable).await;
    }

    /// Guards: Retry observes current cache rows. A wider regional cache hit
    /// replaces just its request, preserves the neighbouring proposal, and
    /// retains raw token ancestry through rejection and sorting.
    /// Kind: journey
    /// Not a type: SQLite rows can change between the two authorized passes, and
    /// returned provider times may be out of order and raw token positions can shift.
    /// State: Measured fixture audio, authored CHAT, private SQLite rows, a progress receiver and the real sidecar writer.
    /// Concurrency: The first pass finishes before the case replaces the second row.
    #[tokio::test]
    async fn partial_attempts_read_current_rows_for_the_same_admitted_requests() {
        for wider in [
            WiderCache::Absent,
            WiderCache::Malformed,
            WiderCache::Available,
        ] {
            exercise_utr_cache_route(FullFallbackCase::PartialRetry(wider)).await;
        }
    }

    /// Guards: A cached whole Whisper response bypasses planned window work
    /// and reaches the sidecar as whole-recording evidence.
    /// Kind: journey
    /// Not a type: Independently cached responses can exist for both spans;
    /// their actual contents and published route must agree.
    /// State: A measured and removed recording, private whole and partial rows,
    /// and actual admission and sidecar writing.
    /// Concurrency: The case owns the cache, audio lifetime and sidecar.
    #[tokio::test]
    async fn cached_whole_whisper_evidence_bypasses_the_window_schedule() {
        exercise_utr_cache_route(FullFallbackCase::PreferWholeCache).await;
    }

    /// Guards: Failed full fallback preserves partial evidence or identifies a genuine write refusal.
    /// Kind: journey
    /// Not a type: The persistence adapter can fail while reporting an independently failed fallback.
    /// State: Private cache fixture and alternate writable/unwritable evidence paths.
    /// Concurrency: One test controls both transitions and their directories.
    #[tokio::test]
    async fn failed_full_fallback_retains_partial_evidence_or_reports_write_failure() {
        exercise_utr_cache_route(FullFallbackCase::CacheMiss).await;
        exercise_utr_cache_route(FullFallbackCase::CacheMissUnwritableEvidence).await;
    }

    struct CountingRevService {
        calls: AtomicUsize,
    }

    struct UnavailableRevService;

    #[async_trait::async_trait]
    impl RevAsrEvidenceInference for UnavailableRevService {
        async fn infer(
            &self,
            _: AuthorizedRevEvidenceRun,
        ) -> Result<crate::revai::RevAsrInferenceOutcome, ServerError> {
            Err(ServerError::Worker(
                crate::worker::error::WorkerError::WorkerResponse(
                    "controlled provider unavailable".into(),
                ),
            ))
        }
    }

    /// Real evidence resolution and the admitted-document recovery transition,
    /// with a controlled failing provider rather than a paid network call.
    /// Guards: Unavailable ASR provider preserves admitted source and records its actual failure.
    /// Kind: contract
    /// Not a type: A provider can refuse after media and source admission and must preserve that boundary result.
    /// State: Local synthetic audio, explicit provider failure double and private cache.
    /// Concurrency: The injected provider cannot make a paid request.
    #[tokio::test]
    async fn unavailable_provider_retains_admitted_document_and_records_the_cause() {
        let temp = tempfile::tempdir().unwrap();
        let audio = temp.path().join("audio.wav");
        crate::media::probe::fixtures::write_pcm_wav_deciseconds(&audio, 0, 10);
        let measured = super::super::fa_pipeline::ResolvedMedia::for_tests(audio.clone()).await;
        let cache = UtteranceCache::sqlite(Some(temp.path().join("cache")))
            .await
            .unwrap();
        let request = RevAsrEvidenceRequest::from_audio(
            &audio,
            &crate::types::revai_language::RevLanguage::admit(
                &crate::api::AsrLanguageRequest::One(LanguageCode3::eng()),
            )
            .unwrap(),
            crate::transcribe::SpeakerCount::Known(std::num::NonZeroU8::MIN),
            &RevAsrModelRevision::current(),
        )
        .await
        .unwrap();
        let model = crate::fa::read_fa_source(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n@ID:\teng|test|PAR|||||Participant|||\n@Media:\taudio, audio\n*PAR:\thello . \u{15}100_400\u{15}\n*PAR:\tgoodbye .\n@End\n"
        ).unwrap();
        let before = model
            .document()
            .unvalidated_text()
            .into_unvalidated_string();
        let crate::fa::AlignRoute::NeedsAudio(alignment) =
            crate::fa::AlignRoute::decide(model, crate::fa::RealignmentRequest::NotRequested)
        else {
            panic!("the source needs recording-backed alignment");
        };
        let dumper = DebugDumper::new(None);
        let mut ready = alignment
            .bind_duration(measured.context().measured_recording())
            .recover_initial(&UtrEngine::RevAi, async |_| {
                resolve_rev_utr_asr_response(
                    &request,
                    &cache,
                    CachePolicy::UseCache,
                    &UnavailableRevService,
                    &dumper,
                    "sample.cha",
                )
                .await
                .map(|_| panic!("the controlled provider cannot return timing"))
            })
            .await
            .unwrap();
        assert_eq!(
            ready
                .document()
                .unvalidated_text()
                .into_unvalidated_string(),
            before
        );
        assert!(ready.fallback().is_some());
        let report = ready.recovery_report();
        assert!(
            report
                .completed()
                .map(crate::provenance::UtrProducer::engine)
                .is_none()
        );
        assert!(matches!(
            &report.shortfalls()[..],
            [crate::api::OutputShortfallRecord::UtrUnavailable {
                pass: crate::api::UtrPass::Initial,
                category: crate::scheduling::FailureCategory::ProviderTransient,
                ..
            }]
        ));
    }

    #[async_trait::async_trait]
    impl RevAsrEvidenceInference for CountingRevService {
        async fn infer(
            &self,
            _run: AuthorizedRevEvidenceRun,
        ) -> Result<crate::revai::RevAsrInferenceOutcome, ServerError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(crate::revai::RevAsrInferenceOutcome::Fetched(
                FetchedRevAsrEvidence {
                    transcript_evidence:
                        crate::revai::RevTranscriptEvidence::from_legacy_transcript(
                            serde_json::from_str(
                                r#"{
                        "monologues": [{
                            "speaker": 0,
                            "elements": [{
                                "type": "text",
                                "value": "hello",
                                "ts": 0.1,
                                "end_ts": 0.5,
                                "confidence": 0.9
                            }]
                        }]
                    }"#,
                            )
                            .expect("valid Rev transcript"),
                        ),
                    resolved_language: crate::api::TranscriptLanguage::One(LanguageCode3::eng()),
                },
            ))
        }
    }

    /// Guards: Rev.AI UTR replay uses persisted raw evidence without a second provider call.
    /// Kind: journey
    /// Not a type: A later cache hit can still invoke the provider if the actual evidence handoff loses identity.
    /// State: Private cache, paid-effect counting double and exact retained raw response.
    /// Concurrency: The two calls share only case-owned cache storage and counter.
    #[tokio::test]
    async fn rev_utr_replays_raw_evidence_without_a_second_paid_call() {
        let tempdir = tempfile::tempdir().expect("tempdir");
        let audio = tempdir.path().join("audio.wav");
        crate::media::probe::fixtures::write_pcm_wav(&audio, 0);
        let cache_dir = tempdir.path().join("cache");
        let cache = UtteranceCache::sqlite(Some(cache_dir.clone()))
            .await
            .expect("cache");
        let request = RevAsrEvidenceRequest::from_audio(
            &audio,
            &crate::types::revai_language::RevLanguage::admit(
                &crate::api::AsrLanguageRequest::One(LanguageCode3::eng()),
            )
            .expect("Rev.AI recognizes English"),
            crate::transcribe::SpeakerCount::Known(std::num::NonZeroU8::MIN),
            &RevAsrModelRevision::current(),
        )
        .await
        .expect("request");
        let service = CountingRevService {
            calls: AtomicUsize::new(0),
        };
        let debug_dir = tempdir.path().join("debug");
        let dumper = DebugDumper::new(Some(&debug_dir));
        let evidence_identity = rev_utr_evidence_identity("sample.cha", request.cache_key());

        let cold = resolve_rev_utr_asr_response(
            &request,
            &cache,
            CachePolicy::UseCache,
            &service,
            &dumper,
            &evidence_identity,
        )
        .await
        .expect("cold resolution");
        drop(cache);

        let reopened = UtteranceCache::sqlite(Some(cache_dir))
            .await
            .expect("reopen");
        let warm = resolve_rev_utr_asr_response(
            &request,
            &reopened,
            CachePolicy::UseCache,
            &service,
            &dumper,
            &evidence_identity,
        )
        .await
        .expect("warm resolution");

        assert_eq!(
            serde_json::to_value(cold).expect("cold JSON"),
            serde_json::to_value(warm).expect("warm JSON")
        );
        assert_eq!(service.calls.load(Ordering::SeqCst), 1);
        let trace_paths: Vec<_> = std::fs::read_dir(&debug_dir)
            .expect("read debug dir")
            .map(|entry| entry.expect("debug entry").path())
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.ends_with("_rev_evidence.json"))
            })
            .collect();
        assert_eq!(trace_paths.len(), 1);
        let trace: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&trace_paths[0]).expect("read trace"))
                .expect("parse trace");
        assert_eq!(trace["cache_outcome"], "replayed");
        assert_eq!(
            trace["projection_revision"],
            "rev-transcript-to-utr-asr-response-v1"
        );
    }

    /// Guards: Required cold ASR evidence refuses without authorizing a provider effect.
    /// Kind: contract
    /// Not a type: A real cache may have no evidence for an otherwise admitted ASR request.
    /// State: Private SQLite cache, synthetic media and refusing provider double.
    /// Concurrency: All mutable account-free state belongs to the test.
    #[tokio::test]
    async fn task_scoped_required_asr_cold_miss_never_calls_provider() {
        let root = tempfile::tempdir().unwrap();
        let audio = root.path().join("audio.wav");
        crate::media::probe::fixtures::write_pcm_wav(&audio, 0);
        let request = RevAsrEvidenceRequest::from_audio(
            &audio,
            &crate::types::revai_language::RevLanguage::admit(
                &crate::api::AsrLanguageRequest::One(LanguageCode3::eng()),
            )
            .unwrap(),
            crate::transcribe::SpeakerCount::Known(std::num::NonZeroU8::MIN),
            &RevAsrModelRevision::current(),
        )
        .await
        .unwrap();
        let overrides =
            crate::params::CacheOverrides::from_common(&crate::options::CommonOptions {
                require_media_cache_tasks: vec!["utr_asr".into()],
                override_media_cache_tasks: vec!["forced_alignment".into()],
                ..Default::default()
            })
            .unwrap();
        let policies = crate::params::UtrCachePolicies::from_overrides(&overrides);
        let cache = UtteranceCache::sqlite(Some(root.path().join("cache")))
            .await
            .unwrap();
        let service = CountingRevService {
            calls: AtomicUsize::new(0),
        };
        let dumper = DebugDumper::new(None);
        let result = resolve_rev_utr_asr_response(
            &request,
            &cache,
            policies.rev_evidence(),
            &service,
            &dumper,
            "synthetic",
        )
        .await;
        assert!(result.is_err());
        assert_eq!(service.calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            overrides.policy_for(crate::chat_ops::CacheTaskName::ForcedAlignment),
            CachePolicy::SkipCache
        );
    }

    /// The cache as a recording with a stable identity opens it.
    fn stable(cache: &UtteranceCache) -> crate::fa::RecordingCache<'_> {
        crate::fa::RecordingCache::for_recording(
            cache,
            &crate::chat_ops::fa::RecordingIdentity::stable_for_tests(),
        )
    }

    /// `key` as the current key of a recording with no earlier identity.
    fn keyed(key: &CacheKey) -> crate::chat_ops::fa::RecordingKey {
        crate::chat_ops::fa::RecordingIdentity::stable_for_tests().keys(|_| key.clone())
    }

    /// The cache eligibility one engine resolves for a test, which must be the
    /// pinned arm: every UTR engine's composition is fully pinned in this
    /// build, and a test that silently ran against `Floating` would exercise
    /// the no-cache path while claiming to test the cache.
    fn test_eligibility(engine: &UtrEngine) -> UtrAsrCacheEligibility {
        let lang = crate::api::LanguageCode3::eng();
        let models = crate::model_manifest::utr_pinned_models(
            engine,
            &lang,
            &crate::model_manifest::TencentEngineSetting::LARGE_MODEL_2,
        )
        .expect("a UTR engine resolves a pinned composition");
        let eligibility = UtrAsrCacheNamespace::for_pinned_plan(
            engine,
            &models,
            &crate::transcribe::SingleAsrLanguage::One(lang.clone()),
        )
        .expect("the engine can decode English");
        assert!(
            matches!(eligibility, UtrAsrCacheEligibility::Pinned(_)),
            "every UTR engine composition is fully pinned in this build"
        );
        eligibility
    }

    /// Guards: Corrupt derived UTR cache is a hard persistence error.
    /// Kind: wire
    /// Not a type: The stored JSON can fail decoding despite a valid cache key and declared type.
    /// State: A private SQLite database containing corrupt derived evidence.
    /// Concurrency: No other readers, writers or providers are active.
    #[tokio::test]
    async fn corrupt_derived_utr_cache_fails_closed() {
        let tempdir = tempfile::tempdir().expect("tempdir");
        let cache = UtteranceCache::sqlite(Some(tempdir.path().join("cache")))
            .await
            .expect("cache");
        let key = CacheKey::from_content("corrupt UTR cache test");
        let eligibility = test_eligibility(&UtrEngine::Whisper);
        // The seed write takes the namespace itself; the lookup under test
        // takes the eligibility. Binding the pinned arm here makes the two
        // halves provably the same namespace, which is what puts the corrupt
        // row where the read below will actually find it.
        let UtrAsrCacheEligibility::Pinned(namespace) = &eligibility else {
            panic!("every UTR engine composition is fully pinned in this build")
        };
        cache
            .put(
                key.as_str(),
                tasks::UTR_ASR,
                namespace,
                &serde_json::json!({"not": "an AsrResponse"}),
            )
            .await
            .expect("seed corrupt cache value");

        let error = lookup_utr_asr_cache(
            stable(&cache),
            keyed(&key),
            &eligibility,
            UtrCacheAccess::Use,
        )
        .await
        .expect_err("corrupt cache must not become an inference-authorizing miss");
        assert!(matches!(error, ServerError::Persistence(_)));
    }

    /// Two jobs asking for the same recording's UTR ASR at the same moment must
    /// share ONE inference (two jobs over the same recordings each logged "UTR ASR
    /// cache miss, running inference" within a millisecond of each other, and
    /// both ran the same long Whisper pass per file).
    ///
    /// The first lookup is the in-flight leader: it holds a miss. A second
    /// identical lookup must PARK behind it rather than authorize a second
    /// inference, and must then replay what the leader stored. The wait is
    /// observed through the lease registry, never a clock: before the fix the
    /// second lookup finishes on its own with a miss, which ends the loop.
    /// Guards: Concurrent identical UTR lookups share an inference lease and committed response.
    /// Kind: contract
    /// Not a type: Two async callers can interleave cache misses before either publishes the value.
    /// State: Private SQLite and counted materialization on one shared evidence key.
    /// Concurrency: Both tasks join before the cache is checked.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_identical_utr_lookups_share_one_inference() {
        let tempdir = tempfile::tempdir().expect("tempdir");
        let cache = std::sync::Arc::new(
            UtteranceCache::sqlite(Some(tempdir.path().join("cache")))
                .await
                .expect("cache"),
        );
        let key = CacheKey::from_content("single-flight UTR ASR lookup");
        let eligibility = std::sync::Arc::new(test_eligibility(&UtrEngine::Whisper));

        let leader = lookup_utr_asr_cache(
            stable(&cache),
            keyed(&key),
            &eligibility,
            UtrCacheAccess::Use,
        )
        .await
        .expect("cold lookup");
        let UtrAsrCacheLookup::Miss(leader) = leader else {
            panic!("an empty cache must authorize the first inference")
        };

        let follower = {
            let (cache, key, eligibility) = (cache.clone(), key.clone(), eligibility.clone());
            // The lookup borrows the task's own cache handle, so the task
            // returns only what it replayed: the response on a hit.
            tokio::spawn(async move {
                lookup_utr_asr_cache(
                    stable(&cache),
                    keyed(&key),
                    &eligibility,
                    UtrCacheAccess::Use,
                )
                .await
                .map(|lookup| match lookup {
                    UtrAsrCacheLookup::Hit(response) => Some(*response),
                    // `Use` never refuses; either arm is "not replayed".
                    UtrAsrCacheLookup::Miss(_) | UtrAsrCacheLookup::Refused(_) => None,
                })
            })
        };
        // Either the follower parks behind the leader's lease (two contenders),
        // or it finishes by itself, which is the defect.
        while !follower.is_finished() && crate::cache::InferenceLease::contenders_for_test(&key) < 2
        {
            tokio::task::yield_now().await;
        }
        assert!(
            !follower.is_finished(),
            "a second identical lookup completed while the first inference was \
             still in flight: {:?}; both would run the same inference",
            follower.await.expect("follower task")
        );

        let response = crate::transcribe::AsrResponse {
            seam_ambiguities: Vec::new(),
            tokens: Vec::new(),
            lang: LanguageCode3::eng(),
            whisper_onsets: Vec::new(),
            source_monologues: None,
            model: None,
        };
        let stored = leader
            .run(async { Ok(response.clone()) })
            .await
            .expect("leader inference")
            .commit("leader.cha")
            .await;
        assert_eq!(
            serde_json::to_value(&stored).expect("stored JSON"),
            serde_json::to_value(&response).expect("response JSON")
        );

        let replay = follower
            .await
            .expect("follower task")
            .expect("follower lookup");
        let Some(replayed) = replay else {
            panic!("the follower must replay the leader's result, not infer again")
        };
        assert_eq!(
            serde_json::to_value(replayed).expect("replayed JSON"),
            serde_json::to_value(&response).expect("response JSON")
        );

        // The same row is invisible to a recording whose identity could not
        // be read: its lookup misses, and its miss may store nothing.
        let withheld = crate::fa::RecordingCache::for_recording(
            &cache,
            &crate::chat_ops::fa::RecordingIdentity::read(
                &crate::ensure_wav::MeasuredAudio::unmeasurable_fixture(
                    "/nonexistent/unidentified.wav",
                ),
            )
            .await,
        );
        let lookup = lookup_utr_asr_cache(withheld, keyed(&key), &eligibility, UtrCacheAccess::Use)
            .await
            .expect("withheld lookup");
        assert!(matches!(
            lookup,
            UtrAsrCacheLookup::Miss(UtrAsrCacheMiss {
                authority: UtrAsrWriteAuthority::Unshared,
                ..
            })
        ));
    }

    /// Guards: A derived cache miss in cache-only mode can reach raw evidence admission.
    /// Kind: policy
    /// Not a type: Derived and raw evidence are independently present and require a distinct refusal boundary.
    /// State: Private cache with no derived row and a declared eligibility policy.
    /// Concurrency: One owned cache and no provider effect.
    #[tokio::test]
    async fn required_utr_derived_cache_miss_can_reach_raw_evidence_resolution() {
        let tempdir = tempfile::tempdir().expect("tempdir");
        let cache = UtteranceCache::sqlite(Some(tempdir.path().join("cache")))
            .await
            .expect("cache");
        let key = CacheKey::from_content("required UTR cache test");
        let eligibility = test_eligibility(&UtrEngine::RevAi);

        let recording = tempdir.path().join("recording.wav");
        let access = UtrCacheAccess::of(
            CachePolicy::RequireCache,
            UtrInput::RevAi(super::super::fa_pipeline::OriginalRecording::for_tests(
                &recording,
            )),
        );
        let lookup = lookup_utr_asr_cache(stable(&cache), keyed(&key), &eligibility, access)
            .await
            .expect("a derived miss must remain distinguishable from a raw evidence miss");

        assert!(matches!(lookup, UtrAsrCacheLookup::Miss(_)));
    }

    /// Guards: A row the same request stored under the recording's earlier
    /// metadata identity is replayed by a lookup that may replay, and written
    /// forward under the content key; a forced refresh carries nothing.
    /// Kind: contract
    /// Not a type: Which rows a user's cache already holds is persistent
    /// state written by earlier builds.
    /// State: Private SQLite cache seeded with one row under the carried key.
    /// Concurrency: One owned cache; lookups run one after another.
    #[tokio::test]
    async fn a_row_under_the_earlier_identity_is_carried_forward() {
        let tempdir = tempfile::tempdir().expect("tempdir");
        let cache = UtteranceCache::sqlite(Some(tempdir.path().join("cache")))
            .await
            .expect("cache");
        let eligibility = test_eligibility(&UtrEngine::Whisper);
        let UtrAsrCacheEligibility::Pinned(namespace) = &eligibility else {
            panic!("every UTR engine composition is fully pinned in this build")
        };
        let identity =
            crate::chat_ops::fa::RecordingIdentity::carrying_for_tests("content", "metadata");
        let recording = crate::fa::RecordingCache::for_recording(&cache, &identity);
        let key = || {
            identity.keys(|audio| {
                crate::chat_ops::fa::utr_asr_cache_key(audio, &UtrEngine::Whisper, "eng")
            })
        };
        let response = crate::transcribe::AsrResponse {
            seam_ambiguities: Vec::new(),
            tokens: Vec::new(),
            lang: LanguageCode3::eng(),
            whisper_onsets: Vec::new(),
            source_monologues: None,
            model: None,
        };
        let stored = serde_json::to_value(&response).expect("response JSON");
        let carried = key();
        let carried = carried.carried().expect("the identity carries one");
        cache
            .put(
                carried.stored().as_str(),
                tasks::UTR_ASR,
                namespace,
                &stored,
            )
            .await
            .expect("seed the earlier row");

        let refresh = lookup_utr_asr_cache(recording, key(), &eligibility, UtrCacheAccess::Refresh)
            .await
            .expect("refresh lookup");
        assert!(
            matches!(refresh, UtrAsrCacheLookup::Miss(_)),
            "a refresh replays nothing"
        );
        drop(refresh);
        assert_eq!(
            cache
                .get(carried.current().as_str(), tasks::UTR_ASR, namespace)
                .await
                .expect("read current"),
            None,
            "a refresh carries nothing forward"
        );

        let lookup = lookup_utr_asr_cache(recording, key(), &eligibility, UtrCacheAccess::Use)
            .await
            .expect("carrying lookup");
        assert!(
            matches!(lookup, UtrAsrCacheLookup::Hit(_)),
            "the earlier row is replayed"
        );
        assert_eq!(
            cache
                .get(carried.current().as_str(), tasks::UTR_ASR, namespace)
                .await
                .expect("read current"),
            Some(stored),
            "the row is written forward, unchanged, under the content key"
        );
    }
}
