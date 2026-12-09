//! Transcribe pipeline built on the internal stage runner.

#[cfg(test)]
use crate::revai::FetchedRevAsrEvidence;

use crate::chat_ops::morphosyntax_ops::{MultilingualPolicy, TokenizationMode};
use crate::chat_ops::speaker::{
    AdmittedSpeakerProjectionEvidence, PreparedSpeakerInput, SpeakerProjectionPolicy,
    SpeakerSegment as ChatSpeakerSegment, project_prepared_speakers,
};
use batchalign_transform::asr_postprocess::{
    self, AsrPipelineSnapshot, PreparedMonologueChunk, Utterance,
};
use batchalign_transform::build_chat;
use batchalign_transform::utseg::UtsegBatchItem;
use std::path::Path;

use tracing::info;

use crate::api::{
    AsrLanguageRequest, LanguageCode3, ReportedEngineName, StageRefusalRecord, TranscriptLanguage,
    WorkerLanguage,
};
use crate::error::{EmptyTranscription, OutputAdmissionRefusal, ServerError};
use crate::params::MorphosyntaxParams;
#[cfg(test)]
use crate::params::UtsegFallbackPolicy;
use crate::pipeline::PipelineServices;
use crate::pipeline::plan::{StageId, observe_stage};
use crate::pipeline::post_validate::{OptionalStage, PostValidated, ProducedOutput, Shortfall};
use crate::revai::{
    PreparedRevProviderMedia, RevAsrEvidenceInference, RevAsrEvidenceRequest, RevAsrEvidenceSource,
    RevAsrEvidenceTrace, RevAsrModelRevision, RevAsrProjectionRevision, RevAsrService,
    resolve_rev_asr_evidence, rev_asr_resolution_error_to_server_error,
    rev_evidence_to_asr_response,
};
use crate::runner::debug_dumper::DebugDumper;
use crate::runner::util::{FileStage, ProgressSender, ProgressUpdate};
#[cfg(test)]
use crate::transcribe::convert_asr_response;
use crate::transcribe::replay::AdmittedLegacyTranscribeReplay;
use crate::transcribe::{
    AsrInferParams, AsrResponse, NonRevAsrBackend, PreparedAsrResponse, ResponsePreparationRefusal,
    SeamEvidencePolicy, SpeakerEvidenceRunParams, SpeakerEvidenceSource, TranscribeOptions,
    infer_asr, resolve_speaker_evidence_for_audio,
};
use crate::transcribe::{ReplayAsrPlan, TranscribeAsrPlan, TranscribePlan};
use crate::types::worker_v2::{DecodeBudgetSeconds, SpeakerBackendV2, SpeakerSegmentV2};
use crate::utseg::TranscribeUtsegExecution;
use crate::utseg_evidence::{UtsegEvidencePhase, UtsegEvidenceSink, UtsegEvidenceTrace};

static PRODUCTION_REV_INFERENCE: RevAsrService = RevAsrService;

use crate::transcribe::whisper_reprojection::{
    PendingWhisperInput, WhisperReplay, WhisperReplayAttribution, WhisperReplayParts,
};

struct PendingAsr;

/// The ASR producer resolves language and identity before any downstream stage.
struct Recognized {
    response: AsrResponse,
    language: TranscriptLanguage,
    segmentation: Option<crate::transcribe::segmentation::TranscribeSegmentation>,
    identity: crate::transcribe::types::AsrIdentity,
    pending_whisper_replay: Option<PendingWhisperInput>,
}

impl Recognized {
    fn admit<P: TranscribePlan>(
        response: AsrResponse,
        language: TranscriptLanguage,
        identity: crate::transcribe::types::AsrIdentity,
        plan: &crate::transcribe::types::AdmittedTranscribePlan<P>,
    ) -> Result<Self, ServerError> {
        let segmentation = plan
            .resolve_segmentation(&language)
            .map_err(|error| ServerError::Validation(error.to_string()))?;
        Ok(Self {
            response,
            language,
            segmentation,
            identity,
            pending_whisper_replay: None,
        })
    }
}

struct Postprocessed {
    asr: Recognized,
    /// Nonempty, and at least one utterance has words: post-processing
    /// refuses anything less as an empty transcription.
    utterances: talkbank_model::model::NonEmptyVec<Utterance>,
    speaker_assignments: SpeakerAssignmentOutcome,
    /// The segmenter that changed the words, for the provenance stamp:
    /// `None` when the language has none or nothing was segmented.
    word_segmenter: Option<ReportedEngineName>,
    /// What the abbreviation step did, for the provenance stamp.
    abbreviations: AbbreviationMerging,
}

/// Whether `--merge-abbrev` ran on a transcript's recognized words. Made by
/// the step itself (`resolve_abbreviations`) and carried to CHAT assembly, so
/// the output's stamp records what ran, not what was asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbbreviationMerging {
    /// The job did not ask for the merge; the words are as recognized.
    NotRequested,
    /// The merge ran over the speaker-attributed words.
    Ran,
}

/// The generated document, judged once at assembly by the producer
/// transition: admitted, or written with its diagnostics. A sum, so the
/// optional stages below are reachable only from the admitted arm.
enum Built {
    /// Admitted: the optional stages may run.
    Admitted(ChatReady),
    /// Diagnosed: the per-utterance stages (segmentation, morphosyntax) run
    /// outside the faulty utterances when the findings are confined to them,
    /// and are skipped, with the skips recorded, when they are not.
    Diagnosed(ChatDiagnosed),
}

/// An admitted document, ready for stages that require admission.
struct ChatReady {
    asr: Recognized,
    document: PostValidated,
    speaker_assignments: SpeakerAssignmentOutcome,
    /// Optional stages that ran and whose output was refused, so this
    /// document is the one from before them.
    shortfalls: Vec<Shortfall>,
}

/// A generated document that did not pass admission. It is written with its
/// diagnostics; only a per-utterance stage may still run on it, outside the
/// utterances its findings belong to.
struct ChatDiagnosed {
    /// The recognition, kept for a per-utterance stage that can still run on
    /// the utterances the findings do not belong to.
    asr: Recognized,
    document: crate::pipeline::post_validate::DiagnosedOutput,
    speaker_assignments: SpeakerAssignmentOutcome,
    /// What assembly itself recorded (a window seam reconciled by rule), to
    /// which the skipped and held-out stages below add theirs.
    shortfalls: Vec<Shortfall>,
}

/// The admitted document after the last optional stage. Every stage ends in
/// the strict gate (or kept an admitted predecessor), so it needs no second
/// judgement before writing.
struct Analyzed {
    document: PostValidated,
    speaker_assignments: SpeakerAssignmentOutcome,
    shortfalls: Vec<Shortfall>,
}

/// What transcription hands the writer: the judged document and every piece
/// of requested work it does not carry. The shortfalls are facts about this
/// run, so they travel here, beside the document, and are reported whatever
/// its standing.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscribeOutput {
    /// The generated document, admitted or diagnosed.
    pub(crate) document: ProducedOutput,
    /// Requested work it does not carry, in the order it was recorded.
    pub(crate) shortfalls: Vec<Shortfall>,
    donor: Option<Box<crate::transcribe::donor::TranscribeDonorEvidence>>,
}

/// The final output and its source-bound receipt move into the writer together.
#[derive(Debug)]
pub struct TranscribeDonorOutput {
    output: ProducedOutput,
    shortfalls: Vec<Shortfall>,
    receipt: crate::transcribe::donor::PendingDonorReceipt,
}

impl TranscribeOutput {
    pub(crate) fn retain_donor(
        self,
        recording: crate::transcribe::donor::SuppliedRecording,
        directory: &Path,
    ) -> Result<TranscribeDonorOutput, ServerError> {
        let Self {
            document,
            shortfalls,
            donor,
        } = self;
        let donor = donor.ok_or_else(|| {
            ServerError::Persistence(
                "Transcription did not retain the requested donor evidence".into(),
            )
        })?;
        Ok(TranscribeDonorOutput {
            output: document,
            shortfalls,
            receipt: donor.bind_recording(recording, directory),
        })
    }
}

impl TranscribeDonorOutput {
    pub(crate) fn into_writer_parts(
        self,
    ) -> (
        ProducedOutput,
        Vec<Shortfall>,
        crate::transcribe::donor::PendingDonorReceipt,
    ) {
        (self.output, self.shortfalls, self.receipt)
    }
}

/// No dedicated operation is distinct from an operation with empty evidence.
/// Every postprocessing route must retain its actual producer outcome.
#[derive(Debug)]
enum SpeakerAssignmentOutcome {
    AsrOnly,
    Dedicated(AdmittedSpeakerProjectionEvidence),
}

impl SpeakerAssignmentOutcome {
    fn review_warning(&self) -> Option<String> {
        match self {
            Self::AsrOnly => None,
            Self::Dedicated(evidence) => evidence.review_warning(),
        }
    }
}

trait HasAsr {
    fn asr(&self) -> &Recognized;
}
impl HasAsr for Recognized {
    fn asr(&self) -> &Recognized {
        self
    }
}
impl HasAsr for Postprocessed {
    fn asr(&self) -> &Recognized {
        &self.asr
    }
}
impl HasAsr for ChatReady {
    fn asr(&self) -> &Recognized {
        &self.asr
    }
}

/// A consuming transition replaces the state; prerequisites are not optional.
struct TranscribePipelineContext<'a, S, P: TranscribePlan = TranscribeAsrPlan> {
    services: PipelineServices<'a>,
    opts: &'a TranscribeOptions<P>,
    audio_path: &'a Path,
    speaker_segments: Option<Vec<SpeakerSegmentV2>>,
    dumper: DebugDumper,
    utseg: UtsegStage,
    evidence: RunEvidence,
    debug_identity: Option<&'a str>,
    asr_pipeline_snapshot: Option<Box<AsrPipelineCapture>>,
    provenance_clock: crate::provenance::ProvenanceClock,
    state: S,
}

/// The optional diagnostic owns its destination and observations. Keep the
/// payload off the inline stage futures, including when capture is disabled.
struct AsrPipelineCapture {
    path: std::path::PathBuf,
    snapshot: AsrPipelineSnapshot,
}

impl AsrPipelineCapture {
    fn from_environment() -> Option<Box<Self>> {
        let path = std::env::var("BA3_DUMP_ASR_PIPELINE").ok()?;
        Some(Box::new(Self {
            path: path.into(),
            snapshot: AsrPipelineSnapshot::default(),
        }))
    }

    fn snapshot_mut(&mut self) -> &mut AsrPipelineSnapshot {
        &mut self.snapshot
    }
}

/// The utterance segmentation stage's two handles: how it runs and where its
/// evidence goes. They are chosen together when the run is planned.
struct UtsegStage {
    evidence_sink: UtsegEvidenceSink,
    execution: TranscribeUtsegExecution,
}

/// What the stages observed about how this transcript was produced, gathered
/// as they run and read once, by the donor receipt. Each stage fills only its
/// own field; a run that collects no word ancestry writes no receipt.
struct RunEvidence {
    /// The hosted recogniser's trace, when Rev.AI produced the words.
    rev: Option<RevAsrEvidenceTrace>,
    /// The speaker engine's trace, when a dedicated engine labelled speakers.
    speaker: Option<crate::transcribe::SpeakerEvidenceTrace>,
    /// Which recognised token each written word came from.
    emitted_ancestry: Option<build_chat::EmittedWordAncestry>,
    /// The audio the recogniser decoded, where that could be observed.
    asr_audio: crate::transcribe::donor::AsrAudioObservation,
    whisper_replay: Option<WhisperReplayAttribution>,
    recognition_reviews: asr_postprocess::RecognitionReviews,
    window_seams: Option<Box<crate::transcribe::donor::PreparedWindowSeams>>,
}

impl RunEvidence {
    const fn none_yet() -> Self {
        Self {
            rev: None,
            speaker: None,
            emitted_ancestry: None,
            asr_audio: crate::transcribe::donor::AsrAudioObservation::NotCollected,
            whisper_replay: None,
            recognition_reviews: asr_postprocess::RecognitionReviews::empty(),
            window_seams: None,
        }
    }
}

impl<'a, S, P: TranscribePlan> TranscribePipelineContext<'a, S, P> {
    fn debug_source(&self) -> std::borrow::Cow<'a, str> {
        self.debug_identity.map_or_else(
            || self.audio_path.to_string_lossy(),
            std::borrow::Cow::Borrowed,
        )
    }

    /// Take the state out, leaving the context to be given a new one with
    /// [`Self::map_state`]: how a branch on the state keeps the context.
    fn split_state(self) -> (S, TranscribePipelineContext<'a, (), P>) {
        let Self {
            services,
            opts,
            audio_path,
            speaker_segments,
            dumper,
            utseg,
            evidence,
            debug_identity,
            asr_pipeline_snapshot,
            provenance_clock,
            state,
        } = self;
        (
            state,
            TranscribePipelineContext {
                services,
                opts,
                audio_path,
                speaker_segments,
                dumper,
                utseg,
                evidence,
                debug_identity,
                asr_pipeline_snapshot,
                provenance_clock,
                state: (),
            },
        )
    }

    fn map_state<T>(self, transition: impl FnOnce(S) -> T) -> TranscribePipelineContext<'a, T, P> {
        let Self {
            services,
            opts,
            audio_path,
            speaker_segments,
            dumper,
            utseg,
            evidence,
            debug_identity,
            asr_pipeline_snapshot,
            provenance_clock,
            state,
        } = self;
        TranscribePipelineContext {
            services,
            opts,
            audio_path,
            speaker_segments,
            dumper,
            utseg,
            evidence,
            debug_identity,
            asr_pipeline_snapshot,
            provenance_clock,
            state: transition(state),
        }
    }

    fn new(
        audio_path: &'a Path,
        services: PipelineServices<'a>,
        opts: &'a TranscribeOptions<P>,
        dumper: DebugDumper,
        utseg_evidence_sink: UtsegEvidenceSink,
        utseg_execution: TranscribeUtsegExecution,
        state: S,
    ) -> Self {
        Self {
            services,
            opts,
            audio_path,
            speaker_segments: None,
            dumper,
            utseg: UtsegStage {
                evidence_sink: utseg_evidence_sink,
                execution: utseg_execution,
            },
            evidence: RunEvidence::none_yet(),
            debug_identity: None,
            asr_pipeline_snapshot: AsrPipelineCapture::from_environment(),
            // A cold system-zone lookup can parse a TZif file. Resolve it
            // before nesting the worker and writer futures.
            provenance_clock: crate::provenance::ProvenanceClock::admit_system_zone(),
            state,
        }
    }
}

impl<S: HasAsr, P: TranscribePlan> TranscribePipelineContext<'_, S, P> {
    fn asr_identity(&self) -> crate::transcribe::types::AsrIdentity {
        self.state.asr().identity.clone()
    }
}

impl<'a> TranscribePipelineContext<'a, PendingAsr> {
    #[cfg(test)]
    fn new_with_rev_inference(
        audio_path: &'a Path,
        services: PipelineServices<'a>,
        opts: &'a TranscribeOptions,
        dumper: DebugDumper,
        sink: UtsegEvidenceSink,
        _inference: &'a dyn RevAsrEvidenceInference,
    ) -> Self {
        Self::new(
            audio_path,
            services,
            opts,
            dumper,
            sink,
            TranscribeUtsegExecution::production(opts.plan.with_utseg()),
            PendingAsr,
        )
    }

    #[cfg(test)]
    fn admit_response(
        self,
        response: AsrResponse,
    ) -> Result<TranscribePipelineContext<'a, Recognized>, ServerError> {
        let language = resolved_asr_language(self.opts, &response)?;
        let identity = self.opts.plan.asr().identity();
        let recognized = Recognized::admit(response, language, identity, &self.opts.plan)?;
        Ok(self.map_state(|_| recognized))
    }
}

/// The observer preserves stage progress and timing without erasing transitions.
struct TranscribeProgress {
    sender: Option<ProgressSender>,
    completed: usize,
    total: usize,
}

impl TranscribeProgress {
    async fn run<T>(
        &mut self,
        stage: StageId,
        transition: crate::pipeline::plan::StageFuture<'_, T>,
    ) -> Result<T, ServerError> {
        if let Some(sender) = &self.sender {
            let _ = sender.send(ProgressUpdate::new(
                progress_stage_for_stage(stage),
                Some(self.completed as i64),
                Some(self.total as i64),
            ));
        }
        let result = observe_stage("transcribe", stage, transition).await?;
        self.completed += 1;
        Ok(result)
    }

    /// Count a planned stage that will not run, so the progress total stays
    /// honest; the reason is recorded on the file's diagnosed outcome.
    fn skip(&mut self, stage: StageId) {
        info!(stage = %stage, "Skipping transcribe stage: the generated document was not admitted");
        self.completed += 1;
    }
}

struct TranscribeTail {
    post_chat: Option<crate::utseg::UtsegDecisionPolicy>,
    morphosyntax: MorphosyntaxTail,
}

/// What the requested morphosyntax stage does for this transcript, decided
/// once before recognition.
enum MorphosyntaxTail {
    /// Not requested.
    NotRequested,
    /// Requested, and the stage runs; its own admission meets an
    /// auto-detected language once recognition names it.
    Run,
    /// Requested for a known language the admitted registry cannot serve:
    /// the stage is not applied, and the shortfall says why.
    Unservable(Shortfall),
}

impl MorphosyntaxTail {
    /// Whether the stage runs, for the progress total.
    const fn runs(&self) -> bool {
        matches!(self, Self::Run)
    }
}

fn prepare_tail<P: TranscribePlan>(
    services: &PipelineServices<'_>,
    opts: &TranscribeOptions<P>,
    execution: TranscribeUtsegExecution,
    progress: Option<ProgressSender>,
) -> (TranscribeTail, TranscribeProgress) {
    // Segmentation is decided once, by `post_chat_route`, once recognition
    // has named the language, for a known and an auto-detected language
    // alike: a route the runtime cannot serve is recorded there as a
    // `stage_not_applied` shortfall. Deciding it here as well, for known
    // languages only, was a second decision that logged and recorded
    // nothing.
    let post_chat = execution.post_chat_policy();
    // Morphosyntax is skipped only when the admitted registry says a known
    // language does not meet its requirement. An auto-detected language is
    // not known yet, and a server with no admitted registry cannot say: both
    // run the stage, whose own admission refuses and records a shortfall,
    // rather than skipping on a guess.
    let morphosyntax = if !opts.with_morphosyntax {
        MorphosyntaxTail::NotRequested
    } else {
        let gap = opts.language().primary_if_known().and_then(|code| {
            use crate::stanza_registry::{Morphosyntax, StanzaRefusal, admit_from};
            match admit_from::<Morphosyntax>(&services.pool.stanza_registry(), code) {
                Err(StanzaRefusal::Gap(gap)) => Some(gap),
                Ok(_) | Err(StanzaRefusal::RegistryUnavailable(_)) => None,
            }
        });
        match gap {
            None => MorphosyntaxTail::Run,
            Some(gap) => {
                info!(lang = %opts.language(), %gap, "Skipping requested morphosyntax: no Stanza pipeline for it in this language");
                MorphosyntaxTail::Unservable(Shortfall::StageNotApplied {
                    stage: OptionalStage::Morphosyntax,
                    refusal: StageRefusalRecord::Unestablished {
                        reason: format!(
                            "language '{}' is not served by this runtime's Stanza catalog: {gap}",
                            opts.language()
                        ),
                    },
                })
            }
        }
    };
    let total = 4
        + usize::from(opts.speakers.dedicated().is_some())
        + usize::from(post_chat.is_some())
        + usize::from(morphosyntax.runs());
    (
        TranscribeTail {
            post_chat,
            morphosyntax,
        },
        TranscribeProgress {
            sender: progress,
            completed: 0,
            total,
        },
    )
}

/// Keep the submitted name for debug artifacts even when the input has been
/// snapshotted or the media converter uses a content-addressed filename.
pub(crate) struct TranscribeDebug<'a> {
    pub directory: &'a Path,
    pub identity: &'a str,
}

/// Run the transcribe pipeline for a single audio file.
pub(crate) async fn run_transcribe_pipeline<'a>(
    audio_path: &'a Path,
    services: PipelineServices<'a>,
    opts: &'a TranscribeOptions,
    progress: Option<ProgressSender>,
    debug: Option<TranscribeDebug<'a>>,
) -> Result<TranscribeOutput, ServerError> {
    let debug_dir = debug.as_ref().map(|debug| debug.directory);
    let execution = TranscribeUtsegExecution::production(opts.plan.with_utseg());
    let (tail, mut progress) = prepare_tail(&services, opts, execution, progress);
    let mut ctx = TranscribePipelineContext::new(
        audio_path,
        services,
        opts,
        DebugDumper::new(debug_dir),
        UtsegEvidenceSink::new(debug_dir),
        execution,
        PendingAsr,
    );
    ctx.debug_identity = debug.map(|debug| debug.identity);
    let ctx = progress
        .run(
            StageId::AsrInfer,
            Box::pin(stage_asr_infer(ctx, &PRODUCTION_REV_INFERENCE)),
        )
        .await?;
    // Keep the full continuation off the entry point's worker stack.
    Box::pin(finish_transcribe(ctx, tail, progress)).await
}

/// Replay options cannot be supplied to the live entry point.
pub async fn run_transcribe_pipeline_with_legacy_replay<'a>(
    replay: AdmittedLegacyTranscribeReplay,
    execution: TranscribeUtsegExecution,
    services: PipelineServices<'a>,
    opts: &'a TranscribeOptions<ReplayAsrPlan>,
    progress: Option<ProgressSender>,
    debug_dir: Option<&Path>,
) -> Result<TranscribeOutput, ServerError> {
    let audio_path = replay.media_path().to_owned();
    let (tail, mut progress) = prepare_tail(&services, opts, execution, progress);
    let ctx = progress.run(StageId::AsrInfer, Box::pin(async {
        let response = replay.asr_response().clone();
        let language = resolved_asr_language(opts, &response)?;
        let identity = crate::transcribe::types::AsrIdentity::of_replay(replay.producer());
        let recognized = Recognized::admit(response, language, identity, &opts.plan)?;
        let mut ctx = TranscribePipelineContext::new(&audio_path, services, opts, DebugDumper::new(debug_dir),
            UtsegEvidenceSink::new(debug_dir), execution, recognized);
        if opts.speakers.dedicated().is_some() {
            ctx.speaker_segments = Some(replay.speaker_segments().ok_or_else(|| ServerError::Validation(
                format!("replay {} requested diarization but its manifest has no speaker-turn artifact", replay.recording_id())
            ))?.to_vec());
        }
        Ok(ctx)
    })).await?;
    // Keep the full continuation off the entry point's worker stack.
    Box::pin(finish_transcribe(ctx, tail, progress)).await
}

/// Reproject a verified English Whisper result with retained Precision-2
/// turns. This lane owns no ASR, speaker inference or text-model invocation.
pub(crate) async fn run_whisper_reprojection(
    replay: WhisperReplay,
    services: PipelineServices<'_>,
    receipt_directory: &Path,
) -> Result<TranscribeDonorOutput, ServerError> {
    use crate::transcribe::{SpeakerPlan, SpeakerSeparation, TranscribeCachePolicies};
    let WhisperReplayParts {
        recording,
        anchor,
        response,
        observed_model,
        audio,
        speaker,
        count,
    } = replay.into_parts();
    let lang = crate::api::LanguageSpec::try_from("eng")
        .map_err(|error| ServerError::Validation(error.to_string()))?;
    let plan = crate::transcribe::types::AdmittedTranscribePlan::admit(
        ReplayAsrPlan::for_legacy_replay(&lang)
            .map_err(|error| ServerError::Validation(error.to_string()))?,
        false,
        crate::params::UtsegFallbackPolicy::Refuse,
    )
    .map_err(|error| ServerError::Validation(error.to_string()))?;
    let media_name =
        crate::runner::preserved_media_name_for_chat(recording.path(), recording.path())
            .map(|name| talkbank_model::model::MediaFilename::parse(&name))
            .transpose()
            .map_err(|error| ServerError::Validation(error.to_string()))?;
    let opts = TranscribeOptions {
        plan,
        speakers: SpeakerPlan::admit(
            count,
            SpeakerSeparation::Dedicated(SpeakerBackendV2::PyannoteAiPrecision2),
            None,
        )
        .map_err(|error| ServerError::Validation(error.to_string()))?,
        with_morphosyntax: false,
        cache_policies: TranscribeCachePolicies::uniform(crate::params::CachePolicy::RequireCache),
        wor: crate::params::WorTierPolicy::Include,
        merge_abbrev: crate::params::MergeAbbrevPolicy::Keep,
        media_name,
        engine_extras: Default::default(),
    };
    let language = resolved_asr_language(&opts, &response)?;
    let identity =
        crate::transcribe::types::AsrIdentity::of_prepared_whisper_replay(observed_model);
    let mut recognized = Recognized::admit(response, language, identity, &opts.plan)?;
    recognized.pending_whisper_replay = Some(anchor);
    let execution = TranscribeUtsegExecution::production(false);
    let (tail, progress) = prepare_tail(&services, &opts, execution, None);
    let mut ctx = TranscribePipelineContext::new(
        recording.path(),
        services,
        &opts,
        DebugDumper::new(None),
        UtsegEvidenceSink::new(None),
        execution,
        recognized,
    );
    ctx.evidence.speaker = Some(speaker);
    ctx.evidence.asr_audio = audio;
    let written = Box::pin(finish_with_speaker_observation(
        ctx,
        tail,
        progress,
        SpeakerNaming::Numbered,
    ))
    .await?;
    written.retain_donor(recording, receipt_directory)
}

async fn finish_transcribe<P: TranscribePlan>(
    mut ctx: TranscribePipelineContext<'_, Recognized, P>,
    tail: TranscribeTail,
    mut progress: TranscribeProgress,
) -> Result<TranscribeOutput, ServerError> {
    if ctx.opts.speakers.dedicated().is_some() {
        progress
            .run(
                StageId::SpeakerDiarization,
                Box::pin(stage_speaker_diarization(&mut ctx)),
            )
            .await?;
    }
    finish_with_speaker_observation(ctx, tail, progress, SpeakerNaming::Numbered).await
}

async fn finish_with_speaker_observation<P: TranscribePlan>(
    ctx: TranscribePipelineContext<'_, Recognized, P>,
    tail: TranscribeTail,
    mut progress: TranscribeProgress,
    naming: SpeakerNaming,
) -> Result<TranscribeOutput, ServerError> {
    let ctx = progress
        .run(
            StageId::AsrPostprocess,
            Box::pin(stage_asr_postprocess(ctx)),
        )
        .await?;
    let ctx = progress
        .run(StageId::BuildChat, Box::pin(stage_build_chat(ctx, naming)))
        .await?;
    let (built, ctx) = ctx.split_state();
    match built {
        Built::Admitted(ready) => {
            let mut ctx = ctx.map_state(|()| ready);
            if let Some(policy) = tail.post_chat {
                ctx = progress
                    .run(
                        StageId::OptionalUtseg,
                        Box::pin(stage_run_utseg(ctx, policy)),
                    )
                    .await?;
            }
            finish_admitted(ctx, tail.morphosyntax, progress).await
        }
        Built::Diagnosed(ChatDiagnosed {
            asr,
            document,
            speaker_assignments,
            mut shortfalls,
        }) => {
            // Utterance segmentation works utterance by utterance, so it
            // refuses only the utterances the findings belong to: when they
            // can be confined to some utterances, every other one is
            // segmented. Findings about the document as a whole leave
            // nothing to confine them to, and the stage is skipped.
            let document = match tail.post_chat {
                None => ProducedOutput::Diagnosed(document),
                Some(policy) => match document.localize() {
                    Ok(localized) => {
                        let (segmented, shortfall) = progress
                            .run(
                                StageId::OptionalUtseg,
                                Box::pin(stage_run_localized_utseg(&ctx, &asr, localized, policy)),
                            )
                            .await?;
                        shortfalls.push(shortfall);
                        segmented
                    }
                    Err(document) => {
                        progress.skip(StageId::OptionalUtseg);
                        shortfalls.push(Shortfall::StageSkipped {
                            stage: OptionalStage::UtteranceSegmentation,
                        });
                        ProducedOutput::Diagnosed(document)
                    }
                },
            };
            let diagnosed = match document {
                // Segmentation removed every finding's cause: the document
                // is admitted now, and continues as one.
                ProducedOutput::Admitted(document) => {
                    let ctx = ctx.map_state(|()| ChatReady {
                        asr,
                        document,
                        speaker_assignments,
                        shortfalls,
                    });
                    return finish_admitted(ctx, tail.morphosyntax, progress).await;
                }
                ProducedOutput::Diagnosed(diagnosed) => diagnosed,
            };
            // Morphosyntax works utterance by utterance too: the document,
            // as segmentation left it, is localized afresh (segmentation
            // renumbered its utterances) and every utterance but the faulty
            // ones is analyzed. Findings about the document as a whole skip
            // the stage, counted in progress and recorded.
            let document = if let MorphosyntaxTail::Unservable(shortfall) = tail.morphosyntax {
                shortfalls.push(shortfall);
                ProducedOutput::Diagnosed(diagnosed)
            } else if tail.morphosyntax.runs() {
                match diagnosed.localize() {
                    Ok(localized) => {
                        let (document, shortfall) = progress
                            .run(
                                StageId::OptionalMorphosyntax,
                                Box::pin(stage_run_localized_morphosyntax(&ctx, localized)),
                            )
                            .await?;
                        shortfalls.extend(shortfall);
                        document
                    }
                    Err(diagnosed) => {
                        progress.skip(StageId::OptionalMorphosyntax);
                        shortfalls.push(Shortfall::StageSkipped {
                            stage: OptionalStage::Morphosyntax,
                        });
                        ProducedOutput::Diagnosed(diagnosed)
                    }
                }
            } else {
                ProducedOutput::Diagnosed(diagnosed)
            };
            progress
                .run(
                    StageId::Serialize,
                    Box::pin(async {
                        Ok(transcribe_output(
                            document,
                            ctx.opts.wor,
                            shortfalls,
                            ctx.evidence,
                            asr.identity,
                            speaker_assignments,
                        ))
                    }),
                )
                .await
        }
    }
}

/// The admitted document's remaining stages: morphosyntax, if planned, then
/// serialization.
async fn finish_admitted<P: TranscribePlan>(
    ctx: TranscribePipelineContext<'_, ChatReady, P>,
    morphosyntax: MorphosyntaxTail,
    mut progress: TranscribeProgress,
) -> Result<TranscribeOutput, ServerError> {
    let asr = ctx.asr_identity();
    let ctx = match morphosyntax {
        MorphosyntaxTail::Run => {
            progress
                .run(
                    StageId::OptionalMorphosyntax,
                    Box::pin(stage_run_morphosyntax(ctx)),
                )
                .await?
        }
        MorphosyntaxTail::NotRequested => ctx.map_state(|ready| Analyzed {
            document: ready.document,
            speaker_assignments: ready.speaker_assignments,
            shortfalls: ready.shortfalls,
        }),
        MorphosyntaxTail::Unservable(shortfall) => ctx.map_state(|ready| Analyzed {
            document: ready.document,
            speaker_assignments: ready.speaker_assignments,
            shortfalls: ready.shortfalls.into_iter().chain([shortfall]).collect(),
        }),
    };
    progress
        .run(
            StageId::Serialize,
            Box::pin(async {
                // Admitted already: assembly was judged by the producer
                // transition, and every later stage ends in the strict gate or
                // kept its admitted predecessor.
                Ok(transcribe_output(
                    ProducedOutput::Admitted(ctx.state.document),
                    ctx.opts.wor,
                    ctx.state.shortfalls,
                    ctx.evidence,
                    asr,
                    ctx.state.speaker_assignments,
                ))
            }),
        )
        .await
}

fn transcribe_output(
    document: ProducedOutput,
    wor: crate::params::WorTierPolicy,
    shortfalls: Vec<Shortfall>,
    evidence: RunEvidence,
    asr: crate::transcribe::types::AsrIdentity,
    assignments: SpeakerAssignmentOutcome,
) -> TranscribeOutput {
    let RunEvidence {
        rev,
        speaker,
        emitted_ancestry,
        asr_audio,
        whisper_replay,
        recognition_reviews,
        window_seams,
    } = evidence;
    // The transcript was built with `%wor` for the stages above; the written
    // file keeps it only when the user asked (`--wor`). Removed before the
    // donor evidence is drawn, so that evidence describes the written file.
    let document = match wor {
        crate::params::WorTierPolicy::Include => document,
        crate::params::WorTierPolicy::Omit => document.without_word_tiers(),
    };
    let donor = emitted_ancestry.map(|ancestry| {
        Box::new(
            crate::transcribe::donor::TranscribeDonorEvidence::of_output(
                ancestry,
                &document,
                crate::transcribe::donor::DonorProducerEvidence {
                    asr,
                    asr_audio,
                    rev,
                    speaker_producer: speaker,
                    speaker_projection: match assignments {
                        SpeakerAssignmentOutcome::AsrOnly => None,
                        SpeakerAssignmentOutcome::Dedicated(evidence) => Some(evidence),
                    },
                    whisper_replay,
                    recognition_reviews,
                    window_seams: window_seams.map(|seams| *seams),
                },
            ),
        )
    });
    TranscribeOutput {
        document,
        shortfalls,
        donor,
    }
}

/// Map transcribe-pipeline stage ids onto the shared file-progress stage
/// vocabulary.
///
/// This match is intentionally explicit. If the transcribe plan adds a new
/// stage, contributors should decide its operator-facing stage here rather
/// than silently falling back to a generic string.
fn progress_stage_for_stage(stage: StageId) -> FileStage {
    // The typed transcribe sequence only emits stages
    // from the `StageId` set listed above. New `StageId` variants
    // not handled here will fail this match, caught by the
    // catalog test in `recipe_runner/catalog.rs` before reaching
    // production.
    #[allow(clippy::unreachable)]
    match stage {
        StageId::AsrInfer => FileStage::Transcribing,
        StageId::SpeakerDiarization => FileStage::PostProcessing,
        StageId::AsrPostprocess => FileStage::PostProcessing,
        StageId::BuildChat => FileStage::BuildingChat,
        StageId::OptionalUtseg => FileStage::SegmentingUtterances,
        StageId::OptionalMorphosyntax => FileStage::AnalyzingMorphosyntax,
        StageId::Serialize => FileStage::Finalizing,
        _ => unreachable!("transcribe plan emitted unsupported stage id {stage}"),
    }
}

/// Whether the dedicated post-ASR speaker diarization stage should run.
///
/// BA2-jan9 semantics are explicit: `transcribe_s` means "run the separate
/// speaker backend as a post-processing step" even when the ASR engine already
/// returned first-pass speaker labels. The default non-diarized Rev path still
/// uses ASR labels directly; this helper only governs the opt-in `--diarize`
/// stage.
/// The dedicated speaker engine to run after recognition, if any: the plan's,
/// when recognition produced something to attribute. An empty response has no
/// words to label, so no engine runs for it.
const fn dedicated_diarization_to_run(
    speakers: crate::transcribe::SpeakerPlan,
    response: &AsrResponse,
) -> Option<SpeakerBackendV2> {
    if response.tokens.is_empty() {
        None
    } else {
        speakers.dedicated()
    }
}

/// Decide the transcript's language(s) for CHAT headers and NLP dispatch.
///
/// One language or a pair is what was requested. Detection resolves to the
/// language the engine reported, or, when it reported none, to offline
/// detection over the transcript text, and errors when that fails too.
///
/// No silent fallback to English. CHAT files must declare a real
/// `@Languages:` value, and downstream NLP needs the real code; pretending
/// the language is English when it is not is exactly the kind of provenance
/// corruption the 2026-05-03 morphotag incident punished.
fn resolved_asr_language<P: TranscribePlan>(
    opts: &TranscribeOptions<P>,
    response: &AsrResponse,
) -> Result<TranscriptLanguage, ServerError> {
    match opts.language() {
        AsrLanguageRequest::Detect => {
            let detected = response.lang.clone();
            if &*detected == "auto" || detected.is_empty() {
                // ASR did not return a usable language. Try off-line detection
                // on the transcript text. If that also fails, error out, do
                // NOT silently stamp the file as English.
                let all_text: String = response
                    .tokens
                    .iter()
                    .map(|t| t.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                let detected_iso3 =
                    batchalign_transform::asr_postprocess::lang_detect::detect_primary_language(&[
                        &all_text,
                    ])
                    .ok_or_else(|| {
                        ServerError::Validation(
                            "ASR returned no language and offline detection on the transcript \
                             text failed; cannot stamp `@Languages:` honestly. Re-run with an \
                             explicit `--lang <iso3>` instead of `--lang auto`."
                                .into(),
                        )
                    })?;
                LanguageCode3::try_new(&detected_iso3)
                    .map(TranscriptLanguage::One)
                    .map_err(|err| {
                        ServerError::Validation(format!(
                            "offline language detection produced invalid ISO 639-3 code \
                             '{detected_iso3}': {err}",
                        ))
                    })
            } else {
                Ok(TranscriptLanguage::One(detected))
            }
        }
        AsrLanguageRequest::One(code) => Ok(TranscriptLanguage::One(code)),
        AsrLanguageRequest::Pair(pair) => Ok(TranscriptLanguage::Pair(pair)),
    }
}

async fn stage_run_utseg<'a, P: TranscribePlan>(
    ctx: TranscribePipelineContext<'a, ChatReady, P>,
    post_chat_policy: crate::utseg::UtsegDecisionPolicy,
) -> Result<TranscribePipelineContext<'a, ChatReady, P>, ServerError> {
    let (
        ChatReady {
            asr,
            document,
            speaker_assignments,
            mut shortfalls,
        },
        ctx,
    ) = ctx.split_state();
    let route = match post_chat_route(&ctx, &asr)? {
        PostChatRoute::Run(route) => route,
        PostChatRoute::RecognizerBoundaries => {
            return Ok(ctx.map_state(|()| ChatReady {
                asr,
                document,
                speaker_assignments,
                shortfalls,
            }));
        }
        PostChatRoute::Unservable(shortfall) => {
            shortfalls.push(shortfall);
            return Ok(ctx.map_state(|()| ChatReady {
                asr,
                document,
                speaker_assignments,
                shortfalls,
            }));
        }
    };
    let filename = ctx
        .audio_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown");
    ctx.dumper.dump_pre_utseg_chat(filename, document.as_str());
    let evidence_filename = ctx.debug_source();
    // Kept so a refused segmentation leaves the admitted document it started
    // from: one clone per file, against losing the whole transcript.
    let before = document.clone();
    let outcome =
        crate::utseg::process_utseg_with_evidence(crate::utseg::EvidenceRetainingUtsegRequest {
            document,
            route: &route,
            services: ctx.services,
            decision_policy: post_chat_policy,
            evidence_filename: evidence_filename.as_ref(),
            evidence_sink: &ctx.utseg.evidence_sink,
            cancellation: crate::infer_retry::Cancellation::NotWired {
                reason: "TranscribePipelineContext has no job cancellation token wired yet",
            },
        })
        .await;
    let document = match not_applied(OptionalStage::UtteranceSegmentation, outcome)? {
        StageOutcome::Applied(result) => {
            ctx.dumper.dump_post_utseg_chat(filename, result.as_str());
            result
        }
        StageOutcome::NotApplied(shortfall) => {
            tracing::warn!(%filename, %shortfall, "transcribe kept its pre-segmentation document");
            shortfalls.push(shortfall);
            before
        }
    };
    Ok(ctx.map_state(|()| ChatReady {
        asr,
        document,
        speaker_assignments,
        shortfalls,
    }))
}

/// What post-CHAT segmentation does for this transcript.
enum PostChatRoute {
    /// Run the admitted route.
    Run(crate::utseg_route::ServableUtsegRoute),
    /// The language keeps the recognizer's boundaries: nothing to segment.
    RecognizerBoundaries,
    /// The route runs Stanza and this runtime cannot serve it: the stage is
    /// not applied, and the shortfall says why, instead of the route being
    /// sent to fail item by item at the worker. The one decision, for a known
    /// and an auto-detected language alike.
    Unservable(Shortfall),
}

/// The post-CHAT route of a recognized transcript, admitted against the
/// Stanza registry.
fn post_chat_route<S, P: TranscribePlan>(
    ctx: &TranscribePipelineContext<'_, S, P>,
    asr: &Recognized,
) -> Result<PostChatRoute, ServerError> {
    let segmentation = asr.segmentation.as_ref().ok_or_else(|| {
        ServerError::Validation("post-CHAT segmentation requested from a disabled plan".into())
    })?;
    let Some(route) = segmentation.model() else {
        return Ok(PostChatRoute::RecognizerBoundaries);
    };
    Ok(
        match route.clone().admit(&ctx.services.pool.stanza_registry()) {
            Ok(route) => PostChatRoute::Run(route),
            Err(unservable) => {
                info!(%unservable, "Skipping requested utterance segmentation");
                PostChatRoute::Unservable(Shortfall::StageNotApplied {
                    stage: OptionalStage::UtteranceSegmentation,
                    refusal: StageRefusalRecord::Unestablished {
                        reason: unservable.to_string(),
                    },
                })
            }
        },
    )
}

/// Post-CHAT segmentation of a diagnosed transcript, outside the utterances
/// its findings belong to. The held-out utterances are not sent to the model
/// and keep their generated form; the result is judged afresh.
///
/// Returns the document to continue with and what the file's outcome must
/// say, as the morphosyntax stage does: the held-out shortfall when the
/// stage applied; the stage's refusal, with the document from before it,
/// when segmentation added a finding of its own outside the held-out
/// utterances (as the strict gate refuses an admitted document's stage
/// output).
async fn stage_run_localized_utseg<P: TranscribePlan>(
    ctx: &TranscribePipelineContext<'_, (), P>,
    asr: &Recognized,
    localized: crate::pipeline::post_validate::LocalizedDiagnosis,
    post_chat_policy: crate::utseg::UtsegDecisionPolicy,
) -> Result<(ProducedOutput, Shortfall), ServerError> {
    let route = match post_chat_route(ctx, asr)? {
        PostChatRoute::Run(route) => route,
        PostChatRoute::RecognizerBoundaries => {
            let held_out = held_out_shortfall(OptionalStage::UtteranceSegmentation, &localized)?;
            return Ok((
                ProducedOutput::Diagnosed(localized.into_diagnosed()),
                held_out,
            ));
        }
        // The stage did not run at all, so that, not a held-out count, is
        // what the file's outcome says.
        PostChatRoute::Unservable(shortfall) => {
            return Ok((
                ProducedOutput::Diagnosed(localized.into_diagnosed()),
                shortfall,
            ));
        }
    };
    let filename = ctx
        .audio_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown");
    ctx.dumper.dump_pre_utseg_chat(filename, localized.as_str());
    let evidence_filename = ctx.debug_source();
    let held_out = held_out_shortfall(OptionalStage::UtteranceSegmentation, &localized)?;
    // Kept so a refused segmentation leaves the document it started from.
    let before = localized.clone().into_diagnosed();
    let segmented = crate::utseg::process_localized_utseg_with_evidence(
        crate::utseg::EvidenceRetainingUtsegRequest {
            document: localized,
            route: &route,
            services: ctx.services,
            decision_policy: post_chat_policy,
            evidence_filename: evidence_filename.as_ref(),
            evidence_sink: &ctx.utseg.evidence_sink,
            cancellation: crate::infer_retry::Cancellation::NotWired {
                reason: "TranscribePipelineContext has no job cancellation token wired yet",
            },
        },
    )
    .await;
    Ok(
        match not_applied(OptionalStage::UtteranceSegmentation, segmented)? {
            StageOutcome::Applied(segmented) => {
                ctx.dumper
                    .dump_post_utseg_chat(filename, segmented.as_str());
                (segmented, held_out)
            }
            StageOutcome::NotApplied(shortfall) => {
                tracing::warn!(%filename, %shortfall, "transcribe kept its pre-segmentation document");
                (ProducedOutput::Diagnosed(before), shortfall)
            }
        },
    )
}

/// What one optional stage did with its document: by default an admitted
/// one, whose stage output must pass the strict gate.
enum StageOutcome<T = PostValidated> {
    /// The stage's output passed its judgement.
    Applied(T),
    /// The stage's own output could not be admitted; the caller keeps the
    /// document it started from and records this.
    NotApplied(Shortfall),
}

/// Classify an optional stage's result. Only a refusal of the stage's OWN
/// output (`ServerError::OutputAdmission`) is a shortfall: the admitted
/// document before the stage is still good, so losing it would discard a
/// whole transcript for one stage's defect. Every other failure (a worker
/// that died, cancellation, persistence) is still the file's error, so the
/// runner's retry and failure policy apply to it unchanged.
fn not_applied<T>(
    stage: OptionalStage,
    result: Result<T, ServerError>,
) -> Result<StageOutcome<T>, ServerError> {
    match result {
        Ok(output) => Ok(StageOutcome::Applied(output)),
        Err(ServerError::OutputAdmission { command, details }) => {
            // The full refusal goes to the server log once; the shortfall,
            // which every poll copies, keeps a bounded record of it.
            tracing::warn!(%command, stage = stage.name(), refusal = %details, "optional stage output refused");
            let refusal = match details {
                OutputAdmissionRefusal::Judged { bar, first, rest } => {
                    StageRefusalRecord::judged(bar, std::iter::once(&first).chain(&rest))
                }
                OutputAdmissionRefusal::Unestablished(reason) => {
                    StageRefusalRecord::Unestablished { reason }
                }
            };
            Ok(StageOutcome::NotApplied(Shortfall::StageNotApplied {
                stage,
                refusal,
            }))
        }
        Err(other) => Err(other),
    }
}

/// The shortfall of a per-utterance stage that ran outside the utterances a
/// diagnosed document's findings are confined to.
fn held_out_shortfall(
    stage: OptionalStage,
    localized: &crate::pipeline::post_validate::LocalizedDiagnosis,
) -> Result<Shortfall, ServerError> {
    Ok(Shortfall::StageHeldOut {
        stage,
        held_out_utterances: localized.held_out().len() as u64,
        first_held_out: localized.held_out_locations()?,
    })
}

/// Morphosyntax on a diagnosed transcript, outside the utterances its
/// findings belong to: those are never sent to a worker and keep their form.
///
/// Returns the document to continue with and what the file's outcome must
/// say: the held-out shortfall when the stage applied; the stage's refusal,
/// with the document from before it, when the analysis added a finding of its
/// own (as the strict gate refuses an admitted document's stage output); and
/// nothing when an `@Options: CA` document is declined, as the admitted path
/// declines one.
async fn stage_run_localized_morphosyntax<P: TranscribePlan>(
    ctx: &TranscribePipelineContext<'_, (), P>,
    localized: crate::pipeline::post_validate::LocalizedDiagnosis,
) -> Result<(ProducedOutput, Vec<Shortfall>), ServerError> {
    let filename = ctx
        .audio_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown");
    ctx.dumper
        .dump_pre_morphosyntax_chat(filename, localized.as_str());
    let held_out = held_out_shortfall(OptionalStage::Morphosyntax, &localized)?;
    // Kept so a refused analysis leaves the document it started from.
    let before = localized.clone().into_diagnosed();
    let empty_mwt = std::collections::BTreeMap::new();
    let mor_params = transcribe_morphosyntax_params(&empty_mwt);
    let analyzed = crate::pipeline::morphosyntax::run_localized_morphosyntax(
        localized,
        ctx.services,
        &mor_params,
    )
    .await;
    Ok(match not_applied(OptionalStage::Morphosyntax, analyzed)? {
        StageOutcome::Applied(crate::pipeline::morphosyntax::LocalizedMorphosyntax::Analyzed(
            output,
        )) => {
            let finished = analysed_with_records(*output)?;
            let mut shortfalls = vec![held_out];
            shortfalls.extend(finished.shortfalls);
            (finished.document, shortfalls)
        }
        StageOutcome::Applied(crate::pipeline::morphosyntax::LocalizedMorphosyntax::Declined(
            document,
        )) => (ProducedOutput::Diagnosed(document), Vec::new()),
        StageOutcome::NotApplied(shortfall) => {
            tracing::warn!(%filename, %shortfall, "transcribe kept its pre-morphosyntax document");
            (ProducedOutput::Diagnosed(before), vec![shortfall])
        }
    })
}

/// Transcribe's morphosyntax parameters, whatever the document's standing.
const fn transcribe_morphosyntax_params(
    empty_mwt: &crate::chat_ops::morphosyntax_ops::MwtDict,
) -> MorphosyntaxParams<'_> {
    MorphosyntaxParams {
        tokenization_mode: TokenizationMode::Preserve,
        multilingual_policy: MultilingualPolicy::ProcessAll,
        mwt: empty_mwt,
        policy: crate::params::MorphotagExecutionPolicy {
            l2: crate::params::L2MorphotagPolicy::Placeholder,
            pos_hints: crate::params::PosHintPolicy::Ignore,
            ca_policy: crate::options::CaMorphotagPolicy::Honor,
        },
        // Transcribe's morphotag sub-step never surfaces review tiers.
        review_level: crate::chat_ops::fa::ReviewLevel::None,
        // No job-level reporter on this path: see the field doc.
        progress: None,
        // `TranscribePipelineContext` does not carry the job's
        // cancellation token yet (see `process_one_transcribe_file`,
        // which has one, and the several wrapper layers between it and
        // here that would need a new field each); genuinely NotWired
        // rather than a fabricated stand-in. Follow-up: thread a real
        // token through `TranscribePipelineContext` the same way
        // `services`/`opts` are threaded.
        cancellation: crate::infer_retry::Cancellation::NotWired {
            reason: "TranscribePipelineContext has no job cancellation token wired yet",
        },
    }
}

/// Transcribe's morphosyntax output, with what it records located against the
/// document written: declined utterances (and any provenance shortfall) become
/// the file's shortfalls. Transcribe runs no secondary-language analysis, so
/// an exclusion would be a report it has nowhere to carry, and is refused.
fn analysed_with_records<D: crate::morphosyntax::report::WrittenDocument>(
    output: crate::morphosyntax::report::MorphosyntaxOutput<D>,
) -> Result<crate::morphosyntax::report::FinishedMorphosyntax<D>, ServerError> {
    let finished = output.finish().map_err(ServerError::from)?;
    if finished.exclusions.is_empty() {
        Ok(finished)
    } else {
        Err(ServerError::UnexpectedMorphologyReport)
    }
}

async fn stage_run_morphosyntax<'a, P: TranscribePlan>(
    ctx: TranscribePipelineContext<'a, ChatReady, P>,
) -> Result<TranscribePipelineContext<'a, Analyzed, P>, ServerError> {
    let input = ctx.state.document.as_str();
    let filename = ctx
        .audio_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown");
    ctx.dumper.dump_pre_morphosyntax_chat(filename, input);
    let empty_mwt = std::collections::BTreeMap::new();
    let mor_params = transcribe_morphosyntax_params(&empty_mwt);
    let (ready, ctx) = ctx.split_state();
    let ChatReady {
        document: before,
        speaker_assignments,
        mut shortfalls,
        ..
    } = ready;
    // Kept so refused analysis leaves the admitted document it started from.
    let analyzed = async {
        let parsed = crate::pipeline::morphosyntax::ParsedFile::from_output(
            before.clone(),
            mor_params.policy.ca_policy,
            &ctx.services.pool.stanza_registry(),
        )?;
        crate::pipeline::morphosyntax::run_admitted_morphosyntax(parsed, ctx.services, &mor_params)
            .await
    }
    .await;
    let document = match not_applied(OptionalStage::Morphosyntax, analyzed)? {
        StageOutcome::Applied(output) => {
            let finished = analysed_with_records(output)?;
            shortfalls.extend(finished.shortfalls);
            finished.document
        }
        StageOutcome::NotApplied(shortfall) => {
            tracing::warn!(%filename, %shortfall, "transcribe kept its pre-morphosyntax document");
            shortfalls.push(shortfall);
            before
        }
    };
    Ok(ctx.map_state(|()| Analyzed {
        document,
        speaker_assignments,
        shortfalls,
    }))
}

mod assembly;
mod inference;
mod preprocessing;
mod word_segmentation;
use assembly::{SpeakerNaming, stage_build_chat};
use inference::{stage_asr_infer, stage_speaker_diarization};
#[cfg(test)]
use preprocessing::prepare_asr_chunks_with_snapshot;
use preprocessing::stage_asr_postprocess;
pub use preprocessing::{
    apply_prechat_segmentations, build_prechat_utseg_requests, prepare_asr_chunks,
    resolve_abbreviations,
};
#[cfg(test)]
mod tests;
