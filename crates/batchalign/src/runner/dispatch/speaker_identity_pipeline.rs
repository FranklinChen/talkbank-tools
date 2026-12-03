//! Per-file dispatch for `speaker-identify`.
//!
//! The command is `align`'s shape with a different output: a CHAT transcript
//! comes in, its recording is resolved beside it, one model runs over spans of
//! that recording, and one document is written per file. Everything shared with
//! `align` is shared code: the six-rung media search
//! (`media_search::resolve_transcript_media`) and the retry, lifecycle,
//! progress and writeback shell (`audio_task::run_audio_file_task`). What is
//! new here is only the part that is actually new.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use talkbank_model::validation::ValidChatFile;
use tracing::warn;

use crate::chat_ops::speaker_identity::{
    EmbeddingInferenceFailure, EmbeddingRequest, EmbeddingResponse, RunFacts,
    SpeakerEmbeddingInference, ThresholdPolicy, TierSelection, identify_speakers,
    pinned_embedding_revision, read_utterances,
};
use crate::error::ServerError;
use crate::options::CommandOptions;
use crate::runner::DispatchHostContext;
use crate::scheduling::{FailureCategory, WorkUnitKind};
use crate::store::RunnerJobSnapshot;
use crate::worker::pool::WorkerPool;
use crate::worker::speaker_embedding_request_v2::{
    PreparedRecording, parse_speaker_embedding_response_v2, prepare_recording_for_embedding,
};

use super::super::util::{
    FileRunTracker, FileStage, FileTaskOutcome, RunnerEventSink, drain_supervised_file_tasks,
    spawn_supervised_file_task,
};
use super::audio_output::FileOutput;
use super::audio_task::{AudioFileTask, AudioTaskReporting, run_audio_file_task};
use super::media_search::resolve_transcript_media;
use super::transcript_input::{StagedTranscript, read_retained_transcript};

/// The worker-backed embedding capability, as the pipeline sees it.
///
/// The pipeline depends on the TRAIT, so the whole decision path is provable
/// against a fake, and production still cannot ask the worker about a span that
/// never went through `PreparedPcm::locate`: the trait method consumes an
/// `EmbeddingRequest`, which only `identify_speakers` builds.
struct WorkerEmbedding {
    pool: Arc<WorkerPool>,
    route: crate::worker::pool::GpuRoute,
    recording: PreparedRecording,
    // Held so the prepared PCM file outlives every request that references it.
    // Dropping the runtime deletes the artifact, and a request naming a file
    // the worker can no longer open fails in a way that reads like a worker
    // fault rather than a lifetime bug.
    _artifacts: crate::worker::artifacts_v2::PreparedArtifactRuntimeV2,
}

#[async_trait]
impl SpeakerEmbeddingInference for WorkerEmbedding {
    async fn embed(
        &self,
        request: EmbeddingRequest,
    ) -> Result<EmbeddingResponse, EmbeddingInferenceFailure> {
        let response = self
            .pool
            .dispatch_routed_v2(&self.route, &self.recording.request_for(&request))
            .await
            .map_err(EmbeddingInferenceFailure::from)?;

        parse_speaker_embedding_response_v2(&response, &request)
            .map_err(EmbeddingInferenceFailure::from)
    }
}

/// Per-file task: read the transcript, score it, hand back the evidence.
struct SpeakerIdentityTask {
    filename: String,
    transcript: ValidChatFile,
    audio_path: PathBuf,
    media_display: String,
    pool: Arc<WorkerPool>,
    route: crate::worker::pool::GpuRoute,
    options: crate::options::SpeakerIdentifyOptions,
}

#[async_trait]
impl AudioFileTask for SpeakerIdentityTask {
    /// The serialized evidence document.
    type AttemptOutput = FileOutput;

    async fn run_attempt(
        &mut self,
        _progress_tx: crate::runner::util::ProgressSender,
    ) -> Result<Self::AttemptOutput, ServerError> {
        let tiers = TierSelection::from_option(&self.options.tiers);
        let utterances = read_utterances(self.transcript.document(), &tiers);

        let model_revision = pinned_embedding_revision()?;

        // Decoded ONCE. Every enrolled span and every utterance indexes into
        // this one decode, which is what makes their vectors comparable: two
        // embeddings from separately decoded files can differ for reasons that
        // have nothing to do with who was speaking.
        let artifacts =
            crate::worker::artifacts_v2::PreparedArtifactRuntimeV2::new("speaker_embedding_v2")?;
        let recording =
            prepare_recording_for_embedding(artifacts.store(), &self.audio_path).await?;
        let prepared = recording.prepared;

        let inference = WorkerEmbedding {
            pool: self.pool.clone(),
            route: self.route.clone(),
            recording,
            _artifacts: artifacts,
        };

        let facts = RunFacts {
            transcript: self.filename.clone(),
            media: self.media_display.clone(),
            prepared_sample_rate_hz: prepared.sample_rate_hz(),
            embedding_backend: crate::types::worker_v2::SpeakerEmbeddingBackendV2::Pyannote,
            embedding_model_revision: model_revision,
            tiers: tiers.recorded(),
            produced_by: format!("batchalign3 {}", crate::build_hash()),
        };

        let evidence = identify_speakers(
            facts,
            &self.options.enrollments,
            &utterances,
            prepared,
            &ThresholdPolicy::new(self.options.threshold),
            self.options.permutation,
            &inference,
        )
        .await?;

        // Evidence, not CHAT: the transcript is not rewritten by this command.
        FileOutput::evidence_json(&evidence, "speaker-identity evidence", &self.filename)
    }

    async fn finalize_success(
        self,
        output: Self::AttemptOutput,
    ) -> Result<FileOutput, ServerError> {
        Ok(output)
    }
}

/// Dispatch `speaker-identify` over every pending file.
pub async fn dispatch_speaker_identity(
    job: &RunnerJobSnapshot,
    host: &DispatchHostContext,
    pool: Arc<WorkerPool>,
) -> crate::runner::DispatchEnd {
    use crate::runner::DispatchEnd;
    use crate::runner::refuse;

    let job_id = &job.identity.job_id;
    let sink = host.sink().clone();

    let CommandOptions::SpeakerIdentify(options) = &job.dispatch.options else {
        return DispatchEnd::Refused(refuse(
            job,
            "speaker-identify job carries options for another command; its row is corrupt"
                .to_owned(),
        ));
    };

    // Speaker embedding is language-independent, but the pool still needs a
    // concrete key. Refused rather than invented, exactly as the other audio
    // commands do.
    let Some(pool_key) = job.dispatch.lang.as_resolved().cloned() else {
        return DispatchEnd::Refused(refuse(
            job,
            format!(
                "speaker-identify requires `--lang <iso3>`; got '{}'.",
                job.dispatch.lang
            ),
        ));
    };
    // One route for the whole job, so every embedding request reaches the
    // worker the probe selected and prepared: the plan routing probed with,
    // whose speaker model is the embedding model.
    let route = match pool.gpu_route(
        &crate::worker::pool::GpuModelPlan::speaker_identity(),
        crate::worker::pool::GpuTask::Speaker,
        pool_key,
    ) {
        Ok(route) => route,
        Err(refusal) => {
            return DispatchEnd::Refused(refuse(
                job,
                format!("cannot run speaker-identify: {refusal}"),
            ));
        }
    };

    let mut tasks = Vec::new();
    for file in &job.pending_files {
        if job.cancel_token.is_cancelled() {
            break;
        }
        let job = job.clone();
        let host = host.clone();
        let sink = sink.clone();
        let pool = pool.clone();
        let route = route.clone();
        let options = options.clone();
        let file = file.clone();
        let filename = file.filename().clone();

        tasks.push(spawn_supervised_file_task(
            filename,
            "speaker-identify file task",
            async move { process_one_file(&job, &host, sink, pool, route, options, &file).await },
        ));
    }

    let abnormal_exits = drain_supervised_file_tasks(sink.as_ref(), &job.cancel_token, tasks).await;
    if abnormal_exits > 0 {
        warn!(
            job_id = %job_id,
            abnormal_exits,
            "Supervised speaker-identify file tasks exited abnormally"
        );
    }
    DispatchEnd::Dispatched
}

async fn process_one_file(
    job: &RunnerJobSnapshot,
    host: &DispatchHostContext,
    sink: Arc<dyn RunnerEventSink>,
    pool: Arc<WorkerPool>,
    route: crate::worker::pool::GpuRoute,
    options: crate::options::SpeakerIdentifyOptions,
    file: &crate::store::PendingJobFile,
) -> FileTaskOutcome {
    let filename = file.filename().as_ref();
    let lifecycle = FileRunTracker::new(sink.as_ref(), filename);

    lifecycle
        .begin_first_attempt(WorkUnitKind::FileInfer, FileStage::Reading)
        .await;

    let StagedTranscript {
        transcript,
        read_path,
    } = match read_retained_transcript(job, file, &lifecycle).await {
        Ok(staged) => staged,
        Err(outcome) => return outcome,
    };

    lifecycle.stage(FileStage::ResolvingAudio).await;
    let original_audio_path = match resolve_transcript_media(
        job,
        host,
        filename,
        read_path.as_path(),
        || crate::media::DeclaredMedia::from_document(transcript.document()),
        None,
    )
    .await
    {
        Ok(path) => path,
        Err(unresolved) => {
            return lifecycle
                .fail(&unresolved.message, FailureCategory::Validation)
                .await
                .into();
        }
    };

    let audio_path = match crate::ensure_wav::ensure_wav(&original_audio_path, None).await {
        Ok(path) => path,
        Err(error) => {
            return lifecycle
                .fail(
                    &format!("Media conversion failed for {filename}: {error}"),
                    FailureCategory::Validation,
                )
                .await
                .into();
        }
    };

    let media_display = original_audio_path.to_string_lossy().to_string();
    let task = SpeakerIdentityTask {
        filename: filename.to_owned(),
        transcript,
        audio_path,
        media_display,
        pool,
        route,
        options,
    };

    run_audio_file_task(
        job,
        sink.clone(),
        file,
        &lifecycle,
        AudioTaskReporting {
            work_unit_kind: WorkUnitKind::FileInfer,
            running_stage: FileStage::Processing,
            command_label: "Speaker identification",
        },
        task,
    )
    .await
}
