//! Rust-owned worker-protocol V2 prepared-audio executor control plane.
//!
//! **See also:** [`INTERFACE_MAP.md`](../../../INTERFACE_MAP.md) for:
//! - Section "4. Media Analysis V2: `OpenSMILE`" → `batchalign/worker/_opensmile_v2.py`
//! - Section "5. Media Analysis V2: AVQI" → `batchalign/worker/_avqi_v2.py`
//! - Section "6. Media Analysis V2: Speaker Diarization" → `batchalign/worker/_speaker_v2.py`

use std::collections::BTreeSet;

use batchalign_types::worker_v2::{
    AvqiResultV2, OpenSmileResultV2, PyannoteAiModelV2, SpeakerEmbeddingRequestV2,
    SpeakerEmbeddingResultV2, SpeakerHostCallV2, SpeakerInferenceEvidenceV2, SpeakerInputV2,
    SpeakerResultV2, SpeakerRuntimeV2, TaskRequestV2, TaskResultV2,
};
use numpy::IntoPyArray;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use crate::worker_artifacts::require_mono_prepared_audio;
use crate::worker_execute::{
    ExecuteFailure, LoadedRunner, ValidatedRequestV2, admit_loaded_host, execute_request_v2,
    extract_task_payload, parse_host_output,
};

fn parse_opensmile_result(
    response: &Bound<'_, PyAny>,
) -> Result<OpenSmileResultV2, ExecuteFailure> {
    parse_host_output(response, "openSMILE")
}

fn parse_avqi_result(response: &Bound<'_, PyAny>) -> Result<AvqiResultV2, ExecuteFailure> {
    parse_host_output(response, "AVQI")
}

fn parse_speaker_result(
    response: &Bound<'_, PyAny>,
    expected: SpeakerRuntimeV2,
) -> Result<SpeakerResultV2, ExecuteFailure> {
    let parsed: SpeakerResultV2 = parse_host_output(response, "speaker")?;
    // Each segment's bounds are an `AdmittedInterval`, refused at parse when
    // inverted, so only the evidence's runtime is checked here. The model is
    // not in the provider's output; the request named it, and the cache
    // namespace derived from the request keeps two models' evidence apart.
    match (&parsed.evidence, expected) {
        (SpeakerInferenceEvidenceV2::PyannoteAi { .. }, SpeakerRuntimeV2::PyannoteAi)
        | (SpeakerInferenceEvidenceV2::Pyannote { .. }, SpeakerRuntimeV2::Pyannote) => Ok(parsed),
        _ => Err(ExecuteFailure::Runtime(format!(
            "speaker host evidence does not match requested runtime {expected:?}"
        ))),
    }
}

fn run_opensmile(
    py: Python<'_>,
    request: ValidatedRequestV2<'_>,
    runner: LoadedRunner,
) -> Result<TaskResultV2, ExecuteFailure> {
    let opensmile_request = extract_task_payload(
        &request,
        |payload| match payload {
            TaskRequestV2::Opensmile(value) => Some(value),
            _ => None,
        },
        "openSMILE",
    )?;
    let audio = require_mono_prepared_audio(
        &request.attachments,
        opensmile_request.audio_ref_id.as_ref(),
        "openSMILE V2",
    )?;
    let audio_array = audio.samples()?.into_pyarray(py);
    let descriptor = audio.descriptor();
    let response = runner.call1(
        py,
        (
            audio_array,
            descriptor.sample_rate_hz.0,
            opensmile_request.feature_set.as_str(),
            opensmile_request.feature_level.as_str(),
            descriptor.path.as_ref(),
        ),
    )?;
    Ok(TaskResultV2::OpensmileResult(parse_opensmile_result(
        &response,
    )?))
}

fn run_avqi(
    py: Python<'_>,
    request: ValidatedRequestV2<'_>,
    runner: LoadedRunner,
) -> Result<TaskResultV2, ExecuteFailure> {
    let avqi_request = extract_task_payload(
        &request,
        |payload| match payload {
            TaskRequestV2::Avqi(value) => Some(value),
            _ => None,
        },
        "AVQI",
    )?;
    let cs_audio = require_mono_prepared_audio(
        &request.attachments,
        avqi_request.cs_audio_ref_id.as_ref(),
        "AVQI V2",
    )?;
    let sv_audio = require_mono_prepared_audio(
        &request.attachments,
        avqi_request.sv_audio_ref_id.as_ref(),
        "AVQI V2",
    )?;
    let cs_audio_array = cs_audio.samples()?.into_pyarray(py);
    let sv_audio_array = sv_audio.samples()?.into_pyarray(py);
    let cs_descriptor = cs_audio.descriptor();
    let sv_descriptor = sv_audio.descriptor();
    let response = runner.call1(
        py,
        (
            cs_audio_array,
            cs_descriptor.sample_rate_hz.0,
            sv_audio_array,
            sv_descriptor.sample_rate_hz.0,
            cs_descriptor.path.as_ref(),
            sv_descriptor.path.as_ref(),
        ),
    )?;
    Ok(TaskResultV2::AvqiResult(parse_avqi_result(&response)?))
}

fn run_speaker(
    py: Python<'_>,
    request: ValidatedRequestV2<'_>,
    host: &Bound<'_, PyAny>,
) -> Result<TaskResultV2, ExecuteFailure> {
    let speaker_request = extract_task_payload(
        &request,
        |payload| match payload {
            TaskRequestV2::Speaker(value) => Some(value),
            _ => None,
        },
        "speaker",
    )?;
    let audio_ref_id = match &speaker_request.input {
        SpeakerInputV2::PreparedAudio(value) => value.audio_ref_id.as_ref(),
    };
    let audio = require_mono_prepared_audio(
        &request.attachments,
        audio_ref_id,
        "worker protocol V2 speaker",
    )?;
    // The count crosses as the tagged value it is (estimate, exactly N, at
    // least N) and is parsed once, by the Python mirror's adapter, into the
    // model the runner takes. Serialized rather than assembled here, so the
    // tags are serde's and the generated schema's.
    //
    // It once crossed as `.unwrap_or(2)` of an optional count, which made
    // "estimate" indistinguishable from "exactly two", and then as the bare
    // optional, which could not say "at least".
    let speakers = speaker_count_for_python(py, speaker_request.speakers)?;
    // The host is the load the request's backend runs on: local pyannote,
    // or the pyannoteAI client, which serves every hosted model. Its own
    // runtime is checked against the request's, and each host is called with
    // only what it can use: the hosted runner is told the model, the local
    // runner is told nothing more, so neither can be handed the other's work.
    let call = speaker_request.backend.host_call();
    let runtime = call.runtime();
    let runner = admit_loaded_host(host, runtime, "speaker")?;
    let audio_array = audio.samples()?.into_pyarray(py);
    let sample_rate_hz = audio.descriptor().sample_rate_hz.0;
    let response = match call {
        SpeakerHostCallV2::PyannoteAi(model) => runner.call1(
            py,
            (
                audio_array,
                sample_rate_hz,
                speakers,
                pyannote_ai_model_for_python(py, model)?,
            ),
        )?,
        SpeakerHostCallV2::Pyannote => runner.call1(py, (audio_array, sample_rate_hz, speakers))?,
    };
    Ok(TaskResultV2::SpeakerResult(parse_speaker_result(
        &response, runtime,
    )?))
}

/// An attribute of the Python mirror module, `batchalign.worker._types_v2`.
fn types_v2_attr<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    PyModule::import(py, "batchalign.worker._types_v2").and_then(|module| module.getattr(name))
}

/// The hosted model as the Python mirror's `PyannoteAiModelV2` member, built
/// from its serde spelling (the provider's own model name), so the two
/// languages share one name, held to the generated schema.
fn pyannote_ai_model_for_python(
    py: Python<'_>,
    model: PyannoteAiModelV2,
) -> Result<Bound<'_, PyAny>, ExecuteFailure> {
    let raw = crate::py_json_bridge::serde_to_py(py, &model, "the pyannoteAI model")
        .map_err(ExecuteFailure::Runtime)?;
    types_v2_attr(py, "PyannoteAiModelV2")
        .and_then(|enum_type| enum_type.call1((raw,)))
        .map_err(|error| ExecuteFailure::Runtime(error.to_string()))
}

/// The request's speaker count as the Python mirror's `SpeakerCountV2` model.
fn speaker_count_for_python(
    py: Python<'_>,
    speakers: batchalign_types::worker_v2::SpeakerCountV2,
) -> Result<Bound<'_, PyAny>, ExecuteFailure> {
    let runtime = |error: PyErr| ExecuteFailure::Runtime(error.to_string());
    let raw = crate::py_json_bridge::serde_to_py(
        py,
        &speakers,
        "the worker protocol V2 speaker request's count",
    )
    .map_err(ExecuteFailure::Runtime)?;
    types_v2_attr(py, "SPEAKER_COUNT_V2")
        .and_then(|adapter| adapter.call_method1("validate_python", (raw,)))
        .map_err(runtime)
}

/// Check that the host answered about EXACTLY the spans it was asked about.
///
/// The request and the response are two sequences of the same length carrying
/// the same ids, which is the shape that misattributes one speaker's acoustic
/// evidence to another utterance when the two drift apart. An arity check
/// alone does not catch a reordering or a substitution, so the ids are
/// compared as sets and any disagreement is refused rather than reconciled.
fn require_answers_for_exactly_the_requested_spans(
    request: &SpeakerEmbeddingRequestV2,
    result: &SpeakerEmbeddingResultV2,
) -> Result<(), ExecuteFailure> {
    let asked: BTreeSet<&str> = request
        .spans
        .iter()
        .map(|span| span.span_id.as_ref())
        .collect();
    let answered: BTreeSet<&str> = result
        .spans
        .iter()
        .map(|span| span.span_id.as_ref())
        .collect();
    if asked != answered {
        return Err(ExecuteFailure::Runtime(format!(
            "speaker embedding host answered about {} span(s) and was asked about {}",
            answered.len(),
            asked.len()
        )));
    }
    if answered.len() != result.spans.len() {
        return Err(ExecuteFailure::Runtime(
            "speaker embedding host answered about one span more than once".to_owned(),
        ));
    }
    Ok(())
}

fn run_speaker_embedding(
    py: Python<'_>,
    request: ValidatedRequestV2<'_>,
    host: &Bound<'_, PyAny>,
) -> Result<TaskResultV2, ExecuteFailure> {
    let embedding_request = extract_task_payload(
        &request,
        |payload| match payload {
            TaskRequestV2::SpeakerEmbedding(value) => Some(value),
            _ => None,
        },
        "speaker embedding",
    )?;
    let audio = require_mono_prepared_audio(
        &request.attachments,
        embedding_request.audio_ref_id.as_ref(),
        "worker protocol V2 speaker embedding",
    )?;
    let runner = admit_loaded_host(host, embedding_request.backend, "speaker-embedding")?;

    // Preserve the V2 request schema across the Rust/Python boundary. Passing
    // JSON lets Python validate named fields instead of rebuilding typed
    // requests from positional tuples.
    let spans_json = serde_json::to_string(&embedding_request.spans)
        .map_err(|error| ExecuteFailure::Runtime(error.to_string()))?;

    let audio_array = audio.samples()?.into_pyarray(py);
    let response = runner.call1(
        py,
        (audio_array, audio.descriptor().sample_rate_hz.0, spans_json),
    )?;

    let parsed: SpeakerEmbeddingResultV2 = parse_host_output(&response, "speaker embedding")?;
    require_answers_for_exactly_the_requested_spans(embedding_request, &parsed)?;
    Ok(TaskResultV2::SpeakerEmbeddingResult(parsed))
}

/// Execute one openSMILE request with the analysis its (model-free) load
/// recorded.
#[pyfunction]
pub fn execute_opensmile_request_v2(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    prepared_audio_runner: Py<PyAny>,
) -> PyResult<String> {
    let runner = LoadedRunner::of_host(prepared_audio_runner);
    execute_request_v2(request, |request| run_opensmile(py, request, runner))
}

/// Execute one AVQI request with the analysis its (model-free) load recorded.
#[pyfunction]
pub fn execute_avqi_request_v2(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    prepared_audio_runner: Py<PyAny>,
) -> PyResult<String> {
    let runner = LoadedRunner::of_host(prepared_audio_runner);
    execute_request_v2(request, |request| run_avqi(py, request, runner))
}

/// Execute one diarization request on `loaded`, the host the request's
/// speaker load built (`LoadedDiarization` on the Python side): its
/// `backend` and `runner` are read from it.
#[pyfunction]
pub fn execute_speaker_request_v2(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    loaded: &Bound<'_, PyAny>,
) -> PyResult<String> {
    execute_request_v2(request, |request| run_speaker(py, request, loaded))
}

/// Execute one embedding request on `loaded`, the host the embedding load
/// built (`LoadedSpeakerEmbedding` on the Python side).
#[pyfunction]
pub fn execute_speaker_embedding_request_v2(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    loaded: &Bound<'_, PyAny>,
) -> PyResult<String> {
    execute_request_v2(request, |request| {
        run_speaker_embedding(py, request, loaded)
    })
}
