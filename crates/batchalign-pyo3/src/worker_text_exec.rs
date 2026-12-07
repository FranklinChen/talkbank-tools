//! Rust-owned worker-protocol V2 text-task executor control plane.
//!
//! The four batched text tasks (morphosyntax, utseg, translate, coref) were
//! the odd executors out: five audio/media executors were Rust control plane
//! over a Python model runner, while these were Python control plane over a
//! Python model runner (`_text_v2.py`), carrying a private copy of everything
//! `worker_execute` consolidates: response building with hand-threaded
//! elapsed times, four task extractors, and a six-arm exception ladder
//! written at four call sites. This module is that control plane, ported.
//!
//! Python keeps exactly one thing per task: a runner adapter that builds the
//! host's `BatchInferRequest` from the typed arguments, manages the progress
//! callback where the host reads one, and calls the loaded model. See
//! `batchalign/worker/_text_v2.py`.
//!
//! Word segmentation joined later, on the same control plane, with a runner
//! that holds no model: see `run_word_segmentation`. Universal Dependencies
//! pieces joined after it, with a runner over the morphosyntax host's Stanza:
//! see `run_ud_pieces`.
//!
//! **See also:** [`INTERFACE_MAP.md`](../../../INTERFACE_MAP.md) section
//! "7. Text Task Result Normalization" for the shared result contracts.

use batchalign_types::worker::BatchInferResponse;
use batchalign_types::worker_v2::{
    ExecuteRequestV2, TaskRequestV2, TaskResultV2, UdPiecesResultV2, WordSegmentationResultV2,
};
use pyo3::prelude::*;

use crate::worker_artifacts::{ArtifactFailure, load_json_attachment_text};
use crate::worker_execute::{
    ExecuteFailure, LoadedRunner, ValidatedRequestV2, execute_request_v2, extract_task_payload,
    parse_host_output,
};
use crate::worker_text_results::{
    TextResultShapeError, normalize_coref_result, normalize_morphosyntax_result,
    normalize_translation_result, normalize_utseg_result,
};

/// A prepared text batch, loaded and counted against the request's metadata.
///
/// The only constructor checks the item count, so a runner adapter cannot be
/// handed a batch whose length disagrees with what the request declared.
struct CountedBatch {
    /// The batch JSON text: for a prepared-text artifact these are the frozen
    /// bytes exactly as Rust wrote them, for an inline value one
    /// serialization of it. The Python adapter parses this into its own
    /// typed models (pydantic validation is the model-side boundary).
    json: String,
}

/// Counting probe: `IgnoredAny` items make this a length check, not a parse
/// of the batch's content, so a large batch is walked once without building
/// values.
#[derive(serde::Deserialize)]
struct BatchItemsProbe {
    items: Vec<serde::de::IgnoredAny>,
}

impl CountedBatch {
    fn load(
        request: &ExecuteRequestV2,
        payload_ref_id: &str,
        expected_count: u32,
        task: &str,
    ) -> Result<Self, ExecuteFailure> {
        let json = load_json_attachment_text(&request.attachments, payload_ref_id)?;
        let actual_count = match serde_json::from_str::<BatchItemsProbe>(&json) {
            Ok(probe) => probe.items.len(),
            Err(probe_error) => {
                // Two different defects fail the probe, and they carry
                // different wire codes (adjudicated 2026-08-21): a frozen
                // artifact that is not valid JSON is corrupt STORAGE
                // (`attachment_unreadable`), while valid JSON with no items
                // list is a malformed PAYLOAD (`invalid_payload`).
                return Err(match serde_json::from_str::<serde::de::IgnoredAny>(&json) {
                    Ok(_) => ExecuteFailure::InvalidPayload(format!(
                        "worker protocol V2 {task} payload must carry an items list"
                    )),
                    Err(_) => ArtifactFailure::Unreadable(format!(
                        "worker protocol V2 attachment {payload_ref_id:?} held \
                         invalid JSON: {probe_error}"
                    ))
                    .into(),
                });
            }
        };
        if actual_count != expected_count as usize {
            return Err(ExecuteFailure::InvalidPayload(format!(
                "worker protocol V2 {task} payload had {actual_count} items, \
                 expected {expected_count}"
            )));
        }
        Ok(Self { json })
    }
}

/// Wrap a normalization refusal in the established per-task message prefix
/// the Python test matrix asserts on.
fn host_output_error(task: &str, error: TextResultShapeError) -> ExecuteFailure {
    let TextResultShapeError(message) = error;
    ExecuteFailure::Runtime(format!("invalid {task} host output: {message}"))
}

fn run_morphosyntax(
    py: Python<'_>,
    request: ValidatedRequestV2<'_>,
    runner: LoadedRunner,
) -> Result<TaskResultV2, ExecuteFailure> {
    let task_request = extract_task_payload(
        &request,
        |payload| match payload {
            TaskRequestV2::Morphosyntax(value) => Some(value),
            _ => None,
        },
        "morphosyntax",
    )?;
    let batch = CountedBatch::load(
        &request,
        task_request.payload_ref_id.as_ref(),
        task_request.item_count,
        "morphosyntax",
    )?;
    let response = runner.call1(
        py,
        (
            request.request_id.as_ref(),
            task_request.lang.as_ref(),
            batch.json.as_str(),
            task_request.retokenize,
        ),
    )?;
    let response: BatchInferResponse = parse_host_output(&response, "morphosyntax")?;
    Ok(TaskResultV2::MorphosyntaxResult(
        normalize_morphosyntax_result(&response, task_request.item_count as usize)
            .map_err(|error| host_output_error("morphosyntax", error))?,
    ))
}

fn run_utseg(
    py: Python<'_>,
    request: ValidatedRequestV2<'_>,
    runner: LoadedRunner,
) -> Result<TaskResultV2, ExecuteFailure> {
    let task_request = extract_task_payload(
        &request,
        |payload| match payload {
            TaskRequestV2::Utseg(value) => Some(value),
            _ => None,
        },
        "utseg",
    )?;
    let batch = CountedBatch::load(
        &request,
        task_request.payload_ref_id.as_ref(),
        task_request.item_count,
        "utseg",
    )?;
    let response = runner.call1(
        py,
        (
            task_request.lang.as_ref(),
            batch.json.as_str(),
            task_request.segmenter.as_wire_str(),
        ),
    )?;
    let response: BatchInferResponse = parse_host_output(&response, "utseg")?;
    Ok(TaskResultV2::UtsegResult(
        normalize_utseg_result(&response, task_request.item_count as usize)
            .map_err(|error| host_output_error("utseg", error))?,
    ))
}

fn run_translate(
    py: Python<'_>,
    request: ValidatedRequestV2<'_>,
    runner: LoadedRunner,
) -> Result<TaskResultV2, ExecuteFailure> {
    let task_request = extract_task_payload(
        &request,
        |payload| match payload {
            TaskRequestV2::Translate(value) => Some(value),
            _ => None,
        },
        "translate",
    )?;
    let batch = CountedBatch::load(
        &request,
        task_request.payload_ref_id.as_ref(),
        task_request.item_count,
        "translate",
    )?;
    let response = runner.call1(
        py,
        (
            task_request.source_lang.as_ref(),
            task_request.target_lang.as_ref(),
            batch.json.as_str(),
        ),
    )?;
    let response: BatchInferResponse = parse_host_output(&response, "translate")?;
    Ok(TaskResultV2::TranslationResult(
        normalize_translation_result(&response, task_request.item_count as usize)
            .map_err(|error| host_output_error("translate", error))?,
    ))
}

fn run_coref(
    py: Python<'_>,
    request: ValidatedRequestV2<'_>,
    runner: LoadedRunner,
) -> Result<TaskResultV2, ExecuteFailure> {
    let task_request = extract_task_payload(
        &request,
        |payload| match payload {
            TaskRequestV2::Coref(value) => Some(value),
            _ => None,
        },
        "coref",
    )?;
    let batch = CountedBatch::load(
        &request,
        task_request.payload_ref_id.as_ref(),
        task_request.item_count,
        "coref",
    )?;
    let response = runner.call1(py, (task_request.lang.as_ref(), batch.json.as_str()))?;
    let response: BatchInferResponse = parse_host_output(&response, "coref")?;
    Ok(TaskResultV2::CorefResult(
        normalize_coref_result(&response, task_request.item_count as usize)
            .map_err(|error| host_output_error("coref", error))?,
    ))
}

/// Word segmentation: the runner is a pure function of the segmenter named in
/// the request and the frozen batch, so there is no loaded host to require.
/// The result is admitted here only for its wire shape. That it holds one
/// token list per run, each re-spelling its run, is checked once, where the
/// words are merged, by the plan that holds the runs
/// (`SegmentationPlan::apply` in `batchalign-transform`).
fn run_word_segmentation(
    py: Python<'_>,
    request: ValidatedRequestV2<'_>,
    runner: LoadedRunner,
) -> Result<TaskResultV2, ExecuteFailure> {
    let task_request = extract_task_payload(
        &request,
        |payload| match payload {
            TaskRequestV2::WordSegmentation(value) => Some(value),
            _ => None,
        },
        "word segmentation",
    )?;
    let batch = CountedBatch::load(
        &request,
        task_request.payload_ref_id.as_ref(),
        task_request.item_count,
        "word segmentation",
    )?;
    let response = runner.call1(
        py,
        (task_request.segmenter.as_wire_str(), batch.json.as_str()),
    )?;
    let result: WordSegmentationResultV2 = parse_host_output(&response, "word segmentation")?;
    Ok(TaskResultV2::WordSegmentationResult(result))
}

/// Universal Dependencies pieces: the runner divides each prepared item's
/// words with the model the request names, forcing a token boundary at every
/// word boundary. The result is admitted here for its shape against the
/// request (one piece list per item). That each list re-spells its item's
/// words is checked once, where the words are held, when the pieces are
/// regrouped under them (`UdPieces` in `batchalign-transform`).
fn run_ud_pieces(
    py: Python<'_>,
    request: ValidatedRequestV2<'_>,
    runner: LoadedRunner,
) -> Result<TaskResultV2, ExecuteFailure> {
    let task_request = extract_task_payload(
        &request,
        |payload| match payload {
            TaskRequestV2::UdPieces(value) => Some(value),
            _ => None,
        },
        "UD pieces",
    )?;
    let batch = CountedBatch::load(
        &request,
        task_request.payload_ref_id.as_ref(),
        task_request.item_count,
        "UD pieces",
    )?;
    let response = runner.call1(
        py,
        (
            request.request_id.as_ref(),
            task_request.model.as_wire_str(),
            batch.json.as_str(),
        ),
    )?;
    let result: UdPiecesResultV2 = parse_host_output(&response, "UD pieces")?;
    if result.items.len() != task_request.item_count as usize {
        return Err(ExecuteFailure::Runtime(format!(
            "invalid UD pieces host output: {} items for {} sent",
            result.items.len(),
            task_request.item_count
        )));
    }
    Ok(TaskResultV2::UdPiecesResult(result))
}

#[pyfunction]
pub fn execute_ud_pieces_request_v2(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    runner: Py<PyAny>,
) -> PyResult<String> {
    let runner = LoadedRunner::of_host(runner);
    execute_request_v2(request, |request| run_ud_pieces(py, request, runner))
}

// Each text executor takes the runner of the host its load built, never an
// absent one: Python resolves the request's load once, at its boundary, and
// refuses an absent load there as `model_unavailable`.

#[pyfunction]
pub fn execute_word_segmentation_request_v2(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    runner: Py<PyAny>,
) -> PyResult<String> {
    let runner = LoadedRunner::of_host(runner);
    execute_request_v2(request, |request| {
        run_word_segmentation(py, request, runner)
    })
}

#[pyfunction]
pub fn execute_morphosyntax_request_v2(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    runner: Py<PyAny>,
) -> PyResult<String> {
    let runner = LoadedRunner::of_host(runner);
    execute_request_v2(request, |request| run_morphosyntax(py, request, runner))
}

#[pyfunction]
pub fn execute_utseg_request_v2(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    runner: Py<PyAny>,
) -> PyResult<String> {
    let runner = LoadedRunner::of_host(runner);
    execute_request_v2(request, |request| run_utseg(py, request, runner))
}

#[pyfunction]
pub fn execute_translate_request_v2(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    runner: Py<PyAny>,
) -> PyResult<String> {
    let runner = LoadedRunner::of_host(runner);
    execute_request_v2(request, |request| run_translate(py, request, runner))
}

#[pyfunction]
pub fn execute_coref_request_v2(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    runner: Py<PyAny>,
) -> PyResult<String> {
    let runner = LoadedRunner::of_host(runner);
    execute_request_v2(request, |request| run_coref(py, request, runner))
}
