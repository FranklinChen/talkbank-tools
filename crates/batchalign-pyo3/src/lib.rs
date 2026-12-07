// Test code is exempt from this crate's `deny`-level panic lints: assertion
// macros panic by design.
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unreachable,
        clippy::todo,
        clippy::unimplemented
    )
)]
//! `PyO3` worker runtime for batchalign3.
//!
//! This crate is the thin Rust↔Python boundary for batchalign3's ML worker
//! processes. Python workers are stateless inference endpoints; this crate
//! provides:
//!
//! - `worker_protocol`: IPC message dispatch (health, capabilities, infer,
//!   `batch_infer`, `execute_v2`)
//! - `worker_asr_exec`: ASR execution (Whisper, HK providers)
//! - `worker_fa_exec`: Forced alignment execution
//! - `worker_media_exec`: Speaker diarization, `OpenSMILE`, AVQI
//! - `worker_text_exec`: Batched text-task executor control plane
//! - `worker_text_results`: Text task result normalization + token alignment
//! - `worker_artifacts`: Prepared artifact loading from IPC attachments
//! - `cantonese_asr_bridge`: HK/Cantonese provider projection + normalization,
//!   with `FunASR` segment admission in its `funasr_projection` child module
//!
//! **See also:** [Interface Map](../../INTERFACE_MAP.md) for unified documentation of all
//! Python/Rust boundaries, including Python caller locations and schema definitions.

mod cantonese_asr_bridge;
pub(crate) mod error;
pub(crate) mod py_json_bridge;
mod whisper_alignment;
mod worker_artifacts;
mod worker_asr_exec;
mod worker_execute;
mod worker_fa_exec;
mod worker_media_exec;
mod worker_protocol;
mod worker_stdio;
mod worker_text_exec;
mod worker_text_results;

use pyo3::prelude::*;

/// Initialize tracing subscriber for structured logging.
///
/// Uses the `BATCHALIGN_RUST_LOG` env var for filtering (default: `warn`).
/// Safe to call multiple times, `try_init` is a no-op if already initialized.
fn init_rust_tracing() {
    use tracing_subscriber::EnvFilter;
    let filter =
        EnvFilter::try_from_env("BATCHALIGN_RUST_LOG").unwrap_or_else(|_| EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_writer(std::io::stderr)
        .try_init();
}

/// The worker's FEATS repair, decided in Rust
/// (`batchalign_types::worker_v2::repair_feats`): the FEATS left (`None` when
/// no feature is left) and each removed `(feature, value)`, so the worker
/// removes exactly what the server would refuse and never classifies a value
/// itself.
#[pyfunction]
fn repair_feats(feats: &str) -> (Option<String>, Vec<(String, String)>) {
    let repaired = batchalign_types::worker_v2::repair_feats(feats);
    (
        repaired.feats,
        repaired
            .removed
            .into_iter()
            .map(|removed| (removed.feature, String::from(removed.value)))
            .collect(),
    )
}

/// The worker's lemma test, decided in Rust
/// (`batchalign_types::worker_v2::is_punctuation_lemma`): whether `lemma` is
/// punctuation only for a word `text` that has letters, so the worker
/// replaces exactly the lemma the server would refuse and never classifies a
/// lemma itself.
#[pyfunction]
fn is_punctuation_lemma(text: &str, lemma: &str) -> bool {
    batchalign_types::worker_v2::is_punctuation_lemma(text, lemma)
}

/// The worker's padding test, decided in Rust
/// (`batchalign_types::worker_v2::PaddingValue::admit`): whether `value` is
/// model padding (`<PAD>`, `<UNK>`), the test the server's feature admission
/// and relation admission apply, so the worker rewrites exactly the relation
/// the server would refuse and never classifies a label itself.
#[pyfunction]
fn is_padding_value(value: &str) -> bool {
    batchalign_types::worker_v2::PaddingValue::admit(value).is_some()
}

/// `batchalign_core`: Rust worker runtime for batchalign3.
#[pymodule]
fn batchalign_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    init_rust_tracing();
    m.add_function(wrap_pyfunction!(
        whisper_alignment::whisper_lexical_frame_indices,
        m
    )?)?;

    // Typed boundary exceptions. Python `batchalign/errors.py`
    // re-exports these so application catch sites match by class
    // rather than parsing the message string. See
    // `book/src/architecture/errors-and-validation/python-rust-errors.md`.
    let py = m.py();
    m.add("BatchalignError", py.get_type::<error::BatchalignError>())?;
    m.add(
        "CHATValidationException",
        py.get_type::<error::CHATValidationException>(),
    )?;
    m.add(
        "DocumentValidationException",
        py.get_type::<error::DocumentValidationException>(),
    )?;
    m.add(
        "ConfigNotFoundError",
        py.get_type::<error::ConfigNotFoundError>(),
    )?;
    m.add("ConfigError", py.get_type::<error::ConfigError>())?;
    m.add(
        "PayloadTooLargeError",
        py.get_type::<error::PayloadTooLargeError>(),
    )?;
    m.add("SkipFileWarning", py.get_type::<error::SkipFileWarning>())?;
    m.add(
        "ArtifactInputError",
        py.get_type::<error::ArtifactInputError>(),
    )?;

    // Worker protocol dispatch
    m.add_class::<worker_stdio::ProtocolStdin>()?;
    m.add_function(wrap_pyfunction!(worker_stdio::open_protocol_stdin, m)?)?;
    m.add_class::<worker_protocol::PendingProtocolRequest>()?;
    m.add_class::<worker_protocol::ImmediateProtocolReply>()?;
    m.add_function(wrap_pyfunction!(
        worker_protocol::prepare_protocol_message,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        worker_protocol::dispatch_protocol_message,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(worker_protocol::error_envelope, m)?)?;
    m.add_function(wrap_pyfunction!(
        worker_protocol::error_kind_ends_worker,
        m
    )?)?;
    // The error kinds' wire spellings, from the one Rust list, so Python's
    // type-level spelling (the stub's `WorkerErrorKind`) is checked against
    // it rather than kept in step by hand.
    m.add(
        "WORKER_ERROR_KINDS",
        pyo3::types::PyTuple::new(
            m.py(),
            batchalign_types::worker_v2::WorkerErrorKind::ALL
                .iter()
                .map(|kind| kind.wire_name()),
        )?,
    )?;

    // ISO 639-3 to ISO 639-1, from the one Rust table, so the worker's
    // Stanza capability table maps languages through the same standard the
    // server does rather than through a second copy (`pycountry`).
    m.add(
        "ISO_639_1_PAIRS",
        pyo3::types::PyTuple::new(
            m.py(),
            batchalign_types::iso639_part1::pairs()
                .map(|(alpha_3, part1)| (alpha_3, part1.as_str())),
        )?,
    )?;

    // What counts as model padding in a feature value, from the one Rust
    // test the server's FEATS admission and repair deserialization use.
    m.add_function(wrap_pyfunction!(repair_feats, m)?)?;
    // Likewise what counts as a punctuation-only lemma, from the one Rust
    // test the server's UD word admission and lemma-repair deserialization
    // use.
    m.add_function(wrap_pyfunction!(is_punctuation_lemma, m)?)?;
    m.add_function(wrap_pyfunction!(is_padding_value, m)?)?;

    // Every processor a Stanza catalog entry can ship, in Rust's order: the
    // closed set the server's registry parses a worker's catalog report by.
    m.add(
        "STANZA_PROCESSORS",
        pyo3::types::PyTuple::new(
            m.py(),
            batchalign_types::stanza_catalog::StanzaProcessor::ALL
                .map(|processor| processor.wire_name()),
        )?,
    )?;

    // Each Stanza-backed command's processor requirement, from the one
    // closed table the server admits languages by, so the worker builds its
    // pipelines from the same sets rather than from copies.
    m.add(
        "STANZA_REQUIREMENTS",
        pyo3::types::PyTuple::new(
            m.py(),
            batchalign_types::stanza_catalog::StanzaRequirement::ALL.map(|requirement| {
                (
                    requirement.wire_name(),
                    requirement
                        .processors()
                        .iter()
                        .map(|processor| processor.wire_name())
                        .collect::<Vec<_>>(),
                )
            }),
        )?,
    )?;

    // Worker V2 execution
    m.add_function(wrap_pyfunction!(
        worker_asr_exec::execute_asr_request_v2,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        worker_fa_exec::execute_forced_alignment_request_v2,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        worker_media_exec::execute_opensmile_request_v2,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        worker_media_exec::execute_avqi_request_v2,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        worker_media_exec::execute_speaker_request_v2,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        worker_media_exec::execute_speaker_embedding_request_v2,
        m
    )?)?;
    m.add_class::<worker_text_results::PyRealignLanguage>()?;
    m.add_function(wrap_pyfunction!(worker_text_results::align_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(
        worker_text_exec::execute_morphosyntax_request_v2,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        worker_text_exec::execute_utseg_request_v2,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        worker_text_exec::execute_translate_request_v2,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        worker_text_exec::execute_coref_request_v2,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        worker_text_exec::execute_word_segmentation_request_v2,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        worker_text_exec::execute_ud_pieces_request_v2,
        m
    )?)?;

    // Worker artifact loaders

    // HK/Cantonese ASR bridges
    m.add_function(wrap_pyfunction!(
        cantonese_asr_bridge::funaudio_segments_to_asr,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        cantonese_asr_bridge::tencent_result_detail_to_asr,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        cantonese_asr_bridge::aliyun_sentences_to_asr,
        m
    )?)?;
    Ok(())
}
