//! Rust-side adapters for live worker-protocol V2 ASR results.
//!
//! The live V2 ASR worker path now returns typed `ExecuteResponseV2` payloads,
//! but the transcription pipeline still expects the established Rust
//! `AsrResponse` domain. This module keeps that normalization in Rust.

use crate::api::LanguageCode3;
use crate::transcribe::{AsrResponse, AsrToken};
use crate::types::worker_v2::{
    AsrBackendV2, AsrElementKindV2, AsrElementTimingV2, AsrIdentityMismatchV2, ExecuteResponseV2,
    SpeakerAttributionV2, TaskResultV2, WhisperChunkResultV2,
};
use crate::worker::execute_result_v2::{ExecuteFailureRead, require_success_result};
use batchalign_transform::asr_postprocess::{
    AsrElement, AsrElementKind, AsrMonologue, AsrOutput, AsrRawText, SpeakerIndex,
};
use tracing::warn;

/// Why a live V2 ASR response could not become an [`AsrResponse`].
///
/// Two different facts, kept apart: a response this build cannot lower, and a
/// response describing models the plan did not pin. The second is not a parse
/// failure at all, and flattening it into a message is what let it travel as a
/// string nobody matched on.
#[derive(Debug, thiserror::Error)]
pub enum AsrResponseAdmissionError {
    /// The worker answered with a failure rather than a result.
    ///
    /// Carried whole, not flattened into a message: it holds the protocol
    /// code, which is the part a caller can route on, beside the backend
    /// that failed, which says whether a runtime failure is worth retrying.
    #[error("{failure}")]
    Failure {
        /// The worker's report.
        failure: ExecuteFailureRead,
        /// The backend the request named.
        backend: AsrBackendV2,
        /// The product the pinned plan was billed as, which a billing
        /// refusal names.
        billed: crate::error::BilledProduct,
    },
    /// The response could not be lowered into the established ASR domain.
    #[error("{0}")]
    Lowering(String),
    /// A successful response carried another task's result.
    #[error("worker protocol V2 ASR response returned {0}")]
    WrongResult(&'static str),
    /// The worker reported models that are not the ones the plan pinned.
    #[error(transparent)]
    Identity(#[from] AsrIdentityMismatchV2),
}

impl From<AsrResponseAdmissionError> for crate::error::ServerError {
    /// Consume the admission failure once. A worker-reported failure keeps
    /// the category its protocol code names
    /// ([`ExecuteFailureRead::into_server_error`]) instead of being retyped
    /// as invalid input.
    ///
    /// Neither of the other two is invalid input either: a response this
    /// build cannot lower is the worker breaking the protocol, and a response
    /// naming other models than the pinned ones is a provenance fault of its
    /// own ([`crate::error::ServerError::AsrModelIdentity`]). Both used to be
    /// `Validation`, which the dashboard reports as "Input Refused".
    fn from(error: AsrResponseAdmissionError) -> Self {
        match error {
            AsrResponseAdmissionError::Failure {
                failure,
                backend,
                billed,
            } => failure.into_server_error(
                crate::worker::execute_result_v2::ModelLocality::of_asr(backend),
                billed,
            ),
            AsrResponseAdmissionError::Lowering(message) => {
                Self::Worker(crate::worker::error::WorkerError::Protocol(format!(
                    "ASR V2 response could not be lowered: {message}"
                )))
            }
            AsrResponseAdmissionError::WrongResult(_) => Self::Worker(
                crate::worker::error::WorkerError::Protocol(error.to_string()),
            ),
            AsrResponseAdmissionError::Identity(mismatch) => Self::AsrModelIdentity(mismatch),
        }
    }
}

/// Parse one live V2 ASR execute response into the established Rust ASR
/// domain, refusing a response whose models are not the ones `pinned` names.
///
/// `fallback_lang` is consulted only when the worker's response carries
/// an empty language string. Pass `Some(code)` for `Resolved(code)` jobs;
/// pass `None` for `Auto` jobs, in which case an empty worker response
/// becomes a typed error rather than a silent eng substitution.
///
/// # Why the admission is here and not only in the worker
///
/// The worker admits the same two halves inside the process that loaded the
/// models, and that check is worth keeping: it is the one that can refuse
/// before a paid cloud call is spent. But it cannot be the only one. It runs
/// in the process whose report is the thing in question, while THIS side holds
/// the requested half independently and writes the reported half into the
/// transcript's `asr_model=` stamp. Until this call existed the server copied
/// that identity through unread, so provenance said "pinned and verified" on
/// the strength of a check no server-side code had made. Taking `pinned` as a
/// parameter rather than reading it back off the response is the point: the
/// requested half must come from the plan, never from the answer.
pub(crate) fn parse_asr_response_v2(
    response: &ExecuteResponseV2,
    fallback_lang: Option<&LanguageCode3>,
    pinned: &crate::model_manifest::PinnedAsrPlan,
    backend: AsrBackendV2,
) -> Result<AsrResponse, AsrResponseAdmissionError> {
    let result = require_success_result(response, "ASR").map_err(|failure| {
        AsrResponseAdmissionError::Failure {
            failure,
            backend,
            billed: pinned.billed().clone(),
        }
    })?;

    match result {
        TaskResultV2::FaPreparation(_) => Err(AsrResponseAdmissionError::WrongResult(
            "FA preparation data",
        )),
        TaskResultV2::WhisperChunkResult(result) => {
            result.model.admit(pinned.models(), backend)?;
            whisper_chunk_result_to_asr_response(result, fallback_lang)
                .map_err(AsrResponseAdmissionError::Lowering)
        }
        TaskResultV2::MonologueAsrResult(result) => {
            result.model.admit(pinned.models(), backend)?;
            Ok(AsrResponse {
                seam_ambiguities: Vec::new(),
                lang: resolve_worker_lang(&result.lang, fallback_lang)
                    .map_err(AsrResponseAdmissionError::Lowering)?,
                // Carried from the wire result only after the admission above,
                // so what lands here, and in `asr_model=`, is what the worker
                // reported loading AND what this side asked for, rather than
                // what either of them hoped for.
                model: Some(result.model.clone()),
                tokens: result
                    .monologues
                    .iter()
                    .flat_map(|monologue| {
                        monologue.elements.iter().filter_map(|element| {
                            if element.kind != AsrElementKindV2::Text {
                                return None;
                            }

                            let text = element.value.trim();
                            if text.is_empty() {
                                return None;
                            }

                            let (start_s, end_s) = element_positions(element.timing);
                            Some(AsrToken {
                                text: text.to_string(),
                                start_s,
                                end_s,
                                // `None` is this field's own spelling of "no
                                // speaker label", which is exactly what an
                                // undiarized engine reports. It used to receive
                                // the string "0", indistinguishable from a
                                // provider's real first speaker.
                                speaker: speaker_label(&monologue.speaker),
                                confidence: element.confidence,
                            })
                        })
                    })
                    .collect(),
                whisper_onsets: Vec::new(),
                source_monologues: Some(
                    AsrOutput {
                        monologues: result
                            .monologues
                            .iter()
                            .map(|monologue| AsrMonologue {
                                speaker: speaker_index(&monologue.speaker),
                                elements: monologue
                                    .elements
                                    .iter()
                                    .filter_map(|element| {
                                        let text = element.value.trim();
                                        if text.is_empty() {
                                            return None;
                                        }
                                        let (ts, end_ts) = element_positions(element.timing);
                                        Some(AsrElement {
                                            value: AsrRawText::new(text),
                                            ts,
                                            end_ts,
                                            kind: match element.kind {
                                                AsrElementKindV2::Text => AsrElementKind::Text,
                                                AsrElementKindV2::Punctuation => {
                                                    AsrElementKind::Punctuation
                                                }
                                            },
                                        })
                                    })
                                    .collect(),
                            })
                            .collect(),
                    }
                    .monologues,
                ),
            })
        }
        TaskResultV2::WhisperTokenTimingResult(_) => Err(AsrResponseAdmissionError::WrongResult(
            "forced-alignment token data",
        )),
        TaskResultV2::IndexedWordTimingResult(_) => Err(AsrResponseAdmissionError::WrongResult(
            "indexed timing data",
        )),
        TaskResultV2::MorphosyntaxResult(_) => {
            Err(AsrResponseAdmissionError::WrongResult("morphosyntax data"))
        }
        TaskResultV2::UtsegResult(_) => Err(AsrResponseAdmissionError::WrongResult(
            "utterance-segmentation data",
        )),
        TaskResultV2::TranslationResult(_) => {
            Err(AsrResponseAdmissionError::WrongResult("translation data"))
        }
        TaskResultV2::CorefResult(_) => {
            Err(AsrResponseAdmissionError::WrongResult("coreference data"))
        }
        TaskResultV2::WordSegmentationResult(_) => Err(AsrResponseAdmissionError::WrongResult(
            "word-segmentation data",
        )),
        TaskResultV2::UdPiecesResult(_) => Err(AsrResponseAdmissionError::WrongResult(
            "Universal Dependencies pieces data",
        )),
        TaskResultV2::SpeakerResult(_) => Err(AsrResponseAdmissionError::WrongResult(
            "speaker diarization data",
        )),
        TaskResultV2::SpeakerEmbeddingResult(_) => Err(AsrResponseAdmissionError::WrongResult(
            "speaker embedding data",
        )),
        TaskResultV2::OpensmileResult(_) => Err(AsrResponseAdmissionError::WrongResult(
            "openSMILE feature data",
        )),
        TaskResultV2::AvqiResult(_) => {
            Err(AsrResponseAdmissionError::WrongResult("AVQI feature data"))
        }
    }
}

/// The provider's own label for a monologue's speaker, when it named one.
///
/// `None` for an undiarized engine, which is what [`AsrToken::speaker`] has
/// always meant by absence. The wire used to carry the string `"0"` there,
/// because it had no way to say "this engine separates nobody".
fn speaker_label(attribution: &SpeakerAttributionV2) -> Option<String> {
    match attribution {
        SpeakerAttributionV2::Attributed { label } => Some(label.as_str().to_owned()),
        SpeakerAttributionV2::Undiarized => None,
    }
}

/// The track a monologue occupies in the transcript.
///
/// Total, and both arms are deliberate:
///
/// - **Attributed**: the provider's label is read as its own speaker number.
///   Every provider that separates speakers numbers them (Tencent's
///   `SpeakerId`, Rev's `speaker`), so this preserves the numbering a
///   transcript has always had. A label that is NOT a number is a provider
///   contract change rather than something to guess at, and it lands on track
///   zero only after saying so; it cannot be silently folded into another
///   speaker's tier, which is what `rsplit('_')` did when it turned
///   `A_0` and `B_0` into the same track.
/// - **Undiarized**: the single track of a recording nobody separated. This is
///   the ONE place that number is chosen, and it is chosen because the engine
///   said it separates nobody, not because a label was missing.
///
/// An element's admitted timing as the two optional positions the
/// transcript's token and element types still store.
///
/// The one lossy step, named so it is a signature: an untimed element's
/// cause stops here (it was logged where the bounds were read), and its
/// positions are absent rather than invented. A timed element's positions
/// are its admitted interval's, so the transcript side admits them again
/// without refusal.
fn element_positions(
    timing: AsrElementTimingV2,
) -> (
    Option<crate::api::AudioPositionSeconds>,
    Option<crate::api::AudioPositionSeconds>,
) {
    match timing.interval() {
        Some(interval) => {
            let (start, end) = interval.as_positions();
            (Some(start), Some(end))
        }
        None => (None, None),
    }
}

fn speaker_index(attribution: &SpeakerAttributionV2) -> SpeakerIndex {
    match attribution {
        SpeakerAttributionV2::Attributed { label } => {
            SpeakerIndex(label.as_str().parse::<usize>().unwrap_or_else(|_| {
                warn!(
                    speaker = label.as_str(),
                    "provider speaker label is not a speaker number; this transcript's \
                     tiers cannot be numbered from it, so it takes the first track"
                );
                0
            }))
        }
        SpeakerAttributionV2::Undiarized => SpeakerIndex(0),
    }
}

/// Resolve a worker-provided language against the control-plane fallback.
///
/// Lower a raw Whisper chunk result into the established `AsrResponse` domain.
///
/// Shared by the Python-worker V2 path (`parse_asr_response_v2`) and the
/// Rust-native whisper.cpp path (`transcribe::infer::infer_whisper_rs_asr`) so
/// both engines emit an identical `AsrResponse` from identical chunks. Each
/// non-empty chunk becomes one timed `AsrToken`; there is no speaker or
/// confidence at the chunk granularity.
pub(crate) fn whisper_chunk_result_to_asr_response(
    result: &WhisperChunkResultV2,
    fallback_lang: Option<&LanguageCode3>,
) -> Result<AsrResponse, String> {
    // Both producers' seams are settled here, once, whatever they sent. A
    // repetition the reconciler could not attribute is kept once and carried
    // on the response as a record, never a refusal of the whole recording.
    let super::whisper_windows::LoweredWhisperWords {
        tokens,
        seams,
        adjusted_boundaries,
        onsets,
    } = super::whisper_windows::reconcile(&result.chunks)
        .map_err(|refused| refused.to_string())?
        .lower()
        .map_err(|refused| refused.to_string())?;
    if adjusted_boundaries > 0 {
        warn!(
            moved = adjusted_boundaries,
            "Whisper chunk boundaries projected onto a non-decreasing sequence \
             (overlap or inversion at chunk seams)"
        );
    }
    Ok(AsrResponse {
        lang: resolve_worker_lang(&result.lang, fallback_lang)?,
        // Shared by the Python worker path and the in-process whisper.cpp path,
        // so both engines report their weights the same way.
        model: Some(result.model.clone()),
        tokens,
        seam_ambiguities: seams,
        whisper_onsets: onsets,
        source_monologues: None,
    })
}

/// When the worker's response carries an empty language string, fall
/// back to `fallback_lang` if the caller supplied one. If the caller
/// supplied `None` (an `Auto` job with no resolved language yet) and
/// the worker also returned nothing, surface a typed error so the
/// caller writes nothing to the output's `@Languages:` rather than
/// silently stamping English.
fn resolve_worker_lang(
    worker_lang: &LanguageCode3,
    fallback_lang: Option<&LanguageCode3>,
) -> Result<LanguageCode3, String> {
    if worker_lang.trim().is_empty() {
        fallback_lang.cloned().ok_or_else(|| {
            "ASR worker returned an empty language and the job has no resolved \
             fallback (`--lang auto` with no Rev.AI/Whisper-detected language). \
             Re-run with an explicit `--lang <iso3>` instead of `--lang auto`."
                .to_string()
        })
    } else {
        Ok(worker_lang.clone())
    }
}

/// Fixtures for the Whisper lowering shared with the pipeline tests, which
/// run a windowed response through this lowering and on to CHAT.
#[cfg(test)]
pub(crate) mod test_fixtures {
    use crate::api::{LanguageCode3, NonNegativeSeconds};
    use crate::types::worker_v2::AsrRequestedModelsV2;
    use crate::types::worker_v2::{
        AsrModelIdentityV2, ExecuteResponseV2, HubCommitV2, LoadedModelV2, ModelIdV2,
        ObservedRevisionV2, RequestedModelV2, RequestedRevisionV2, TaskResultV2,
        WhisperChunkResultV2, WorkerRequestIdV2,
    };

    /// The commit the plan pins in these fixtures.
    pub const PINNED: &str = "06f233fe06e710322aca913c1bc4249a0d71fce1";

    pub fn commit(hex: &str) -> HubCommitV2 {
        HubCommitV2::try_from(hex).expect("a 40 hex character commit is valid")
    }

    pub fn whisper_id() -> ModelIdV2 {
        ModelIdV2::try_from("openai/whisper-large-v3").expect("a hub model id is stamp safe")
    }

    /// A loaded identity for tests whose subject is LOWERING, not which
    /// checkpoint ran. Pinned and observed to the same commit, so it is a value
    /// [`test_requested`] admits: these fixtures must agree, or every test here
    /// would be measuring the refusal instead of the lowering.
    pub fn test_identity() -> AsrModelIdentityV2 {
        AsrModelIdentityV2::Whisper {
            asr: LoadedModelV2 {
                id: whisper_id(),
                requested: RequestedRevisionV2::Commit {
                    commit: commit(PINNED),
                },
                observed: ObservedRevisionV2::Commit {
                    commit: commit(PINNED),
                },
            },
        }
    }

    /// The pin [`test_identity`] answers: the same model at the same commit.
    pub fn test_requested() -> crate::model_manifest::PinnedAsrPlan {
        crate::model_manifest::PinnedAsrPlan::for_test(AsrRequestedModelsV2::Whisper {
            asr: RequestedModelV2 {
                id: whisper_id(),
                revision: RequestedRevisionV2::Commit {
                    commit: commit(PINNED),
                },
            },
        })
    }

    /// Independent decodes of overlapping sample windows.
    pub fn window_response(left: serde_json::Value, right: serde_json::Value) -> ExecuteResponseV2 {
        window_response_with_onsets(
            left,
            right,
            serde_json::Value::Null,
            serde_json::Value::Null,
        )
    }

    pub fn window_response_with_onsets(
        left: serde_json::Value,
        right: serde_json::Value,
        left_onsets: serde_json::Value,
        right_onsets: serde_json::Value,
    ) -> ExecuteResponseV2 {
        let chunks = serde_json::from_value(serde_json::json!({
            "sample_rate_hz": 16000,
            "windows": [
                {"start_sample": 0, "sample_count": 400000, "left_context": 0,
                 "right_context": 48000, "spans": left, "word_onsets": left_onsets},
                {"start_sample": 304000, "sample_count": 400000, "left_context": 48000,
                 "right_context": 0, "spans": right, "word_onsets": right_onsets}
            ]
        }))
        .expect("valid window ownership");
        ExecuteResponseV2::success(
            WorkerRequestIdV2::from("window-test"),
            TaskResultV2::WhisperChunkResult(WhisperChunkResultV2 {
                lang: LanguageCode3::eng(),
                text: String::new(),
                chunks,
                model: test_identity(),
            }),
            NonNegativeSeconds::try_from(0.01).expect("elapsed"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::test_fixtures::*;
    use super::*;
    use crate::api::{AudioPositionSeconds, LanguageCode3, NonNegativeSeconds};

    /// Another valid commit, for the worker that loaded the wrong one.
    const OTHER: &str = "c07281df297b9905d24a508279258cccf987a064";
    use crate::types::worker_v2::{
        AsrElementKindV2, AsrElementV2, AsrModelIdentityV2, AsrMonologueV2, ExecuteResponseV2,
        LoadedModelV2, MonologueAsrResultV2, ObservedRevisionV2, RequestedRevisionV2, TaskResultV2,
        WhisperChunkResultV2, WhisperChunkSpanV2, WorkerRequestIdV2,
    };

    /// A fixture position; every literal in this module is a valid one.
    fn at(seconds: f64) -> Option<AudioPositionSeconds> {
        Some(AudioPositionSeconds::try_from(seconds).expect("fixture position"))
    }

    /// Guards: Seam lowering retains the exact onset for each surviving
    /// occurrence. UTR rebases it and carries a decode limit as separate evidence.
    /// Kind: journey
    /// Not a type: The timed inputs decide which copies intersect and which
    /// independently measured frames belong to the resulting token ordinals.
    /// State: Two authored window payloads in an authored UTR excerpt; no worker.
    /// Concurrency: The fixture owns all wire, response and projection values.
    #[test]
    fn window_boundary_keeps_disjoint_repetitions_and_collapses_shared_observations() {
        use crate::chat_ops::fa::coordinates::{FaWindow, FileMs, Recording};
        use crate::chat_ops::fa::origin::EngineId;

        let response = test_fixtures::window_response_with_onsets(
            serde_json::json!([
                {"text":"again", "start_s":1.0, "end_s":1.5},
                {"text":"shared", "start_s":21.0, "end_s":21.5}]),
            serde_json::json!([
                {"text":"again", "start_s":1.0, "end_s":1.5},
                {"text":"shared", "start_s":2.0, "end_s":2.5}]),
            serde_json::json!([
                {"first_token":3,"last_token":4,"at_s":1.1},
                {"first_token":5,"last_token":5,"at_s":21.2}]),
            serde_json::json!([
                {"first_token":1,"last_token":1,"at_s":1.4},
                {"first_token":2,"last_token":3,"at_s":2.2}]),
        );
        let parsed = parse_asr_response_v2(
            &response,
            Some(&LanguageCode3::eng()),
            &test_requested(),
            AsrBackendV2::LocalWhisper,
        )
        .expect("owned observations");
        assert_eq!(
            parsed
                .tokens
                .iter()
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>(),
            ["again", "again", "shared"]
        );
        assert_eq!(parsed.tokens[1].start_s, at(20.0));
        assert!(
            parsed.seam_ambiguities.is_empty(),
            "an unambiguous overlap leaves no seam record"
        );
        let wire = serde_json::to_vec(&parsed).expect("cache wire");
        let replayed = serde_json::from_slice(&wire).expect("cache replay");
        let recording = Recording::of_duration(crate::chat_ops::fa::coordinates::Ms(100_000))
            .expect("recording");
        let window =
            FaWindow::within(&recording, FileMs::new(5_000), FileMs::new(49_000)).expect("excerpt");
        let projected = crate::provenance::UtrRecognitionWindow::retaining(
            window,
            replayed,
            Vec::new(),
            &EngineId::new("whisper_utr"),
        );
        let projected = serde_json::to_value(projected).expect("UTR wire");
        assert_eq!(
            projected["observed_word_onsets"],
            serde_json::json!([
                {"response_token":0,"onset_ms":6100,"decode_limit_ms":30000},
                {"response_token":1,"onset_ms":25400,"decode_limit_ms":49000},
                {"response_token":2,"onset_ms":26200,"decode_limit_ms":30000},
            ])
        );
        assert_eq!(
            projected["response"]["whisper_onsets"][1]["entry"]["first_token"],
            1
        );
    }

    #[test]
    fn window_boundary_does_not_remove_untimed_or_nonoverlapping_words() {
        let response = window_response(
            serde_json::json!([{"text":"keep", "start_s":20.0, "end_s":20.5}]),
            serde_json::json!([
                {"text":"keep", "start_s":null, "end_s":1.5},
                {"text":"keep", "start_s":3.0, "end_s":3.5}]),
        );
        let parsed = parse_asr_response_v2(
            &response,
            Some(&LanguageCode3::eng()),
            &test_requested(),
            AsrBackendV2::LocalWhisper,
        )
        .expect("words retained");
        assert_eq!(parsed.tokens.len(), 3);
        assert!(parsed.tokens[1].start_s.is_none());
    }

    /// Two earlier observations both fit the incoming one, so which is the
    /// repeat cannot be told. The earlier window's copies stay, the later
    /// window's copy is dropped, and the decision is a record on the response
    /// naming the seam (the first instant window 1 owns: sample 352000 at
    /// 16 kHz, 22000 ms), the text and the window whose copy was dropped.
    /// Until 2026-11-03 this refused the whole recording.
    /// Guards: an ambiguous repeated word records the dropped observation,
    ///   each compatible retained observation, and their actual response-token
    ///   positions after interleaving and filtering. A legacy capture retains
    ///   its recorded fields without gaining observation support.
    /// Kind: wire
    /// Not a type: the exact earlier observations that match, and where they
    ///   land in the response, depend on the input windows and their timing.
    /// State: two authored overlapping Whisper windows with a leading blank
    ///   and an incoming word that interleaves before the retained copies.
    /// Concurrency: parsing and lowering are synchronous and fixture-owned.
    #[test]
    fn window_boundary_keeps_one_copy_of_an_ambiguous_repetition_and_marks_the_seam() {
        let response = window_response(
            serde_json::json!([
                {"text":" ", "start_s":null, "end_s":null},
                {"text":"we", "start_s":19.0, "end_s":19.3},
                {"text":"go", "start_s":20.0, "end_s":22.0},
                {"text":"go", "start_s":20.5, "end_s":22.5}]),
            serde_json::json!([
                {"text":"then", "start_s":0.6, "end_s":0.9},
                {"text":"go", "start_s":1.0, "end_s":3.0}]),
        );
        let parsed = parse_asr_response_v2(
            &response,
            Some(&LanguageCode3::eng()),
            &test_requested(),
            AsrBackendV2::LocalWhisper,
        )
        .expect("the recording is transcribed, with the seam marked");
        assert_eq!(
            parsed
                .tokens
                .iter()
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>(),
            ["we", "then", "go", "go"],
            "the later window's copy is dropped, the earlier window's copies stay"
        );
        let [seam] = parsed.seam_ambiguities.as_slice() else {
            panic!("one seam record, got {:?}", parsed.seam_ambiguities);
        };
        assert_eq!(seam.seam_ms(), 22_000);
        assert_eq!(seam.text(), "go");
        assert_eq!(seam.dropped_from().as_usize(), 1);
        assert_eq!(seam.kept().start_ms(), 20_000);
        assert_eq!(seam.kept().end_ms(), 22_000);
        let serialized = serde_json::to_value(seam).expect("saved seam diagnostic");
        assert_eq!(
            serialized["observation_support"],
            serde_json::json!({
                "dropped": {"window": 1, "span": 1},
                "selected_anchor": {
                    "observation": {"window": 0, "span": 2},
                    "response_token": 2
                },
                "other_compatible": [{
                    "observation": {"window": 0, "span": 3},
                    "response_token": 3
                }]
            }),
        );
        let mut legacy = serialized;
        legacy
            .as_object_mut()
            .expect("seam record object")
            .remove("observation_support");
        let restored: batchalign_transform::asr_postprocess::SeamAmbiguity =
            serde_json::from_value(legacy.clone()).expect("older seam capture still readable");
        assert_eq!(
            serde_json::to_value(restored).expect("older seam capture still writable"),
            legacy,
        );
    }

    /// Two incoming observations claim the same earlier one: the second claim
    /// cannot be attributed, so it is dropped and recorded; the first stays
    /// shared. One copy results.
    #[test]
    fn a_second_claim_on_an_already_matched_observation_is_kept_once_and_marked() {
        let response = window_response(
            serde_json::json!([{"text":"go", "start_s":20.0, "end_s":22.0}]),
            serde_json::json!([
                {"text":"go", "start_s":1.0, "end_s":3.0},
                {"text":"go", "start_s":1.5, "end_s":3.0}]),
        );
        let parsed = parse_asr_response_v2(
            &response,
            Some(&LanguageCode3::eng()),
            &test_requested(),
            AsrBackendV2::LocalWhisper,
        )
        .expect("the recording is transcribed, with the seam marked");
        assert_eq!(
            parsed
                .tokens
                .iter()
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>(),
            ["go"]
        );
        assert_eq!(parsed.seam_ambiguities.len(), 1);
        assert_eq!(parsed.seam_ambiguities[0].dropped_from().as_usize(), 1);
    }

    /// Matches that cross (the later incoming word matches an EARLIER
    /// observation than the one before it did) cannot be attributed either:
    /// the crossing claim is dropped and recorded, the anchors stay in order.
    #[test]
    fn a_crossing_match_is_kept_once_and_marked() {
        let response = window_response(
            serde_json::json!([
                {"text":"yes", "start_s":20.0, "end_s":20.5},
                {"text":"no", "start_s":21.0, "end_s":21.5}]),
            serde_json::json!([
                {"text":"no", "start_s":2.0, "end_s":2.5},
                {"text":"yes", "start_s":1.0, "end_s":1.5}]),
        );
        let parsed = parse_asr_response_v2(
            &response,
            Some(&LanguageCode3::eng()),
            &test_requested(),
            AsrBackendV2::LocalWhisper,
        )
        .expect("the recording is transcribed, with the seam marked");
        assert_eq!(
            parsed
                .tokens
                .iter()
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>(),
            ["yes", "no"],
            "the earlier window's order stands"
        );
        let [seam] = parsed.seam_ambiguities.as_slice() else {
            panic!("one seam record, got {:?}", parsed.seam_ambiguities);
        };
        assert_eq!(seam.text(), "yes");
    }

    #[test]
    fn window_boundary_keeps_untimed_words_between_shared_anchors() {
        let response = window_response(
            serde_json::json!([
                {"text":"first", "start_s":20.0, "end_s":20.5},
                {"text":"last", "start_s":22.0, "end_s":22.5}]),
            serde_json::json!([
                {"text":"first", "start_s":1.0, "end_s":1.5},
                {"text":"middle", "start_s":null, "end_s":null},
                {"text":"last", "start_s":3.0, "end_s":3.5}]),
        );
        let parsed = parse_asr_response_v2(
            &response,
            Some(&LanguageCode3::eng()),
            &test_requested(),
            AsrBackendV2::LocalWhisper,
        )
        .expect("words retained");
        assert_eq!(
            parsed
                .tokens
                .iter()
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>(),
            ["first", "middle", "last"]
        );
    }

    /// A wire bound, through the same proof the deserializer uses.
    fn seconds(value: f64) -> AudioPositionSeconds {
        AudioPositionSeconds::try_from(value).expect("test bound")
    }

    /// An element timed from `start` to `end` seconds.
    fn timed(start: f64, end: f64) -> AsrElementTimingV2 {
        AsrElementTimingV2::admit_positions(Some(seconds(start)), Some(seconds(end)))
            .expect("an ordered fixture pair")
    }

    #[test]
    fn parses_whisper_chunk_result_into_established_asr_domain() {
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("req-asr-v2-1"),
            TaskResultV2::WhisperChunkResult(WhisperChunkResultV2 {
                lang: LanguageCode3::eng(),
                text: "hello world".into(),
                chunks: vec![
                    WhisperChunkSpanV2 {
                        text: "hello".into(),
                        start_s: Some(seconds(0.0)),
                        end_s: Some(seconds(0.5)),
                    },
                    WhisperChunkSpanV2 {
                        text: "world".into(),
                        start_s: Some(seconds(0.5)),
                        end_s: Some(seconds(1.0)),
                    },
                ]
                .into(),
                model: test_identity(),
            }),
            NonNegativeSeconds::try_from(0.01).expect("fixture elapsed"),
        );

        let parsed = parse_asr_response_v2(
            &response,
            Some(&LanguageCode3::eng()),
            &test_requested(),
            AsrBackendV2::LocalWhisper,
        )
        .expect("V2 ASR response should parse");

        assert_eq!(parsed.lang, "eng");
        assert_eq!(parsed.tokens.len(), 2);
        assert_eq!(parsed.tokens[0].text, "hello");
        assert_eq!(parsed.tokens[1].end_s, at(1.0));
    }

    #[test]
    fn parses_monologue_result_into_established_asr_domain() {
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("req-asr-v2-provider"),
            TaskResultV2::MonologueAsrResult(MonologueAsrResultV2 {
                lang: LanguageCode3::yue(),
                monologues: vec![AsrMonologueV2 {
                    speaker: SpeakerAttributionV2::Attributed {
                        label: "1".try_into().expect("a provider label names somebody"),
                    },
                    elements: vec![
                        AsrElementV2 {
                            value: "nei5".into(),
                            timing: timed(0.1, 0.4),
                            kind: AsrElementKindV2::Text,
                            confidence: Some(0.9),
                        },
                        AsrElementV2 {
                            value: ",".into(),
                            timing: AsrElementTimingV2::Untimed {
                                cause: batchalign_types::interval::UntimedCause::ProviderReportedNoTiming,
                            },
                            kind: AsrElementKindV2::Punctuation,
                            confidence: None,
                        },
                        AsrElementV2 {
                            value: "hou2".into(),
                            timing: timed(0.5, 0.8),
                            kind: AsrElementKindV2::Text,
                            confidence: None,
                        },
                    ],
                }],
                model: test_identity(),
            }),
            NonNegativeSeconds::try_from(0.01).expect("fixture elapsed"),
        );

        let parsed = parse_asr_response_v2(
            &response,
            Some(&LanguageCode3::eng()),
            &test_requested(),
            AsrBackendV2::LocalWhisper,
        )
        .expect("V2 monologue response should parse");

        assert_eq!(parsed.lang, "yue");
        assert_eq!(parsed.tokens.len(), 2);
        assert_eq!(parsed.tokens[0].speaker.as_deref(), Some("1"));
        assert_eq!(parsed.tokens[0].confidence, Some(0.9));
        assert_eq!(parsed.tokens[1].text, "hou2");
        let monologues = parsed.source_monologues.unwrap();
        assert_eq!(monologues[0].elements[1].ts, None);
        assert_eq!(monologues[0].elements[1].end_ts, None);
    }

    /// The server's own admission. A worker that loaded a commit the plan did
    /// not pin is refused HERE, whatever its own in-process check concluded,
    /// because this is the side that writes the identity into `asr_model=`.
    #[test]
    fn a_response_naming_another_commit_is_refused_by_the_server() {
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("req-asr-v2-drift"),
            TaskResultV2::WhisperChunkResult(WhisperChunkResultV2 {
                lang: LanguageCode3::eng(),
                text: "hello".into(),
                chunks: vec![WhisperChunkSpanV2 {
                    text: "hello".into(),
                    start_s: Some(seconds(0.0)),
                    end_s: Some(seconds(0.5)),
                }]
                .into(),
                model: AsrModelIdentityV2::Whisper {
                    asr: LoadedModelV2 {
                        id: whisper_id(),
                        // The worker echoes the request it was sent, and
                        // reports loading something else: the shape a moved hub
                        // repository produces, and the one the stamp used to
                        // record as though it had been verified.
                        requested: RequestedRevisionV2::Commit {
                            commit: commit(PINNED),
                        },
                        observed: ObservedRevisionV2::Commit {
                            commit: commit(OTHER),
                        },
                    },
                },
            }),
            NonNegativeSeconds::try_from(0.01).expect("fixture elapsed"),
        );

        let Err(refusal) = parse_asr_response_v2(
            &response,
            Some(&LanguageCode3::eng()),
            &test_requested(),
            AsrBackendV2::LocalWhisper,
        ) else {
            panic!("a commit the plan did not pin must be refused");
        };

        assert!(
            matches!(
                refusal,
                AsrResponseAdmissionError::Identity(AsrIdentityMismatchV2::Observation { .. })
            ),
            "the refusal must stay typed rather than becoming a message: {refusal}"
        );
        let rendered = refusal.to_string();
        assert!(rendered.contains(OTHER), "{rendered}");
        assert!(rendered.contains(PINNED), "{rendered}");
    }
}

#[cfg(test)]
mod provider_failure_tests {
    use super::*;
    use crate::api::{NonNegativeSeconds, OutputShortfallRecord};
    use crate::error::ServerError;
    use crate::options::UtrEngine;
    use crate::provenance::UtrRecovery;
    use crate::scheduling::FailureCategory;
    use crate::types::worker_v2::{ProtocolErrorCodeV2, WorkerRequestIdV2};

    #[test]
    fn quota_refusal_survives_wire_admission_and_cannot_authorize_fallback() {
        let response = ExecuteResponseV2::failure(
            WorkerRequestIdV2::from("quota-request"),
            ProtocolErrorCodeV2::ProviderQuotaExhausted,
            "controlled provider refusal with no quota keywords".to_owned(),
            NonNegativeSeconds::ZERO,
        );
        let wire = serde_json::to_vec(&response).unwrap();
        let received: ExecuteResponseV2 = serde_json::from_slice(&wire).unwrap();
        let models = crate::model_manifest::resolve_asr_models(
            AsrBackendV2::HkTencent,
            Some(&LanguageCode3::try_new("yue").unwrap()),
            &std::collections::BTreeMap::new(),
            &crate::model_manifest::TencentEngineSetting::LARGE_MODEL_2,
        )
        .unwrap();
        let error = parse_asr_response_v2(&received, None, &models, AsrBackendV2::HkTencent)
            .expect_err("the provider returned no result");
        let mapped = ServerError::from(error);
        assert!(matches!(mapped, ServerError::ProviderBillingRefused(_)));
        // The refusal names the engine and the tier the account must buy,
        // not only the provider's "resource pack exhausted".
        let rendered = mapped.to_string();
        assert!(
            rendered.contains("16k_zh_en_2.0 (Large Model 2.0)"),
            "{rendered}"
        );
        assert!(
            rendered.contains("Large Model 2.0 resource pack"),
            "{rendered}"
        );
        assert_eq!(
            crate::runner::util::classify_server_error(&mapped),
            FailureCategory::ProviderQuotaExhausted
        );
        let mut recovery = UtrRecovery::from_initial(&UtrEngine::HkTencent, Err(mapped)).unwrap();
        assert!(recovery.fallback().is_none(), "no same-engine retry permit");
        assert!(
            recovery
                .contribution()
                .completed()
                .map(crate::provenance::UtrProducer::engine)
                .is_none()
        );
        let shortfalls = recovery.contribution().shortfalls();
        assert!(matches!(
            shortfalls.as_slice(),
            [OutputShortfallRecord::UtrUnavailable {
                category: FailureCategory::ProviderQuotaExhausted,
                ..
            }]
        ));
        let summary =
            crate::api::FileOutputDiagnostics::of_findings(Vec::new(), shortfalls).summary();
        assert!(summary.contains("provider_quota_exhausted"), "{summary}");
        assert!(summary.contains("controlled provider refusal"), "{summary}");
    }

    /// RED FIRST: every terminal provider failure withheld the UTR fallback,
    /// so a Rev.AI 4xx, a failed job or an undecodable response for one
    /// request silently cost the fallback's different request too. Only an
    /// exhausted quota withholds it now.
    #[test]
    fn a_terminal_provider_failure_of_one_request_keeps_the_utr_fallback() {
        let terminal = ServerError::AsrProvider {
            disposition: crate::error::AsrProviderDisposition::Terminal,
            message: "Rev.AI job failed: unsupported audio".to_owned(),
        };
        let mut recovery = UtrRecovery::from_initial(&UtrEngine::RevAi, Err(terminal)).unwrap();
        assert!(
            recovery.fallback().is_some(),
            "a request-specific terminal failure keeps the same-engine fallback"
        );
    }

    /// RED FIRST: a success response this build cannot lower, and a model
    /// identity that disagrees with the pinned plan, both became
    /// `Validation`, "Input Refused". The first is the worker breaking the
    /// protocol; the second is a provenance fault classified with the
    /// runtime identity mismatch. Neither is retried, neither is bad input.
    #[test]
    fn lowering_and_identity_faults_are_not_validation_failures() {
        let wrong_task = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("wrong-task-request"),
            TaskResultV2::IndexedWordTimingResult(
                crate::types::worker_v2::IndexedWordTimingResultV2 {
                    indexed_timings: Vec::new(),
                },
            ),
            NonNegativeSeconds::ZERO,
        );
        let models = crate::model_manifest::resolve_asr_models(
            AsrBackendV2::HkTencent,
            Some(&LanguageCode3::try_new("yue").unwrap()),
            &std::collections::BTreeMap::new(),
            &crate::model_manifest::TencentEngineSetting::LARGE_MODEL_2,
        )
        .unwrap();
        let lowering = parse_asr_response_v2(&wrong_task, None, &models, AsrBackendV2::HkTencent)
            .expect_err("an FA payload is not an ASR result");
        assert!(matches!(
            lowering,
            AsrResponseAdmissionError::WrongResult("indexed timing data")
        ));
        assert_eq!(
            crate::runner::util::classify_server_error(&ServerError::from(lowering)),
            FailureCategory::WorkerProtocol
        );

        let identity = ServerError::from(AsrResponseAdmissionError::Identity(
            crate::types::worker_v2::AsrIdentityMismatchV2::Composition {
                requested: crate::types::worker_v2::AsrCompositionShapeV2::Tencent,
                reported: crate::types::worker_v2::AsrCompositionShapeV2::Whisper,
            },
        ));
        assert!(matches!(identity, ServerError::AsrModelIdentity(_)));
        assert_eq!(
            crate::runner::util::classify_server_error(&identity),
            FailureCategory::WorkerBootstrap
        );
    }

    /// RED FIRST: an ASR worker's runtime failure (a provider SDK's internal
    /// error) became `Validation`, "Input Refused". It is a worker response,
    /// retried like one, never a verdict on the input.
    #[test]
    fn an_asr_runtime_failure_is_not_a_validation_failure() {
        let response = ExecuteResponseV2::failure(
            WorkerRequestIdV2::from("runtime-request"),
            ProtocolErrorCodeV2::RuntimeFailure,
            "TencentCloudSDKException: InternalError".to_owned(),
            NonNegativeSeconds::ZERO,
        );
        let models = crate::model_manifest::resolve_asr_models(
            AsrBackendV2::HkTencent,
            Some(&LanguageCode3::try_new("yue").unwrap()),
            &std::collections::BTreeMap::new(),
            &crate::model_manifest::TencentEngineSetting::LARGE_MODEL_2,
        )
        .unwrap();
        let error = parse_asr_response_v2(&response, None, &models, AsrBackendV2::HkTencent)
            .expect_err("the provider returned no result");
        let mapped = ServerError::from(error);
        assert_eq!(
            crate::runner::util::classify_server_error(&mapped),
            FailureCategory::ProviderTransient
        );
    }
}
