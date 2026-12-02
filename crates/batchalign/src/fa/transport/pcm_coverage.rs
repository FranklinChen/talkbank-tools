//! Observational comparison of admitted FA timings with a short PCM decode.

use crate::chat_ops::fa::WordTiming;
use crate::chat_ops::fa::coordinates::{FaProjectionWindow, FaWindow, Ms};
use crate::chat_ops::fa::origin::Origin;
use crate::worker::request_builder_v2::WindowDecodedFaAudio;

use super::super::preparation::ExecutedFaAnswer;

/// A decode that ends before its nominal window. The clock is kept as a
/// rational value so a fraction of a millisecond never rounds into coverage.
pub(super) struct ShortDecodedPcm {
    window: FaWindow,
    end_ticks: u128,
    rounded_end_ticks: u128,
    sample_rate_hz: u128,
}

impl ShortDecodedPcm {
    pub(super) fn from_audio(audio: &WindowDecodedFaAudio) -> Option<Self> {
        let window = audio.window();
        let pcm = audio.descriptor();
        let sample_rate_hz = u128::from(pcm.sample_rate_hz.0);
        // An integer millisecond is sample_rate_hz ticks. Each sample is
        // 1,000 ticks. u64 positions times a u32 rate fit exactly in u128.
        let decoded_ticks = u128::from(pcm.frame_count.0) * 1_000;
        let planned_ticks = u128::from(window.len().0) * sample_rate_hz;
        (decoded_ticks < planned_ticks).then(|| {
            // A positive planned extent in ticks proves a nonzero rate.
            let end_ticks = u128::from(window.audio_start().get()) * sample_rate_hz + decoded_ticks;
            let rounded_end_ticks = end_ticks.div_ceil(sample_rate_hz) * sample_rate_hz;
            Self {
                window,
                end_ticks,
                rounded_end_ticks,
                sample_rate_hz,
            }
        })
    }

    pub(super) fn projection_window(&self) -> FaProjectionWindow {
        let end_ms = self.rounded_end_ticks / self.sample_rate_hz;
        // This is at most the admitted nominal end and never before its origin.
        let duration = end_ms - u128::from(self.window.audio_start().get());
        FaProjectionWindow::from_decoded_length(self.window, Ms(duration as u64))
    }

    fn inspect(self, timings: &[Option<WordTiming>]) -> PcmTimingCoverage {
        let mut coverage = PcmTimingCoverage::default();
        for timing in timings.iter().flatten() {
            let start_ticks = u128::from(timing.start_ms) * self.sample_rate_hz;
            let end_ticks = u128::from(timing.end_ms) * self.sample_rate_hz;
            if end_ticks <= self.end_ticks {
                coverage.inside += 1;
            } else if start_ticks >= self.end_ticks {
                coverage.starts_outside += 1;
            } else {
                if end_ticks <= self.rounded_end_ticks {
                    coverage.ends_within_rounding += 1;
                }
                if matches!(timing.end_origin(), Origin::EngineMeasured { .. }) {
                    coverage.reported_end_outside += 1;
                } else {
                    coverage.inferred_end_outside += 1;
                }
            }
        }
        coverage
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct PcmTimingCoverage {
    inside: usize,
    starts_outside: usize,
    reported_end_outside: usize,
    inferred_end_outside: usize,
    // Subset of the end overruns for which the exact EOF rounds up to
    // the reported whole-millisecond boundary.
    ends_within_rounding: usize,
}

/// Count once at the live execution's admission edge. Cached and shared
/// projections never supply a second observation of this decode.
pub(super) fn observe(
    answer: &ExecutedFaAnswer,
    short: ShortDecodedPcm,
    timings: &[Option<WordTiming>],
) {
    if !tracing::enabled!(tracing::Level::TRACE) {
        return;
    }
    let audio = answer.audio();
    let coverage = short.inspect(timings);
    tracing::trace!(
        request_id = %answer.response().request_id(),
        window_start_ms = audio.window().audio_start().get(),
        window_end_ms = audio.window().end().get(),
        pcm_frames = audio.descriptor().frame_count.0,
        pcm_rate_hz = audio.descriptor().sample_rate_hz.0,
        inside = coverage.inside,
        starts_outside = coverage.starts_outside,
        reported_end_outside = coverage.reported_end_outside,
        inferred_end_outside = coverage.inferred_end_outside,
        ends_within_rounding = coverage.ends_within_rounding,
        "FA timing coverage for short decoded PCM"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::AudioPositionSeconds;
    use crate::chat_ops::fa::coordinates::{FaWindow, FileMs, Ms, Recording};
    use crate::chat_ops::fa::origin::EngineId;
    use crate::chat_ops::fa::{
        FaInferItem, FaWord, WhisperTextMode, align_fa_response, align_fa_response_in,
    };
    use crate::chat_ops::nlp::{FaIndexedTiming, FaRawResponse, FaRawToken};
    use crate::types::engines::FaEngineName;
    use crate::worker::artifacts_v2::PreparedArtifactRuntimeV2;
    use crate::worker::request_builder_v2::{
        ForcedAlignmentBuildInputV2, PreparedFaRequestIdsV2, build_forced_alignment_request_v2,
    };
    use talkbank_model::{UtteranceIdx, WordIdx};

    /// Guards: A measured short decode caps the terminal assumption while reported intervals retain their original ends. Raw cache replay reuses the same cap.
    /// Kind: contract
    /// Not a type: FFmpeg can supply fewer samples than requested. The raw indexed and token reports can each yield nominally valid intervals with different endpoint provenance.
    /// State: A private short WAV decoded by the production request builder, and authored reports interpreted by the production FA projector.
    /// Concurrency: The temporary WAV and its prepared artifacts belong to this fixture. No model or shared cache is used.
    #[tokio::test]
    async fn short_decode_distinguishes_reported_and_inferred_overruns() {
        let artifacts = PreparedArtifactRuntimeV2::new("short-fa-coverage").unwrap();
        let source = artifacts.root().join("authored.wav");
        crate::media::probe::fixtures::write_pcm_wav_frames(&source, 1, 14_399, 16_000);
        let recording = Recording::of_duration(Ms(1_000)).unwrap();
        let window = FaWindow::within(&recording, FileMs::new(251), FileMs::new(1_000)).unwrap();
        let words = ["early", "rounded", "across", "finish"].map(str::to_owned);
        let items: Vec<_> = words
            .iter()
            .enumerate()
            .map(|(index, text)| FaWord {
                utterance_index: UtteranceIdx::new(0),
                utterance_word_index: WordIdx::new(index),
                text: text.clone(),
            })
            .collect();
        let candidate = build_forced_alignment_request_v2(
            artifacts.store(),
            ForcedAlignmentBuildInputV2 {
                ids: &PreparedFaRequestIdsV2::new("request", "words", "pcm"),
                infer_item: &FaInferItem {
                    words: words.to_vec(),
                    word_ids: items.iter().map(FaWord::stable_id).collect(),
                    word_utterance_indices: vec![0; items.len()],
                    word_utterance_word_indices: (0..items.len()).collect(),
                    audio_path: source.to_str().unwrap().into(),
                    window,
                    whisper_text: WhisperTextMode::SpaceJoined,
                },
                engine: FaEngineName::Wave2Vec,
            },
        )
        .await
        .unwrap();
        let audio = candidate.audio();

        // The first end fits physical PCM. The second end at 900 ms is
        // one sample beyond physical EOF and still fits its rounded bound.
        let indexed = FaRawResponse::IndexedWordLevel {
            indexed_timings: [(149, 500), (500, 649), (609, 679), (649, 709)]
                .into_iter()
                .map(|(start_ms, end_ms)| {
                    Some(FaIndexedTiming {
                        start_ms,
                        end_ms,
                        confidence: None,
                    })
                })
                .collect(),
        };
        let measured = ShortDecodedPcm::from_audio(audio).unwrap();
        let projection = measured.projection_window();
        let timings =
            align_fa_response_in(indexed, &items, projection, &EngineId::new("indexed")).unwrap();
        assert_eq!(
            measured.inspect(&timings),
            PcmTimingCoverage {
                inside: 1,
                starts_outside: 1,
                reported_end_outside: 2,
                inferred_end_outside: 0,
                ends_within_rounding: 1,
            }
        );

        let token = FaRawResponse::TokenLevel {
            tokens: vec![FaRawToken {
                text: "finish".into(),
                time_s: AudioPositionSeconds::try_from(0.609).unwrap(),
            }],
        };
        let final_word = &items[3..];
        let engine = EngineId::new("token");
        let nominal = align_fa_response(token.clone(), final_word, &window, &engine).unwrap();
        let nominal_word = nominal[0].as_ref().unwrap();
        assert_eq!(nominal_word.end_ms, 1_000);
        let measured = ShortDecodedPcm::from_audio(audio).unwrap();
        let bounded = align_fa_response_in(token, final_word, projection, &engine).unwrap();
        let bounded_word = bounded[0].as_ref().unwrap();
        assert_eq!(bounded_word.start_ms, nominal_word.start_ms);
        assert_eq!(bounded_word.end_ms, 900);
        assert!(matches!(bounded_word.end_origin(), Origin::ClampedTo {
            bound: crate::chat_ops::fa::origin::ClampBound::DecodedPcmEnd, was, ..
        } if matches!(was.as_ref(), Origin::FallbackDuration { .. })));
        assert_eq!(
            measured.inspect(&nominal),
            PcmTimingCoverage {
                inferred_end_outside: 1,
                ..PcmTimingCoverage::default()
            }
        );

        use crate::api::NonNegativeSeconds;
        use crate::chat_ops::CacheKey;
        use crate::engine_reports::FaCacheNamespace;
        use crate::fa::raw_evidence::{
            ExpectedFaWords, FaEvidenceRoute, FaRawEvidence, ReplayableFaRawEvidence,
        };
        use crate::types::worker_v2::{
            ExecuteResponseV2, TaskResultV2, WhisperTokenTimingResultV2, WhisperTokenTimingV2,
        };
        let namespace = FaCacheNamespace::for_test("authored-whisper");
        let key = CacheKey::from_content("authored-short-window");
        let words = ExpectedFaWords::new(final_word.len());
        let response = ExecuteResponseV2::success(
            "request".into(),
            TaskResultV2::WhisperTokenTimingResult(WhisperTokenTimingResultV2 {
                attention_capture: None,
                tokens: vec![WhisperTokenTimingV2 {
                    text: "finish".into(),
                    time_s: AudioPositionSeconds::try_from(0.609).unwrap(),
                }],
            }),
            NonNegativeSeconds::ZERO,
        );
        let raw = FaRawEvidence::admit_requested(
            &response,
            FaEngineName::Whisper,
            &namespace,
            words,
            &key,
            FaEvidenceRoute::Direct,
        )
        .unwrap()
        .retain_projection_window(projection)
        .into_replayable()
        .unwrap();
        let wire = serde_json::to_value(raw).unwrap();
        let re_admit = |wire| {
            ReplayableFaRawEvidence::decode(wire, FaEngineName::Whisper, &namespace, words, &key)
                .unwrap()
                .into_inner()
        };
        let restored = re_admit(wire.clone());
        let replay = align_fa_response_in(
            restored.payload().clone(),
            final_word,
            restored.replay_window(window).unwrap(),
            &engine,
        )
        .unwrap();
        assert_eq!(replay, bounded);
        let mut unrelated = wire;
        unrelated["decoded_terminal_offset_ms"] = serde_json::json!(window.len().0 + 1);
        assert!(re_admit(unrelated).replay_window(window).is_err());
    }
}
