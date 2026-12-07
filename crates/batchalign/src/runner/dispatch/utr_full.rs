//! The whole-recording request: one function, shared by align's full route
//! and the pairing check, so both key, request and normalize alike.

use super::*;

/// Reuse an already recorded whole response before cutting local windows.
/// A miss grants no inference authority and leaves no whole-recording lease.
pub(super) async fn replay_cached_whole(
    run: &RecognitionRun<'_>,
) -> Result<Option<ProjectedRecognitionWindow>, crate::error::ServerError> {
    let Some(response) = run.replay_cached(whole_key(run.input)).await? else {
        return Ok(None);
    };
    info!(
        run.input.filename,
        "Replaying whole-recording UTR cache hit before local window recognition"
    );
    Ok(Some(run.convert(response, run.recording.whole_window())))
}

/// Recognize the whole recording: replay the UTR ASR cache, or infer on a
/// miss and commit, then convert the response to tokens over the whole
/// window.
///
/// Reads only the recognition. Align's full route and the pairing check
/// both come through here, so the two share one cache key, one request and
/// one normalization, and a recording recognized by one is replayed by the
/// other.
pub(super) async fn recognize_whole(
    run: &RecognitionRun<'_>,
) -> Result<ProjectedRecognitionWindow, crate::error::ServerError> {
    let recognition = run.input;
    let response = match run.lookup(whole_key(recognition)).await? {
        UtrAsrCacheLookup::Hit(cached) => {
            info!(recognition.filename, "UTR ASR cache hit");
            *cached
        }
        UtrAsrCacheLookup::Refused(missing) => {
            return Err(crate::error::ServerError::RequiredEvidenceUnavailable(
                crate::error::MissingRequiredEvidence::UtrAsr(missing),
            ));
        }
        UtrAsrCacheLookup::Miss(miss) => {
            info!(
                recognition.filename,
                engine = recognition.recognizer.engine().as_wire_name(),
                "UTR ASR cache miss, running inference"
            );
            let budget = Some(DecodeBudgetSeconds::for_duration_ms(
                run.recording.duration().get(),
            ));
            match miss.infer_whole(budget, run).await {
                Ok(inferred) => inferred.commit(recognition.filename).await,
                Err(error) => {
                    warn!(recognition.filename, error = %error, "UTR ASR inference failed");
                    return Err(error);
                }
            }
        }
    };
    Ok(run.convert(response, run.recording.whole_window()))
}

fn whole_key(recognition: UtrRecognition<'_>) -> crate::chat_ops::fa::RecordingKey {
    recognition
        .audio
        .identity()
        .utr_whole_key(recognition.recognizer.engine(), recognition.lang)
}
