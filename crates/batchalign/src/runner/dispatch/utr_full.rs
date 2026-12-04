//! The whole-recording request: one function, shared by align's full route
//! and the pairing check, so both key, request and normalize alike.

use super::*;

/// Recognize the whole recording: replay the UTR ASR cache, or infer on a
/// miss and commit, then convert the response to tokens over the whole
/// window.
///
/// Reads only the recognition. Align's full route and the pairing check
/// both come through here, so the two share one cache key, one request and
/// one normalization, and a recording recognized by one is replayed by the
/// other.
pub(super) async fn recognize_whole(
    recognition: UtrRecognition<'_>,
    recording: Recording,
) -> Result<UtrTokenConversion, crate::error::ServerError> {
    let key = recognition.audio.identity().keys(|identity| {
        crate::chat_ops::fa::utr_asr_cache_key(
            identity,
            recognition.recognizer.engine(),
            recognition.lang,
        )
    });
    let response = match lookup_utr_asr_cache(
        recognition.services.recording_cache,
        key,
        &utr_cache_eligibility(recognition),
        UtrCacheAccess::for_recognition(recognition),
    )
    .await?
    {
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
                recording.duration().get(),
            ));
            match miss.infer_whole(budget, recognition).await {
                Ok(inferred) => inferred.commit(recognition.filename).await,
                Err(error) => {
                    warn!(recognition.filename, error = %error, "UTR ASR inference failed");
                    return Err(error);
                }
            }
        }
    };
    let conversion = asr_response_to_utr_tokens(
        response,
        recording.whole_window(),
        &EngineId::new(recognition.recognizer.engine().as_wire_name()),
    );
    conversion.warn_if_lossy(&recognition);
    Ok(conversion)
}
