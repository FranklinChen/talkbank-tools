//! The two sides of a transcript/recording pairing check, cut into the same
//! lexical units.
//!
//! The pairing scorer (`batchalign_transform::pairing`) compares sequences of
//! units and never projects text itself; a transcript cut into words beside a
//! recognition cut into characters would find almost no shared phrase while
//! still showing high exposure, which is a false "may not match" warning. So
//! the projection is decided once, from the transcript's language
//! ([`UtrLexicalUnits::for_language`], the decision UTR's token preparation
//! makes), and the recognition side is admitted only if it was prepared in
//! the same one ([`TranscriptSide::recognized`]).
//!
//! The sides are cut at different times, so a check holds no more than it
//! needs: the transcript side when the file is admitted (the parsed
//! transcript is then dropped), the recognition side when its recognition
//! succeeds (the tokens are then dropped). [`TranscriptSide::join`] binds
//! them through the scorer's only constructor, which refuses two sides
//! labelled with different recordings.
//!
//! The transcript side is UTR's own census of alignable words, so the check
//! reads a transcript as timing recovery does. The recognition side is NOT
//! read as timing recovery reads it, deliberately: timing recovery matches a
//! provider word to a transcript word through a tolerant relation (case,
//! trailing sentence punctuation), while the scorer counts only units that
//! are equal. So both sides are folded alike instead. Han-character
//! projection keeps only Han ideographs on both sides: the rule in
//! `QUALIFIED_RULE` was qualified on Han characters alone, and UTR's own
//! matching also keeps runs of Latin letters and digits, which the
//! qualification never saw. Words of a space-delimited language are compared
//! without case and without punctuation at their edges, on both sides alike.

use std::fmt::Debug;

use batchalign_transform::asr_postprocess::is_cjk_ideograph;
use batchalign_transform::pairing::{
    DifferentRecordings, LexicalUnit, PairingEvidence, RecognitionWords, TranscriptWords,
};
use talkbank_model::model::ChatFile;

use super::{PreparedUtrTokens, UtrLexicalUnits, collect_utr_utterance_info};
use crate::api::LanguageCode3;

/// A transcript's side of the check: every word UTR would try to time, in
/// the units the transcript's language is matched in.
#[derive(Debug)]
pub struct TranscriptSide<R> {
    projection: UtrLexicalUnits,
    words: TranscriptWords<R>,
}

/// A recognition's side, cut in its transcript side's projection. Made only
/// by [`TranscriptSide::recognized`].
#[derive(Debug)]
pub struct RecognitionSide<R>(RecognitionWords<R>);

/// A recognition prepared in other units than its transcript is matched in:
/// it was prepared for another language.
#[derive(Debug, thiserror::Error)]
#[error(
    "the recognition was prepared in {recognition:?} but the transcript is matched in {transcript:?}"
)]
pub struct ProjectionMismatch {
    /// The transcript's projection.
    pub transcript: UtrLexicalUnits,
    /// The recognition's.
    pub recognition: UtrLexicalUnits,
}

impl<R> TranscriptSide<R> {
    /// Cut `transcript`, whose primary language is `language`, labelled with
    /// the recording it is paired with.
    ///
    /// Words of utterances in the recording, in document order. A unit that
    /// is empty after folding cannot arise (the projection drops units with
    /// no letter or digit), and is skipped if it ever did.
    pub fn cut(transcript: &ChatFile, language: &LanguageCode3, recording: R) -> Self {
        let projection = UtrLexicalUnits::for_language(language);
        let units = collect_utr_utterance_info(transcript, projection)
            .iter()
            .flat_map(|utterance| utterance.units.texts())
            .filter_map(|unit| admit(projection, unit))
            .collect();
        Self {
            projection,
            words: TranscriptWords::new(recording, units),
        }
    }

    /// The projection both sides are cut in.
    #[must_use]
    pub const fn projection(&self) -> UtrLexicalUnits {
        self.projection
    }

    /// Cut `recognition`, labelled with the recording it recognized, in this
    /// side's projection.
    ///
    /// # Errors
    ///
    /// [`ProjectionMismatch`] when the recognition was prepared in other
    /// units, which means for another language.
    pub fn recognized(
        &self,
        recognition: &PreparedUtrTokens,
        recording: R,
    ) -> Result<RecognitionSide<R>, ProjectionMismatch> {
        let projection = self.projection;
        if recognition.units() != projection {
            return Err(ProjectionMismatch {
                transcript: projection,
                recognition: recognition.units(),
            });
        }
        let units = recognition
            .tokens()
            .iter()
            .flat_map(|token| projection.split(&token.text))
            .filter_map(|unit| admit(projection, unit))
            .collect();
        Ok(RecognitionSide(RecognitionWords::new(recording, units)))
    }
}

impl<R: PartialEq + Debug> TranscriptSide<R> {
    /// Bind this side to the recognition of its recording.
    ///
    /// # Errors
    ///
    /// [`DifferentRecordings`] when the two sides name different recordings.
    pub fn join(
        self,
        recognition: RecognitionSide<R>,
    ) -> Result<ProjectedPairing<R>, DifferentRecordings<R>> {
        PairingEvidence::bind(self.words, recognition.0).map(|evidence| ProjectedPairing {
            projection: self.projection,
            evidence,
        })
    }
}

/// One file's pairing evidence and the projection both of its sides were cut
/// in. A job is scored per projection, never across two (see
/// [`ProjectedPairing::projection`]).
#[derive(Debug)]
pub struct ProjectedPairing<R> {
    projection: UtrLexicalUnits,
    evidence: PairingEvidence<R>,
}

impl<R> ProjectedPairing<R> {
    /// The projection both sides were cut in. Files of one check are scored
    /// together only when this is equal.
    #[must_use]
    pub const fn projection(&self) -> UtrLexicalUnits {
        self.projection
    }

    /// The evidence, for a job of files sharing [`Self::projection`].
    #[must_use]
    pub fn into_evidence(self) -> PairingEvidence<R> {
        self.evidence
    }
}

/// One unit, as the rule counts it under `projection`.
///
/// A word loses the punctuation at its edges (a provider writes `there,`
/// where the transcript's word is `there`); inner punctuation such as an
/// apostrophe stays. A Han unit counts only if it is one ideograph.
fn admit(projection: UtrLexicalUnits, unit: &str) -> Option<LexicalUnit> {
    let counted = match projection {
        UtrLexicalUnits::SpaceDelimitedWords => unit.trim_matches(|c: char| !c.is_alphanumeric()),
        UtrLexicalUnits::HanCharacters if unit.chars().all(is_cjk_ideograph) => unit,
        UtrLexicalUnits::HanCharacters => return None,
    };
    LexicalUnit::new(counted).ok()
}

#[cfg(test)]
mod tests {
    use talkbank_model::model::TranscriptName;

    use super::{TranscriptSide, UtrLexicalUnits};
    use crate::api::LanguageCode3;
    use crate::chat_ops::fa::utr::{AsrTimingToken, PreparedUtrTokens};

    /// A one-utterance transcript in `language` whose main tier is `words`.
    fn transcript(language: &str, words: &str) -> talkbank_model::model::ChatFile {
        batchalign_transform::parse_source_with_parser(
            &crate::chat_parser(),
            &format!(
                "@UTF8\n@Begin\n@Languages:\t{language}\n@Participants:\tPAR Participant\n@ID:\t{language}|test|PAR|||||Participant|||\n@Media:\taudio, audio, unlinked\n*PAR:\t{words} .\n@End\n"
            ),
        )
        .admit(TranscriptName::Anonymous, &talkbank_model::NullErrorSink)
        .expect("valid synthetic CHAT")
        .into_valid_file()
        .into_unchecked()
    }

    fn recognition(texts: &[&str], language: &LanguageCode3) -> PreparedUtrTokens {
        PreparedUtrTokens::prepare(
            texts
                .iter()
                .zip(0u64..)
                .map(|(text, index)| AsrTimingToken {
                    text: (*text).to_owned(),
                    start_ms: index * 500,
                    end_ms: index * 500 + 400,
                })
                .collect(),
            language,
        )
        .expect("the synthetic tokens are admissible")
    }

    /// Both sides of `document` against `tokens`, as unit texts.
    fn sides(
        document: &talkbank_model::model::ChatFile,
        language: &LanguageCode3,
        tokens: &PreparedUtrTokens,
    ) -> (UtrLexicalUnits, Vec<String>, Vec<String>) {
        let transcript = TranscriptSide::cut(document, language, ());
        let recognition = transcript
            .recognized(tokens, ())
            .expect("prepared for the transcript's language");
        let text = |units: &[batchalign_transform::pairing::LexicalUnit]| {
            units.iter().map(|unit| unit.as_str().to_owned()).collect()
        };
        (
            transcript.projection(),
            text(transcript.words.units()),
            text(recognition.0.units()),
        )
    }

    /// Guards: A transcript and a recognition of the same Cantonese speech
    /// produce the same unit sequence whichever way each side segments it,
    /// and Latin runs and CJK punctuation contribute no unit.
    /// Kind: boundary
    /// Not a type: Segmentation is a property of the text each side carries
    /// (a transcriber's word breaks, a provider's phrase tokens); the
    /// projection that erases it is the code under test, and its output is
    /// a sequence of strings no type can compare to the other side's.
    /// State: Two synthetic transcripts and two synthetic recognitions in memory.
    /// Concurrency: Pure projection over values this test builds; no file,
    /// cache or worker, so nothing is shared with any other test.
    #[test]
    fn cantonese_sides_meet_in_characters_whatever_the_segmentation() {
        let yue = LanguageCode3::yue();
        let words = transcript("yue", "我哋 去 公園");
        let characters = transcript("yue", "我 哋 去 公 園");
        let phrase = recognition(&["我哋去公園。"], &yue);
        let split = recognition(&["我", "哋去", "OK", "公園"], &yue);

        for document in [&words, &characters] {
            for tokens in [&phrase, &split] {
                let (projection, transcript, recognition) = sides(document, &yue, tokens);
                assert_eq!(projection, UtrLexicalUnits::HanCharacters);
                assert_eq!(transcript, ["我", "哋", "去", "公", "園"]);
                assert_eq!(recognition, transcript);
            }
        }
    }

    /// Guards: English is cut into whole words on both sides, compared
    /// without case and without edge punctuation, so a capitalised
    /// transcript word meets the provider's lower-case `there,`.
    /// Kind: boundary
    /// Not a type: Case and punctuation are bytes inside provider and
    /// transcript text; folding them is the projection's job.
    /// State: One synthetic transcript and one synthetic recognition in memory.
    /// Concurrency: One synchronous projection of in-memory values; it
    /// touches no global state, so it runs beside any other test.
    #[test]
    fn english_sides_meet_in_words_without_case() {
        let eng = LanguageCode3::eng();
        let document = transcript("eng", "Hello there Sam");
        let tokens = recognition(&["hello", "there,", "sam"], &eng);
        let (projection, transcript, recognition) = sides(&document, &eng, &tokens);
        assert_eq!(projection, UtrLexicalUnits::SpaceDelimitedWords);
        assert_eq!(transcript, ["hello", "there", "sam"]);
        assert_eq!(recognition, transcript);
    }
}
