//! Correction authority and ordered provenance for a captured Whisper replay.

use std::path::Path;

use batchalign_transform::asr_postprocess::{
    AsrWord, CapturePieceAddress, CapturedWhisperPreparation, PreparedMonologueChunk,
    PreparedTokenAddress,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{read_evidence, refuse};
use crate::error::ServerError;

#[derive(Deserialize)]
struct AuthorityFile {
    correction_authority: CorrectionAuthority,
}

#[derive(Deserialize)]
struct CorrectionAuthority {
    sources: Vec<ApprovedCapture>,
}

#[derive(Deserialize, PartialEq, Eq)]
struct ApprovedCapture {
    historical_chat_sha256: String,
    original_writer_receipt_sha256: String,
    retained_asr_response_sha256: String,
    historical_prepared_words_blake3: String,
}

/// The exact saved response and historical artifacts were approved together.
pub(super) struct AdmittedCapture {
    authority_sha256: String,
    response_sha256: String,
}

impl AdmittedCapture {
    pub(super) async fn admit(
        authority: &Path,
        original_chat: &[u8],
        receipt: &[u8],
        asr_response: &[u8],
        prepared_digest: blake3::Hash,
    ) -> Result<Self, ServerError> {
        let bytes = read_evidence(authority).await?;
        let file: AuthorityFile = serde_json::from_slice(&bytes).map_err(refuse)?;
        let observed = ApprovedCapture {
            historical_chat_sha256: sha256(original_chat),
            original_writer_receipt_sha256: sha256(receipt),
            retained_asr_response_sha256: sha256(asr_response),
            historical_prepared_words_blake3: prepared_digest.to_hex().to_string(),
        };
        if !file.correction_authority.sources.contains(&observed) {
            return Err(refuse(
                "the exact source CHAT, writer receipt, response and prepared words are not in the correction authority",
            ));
        }
        Ok(Self {
            authority_sha256: sha256(&bytes),
            response_sha256: observed.retained_asr_response_sha256,
        })
    }

    pub(super) fn describe_correction(
        self,
        shared: &CapturedWhisperPreparation,
        historical: &[PreparedMonologueChunk],
        corrected: &[PreparedMonologueChunk],
        corrected_digest: blake3::Hash,
    ) -> Result<LexicalCorrection, ServerError> {
        let source: Vec<_> = shared.source_pieces().collect();
        let historical = addressed(historical, source.len())?;
        let corrected = addressed(corrected, source.len())?;
        let changes = compare_components(&source, historical, corrected)?;
        if changes.is_empty() {
            return Err(refuse("the approved capture has no lexical correction"));
        }
        Ok(LexicalCorrection {
            authority_sha256: self.authority_sha256,
            captured_response_sha256: self.response_sha256,
            corrected_prepared_word_input_blake3: corrected_digest.to_hex().to_string(),
            timing_origin: TimingOrigin::DerivedFromCapture,
            changes,
        })
    }
}

fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct LexicalCorrection {
    authority_sha256: String,
    captured_response_sha256: String,
    corrected_prepared_word_input_blake3: String,
    timing_origin: TimingOrigin,
    changes: Vec<ChangedComponent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum TimingOrigin {
    DerivedFromCapture,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct ChangedComponent {
    repair: LexicalRepair,
    captured_pieces: Vec<CapturedPiece>,
    historical: Vec<WordEvidence>,
    corrected: Vec<WordEvidence>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum LexicalRepair {
    UnicodeEllipsis,
    LeadingHyphen,
    EllipsisAndHyphen,
}

impl LexicalRepair {
    fn on(source: &[&AsrWord]) -> Result<Self, ServerError> {
        let mut ellipsis = false;
        let mut hyphen = false;
        for piece in source {
            let text = piece.text.as_str();
            ellipsis |= text.contains('…');
            hyphen |= text
                .split(|ch: char| ch.is_whitespace() || matches!(ch, '.' | '?' | '!' | ',' | '…'))
                .any(|part| {
                    part.strip_prefix('-')
                        .is_some_and(|tail| tail.starts_with(char::is_alphabetic))
                });
        }
        match (ellipsis, hyphen) {
            (true, true) => Ok(Self::EllipsisAndHyphen),
            (true, false) => Ok(Self::UnicodeEllipsis),
            (false, true) => Ok(Self::LeadingHyphen),
            (false, false) => Err(refuse(
                "preparation changed outside an admitted lexical repair",
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct CapturedPiece {
    pre_split_address: CapturePieceAddress,
    text: String,
    start_ms: Option<i64>,
    end_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct WordEvidence {
    prepared_address: PreparedTokenAddress,
    source_pieces: Vec<CapturePieceAddress>,
    text: String,
    start_ms: Option<i64>,
    end_ms: Option<i64>,
}

struct TracedWord<'a> {
    address: PreparedTokenAddress,
    word: &'a AsrWord,
    speaker: usize,
    first: usize,
    last: usize,
}

impl TracedWord<'_> {
    fn same_preparation(&self, other: &Self) -> bool {
        self.speaker == other.speaker && self.word == other.word
    }

    fn evidence(&self) -> WordEvidence {
        WordEvidence {
            prepared_address: self.address,
            source_pieces: self.word.ancestry.capture_pieces().to_vec(),
            text: self.word.text.as_str().to_owned(),
            start_ms: self.word.start_ms,
            end_ms: self.word.end_ms,
        }
    }
}

fn addressed(
    chunks: &[PreparedMonologueChunk],
    source_len: usize,
) -> Result<Vec<TracedWord<'_>>, ServerError> {
    let mut words = Vec::new();
    for (chunk, prepared) in chunks.iter().enumerate() {
        for (ordinal, word) in prepared.words.iter().enumerate() {
            let pieces = word.ancestry.capture_pieces();
            let (Some(first), Some(last)) = (pieces.first(), pieces.last()) else {
                return Err(refuse("a prepared word has no captured source address"));
            };
            if last.0 >= source_len || pieces.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(refuse("a prepared word has invalid captured source order"));
            }
            let traced = TracedWord {
                address: PreparedTokenAddress::new(chunk, ordinal),
                word,
                speaker: prepared.speaker.0,
                first: first.0,
                last: last.0,
            };
            if words
                .last()
                .is_some_and(|previous: &TracedWord<'_>| previous.first > traced.first)
            {
                return Err(refuse("capture order does not survive preparation"));
            }
            words.push(traced);
        }
    }
    Ok(words)
}

/// Consume the two ordered projections by connected source spans. One
/// historic word can span several captured pieces, and a corrected split can
/// produce several words from one piece. Equal spellings never select a match.
fn compare_components(
    source: &[&AsrWord],
    historical: Vec<TracedWord<'_>>,
    corrected: Vec<TracedWord<'_>>,
) -> Result<Vec<ChangedComponent>, ServerError> {
    let mut historical = historical.into_iter().peekable();
    let mut corrected = corrected.into_iter().peekable();
    let mut historical_group = Vec::new();
    let mut corrected_group = Vec::new();
    let mut changes = Vec::new();
    while let Some(first) = historical
        .peek()
        .map(|word| word.first)
        .into_iter()
        .chain(corrected.peek().map(|word| word.first))
        .min()
    {
        let mut last = first;
        loop {
            if historical.peek().is_some_and(|word| word.first <= last) {
                if let Some(word) = historical.next() {
                    last = last.max(word.last);
                    historical_group.push(word);
                }
            } else if corrected.peek().is_some_and(|word| word.first <= last) {
                if let Some(word) = corrected.next() {
                    last = last.max(word.last);
                    corrected_group.push(word);
                }
            } else {
                break;
            }
        }
        let unchanged = historical_group.len() == corrected_group.len()
            && historical_group
                .iter()
                .zip(&corrected_group)
                .all(|(before, after)| before.same_preparation(after));
        if !unchanged {
            let pieces = &source[first..=last];
            changes.push(ChangedComponent {
                repair: LexicalRepair::on(pieces)?,
                captured_pieces: pieces
                    .iter()
                    .enumerate()
                    .map(|(offset, word)| CapturedPiece {
                        pre_split_address: CapturePieceAddress(first + offset),
                        text: word.text.as_str().to_owned(),
                        start_ms: word.start_ms,
                        end_ms: word.end_ms,
                    })
                    .collect(),
                historical: historical_group.iter().map(TracedWord::evidence).collect(),
                corrected: corrected_group.iter().map(TracedWord::evidence).collect(),
            });
        }
        historical_group.clear();
        corrected_group.clear();
    }
    Ok(changes)
}
