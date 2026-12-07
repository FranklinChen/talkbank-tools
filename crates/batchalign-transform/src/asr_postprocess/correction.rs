//! Share the lexical source between historical and corrected preparation.

use super::prepare::{LexicalSource, finish_lexical_source, prepare_lexical_source};
use super::{
    AsrOutput, AsrPreparationRevision, AsrTextLanguage, AsrWord, CapturePieceAddress,
    MonologueWords, NormalizationChangedLength, PreparedMonologueChunk, PreparedTokenAncestry,
    chunk_monologues, write_word_forms,
};

/// Qualified lexical-only recipes. The captured comparison owns no numeric
/// correction grant and cannot request the newer numeric preparation.
#[derive(Clone, Copy)]
pub enum LexicalReplayRevision {
    /// Historical punctuation from before the ellipsis repair.
    BeforeUnicodeEllipsis,
    /// Ellipsis repair before lexical-hyphen admission.
    TypedEllipsisV1,
    /// The qualified output revision of a lexical-only correction.
    LexicalHyphensV2,
}

impl From<LexicalReplayRevision> for AsrPreparationRevision {
    fn from(value: LexicalReplayRevision) -> Self {
        match value {
            LexicalReplayRevision::BeforeUnicodeEllipsis => Self::BeforeUnicodeEllipsis,
            LexicalReplayRevision::TypedEllipsisV1 => Self::TypedEllipsisV1,
            LexicalReplayRevision::LexicalHyphensV2 => Self::LexicalHyphensV2,
        }
    }
}

/// The shared pre-split source of both stock English replay preparations.
pub struct CapturedWhisperPreparation {
    monologues: Vec<CapturedMonologue>,
}

struct CapturedMonologue {
    speaker: super::SpeakerIndex,
    source: LexicalSource,
}

impl CapturedWhisperPreparation {
    /// Run the production prefix once and identify its ordered input pieces.
    pub fn new(output: &AsrOutput) -> Result<Self, NormalizationChangedLength> {
        let mut monologues = Vec::with_capacity(output.monologues.len());
        let mut address = 0;
        for monologue in &output.monologues {
            let mut source =
                prepare_lexical_source(&monologue.elements, AsrTextLanguage::One("eng"), None)?;
            for word in source.words_mut() {
                word.ancestry = PreparedTokenAncestry::captured(CapturePieceAddress(address));
                address += 1;
            }
            monologues.push(CapturedMonologue {
                speaker: monologue.speaker,
                source,
            });
        }
        Ok(Self { monologues })
    }

    /// The exact normalized input before the lexical rules branch.
    pub fn source_pieces(&self) -> impl Iterator<Item = &AsrWord> {
        self.monologues
            .iter()
            .flat_map(|monologue| monologue.source.words())
    }

    /// Project a named revision from the same source. Stock English has no
    /// worker word-segmentation pass between this step and the chunker.
    pub fn prepare(&self, revision: LexicalReplayRevision) -> Vec<PreparedMonologueChunk> {
        let language = AsrTextLanguage::One("eng");
        let monologues = self
            .monologues
            .iter()
            .map(|original| MonologueWords {
                speaker: original.speaker,
                words: write_word_forms(
                    finish_lexical_source(original.source.clone(), language, None, revision.into()),
                    language,
                ),
            })
            .collect();
        chunk_monologues(monologues, language.rules())
    }
}
