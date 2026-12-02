//! Helper functions for sentence-level UD-to-CHAT mapping.

use super::mor_word::{Classified, TagMarker, map_ud_mor_word};
use crate::morphosyntax::{
    ChunkProvenance, MappedItem, MappingContext, MappingError, UdWord, is_clitic,
};
use std::borrow::Cow;
use talkbank_model::model::GrammaticalRelationType;

/// Normalize a UD deprel to a validated CHAT `%gra` relation label.
pub fn normalize_deprel(
    raw: &str,
    context_for_error: impl FnOnce() -> String,
) -> Result<GrammaticalRelationType, MappingError> {
    let needs_transform = raw.bytes().any(|b| b.is_ascii_lowercase() || b == b':');
    let relation: Cow<'_, str> = if needs_transform {
        Cow::Owned(raw.to_uppercase().replace(':', "-"))
    } else {
        Cow::Borrowed(raw)
    };
    GrammaticalRelationType::new(relation.as_ref()).map_err(|error| MappingError::InvalidDeprel {
        details: format!(
            "{}: deprel {raw:?} transforms to {relation:?}: {error}",
            context_for_error()
        ),
    })
}

/// Build chunk provenance for a regular UD word that produced one chunk.
pub fn provenance_for_ud_word(ud: &UdWord) -> Result<ChunkProvenance, MappingError> {
    let deprel = normalize_deprel(&ud.deprel, || format!("word {:?}", ud.text))?;
    Ok(ChunkProvenance::of_word(ud, deprel))
}

/// One UD word mapped to a one-chunk `%mor` item with its provenance.
///
/// Where a top-level token is classified: a tag marker is written by
/// [`TagMarker::mor`], every other token by the generic word path, which
/// takes only the `Lexical` the classifier minted. The marker keeps the
/// relation the model gave it, so its `%gra` is unchanged.
pub fn map_ud_word_item(ud: &UdWord, ctx: &MappingContext) -> Result<MappedItem, MappingError> {
    let mor = match TagMarker::classify(ud) {
        Classified::Marker(marker) => marker.mor(ctx)?,
        Classified::Lexical(word) => map_ud_mor_word(word, ctx)?,
    };
    Ok(MappedItem::word(mor, provenance_for_ud_word(ud)?))
}

/// Assemble multiple UD tokens into a single CHAT MOR with clitics, each
/// chunk with its provenance.
pub fn assemble_mors(
    components: &[UdWord],
    ctx: &MappingContext,
) -> Result<MappedItem, MappingError> {
    // The first component that is not a clitic is the main word; when every
    // component is one, the first is.
    let (main_idx, main) = components
        .iter()
        .enumerate()
        .find(|(_, comp)| !is_clitic(&comp.text, ctx))
        .or_else(|| components.first().map(|first| (0, first)))
        .ok_or(MappingError::EmptyRangeComponents)?;
    components[..main_idx]
        .iter()
        .chain(&components[main_idx + 1..])
        .try_fold(map_ud_word_item(main, ctx)?, |item, comp| {
            // A separator cannot be a clitic: the one place a marker could
            // still reach a `%mor` item, refused by name.
            let word = match TagMarker::classify(comp) {
                Classified::Marker(marker) => {
                    return Err(MappingError::TagMarkerAsClitic { marker });
                }
                Classified::Lexical(word) => word,
            };
            Ok(item.with_post_clitic(map_ud_mor_word(word, ctx)?, provenance_for_ud_word(comp)?))
        })
}

/// The `%gra` position of a 1-based chunk number. Chunks are counted from 1,
/// so only a count past `u32` is refused.
pub(crate) fn chunk_position(
    chunk: usize,
) -> Result<talkbank_model::alignment::SemanticWordIndex1, MappingError> {
    u32::try_from(chunk)
        .ok()
        .and_then(|value| talkbank_model::alignment::SemanticWordIndex1::new(value).ok())
        .ok_or_else(|| MappingError::InvalidHeadReference {
            details: format!("chunk {chunk} has no %gra position"),
        })
}
