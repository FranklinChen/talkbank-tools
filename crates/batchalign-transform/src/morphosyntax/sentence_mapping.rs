//! Sentence-level UD-to-CHAT mapping: the walked tokens of one UD sentence
//! become `%mor` items and their `%gra` relations.
//!
//! The mapper consumes [`UdTokens`], the one walk of a sentence that every
//! alignment also consumes (`crate::morphosyntax::alignment`), so which UD
//! words a `%mor` item covers and which CHAT word an alignment pairs them
//! with cannot drift apart.

use crate::morphosyntax::alignment::{AlignedUd, TokenWordPosition, UdTokenIndex, UdTokens};
use crate::morphosyntax::mapping_helpers::map_ud_word_item;
use crate::morphosyntax::{
    ChunkHead, MappedItem, MappingContext, MappingError, MorProvenance, UdId, UdPunctable,
    UdSentence, UdWord, UdWordId, UniversalPos, assemble_mors, lang2,
    try_handle_italian_range_override, try_handle_italian_single_override, validate_generated_gra,
};
use std::collections::HashMap;
use std::ops::Range;
use talkbank_model::alignment::GraHeadRef;
use talkbank_model::model::dependent_tier::mor::Mor;
use talkbank_model::model::{GrammaticalRelation, GrammaticalRelationType};

/// One consecutive GRA relation per MOR chunk, followed by the sentence's
/// synthesized terminator relation.
#[derive(Debug)]
pub(super) struct MappedTiers {
    mors: Vec<Mor>,
    gras: Vec<GrammaticalRelation>,
}

impl MappedTiers {
    pub(super) fn into_parts(self) -> (Vec<Mor>, Vec<GrammaticalRelation>) {
        (self.mors, self.gras)
    }

    /// Consume a sentence mapping as a secondary block. Its synthesized
    /// terminator belongs to the sentence, outside the span's relations.
    pub(super) fn into_span_parts(mut self) -> (Vec<Mor>, Vec<GrammaticalRelation>) {
        self.gras.pop();
        self.into_parts()
    }
}

/// A per-component mapping carries the item ranges required to rewrite the
/// main tier and place secondary analysis in that rewritten item space.
#[derive(Debug)]
pub(super) struct RetokenizedMapping {
    tiers: MappedTiers,
    token_items: TokenItems,
}

impl RetokenizedMapping {
    pub(super) fn into_indexed(self) -> (Vec<Mor>, Vec<GrammaticalRelation>, TokenItems) {
        let (mors, gras) = self.tiers.into_parts();
        (mors, gras, self.token_items)
    }

    pub(super) fn mors(&self) -> &[Mor] {
        &self.tiers.mors
    }
}

/// The boundaries of the per-component item partition, including the final
/// end. Adjacent retokenized UD tokens share a boundary.
#[derive(Debug)]
pub(super) struct TokenItems(Vec<usize>);

impl TokenItems {
    pub(super) fn items_of(&self, token: UdTokenIndex) -> Option<Range<usize>> {
        let start = token.as_usize();
        Some(*self.0.get(start)?..*self.0.get(start.checked_add(1)?)?)
    }

    pub(super) fn item_of_word(&self, position: TokenWordPosition) -> Option<usize> {
        self.items_of(position.token())?.nth(position.component())
    }
}

/// Items and provenance collected while walking a sentence, kept in step.
#[derive(Default)]
struct SentenceItems {
    mors: Vec<Mor>,
    provenance: Vec<MorProvenance>,
}

impl SentenceItems {
    fn push(&mut self, item: MappedItem) {
        let (mor, provenance) = item.into_parts();
        self.mors.push(mor);
        self.provenance.push(provenance);
    }

    const fn len(&self) -> usize {
        self.mors.len()
    }

    fn finish(self) -> Result<MappedTiers, MappingError> {
        let gras = build_gra_and_validate(&self)?;
        Ok(MappedTiers {
            mors: self.mors,
            gras,
        })
    }
}

/// Preserve one item per top-level token. Its item has the token's position,
/// so neither primary preserve mode nor secondary spans need a range index.
pub(super) fn map_preserved(
    tokens: &UdTokens<'_>,
    ctx: &MappingContext,
) -> Result<MappedTiers, MappingError> {
    let is_it = lang2(&ctx.lang) == "it";
    let mut items = SentenceItems::default();
    for (_, token) in tokens.iter() {
        let item = match token.ud() {
            AlignedUd::Word(word) => {
                let override_item = if is_it {
                    try_handle_italian_single_override(word, ctx)?
                } else {
                    None
                };
                match override_item {
                    Some(item) => item,
                    None => map_ud_word_item(word, ctx)?,
                }
            }
            AlignedUd::Mwt { components, .. } => {
                let override_item = if is_it {
                    try_handle_italian_range_override(token, ctx)?
                } else {
                    None
                };
                match override_item {
                    Some(item) => item,
                    None => assemble_mors(components, ctx)?,
                }
            }
        };
        items.push(item);
    }
    items.finish()
}

/// Expand model components and pair their mapped items with token positions.
pub(super) fn map_retokenized(
    tokens: &UdTokens<'_>,
    ctx: &MappingContext,
) -> Result<RetokenizedMapping, MappingError> {
    let mut items = SentenceItems::default();
    let mut boundaries = Vec::with_capacity(tokens.len().saturating_add(1));
    boundaries.push(0);
    for (_, token) in tokens.iter() {
        for word in token.words() {
            items.push(map_ud_word_item(word, ctx)?);
        }
        boundaries.push(items.len());
    }
    Ok(RetokenizedMapping {
        tiers: items.finish()?,
        token_items: TokenItems(boundaries),
    })
}

/// Map a UD sentence to MOR and GRA structures, one item per CHAT word (a
/// multi-word token's components joined as clitics), with the canonical
/// language-specific reconcilers.
pub fn map_ud_sentence(
    sentence: &UdSentence,
    ctx: &MappingContext,
) -> Result<(Vec<Mor>, Vec<GrammaticalRelation>), MappingError> {
    let tokens = UdTokens::walk(sentence)?;
    Ok(map_preserved(&tokens, ctx)?.into_parts())
}

/// Language-neutral GRA builder + validator: one relation per chunk, then the
/// terminator's `PUNCT` relation on the root. Every item carries one
/// provenance entry per chunk by construction ([`MappedItem`]).
fn build_gra_and_validate(items: &SentenceItems) -> Result<Vec<GrammaticalRelation>, MappingError> {
    let provenance = &items.provenance;
    let total_chunks: usize = provenance.iter().map(|chunks| chunks.len()).sum();

    // Every UD word resolves to the 1-based chunk it was written in.
    let mut chunk_of: HashMap<UdWordId, usize> = HashMap::with_capacity(total_chunks);
    let mut chunk = 1usize;
    for chunks in provenance {
        for chunk_prov in chunks {
            for &id in chunk_prov.source_ud_ids() {
                chunk_of.insert(id, chunk);
            }
            chunk += 1;
        }
    }

    let mut gras: Vec<GrammaticalRelation> = Vec::with_capacity(total_chunks + 1);
    let mut root_chunk: Option<usize> = None;
    let mut main_chunk = 1usize;
    for chunks in provenance {
        for (offset, chunk_prov) in chunks.iter().enumerate() {
            let chunk = main_chunk + offset;
            let (head, relation) = match chunk_prov.head() {
                ChunkHead::Root => {
                    root_chunk = Some(chunk);
                    (GraHeadRef::Root, GrammaticalRelationType::root())
                }
                ChunkHead::FromUd(head) => (
                    GraHeadRef::Word(super::mapping_helpers::chunk_position(*chunk_of.get(head).ok_or_else(|| {
                        MappingError::InvalidHeadReference {
                            details: format!(
                                "chunk {chunk} (deprel={}) has UD head {head} not mapped to any chunk",
                                chunk_prov.deprel()
                            ),
                        }
                    })?)?),
                    chunk_prov.deprel().clone(),
                ),
                ChunkHead::OwningMorMain => (
                    GraHeadRef::Word(super::mapping_helpers::chunk_position(main_chunk)?),
                    chunk_prov.deprel().clone(),
                ),
            };
            gras.push(GrammaticalRelation::new(
                super::mapping_helpers::chunk_position(chunk)?,
                head,
                relation,
            ));
        }
        main_chunk += chunks.len();
    }

    let terminator_head = match (root_chunk, gras.is_empty()) {
        (Some(root), _) => GraHeadRef::Word(super::mapping_helpers::chunk_position(root)?),
        // An empty sentence has no chunk to root; its terminator attaches to
        // the utterance root.
        (None, true) => GraHeadRef::Root,
        (None, false) => {
            return Err(MappingError::InvalidRoot {
                details: format!(
                    "no chunk with ChunkHead::Root in provenance (Stanza returned no root). GRA so far: {gras:?}"
                ),
            });
        }
    };

    gras.push(GrammaticalRelation::new(
        super::mapping_helpers::chunk_position(total_chunks + 1)?,
        terminator_head,
        crate::morphosyntax::mapping_helpers::normalize_deprel("PUNCT", || {
            "mapped sentence terminator".to_owned()
        })?,
    ));

    validate_generated_gra(&gras)?;

    Ok(gras)
}

/// Return whether a UD word is a CHAT utterance terminator.
#[must_use]
pub fn is_terminator_punct(ud: &UdWord) -> bool {
    if !matches!(ud.id, UdId::Single(_)) {
        return false;
    }
    let is_punct_pos = matches!(
        ud.upos,
        UdPunctable::Value(UniversalPos::Punct) | UdPunctable::Punct(_)
    );
    if !is_punct_pos {
        return false;
    }
    use talkbank_model::model::content::Terminator;
    Terminator::is_chat_terminator(ud.lemma.trim())
        || Terminator::is_chat_terminator(ud.text.trim())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::morphosyntax::UdWordAnalysis;
    use talkbank_model::model::LanguageCode;

    fn ud_word(
        id: usize,
        text: &str,
        lemma: &str,
        upos: UniversalPos,
        head: usize,
        deprel: &str,
    ) -> UdWord {
        UdWord::try_from(UdWordAnalysis {
            id: UdId::Single(id),
            text: text.to_string(),
            lemma: lemma.to_string(),
            upos: UdPunctable::Value(upos),
            xpos: None,
            feats: None,
            head,
            deprel: deprel.to_string(),
            deps: None,
            misc: None,
        })
        .expect("test analysis carries no padding feature")
    }

    #[test]
    fn map_ud_sentence_normalizes_compound_prt_to_chat_gra() {
        let sentence = UdSentence {
            words: vec![
                ud_word(1, "wake", "wake", UniversalPos::Verb, 0, "root"),
                ud_word(2, "up", "up", UniversalPos::Adp, 1, "compound:prt"),
                ud_word(3, ".", ".", UniversalPos::Punct, 1, "punct"),
            ],
        };
        let ctx = MappingContext {
            lang: LanguageCode::new("eng").expect("valid test language code"),
        };

        let (_mors, gras) = map_ud_sentence(&sentence, &ctx).expect("map UD sentence");

        let actual: Vec<String> = gras.iter().map(ToString::to_string).collect();
        assert_eq!(
            actual,
            vec![
                "1|0|ROOT".to_string(),
                "2|1|COMPOUND-PRT".to_string(),
                "3|1|PUNCT".to_string(),
            ]
        );
    }

    #[test]
    fn map_ud_sentence_rewrites_head_zero_dep_to_root() {
        let sentence = UdSentence {
            words: vec![
                ud_word(1, "uh", "uh", UniversalPos::Intj, 0, "dep"),
                ud_word(2, ".", ".", UniversalPos::Punct, 1, "punct"),
            ],
        };
        let ctx = MappingContext {
            lang: LanguageCode::new("eng").expect("valid test language code"),
        };

        let (_mors, gras) = map_ud_sentence(&sentence, &ctx).expect("map UD sentence");

        let actual: Vec<String> = gras.iter().map(ToString::to_string).collect();
        assert_eq!(
            actual,
            vec!["1|0|ROOT".to_string(), "2|1|PUNCT".to_string()]
        );
    }

    #[test]
    fn map_ud_sentence_rewrites_head_zero_discourse_to_root() {
        let sentence = UdSentence {
            words: vec![
                ud_word(1, "well", "well", UniversalPos::Intj, 0, "discourse"),
                ud_word(2, ".", ".", UniversalPos::Punct, 1, "punct"),
            ],
        };
        let ctx = MappingContext {
            lang: LanguageCode::new("eng").expect("valid test language code"),
        };

        let (_mors, gras) = map_ud_sentence(&sentence, &ctx).expect("map UD sentence");

        let actual: Vec<String> = gras.iter().map(ToString::to_string).collect();
        assert_eq!(
            actual,
            vec!["1|0|ROOT".to_string(), "2|1|PUNCT".to_string()]
        );
    }
}
