//! Shared retokenization helpers for reconciling CHAT words with NLP tokenization.
//!
//! This module owns the pure CHAT-side retokenization path: deterministic
//! word-to-token mapping, token parsing helpers, AST rebuild, and final
//! morphosyntax injection. Batchalign keeps only the Stanza-facing orchestration
//! that decides when and with what payloads to invoke this transform.

use std::ops::Range;

use smallvec::SmallVec;
use talkbank_model::model::{GrammaticalRelation, Mor, NonEmptyVec, Utterance};

use crate::extract::ExtractedWord;
use crate::inject::{MisalignmentDiagnostic, RewriteRefused, RewrittenWordTiming};
use crate::morphosyntax::UtteranceAddress;

mod parse_helpers;
mod particles;
mod rebuild;
mod refusal;
mod runs;
pub use parse_helpers::{is_ending_punct, is_tag_marker_text, resolve_token_text};
pub(crate) use parse_helpers::{
    try_parse_token_as_bracketed_item, try_parse_token_as_utterance_content,
    try_parse_token_as_word,
};
pub use particles::{
    Division, DivisionCandidates, DivisionWithheld, SplitWords, UdPiece, UnknownUpos,
    WordKeptWhole, WordMarker, divide_utterance,
};
use rebuild::{RetokenizeContext, rebuild_content};
pub use runs::WordRuns;

/// Maps each CHAT word (by index) to one or more NLP token indices.
///
/// `word_count()` remains the original word count. [`build_word_token_mapping`]
/// establishes ownership from matching text. A producer expansion can carry
/// that ownership to differently spelled pieces, and the mapping records that
/// authority alongside their indices. No token takes ownership by position alone.
///
/// # Arena-style optimizations
///
/// Uses a dense vector indexed by word position. Most words map to one or
/// two tokens, which fit inline in the row's `SmallVec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordTokenMapping {
    inner: Vec<OwnedTokens>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OwnedTokens {
    indices: SmallVec<[usize; 4]>,
    origin: TokenOwnership,
}

/// A spelling-changing expansion requires a source token that already owns
/// the word. Text alignment alone gives permission to cut the original text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenOwnership {
    Text,
    ExplicitExpansion,
}

/// The model's tokens do not spell the transcript's words, so no word can be
/// said to own any token.
///
/// There used to be a fallback here that spread the words over the tokens by
/// position and length. Rebuilding the main tier from it wrote a neighbouring
/// token's text into a word: in a real Cantonese transcript whose tokens ended
/// in a stray terminator token, a word was replaced by its neighbour, so one
/// word appeared twice and another vanished (synthetic shape: `a b c +...`
/// with tokens `ab c +...` came out as `ab c c`). Only the
/// special-form and scoped-word paths refused it; plain words took it. A
/// divergence is now this refusal, and the utterance is reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the model's tokens do not spell the transcript's words")]
pub struct TextDiverged;

impl WordTokenMapping {
    /// Number of original words this mapping covers.
    #[must_use]
    pub const fn word_count(&self) -> usize {
        self.inner.len()
    }

    /// Token indices for the given original word index.
    ///
    /// Returns an empty slice if the word has no mapping.
    #[must_use]
    pub fn tokens_for_word(&self, word_idx: usize) -> &[usize] {
        self.inner
            .get(word_idx)
            .map_or(&[], |row| row.indices.as_slice())
    }

    /// Get a non-empty mapping for the given word, or `None`.
    #[must_use]
    pub fn get_nonempty(&self, word_idx: usize) -> Option<&[usize]> {
        self.inner
            .get(word_idx)
            .map(|row| row.indices.as_slice())
            .filter(|indices| !indices.is_empty())
    }

    /// The inclusive overlap between two adjacent rows. An expansion of
    /// a shared token can make this more than one token wide.
    fn shared_at_boundary(&self, next: usize) -> Option<SharedTokens> {
        let previous = self.inner.get(next.checked_sub(1)?)?;
        let next = self.inner.get(next)?;
        let first = *next.indices.first()?;
        let last = *previous.indices.last()?;
        (first <= last).then_some(SharedTokens { first, last })
    }

    /// Use the ordered ownership already established by the text join and
    /// preserved by expansion. Every shared token is written by its first
    /// source word, so previously owned positions form a prefix of this row.
    fn placement(&self, word: usize) -> Option<WordTokenPlacement<'_>> {
        let row = self.inner.get(word)?;
        let before = self.shared_at_boundary(word);
        if before.is_none() && self.shared_at_boundary(word + 1).is_none() {
            return Some(WordTokenPlacement::Exclusive(row));
        }
        let first_owned = before.map_or(0, |shared| {
            row.indices.partition_point(|&index| index <= shared.last)
        });
        Some(WordTokenPlacement::Shared {
            mapped: &row.indices,
            first_owned: &row.indices[first_owned..],
        })
    }
}

struct SharedTokens {
    first: usize,
    last: usize,
}

/// Scoped content and source-word splits require the exclusive case. The
/// merge path can emit only the suffix this word is first to own.
enum WordTokenPlacement<'a> {
    Exclusive(&'a OwnedTokens),
    Shared {
        mapped: &'a [usize],
        first_owned: &'a [usize],
    },
}

/// Normalize a text unit for alignment comparison.
#[must_use]
pub fn normalize_alignment_unit(text: &str) -> String {
    text.chars().flat_map(|ch| ch.to_lowercase()).collect()
}

/// Build a mapping from original word index to NLP token indices.
///
/// A span join over the normalized concatenated text, which must be identical
/// on both sides; otherwise [`TextDiverged`]. Every word must own at least one
/// token, so one empty side against a non-empty other is a divergence too;
/// two empty sides map trivially.
pub fn build_word_token_mapping(
    original_words: &[ExtractedWord],
    stanza_tokens: &[String],
) -> Result<WordTokenMapping, TextDiverged> {
    let mapping = span_join(original_words, stanza_tokens);
    if mapping.is_none() {
        tracing::warn!(
            original_word_count = original_words.len(),
            stanza_token_count = stanza_tokens.len(),
            "retokenize text diverged; refusing the utterance"
        );
    }
    mapping
        .map(|inner| WordTokenMapping { inner })
        .ok_or(TextDiverged)
}

/// The span join itself: `None` exactly when the texts diverge.
fn span_join(
    original_words: &[ExtractedWord],
    stanza_tokens: &[String],
) -> Option<Vec<OwnedTokens>> {
    let mut original_ranges: Vec<(usize, usize)> = Vec::with_capacity(original_words.len());
    let mut token_ranges: Vec<(usize, usize)> = Vec::with_capacity(stanza_tokens.len());
    let mut original_concat = String::new();
    let mut token_concat = String::new();

    let mut cursor = 0usize;
    for word in original_words {
        let normalized = normalize_alignment_unit(word.text.as_str());
        if normalized.is_empty() {
            return None;
        }
        let len = normalized.chars().count();
        original_ranges.push((cursor, cursor + len));
        cursor += len;
        original_concat.push_str(&normalized);
    }

    cursor = 0;
    for token in stanza_tokens {
        let normalized = normalize_alignment_unit(token);
        if normalized.is_empty() {
            return None;
        }
        let len = normalized.chars().count();
        token_ranges.push((cursor, cursor + len));
        cursor += len;
        token_concat.push_str(&normalized);
    }

    if original_concat != token_concat {
        return None;
    }

    let mut mapping = Vec::with_capacity(original_words.len());
    let mut token_idx = 0usize;

    for (word_start, word_end) in original_ranges {
        let mut indices = SmallVec::new();
        while token_idx < token_ranges.len() && token_ranges[token_idx].1 <= word_start {
            token_idx += 1;
        }

        let mut cursor_idx = token_idx;
        while cursor_idx < token_ranges.len() {
            let (token_start, token_end) = token_ranges[cursor_idx];
            if token_start >= word_end {
                break;
            }
            if token_end > word_start {
                indices.push(cursor_idx);
            }
            cursor_idx += 1;
        }

        if indices.is_empty() {
            return None;
        }
        mapping.push(OwnedTokens {
            indices,
            origin: TokenOwnership::Text,
        });
    }

    Some(mapping)
}

/// Token text and its ownership in the exact source word sequence it matched.
/// A caller can change spellings in place. Changing the item layout consumes
/// this value and requires admitting the new text and layout together.
pub(crate) struct MappedTokenText<'source> {
    source: &'source [ExtractedWord],
    tokens: Vec<String>,
    mapping: WordTokenMapping,
}

impl<'source> MappedTokenText<'source> {
    /// Return the supplied token text on refusal for the caller's diagnostic.
    pub(crate) fn admit(
        source: &'source [ExtractedWord],
        tokens: Vec<String>,
    ) -> Result<Self, Vec<String>> {
        match build_word_token_mapping(source, &tokens) {
            Ok(mapping) => Ok(Self {
                source,
                tokens,
                mapping,
            }),
            Err(TextDiverged) => Err(tokens),
        }
    }

    pub(crate) fn source_words(&self) -> &'source [ExtractedWord] {
        self.source
    }

    pub(crate) fn mapping(&self) -> &WordTokenMapping {
        &self.mapping
    }

    pub(crate) fn tokens(&self) -> &[String] {
        &self.tokens
    }

    /// Rewrite one spelling at a time, stopping at the first token that
    /// requires a new layout. The visited prefix keeps its item positions.
    pub(crate) fn rewrite_until_split<T>(
        &mut self,
        mut rewrite: impl FnMut(&mut String) -> Option<T>,
    ) -> Option<(usize, T)> {
        self.tokens
            .iter_mut()
            .enumerate()
            .find_map(|(index, token)| rewrite(token).map(|split| (index, split)))
    }

    pub(crate) fn into_tokens(self) -> Vec<String> {
        self.tokens
    }

    /// Release the current tokens for rewriting. The pending proof can
    /// only go back to the writer after binding the full replacement layout.
    pub(crate) fn begin_expansion(self) -> (Vec<String>, PendingTokenExpansion<'source>) {
        let pending = PendingTokenExpansion {
            source: self.source,
            input_count: self.tokens.len(),
            mapping: self.mapping,
        };
        (self.tokens, pending)
    }
}

pub(crate) struct PendingTokenExpansion<'source> {
    source: &'source [ExtractedWord],
    input_count: usize,
    mapping: WordTokenMapping,
}

/// The producer emits each nonempty group with its spelling data. Its
/// contiguous span is computed at the same time, so it cannot skip, overlap,
/// or extend past the output.
pub(crate) struct TokenExpansion {
    tokens: Vec<String>,
    boundaries: Vec<usize>,
}

/// The ordered boundaries of the admitted partition, including its final end.
pub(crate) struct ExpandedTokenPositions(Vec<usize>);

impl ExpandedTokenPositions {
    /// A contiguous run of input items expands to one contiguous output span.
    pub(crate) fn items_for(&self, input: Range<usize>) -> Option<Range<usize>> {
        if input.is_empty() {
            return None;
        }
        Some(*self.0.get(input.start)?..*self.0.get(input.end)?)
    }
}

impl TokenExpansion {
    pub(crate) fn with_capacity(input_count: usize, output_count: usize) -> Self {
        let mut boundaries = Vec::with_capacity(input_count.saturating_add(1));
        boundaries.push(0);
        Self {
            tokens: Vec::with_capacity(output_count),
            boundaries,
        }
    }

    pub(crate) fn push(&mut self, first: String, rest: impl IntoIterator<Item = String>) {
        self.tokens.push(first);
        self.tokens.extend(rest);
        self.boundaries.push(self.tokens.len());
    }

    pub(crate) fn push_group(&mut self, pieces: NonEmptyVec<String>) {
        self.tokens.extend(pieces.into_vec());
        self.boundaries.push(self.tokens.len());
    }

    pub(crate) fn into_tokens(self) -> Vec<String> {
        self.tokens
    }
}

impl<'source> PendingTokenExpansion<'source> {
    /// Require one emitted group per input token, then transfer ownership and
    /// return the same positions for later item placement.
    pub(crate) fn finish(
        self,
        expansion: TokenExpansion,
    ) -> Result<(MappedTokenText<'source>, ExpandedTokenPositions), Vec<String>> {
        let TokenExpansion { tokens, boundaries } = expansion;
        if boundaries.len() - 1 != self.input_count {
            return Err(tokens);
        }

        let inner = self
            .mapping
            .inner
            .into_iter()
            .map(|row| {
                let mut indices = SmallVec::new();
                let mut origin = row.origin;
                for index in row.indices {
                    let range = boundaries[index]..boundaries[index + 1];
                    if range.len() > 1 {
                        origin = TokenOwnership::ExplicitExpansion;
                    }
                    indices.extend(range);
                }
                OwnedTokens { indices, origin }
            })
            .collect();
        Ok((
            MappedTokenText {
                source: self.source,
                tokens,
                mapping: WordTokenMapping { inner },
            },
            ExpandedTokenPositions(boundaries),
        ))
    }
}

/// A write request carries the exact admitted token text into the rebuild.
pub(crate) struct Retokenization<'source> {
    pub(crate) address: UtteranceAddress,
    pub(crate) text: MappedTokenText<'source>,
}

/// Evidence of a written retokenization. POS hints and secondary morphology
/// read the same mapping that rebuilt the utterance. Only debug serialization
/// expands its inline index rows into separate vectors.
#[derive(Debug)]
pub struct RetokenizationInfo {
    address: UtteranceAddress,
    original_words: Vec<String>,
    stanza_tokens: Vec<String>,
    mapping: WordTokenMapping,
}

impl RetokenizationInfo {
    /// Ordinal among the original document's main tiers.
    #[must_use]
    pub const fn utterance_ordinal(&self) -> usize {
        self.utterance_index().raw()
    }

    pub(crate) const fn utterance_index(&self) -> talkbank_model::UtteranceIdx {
        self.address.utterance()
    }

    /// The installed mapping, also used for post-writeback placement.
    #[must_use]
    pub const fn mapping(&self) -> &WordTokenMapping {
        &self.mapping
    }

    /// Release owned debug evidence in the dashboard's representation.
    #[must_use]
    pub fn into_debug_parts(self) -> (usize, Vec<String>, Vec<String>, Vec<Vec<usize>>) {
        let ordinal = self.utterance_ordinal();
        let rows = self
            .mapping
            .inner
            .into_iter()
            .map(|row| row.indices.into_vec())
            .collect();
        (ordinal, self.original_words, self.stanza_tokens, rows)
    }
}

impl Retokenization<'_> {
    /// Rebuild and install the main tier and its morphology as one operation.
    /// A refused rewrite leaves the utterance unchanged and owns no trace.
    pub(crate) fn write(
        self,
        parser: &talkbank_parser::TreeSitterParser,
        utterance: &mut Utterance,
        mors: Vec<Mor>,
        terminator: crate::inject::MainTierTerminator,
        gra_relations: Vec<GrammaticalRelation>,
    ) -> Result<(RewrittenWordTiming, RetokenizationInfo), RewriteRefused> {
        let Self { address, text } = self;
        let original_words = text.source_words();
        // The utterance's own terminator in its CHAT surface form: a model token
        // of ending punctuation is compared with it (and dropped, since the
        // terminator is not a word), never written as one.
        let terminator_surface = terminator.as_terminator().to_string();
        let expected_terminator = terminator_surface.as_str();

        let mut ctx = RetokenizeContext {
            parser,
            text: &text,
            expected_terminator,
            word_counter: 0,
            diagnostics: Vec::new(),
        };

        // The rebuild reads a copy and the utterance is written once, after
        // expansion and tier admission have both succeeded: a refused rewrite
        // leaves the source utterance exactly as it was, with nothing to restore.
        let old_content: Vec<_> = utterance.main.content.content.iter().cloned().collect();
        let mut new_content = Vec::with_capacity(old_content.len());
        rebuild_content(old_content, &mut ctx, &mut new_content);

        if let Some(first) = ctx.diagnostics.first() {
            // The utterance reports as the first refusal's kind; every refusal
            // is logged.
            for warning in &ctx.diagnostics {
                tracing::warn!("retokenize: {warning}");
            }
            if let refusal::RebuildRefusal::UnsafeSplit(reason) = first {
                return Err(RewriteRefused::UnsafeSplit(reason.clone()));
            }
            let suspected_class = first.class();
            return Err(RewriteRefused::Misaligned(MisalignmentDiagnostic {
                chat_words: original_words
                    .iter()
                    .map(|word| word.text.as_str().to_owned())
                    .collect(),
                expected: talkbank_model::alignment::helpers::MorAlignableWordCount::new(
                    original_words.len(),
                ),
                actual: talkbank_model::alignment::helpers::MorItemCount::new(mors.len()),
                stanza_tokens_after_mapping: text.into_tokens(),
                suspected_class,
            }));
        }

        tracing::debug!(
            mor_count = mors.len(),
            gra_count = gra_relations.len(),
            word_counter = ctx.word_counter,
            "retokenize_utterance: about to inject"
        );
        // Admitted against the rebuilt content, and written with it: the
        // content, its tiers and the decision about the utterance's other
        // word-aligned tiers are installed together or not at all.
        let admitted = match crate::inject::admit_rewrite(
            utterance,
            new_content,
            mors,
            terminator,
            gra_relations,
        ) {
            Ok(admitted) => admitted,
            Err(RewriteRefused::Misaligned(mut diagnostic)) => {
                if diagnostic.stanza_tokens_after_mapping.is_empty() {
                    diagnostic.stanza_tokens_after_mapping = text.into_tokens();
                }
                return Err(RewriteRefused::Misaligned(diagnostic));
            }
            Err(refusal @ (RewriteRefused::AuthoredTiers(_) | RewriteRefused::UnsafeSplit(_))) => {
                return Err(refusal);
            }
        };
        let timing = admitted.write();
        let trace = RetokenizationInfo {
            address,
            original_words: original_words
                .iter()
                .map(|word| word.text.as_str().to_owned())
                .collect(),
            stanza_tokens: text.tokens,
            mapping: text.mapping,
        };
        Ok((timing, trace))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use talkbank_model::alignment::helpers::PositionalDomain;

    /// Extract `words` as a real utterance, through the real parser.
    ///
    /// This used to be a struct literal, and chatter 0.16.0 made that
    /// unwritable by making `ExtractedWord::language` private and deleting its
    /// public `synthetic` constructor. That is the same weakest-constructor
    /// reasoning that took the `test_unchecked` hatch off the text types in
    /// v0.12.0 (see `crate::parsed_word_text`), applied to the whole struct:
    /// the old literal also had to invent a `Span::DUMMY` and assert
    /// `Utterance` governance for words it had never looked at, so a fixture
    /// could claim a shape the extractor would never produce.
    ///
    /// Now the extractor builds them, which is what the tests below are about
    /// in the first place: they exercise the mapping from EXTRACTED words to
    /// Stanza tokens.
    fn extracted_words(words: &[&str]) -> Vec<ExtractedWord> {
        let source = format!(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n\
             @ID:\teng|corpus|CHI|2;||||Target_Child|||\n*CHI:\t{} .\n@End\n",
            words.join(" ")
        );
        // One parser for the whole module, not one per fixture.
        // `parse_and_validate` is `TreeSitterParser::new()` plus the real work,
        // and chatter documents the `_with_parser` sibling as the way to avoid
        // per-call construction. Five call sites, one parser.
        thread_local! {
            static PARSER: talkbank_parser::TreeSitterParser =
                match talkbank_parser::TreeSitterParser::new() {
                    Ok(parser) => parser,
                    Err(e) => panic!("tree-sitter parser must initialise for fixtures: {e:?}"),
                };
        }
        let options = talkbank_model::ParseValidateOptions::default();
        let chat_file = PARSER.with(|parser| {
            match crate::parse_and_validate_with_parser(parser, &source, options) {
                Ok(chat_file) => chat_file,
                Err(e) => panic!("fixture {words:?} must parse as a CHAT utterance: {e:?}"),
            }
        });
        let mut utterances = crate::extract::extract_words(&chat_file, PositionalDomain::Mor);
        assert_eq!(
            utterances.len(),
            1,
            "fixture {words:?} must yield exactly one utterance"
        );
        let extracted = utterances.remove(0).words;
        // A fixture that silently loses a word would make every assertion
        // below about a shorter list than the test says it is testing.
        assert_eq!(
            extracted.len(),
            words.len(),
            "fixture {words:?} extracted {} word(s); the mapping tests below \
             index by position and would silently test something else",
            extracted.len()
        );
        extracted
    }

    /// Guards: Two CHAT words share the merged model token while the next
    /// word keeps its own token.
    /// Kind: boundary
    /// Not a type: These raw spellings and token boundaries determine overlap.
    /// State: Authored extracted words and model tokens.
    /// Concurrency: none
    #[test]
    fn deterministic_mapping_succeeds_for_split_and_merge() {
        let original_words = extracted_words(&["gon", "na", "eat"]);
        let stanza_tokens = vec!["gonna".to_string(), "eat".to_string()];

        let mapping = build_word_token_mapping(&original_words, &stanza_tokens)
            .expect("deterministic mapping should succeed");

        assert_eq!(mapping.word_count(), 3);
        assert_eq!(mapping.tokens_for_word(0), &[0]);
        assert_eq!(mapping.tokens_for_word(1), &[0]);
        assert_eq!(mapping.tokens_for_word(2), &[1]);
    }

    /// Every word must own a token: words against no tokens, or tokens
    /// against no words, is a divergence and never a mapping of empties.
    #[test]
    fn one_empty_side_is_a_divergence() {
        let words = extracted_words(&["i", "eat"]);
        assert_eq!(build_word_token_mapping(&words, &[]), Err(TextDiverged));
        assert_eq!(
            build_word_token_mapping(&[], &["i".to_string()]),
            Err(TextDiverged)
        );
        let empty = build_word_token_mapping(&[], &[]).expect("nothing maps to nothing");
        assert_eq!(empty.word_count(), 0);
    }

    /// Guards: The source owns all parts of an accent-changing expansion.
    /// Admission refuses a producer that omits an input group.
    /// Kind: boundary
    /// Not a type: The number of groups emitted by the producer and the text
    /// match between the original token and the CHAT word are runtime facts.
    /// State: Authored extracted words, model spellings and replacement pieces.
    /// Concurrency: none
    #[test]
    fn admitted_expansions_carry_ownership_without_normalizing_away_accents() {
        let words = extracted_words(&["decírmelo", "hoy"]);
        let prepare = || {
            MappedTokenText::admit(&words, vec!["decírmelo".into(), "hoy".into()])
                .expect("surface spells the words")
                .begin_expansion()
                .1
        };
        let mut expansion = TokenExpansion::with_capacity(2, 4);
        expansion.push("decir".into(), ["me".into(), "lo".into()]);
        expansion.push("hoy".into(), std::iter::empty());
        let (expanded, positions) = prepare()
            .finish(expansion)
            .expect("complete producer expansion");
        assert_eq!(expanded.mapping().tokens_for_word(0), &[0, 1, 2]);
        assert_eq!(expanded.mapping().tokens_for_word(1), &[3]);
        assert_eq!(positions.items_for(0..1), Some(0..3));
        assert_eq!(positions.items_for(1..2), Some(3..4));
        assert_eq!(positions.items_for(0..2), Some(0..4));
        // The components alone do not spell the source, so they own nothing.
        assert_eq!(
            build_word_token_mapping(&words, expanded.tokens()).err(),
            Some(TextDiverged)
        );

        let mut incomplete = TokenExpansion::with_capacity(1, 3);
        incomplete.push("decir".into(), ["me".into(), "lo".into()]);
        assert_eq!(
            prepare().finish(incomplete).err(),
            Some(vec!["decir".into(), "me".into(), "lo".into()])
        );
    }

    /// Diverged tokens are refused, never spread over the words by position.
    ///
    /// The positional fallback this replaces mapped equal counts one to one and
    /// unequal counts by proportional bins, so `gonna eat` against
    /// `going eat` "succeeded" and the rebuild wrote `going` into the
    /// transcript. The Cantonese case that found it: a stray terminator token
    /// made the words and tokens differ in number, and the bins handed a word
    /// its neighbour's token. The third case is a synthetic utterance of that
    /// shape.
    #[test]
    fn diverged_tokens_are_refused_not_spread_by_position() {
        for (words, tokens) in [
            (vec!["gonna", "eat"], vec!["going", "eat"]),
            (vec!["i", "don't", "know"], vec!["alpha", "beta"]),
            (
                vec!["我", "哋", "今", "日", "去", "街"],
                vec!["我哋", "今日", "去", "街", "+..."],
            ),
        ] {
            let original = extracted_words(&words);
            let tokens: Vec<String> = tokens.into_iter().map(str::to_owned).collect();
            assert_eq!(
                build_word_token_mapping(&original, &tokens).err(),
                Some(TextDiverged),
                "{words:?} against {tokens:?}"
            );
        }
    }
}
