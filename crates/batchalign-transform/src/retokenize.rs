//! Shared retokenization helpers for reconciling CHAT words with NLP tokenization.
//!
//! This module owns the pure CHAT-side retokenization path: deterministic
//! word-to-token mapping, token parsing helpers, AST rebuild, and final
//! morphosyntax injection. Batchalign keeps only the Stanza-facing orchestration
//! that decides when and with what payloads to invoke this transform.

use smallvec::SmallVec;
use talkbank_model::model::{GrammaticalRelation, Mor, Utterance};

use crate::extract::ExtractedWord;
use crate::inject::{MisalignmentDiagnostic, RewriteRefused, RewrittenWordTiming};

mod parse_helpers;
mod rebuild;
mod refusal;
mod runs;
pub use parse_helpers::{is_ending_punct, is_tag_marker_text, resolve_token_text};
pub(crate) use parse_helpers::{
    try_parse_token_as_bracketed_item, try_parse_token_as_utterance_content,
    try_parse_token_as_word,
};
use rebuild::{RetokenizeContext, rebuild_content};
pub use runs::WordRuns;

/// Maps each CHAT word (by index) to one or more NLP token indices.
///
/// Invariant: `word_count() == original_word_count` passed at construction,
/// and the words and the tokens spell the same text: a mapping exists only by
/// [`build_word_token_mapping`], which refuses tokens that diverge
/// ([`TextDiverged`]). The main tier is rebuilt from these tokens, so a
/// mapping that paired words with tokens by position alone would write one
/// word's text over another's.
///
/// # Arena-style optimizations
///
/// Uses a dense `Vec<SmallVec<[usize; 4]>>` indexed by word index instead of
/// `HashMap<usize, Vec<usize>>`, eliminating hashing overhead and providing
/// O(1) lookup. Most words map to 1-2 tokens, so `SmallVec<[usize; 4]>`
/// keeps them inline without heap allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordTokenMapping {
    inner: Vec<SmallVec<[usize; 4]>>,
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
        self.inner.get(word_idx).map_or(&[], |s| s.as_slice())
    }

    /// Get a non-empty mapping for the given word, or `None`.
    #[must_use]
    pub fn get_nonempty(&self, word_idx: usize) -> Option<&[usize]> {
        self.inner
            .get(word_idx)
            .filter(|v| !v.is_empty())
            .map(|s| s.as_slice())
    }

    /// Carry existing ownership through a complete ordered token expansion.
    /// Refuse empty pieces, gaps, overlaps, or absent producer positions;
    /// callers cannot establish new source ownership by supplying ranges.
    pub(crate) fn expanded(self, ranges: &[std::ops::Range<usize>]) -> Option<Self> {
        let mut next = 0;
        for range in ranges {
            if range.start != next || range.end <= range.start {
                return None;
            }
            next = range.end;
        }
        let inner = self
            .inner
            .into_iter()
            .map(|indices| {
                let mut expanded = SmallVec::new();
                for index in indices {
                    expanded.extend(ranges.get(index)?.clone());
                }
                Some(expanded)
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self { inner })
    }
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
) -> Option<Vec<SmallVec<[usize; 4]>>> {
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

    let mut mapping: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); original_words.len()];
    let mut token_idx = 0usize;

    for (word_idx, &(word_start, word_end)) in original_ranges.iter().enumerate() {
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
                mapping[word_idx].push(cursor_idx);
            }
            cursor_idx += 1;
        }

        if mapping[word_idx].is_empty() {
            return None;
        }
    }

    Some(mapping)
}

/// Retokenize an utterance to match NLP tokenization, then inject morphosyntax.
///
/// `mapping` is the caller's mapping of `original_words` to `stanza_tokens`
/// ([`build_word_token_mapping`]), the one it also placed items by, so the
/// rebuild and the placement read the same mapping.
///
/// Returns what the rewrite did to the utterance's `%wor`
/// ([`crate::inject::AdmittedRewrite`] decides it), which the caller reports.
///
/// # Errors
///
/// [`RewriteRefused::Misaligned`] when the rebuild or the morphology cannot
/// be placed on the words, and [`RewriteRefused::AuthoredTiers`] when the
/// rewrite would change words an authored tier annotates. The utterance is
/// unchanged either way.
#[expect(
    clippy::too_many_arguments,
    reason = "the rebuild consumes the utterance, its words, the tokens, their mapping and the three injected parts"
)]
pub fn retokenize_utterance(
    parser: &talkbank_parser::TreeSitterParser,
    utterance: &mut Utterance,
    original_words: &[ExtractedWord],
    stanza_tokens: &[String],
    mapping: &WordTokenMapping,
    mors: Vec<Mor>,
    terminator: crate::inject::MainTierTerminator,
    gra_relations: Vec<GrammaticalRelation>,
) -> Result<RewrittenWordTiming, RewriteRefused> {
    // The utterance's own terminator in its CHAT surface form: a model token
    // of ending punctuation is compared with it (and dropped, since the
    // terminator is not a word), never written as one.
    let terminator_surface = terminator.as_terminator().to_string();
    let expected_terminator = terminator_surface.as_str();

    let mut ctx = RetokenizeContext {
        parser,
        mapping,
        stanza_tokens,
        original_words,
        mors: &mors,
        expected_terminator,
        word_counter: 0,
        mor_cursor: 0,
        diagnostics: Vec::new(),
        emitted_tokens: std::collections::HashSet::new(),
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
        let suspected_class = first.class();
        for warning in &ctx.diagnostics {
            tracing::warn!("retokenize: {warning}");
        }
        return Err(RewriteRefused::Misaligned(MisalignmentDiagnostic {
            chat_words: original_words
                .iter()
                .map(|word| word.text.as_str().to_owned())
                .collect(),
            expected: talkbank_model::alignment::helpers::MorAlignableWordCount::new(
                original_words.len(),
            ),
            actual: talkbank_model::alignment::helpers::MorItemCount::new(mors.len()),
            stanza_tokens_after_mapping: stanza_tokens.to_vec(),
            suspected_class,
        }));
    }

    tracing::debug!(
        mor_count = mors.len(),
        gra_count = gra_relations.len(),
        word_counter = ctx.word_counter,
        mor_cursor = ctx.mor_cursor,
        "retokenize_utterance: about to inject"
    );
    // Admitted against the rebuilt content, and written with it: the
    // content, its tiers and the decision about the utterance's other
    // word-aligned tiers are installed together or not at all.
    Ok(
        crate::inject::admit_rewrite(utterance, new_content, mors, terminator, gra_relations)?
            .write(),
    )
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

    #[test]
    fn deterministic_mapping_succeeds_for_exact_match() {
        let original_words = extracted_words(&["i", "eat"]);
        let stanza_tokens = vec!["i".to_string(), "eat".to_string()];

        let mapping = build_word_token_mapping(&original_words, &stanza_tokens)
            .expect("deterministic mapping should succeed");

        assert_eq!(mapping.word_count(), 2);
        assert_eq!(mapping.tokens_for_word(0), &[0]);
        assert_eq!(mapping.tokens_for_word(1), &[1]);
    }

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

    #[test]
    fn deterministic_mapping_rejects_diverged_text() {
        let original_words = extracted_words(&["i", "eat"]);
        let stanza_tokens = vec!["you".to_string(), "eat".to_string()];

        assert_eq!(
            build_word_token_mapping(&original_words, &stanza_tokens),
            Err(TextDiverged)
        );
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

    #[test]
    fn admitted_expansions_carry_ownership_without_normalizing_away_accents() {
        let words = extracted_words(&["decírmelo", "hoy"]);
        let surface = vec!["decírmelo".into(), "hoy".into()];
        let mapping = build_word_token_mapping(&words, &surface)
            .expect("surface spells the words")
            .expanded(&[0..3, 3..4])
            .expect("complete producer expansion");
        assert_eq!(mapping.tokens_for_word(0), &[0, 1, 2]);
        assert_eq!(mapping.tokens_for_word(1), &[3]);
        // The components alone do not spell the source, so they own nothing.
        let components = vec!["decir".into(), "me".into(), "lo".into(), "hoy".into()];
        assert_eq!(
            build_word_token_mapping(&words, &components).err(),
            Some(TextDiverged)
        );
        for ranges in [
            vec![0..0, 0..1],
            vec![0..1, 2..3],
            vec![0..2, 1..3],
            std::iter::once(0..1).collect(),
        ] {
            assert!(
                build_word_token_mapping(&words, &surface)
                    .expect("surface spells the words")
                    .expanded(&ranges)
                    .is_none()
            );
        }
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
