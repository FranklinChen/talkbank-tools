//! AST content rebuilding: walks old content, replacing/splicing words to
//! match NLP tokenization.

// Wildcard matches over closed enums are denied here, following chatter's
// per-file ratchet.
//
// This file walks utterance content in lockstep with a `word_counter` that
// indexes the word list SENT to Stanza, so which variants it descends into is
// not a formatting choice: a variant whose words are counted on one side and
// not the other desynchronizes every later word onto the wrong `%mor` entry.
//
// This used to claim the two sides "agree today ... by coincidence". They did
// not, and the coincidence was the reason. Enumerating the VARIANTS is only
// half the agreement; the other half is the `[e]` exclusion GATE, which the
// extractor applied and this walk did not, so `dog [e] cat .` extracted one
// word and rebuilt two. A deny-lint cannot see that, because the divergence
// was in a gate rather than in a variant list. `excluded_from_mor` is now the
// one place this side states the rule, and
// `word_counter_matches_the_extractor_on_every_exclusion_shape` measures the
// two sides against each other rather than asserting they match.
//
// The variant lists themselves are still hand-maintained here, and chatter
// 0.16.0 exports `UtteranceContent::container_mut` / `BracketedItem::
// container_mut` precisely to end that. Collapsing the twelve container arms
// onto it is the next change; it is deliberately not this one, which is a
// correctness fix with a measured red.
#![deny(clippy::wildcard_enum_match_arm)]
// Test code is exempt, matching this crate's existing treatment of the panic
// lints: `other => panic!("unexpected {other:?}")` is how a test says a variant
// should be unreachable, and denying it there would push tests toward asserting
// less rather than more.
#![cfg_attr(test, allow(clippy::wildcard_enum_match_arm))]

use std::collections::HashSet;

use talkbank_model::alignment::helpers::{
    TierDomain, TierWord, annotations_have_alignment_ignore, is_tag_marker_separator,
};
use talkbank_model::model::ContentAnnotation;
use talkbank_model::model::content::BracketedItems;
use talkbank_model::model::{
    BracketedItem, EmptyCollection, Mor, NonEmptyVec, UtteranceContent, Word,
};

use crate::extract::ExtractedWord;

use super::{
    WordTokenMapping, resolve_token_text, try_parse_token_as_bracketed_item,
    try_parse_token_as_utterance_content,
};

mod scoped;
pub(super) use scoped::ExpansionRefusal;
use scoped::{rebuild_annotated_word, rebuild_replaced_word};

/// Mutable state threaded through the retokenize AST walk.
pub(super) struct RetokenizeContext<'a> {
    /// Tree-sitter parser for validating tokens as CHAT words.
    pub parser: &'a talkbank_parser::TreeSitterParser,
    /// Maps original word index to token indices.
    pub mapping: &'a WordTokenMapping,
    /// NLP tokenized output.
    pub stanza_tokens: &'a [String],
    /// Original words extracted from the utterance.
    pub original_words: &'a [ExtractedWord],
    /// Parsed morphosyntax items from the NLP pipeline.
    pub mors: &'a [Mor],
    /// The utterance's own main-tier terminator, in its CHAT surface form:
    /// a model token of ending punctuation is compared with it and dropped.
    /// Always present, since only a terminated utterance is analysed.
    pub expected_terminator: &'a str,
    /// Current position in the original word list.
    pub word_counter: usize,
    /// Current position in the MOR list.
    pub mor_cursor: usize,
    /// Warnings accumulated during retokenization.
    pub diagnostics: Vec<super::refusal::RebuildRefusal>,
    /// Tracks which token indices have already produced a word node.
    pub emitted_tokens: HashSet<usize>,
}

impl RetokenizeContext<'_> {
    /// The token that merges the word before the walk's position into the
    /// word after it, if one does: the previous word's last token is the next
    /// word's first.
    ///
    /// Derived from the mapping and `word_counter` rather than stored beside
    /// them, so it cannot drift from either.
    fn open_merge(&self) -> Option<usize> {
        let next = self.word_counter;
        let previous = next.checked_sub(1)?;
        let last = *self.mapping.tokens_for_word(previous).last()?;
        (self.mapping.tokens_for_word(next).first() == Some(&last)).then_some(last)
    }

    /// The walk is at content that is not one of the words being retokenized:
    /// a retraced group, a pause, an event, a bracket opening or closing.
    ///
    /// A merged token is written where its first word stood and its later
    /// words are dropped, so a token open across this content would move the
    /// content after the merged word. That reordered speech in a real Cantonese
    /// transcript (synthetic shape: `a <b c> [/] b c d` with one token over
    /// `abcd` came out as `abcd <b c> [/]`), the retraced words now after their
    /// own correction, and where that left the retrace last, E370. The rewrite is
    /// refused instead, and the utterance keeps its transcript.
    ///
    /// Two edges can meet at one position (a container closing where the next
    /// opens, or nested containers opening together); the crossing there is
    /// reported once.
    fn at_boundary(&mut self) {
        if let Some(token) = self.open_merge() {
            let crossing = super::refusal::RebuildRefusal::MergeCrossesContent {
                token,
                first_word: self.word_counter - 1,
            };
            if self.diagnostics.last() != Some(&crossing) {
                self.diagnostics.push(crossing);
            }
        }
    }
}

/// Whether `[e]`-annotated material is dropped from the `%mor` word list.
///
/// THE gate, stated once, because stating it per-site is what broke.
/// `should_retokenize` is `TierWord::admit` under `Mor`, whose contract is that it depends
/// on the word and "nothing about the containers the word sits inside".
/// chatter's extractor, which builds the very list `word_counter` indexes
/// into, additionally drops alignment-ignored material under `Mor`: see
/// `collect_alignable_word` and `collect_replaced_word` in
/// `talkbank-transform/src/extract.rs`, and `descent`'s container verdict.
///
/// Measured before this gate existed: `dog [e] cat .` extracted 1 word and
/// rebuilt 2; `<dog bone> [e] cat .` extracted 1 and rebuilt 3. Every `%mor`
/// entry after the divergence landed on the wrong word. Pinned by
/// `word_counter_matches_the_extractor_on_an_excluded_word` below.
pub(super) fn excluded_from_mor(annotations: &[ContentAnnotation]) -> bool {
    annotations_have_alignment_ignore(annotations)
}

pub(super) fn should_retokenize(word: &Word) -> bool {
    TierWord::admit(word, TierDomain::Mor).is_some()
}

/// Rebuild content vector, replacing alignable words with retokenized versions.
pub(super) fn rebuild_content(
    old_content: Vec<UtteranceContent>,
    ctx: &mut RetokenizeContext<'_>,
    new_content: &mut Vec<UtteranceContent>,
) {
    for item in old_content {
        if !matches!(&item, UtteranceContent::Word(word) if should_retokenize(word)) {
            ctx.at_boundary();
        }
        match item {
            UtteranceContent::Word(word) => {
                if should_retokenize(&word) {
                    handle_word_retokenize(*word, ctx, new_content);
                } else {
                    new_content.push(UtteranceContent::Word(word));
                }
            }
            UtteranceContent::AnnotatedWord(annotated) => {
                new_content.push(rebuild_annotated_word(*annotated, ctx).into_utterance_content());
            }
            UtteranceContent::ReplacedWord(replaced) => {
                new_content.push(UtteranceContent::ReplacedWord(Box::new(
                    rebuild_replaced_word(*replaced, ctx),
                )));
            }
            UtteranceContent::Group(mut group) => {
                if let Some(items) = rebuild_nested(group.content.content, ctx) {
                    group.content.content = items;
                    new_content.push(UtteranceContent::Group(group));
                }
            }
            UtteranceContent::AnnotatedGroup(mut annotated) => {
                // An excluded container contributed NO words to the list sent
                // to Stanza, so descending would count words that are not
                // there. chatter's `descent` returns `Excluded` for exactly
                // this case.
                if excluded_from_mor(&annotated.scoped_annotations) {
                    new_content.push(UtteranceContent::AnnotatedGroup(annotated));
                } else if let Some(items) = rebuild_nested(annotated.inner.content.content, ctx) {
                    annotated.inner.content.content = items;
                    new_content.push(UtteranceContent::AnnotatedGroup(annotated));
                }
            }
            UtteranceContent::PhoGroup(mut pho) => {
                if let Some(items) = rebuild_nested(pho.content.content, ctx) {
                    pho.content.content = items;
                    new_content.push(UtteranceContent::PhoGroup(pho));
                }
            }
            UtteranceContent::SinGroup(mut sin) => {
                if let Some(items) = rebuild_nested(sin.content.content, ctx) {
                    sin.content.content = items;
                    new_content.push(UtteranceContent::SinGroup(sin));
                }
            }
            UtteranceContent::Quotation(mut quot) => {
                if let Some(items) = rebuild_nested(quot.content.content, ctx) {
                    quot.content.content = items;
                    new_content.push(UtteranceContent::Quotation(quot));
                }
            }
            // A CONTAINER, not a passthrough, and the distinction is
            // load-bearing: chatter's `walk_words` descends into
            // `AnnotatedQuotation` under exactly the rule it uses for
            // `Quotation`, and that walk is what built the word list sent to
            // Stanza. Treating it as a leaf here would leave `word_counter`
            // short by the quotation's word count and land every subsequent
            // `%mor` entry on the wrong word.
            UtteranceContent::AnnotatedQuotation(mut annotated) => {
                // An excluded container contributed NO words to the list sent
                // to Stanza, so descending would count words that are not
                // there. chatter's `descent` returns `Excluded` for exactly
                // this case.
                if excluded_from_mor(&annotated.scoped_annotations) {
                    new_content.push(UtteranceContent::AnnotatedQuotation(annotated));
                } else if let Some(items) = rebuild_nested(annotated.inner.content.content, ctx) {
                    annotated.inner.content.content = items;
                    new_content.push(UtteranceContent::AnnotatedQuotation(annotated));
                }
            }
            UtteranceContent::Separator(ref sep) if is_tag_marker_separator(sep) => {
                ctx.word_counter += 1;
                new_content.push(item);
            }
            // Enumerated, not `_`. This arm is a PASSTHROUGH that does not
            // advance `ctx.word_counter`, so membership here is a claim that
            // the variant contributes no words to the list sent to Stanza.
            // That claim is true for `Retrace` and `AnnotatedRetrace` only
            // because chatter's `walk_words` skips retrace content under
            // `TierDomain::Mor`, which is the same walk that built that list;
            // if that rule ever changes, every word after a retrace lands on
            // the wrong `%mor` entry. Listing the variants is what makes the
            // compiler notice a new one instead of silently assuming it too.
            UtteranceContent::OrphanAnnotation(_)
            | UtteranceContent::Event(_)
            | UtteranceContent::AnnotatedEvent(_)
            | UtteranceContent::Pause(_)
            | UtteranceContent::Retrace(_)
            | UtteranceContent::AnnotatedRetrace(_)
            | UtteranceContent::Action(_)
            | UtteranceContent::AnnotatedAction(_)
            | UtteranceContent::Freecode(_)
            | UtteranceContent::Separator(_)
            | UtteranceContent::OverlapPoint(_)
            | UtteranceContent::InternalBullet(_)
            | UtteranceContent::LongFeatureBegin(_)
            | UtteranceContent::LongFeatureEnd(_)
            | UtteranceContent::UnderlineBegin(_)
            | UtteranceContent::UnderlineEnd(_)
            | UtteranceContent::NonvocalBegin(_)
            | UtteranceContent::NonvocalEnd(_)
            | UtteranceContent::NonvocalSimple(_)
            | UtteranceContent::OtherSpokenEvent(_)
            | UtteranceContent::Unreadable(_) => new_content.push(item),
        }
    }
}

fn handle_word_retokenize(
    word: Word,
    ctx: &mut RetokenizeContext<'_>,
    new_content: &mut Vec<UtteranceContent>,
) {
    let orig_idx = ctx.word_counter;
    ctx.word_counter += 1;

    let token_indices = match ctx.mapping.get_nonempty(orig_idx) {
        Some(indices) => indices.to_vec(),
        None => {
            ctx.diagnostics
                .push(super::refusal::RebuildRefusal::WordUnmapped { word: orig_idx });
            if ctx.mor_cursor < ctx.mors.len() {
                ctx.mor_cursor += 1;
            }
            new_content.push(UtteranceContent::Word(Box::new(word)));
            return;
        }
    };

    if token_indices.is_empty() {
        if ctx.mor_cursor < ctx.mors.len() {
            ctx.mor_cursor += 1;
        }
        new_content.push(UtteranceContent::Word(Box::new(word)));
        return;
    }

    if token_indices
        .iter()
        .all(|ti| ctx.emitted_tokens.contains(ti))
    {
        return;
    }

    for &ti in &token_indices {
        let token_text = resolve_token_text(&ctx.stanza_tokens[ti], orig_idx, ctx.original_words);
        if token_indices.len() == 1 && word.cleaned_text() == token_text {
            ctx.mor_cursor += 1;
            ctx.emitted_tokens.insert(ti);
            new_content.push(UtteranceContent::Word(Box::new(word)));
            return;
        }
        ctx.mor_cursor += 1;
        ctx.emitted_tokens.insert(ti);
        match try_parse_token_as_utterance_content(
            ctx.parser,
            &token_text,
            ctx.expected_terminator,
            &mut ctx.diagnostics,
        ) {
            Some(content) => new_content.push(content),
            None => {
                new_content.push(UtteranceContent::Word(Box::new(word)));
                #[allow(clippy::unwrap_used)]
                let pos = token_indices.iter().position(|&x| x == ti).unwrap();
                for &remaining_ti in &token_indices[(pos + 1)..] {
                    ctx.emitted_tokens.insert(remaining_ti);
                    ctx.mor_cursor += 1;
                }
                return;
            }
        }
    }
}

/// Rebuild one container's items, or `None` when the rewrite left the
/// container with nothing to enclose.
///
/// The container's edges are other main-tier content. Its opening edge was
/// checked before descending (the container is not a retokenized word); this
/// checks its closing edge, so every container on either walk checks both
/// edges and none can forget the second.
///
/// A container empties only when every word in it was merged into a token
/// that a word before it already wrote, which is a merge across the
/// container's opening edge. CHAT has no empty group, so that rewrite is
/// refused with [`RebuildRefusal::EmptiedContainer`] beside the crossing,
/// and the caller leaves the container out of content that a refusal
/// discards anyway.
///
/// [`RebuildRefusal::EmptiedContainer`]: super::refusal::RebuildRefusal::EmptiedContainer
fn rebuild_nested(
    items: BracketedItems,
    ctx: &mut RetokenizeContext<'_>,
) -> Option<BracketedItems> {
    let old_items = items.into_vec();
    let mut new_items = Vec::with_capacity(old_items.len());
    rebuild_bracketed_content(old_items, ctx, &mut new_items);
    ctx.at_boundary();
    match NonEmptyVec::try_from(new_items) {
        Ok(items) => Some(BracketedItems::from(items)),
        Err(EmptyCollection) => {
            ctx.diagnostics
                .push(super::refusal::RebuildRefusal::EmptiedContainer);
            None
        }
    }
}

fn rebuild_bracketed_content(
    old_items: Vec<BracketedItem>,
    ctx: &mut RetokenizeContext<'_>,
    new_items: &mut Vec<BracketedItem>,
) {
    for item in old_items {
        if !matches!(&item, BracketedItem::Word(word) if should_retokenize(word)) {
            ctx.at_boundary();
        }
        match item {
            BracketedItem::Word(word) => {
                if should_retokenize(&word) {
                    handle_bracketed_word_retokenize(*word, ctx, new_items);
                } else {
                    new_items.push(BracketedItem::Word(word));
                }
            }
            BracketedItem::AnnotatedWord(annotated) => {
                new_items.push(rebuild_annotated_word(*annotated, ctx).into_bracketed_item());
            }
            BracketedItem::ReplacedWord(replaced) => {
                new_items.push(BracketedItem::ReplacedWord(Box::new(
                    rebuild_replaced_word(*replaced, ctx),
                )));
            }
            BracketedItem::Group(mut group) => {
                if let Some(items) = rebuild_nested(group.content.content, ctx) {
                    group.content.content = items;
                    new_items.push(BracketedItem::Group(group));
                }
            }
            BracketedItem::AnnotatedGroup(mut annotated) => {
                // Excluded: see the utterance-level twin above.
                if excluded_from_mor(&annotated.scoped_annotations) {
                    new_items.push(BracketedItem::AnnotatedGroup(annotated));
                } else if let Some(items) = rebuild_nested(annotated.inner.content.content, ctx) {
                    annotated.inner.content.content = items;
                    new_items.push(BracketedItem::AnnotatedGroup(annotated));
                }
            }
            BracketedItem::PhoGroup(mut pho) => {
                if let Some(items) = rebuild_nested(pho.content.content, ctx) {
                    pho.content.content = items;
                    new_items.push(BracketedItem::PhoGroup(pho));
                }
            }
            BracketedItem::SinGroup(mut sin) => {
                if let Some(items) = rebuild_nested(sin.content.content, ctx) {
                    sin.content.content = items;
                    new_items.push(BracketedItem::SinGroup(sin));
                }
            }
            BracketedItem::Quotation(mut quot) => {
                if let Some(items) = rebuild_nested(quot.content.content, ctx) {
                    quot.content.content = items;
                    new_items.push(BracketedItem::Quotation(quot));
                }
            }
            // Containers, both of them, for the same reason the utterance-level
            // `AnnotatedQuotation` arm above is: chatter's bracketed walk lists
            // `Group` and `AnnotatedQuotation` in its container arm alongside
            // `AnnotatedGroup` and `Quotation`, so a passthrough here would
            // desynchronise `word_counter` from the list sent to Stanza.
            BracketedItem::AnnotatedQuotation(mut annotated) => {
                // Excluded: see the utterance-level twin above.
                if excluded_from_mor(&annotated.scoped_annotations) {
                    new_items.push(BracketedItem::AnnotatedQuotation(annotated));
                } else if let Some(items) = rebuild_nested(annotated.inner.content.content, ctx) {
                    annotated.inner.content.content = items;
                    new_items.push(BracketedItem::AnnotatedQuotation(annotated));
                }
            }
            BracketedItem::Separator(ref sep) if is_tag_marker_separator(sep) => {
                ctx.word_counter += 1;
                new_items.push(item);
            }
            // The bracketed twin of the passthrough above; same claim, same reason.
            BracketedItem::OrphanAnnotation(_)
            | BracketedItem::Event(_)
            | BracketedItem::AnnotatedEvent(_)
            | BracketedItem::Pause(_)
            | BracketedItem::Action(_)
            | BracketedItem::AnnotatedAction(_)
            | BracketedItem::Retrace(_)
            | BracketedItem::AnnotatedRetrace(_)
            | BracketedItem::OverlapPoint(_)
            | BracketedItem::Separator(_)
            | BracketedItem::InternalBullet(_)
            | BracketedItem::Freecode(_)
            | BracketedItem::LongFeatureBegin(_)
            | BracketedItem::LongFeatureEnd(_)
            | BracketedItem::UnderlineBegin(_)
            | BracketedItem::UnderlineEnd(_)
            | BracketedItem::NonvocalBegin(_)
            | BracketedItem::NonvocalEnd(_)
            | BracketedItem::NonvocalSimple(_)
            | BracketedItem::OtherSpokenEvent(_)
            | BracketedItem::Unreadable(_) => new_items.push(item),
        }
    }
}

fn handle_bracketed_word_retokenize(
    word: Word,
    ctx: &mut RetokenizeContext<'_>,
    new_items: &mut Vec<BracketedItem>,
) {
    let orig_idx = ctx.word_counter;
    ctx.word_counter += 1;

    let token_indices = match ctx.mapping.get_nonempty(orig_idx) {
        Some(indices) => indices.to_vec(),
        None => {
            ctx.diagnostics
                .push(super::refusal::RebuildRefusal::WordUnmapped { word: orig_idx });
            if ctx.mor_cursor < ctx.mors.len() {
                ctx.mor_cursor += 1;
            }
            new_items.push(BracketedItem::Word(Box::new(word)));
            return;
        }
    };

    if token_indices.is_empty() {
        if ctx.mor_cursor < ctx.mors.len() {
            ctx.mor_cursor += 1;
        }
        new_items.push(BracketedItem::Word(Box::new(word)));
        return;
    }

    if token_indices
        .iter()
        .all(|ti| ctx.emitted_tokens.contains(ti))
    {
        return;
    }

    for &ti in &token_indices {
        let token_text = resolve_token_text(&ctx.stanza_tokens[ti], orig_idx, ctx.original_words);
        if token_indices.len() == 1 && word.cleaned_text() == token_text {
            ctx.mor_cursor += 1;
            ctx.emitted_tokens.insert(ti);
            new_items.push(BracketedItem::Word(Box::new(word)));
            return;
        }
        ctx.mor_cursor += 1;
        ctx.emitted_tokens.insert(ti);
        match try_parse_token_as_bracketed_item(
            ctx.parser,
            &token_text,
            ctx.expected_terminator,
            &mut ctx.diagnostics,
        ) {
            Some(item) => new_items.push(item),
            None => {
                new_items.push(BracketedItem::Word(Box::new(word)));
                #[allow(clippy::unwrap_used)]
                let pos = token_indices.iter().position(|&x| x == ti).unwrap();
                for &remaining_ti in &token_indices[(pos + 1)..] {
                    ctx.emitted_tokens.insert(remaining_ti);
                    ctx.mor_cursor += 1;
                }
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    // Test code: the panic family is relaxed by policy here, as at every
    // other test site in this workspace.
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;
    use crate::extract::extract_words;
    use talkbank_model::alignment::helpers::PositionalDomain;

    const HEADER: &str = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n\
                          @ID:\teng|corpus|CHI|2;||||Target_Child|||\n";

    /// Rebuild's `word_counter` must count exactly the words the EXTRACTOR
    /// produced, because that list is what was sent to Stanza and the counter
    /// is what indexes back into it.
    ///
    /// This is the invariant this whole file rests on, and until now it was
    /// asserted only in prose. `should_retokenize` is `TierWord::admit(word,
    /// Mor)`, whose own contract is that it depends on the word and "nothing
    /// about the containers the word sits inside", while chatter's extractor
    /// additionally drops `[e]`-annotated material under `Mor`
    /// (`excluded_by_annotations`, and `extract.rs` applies
    /// `annotations_have_alignment_ignore` at two sites). So the two walks
    /// disagreed on exactly the `[e]` cases, and every `%mor` entry after one
    /// landed on the wrong word.
    fn assert_lockstep(body: &str) {
        let source = format!("{HEADER}*CHI:\t{body}\n@End\n");
        let parser = talkbank_parser::TreeSitterParser::new().expect("parser");
        let chat_file = match crate::parse_and_validate_with_parser(
            &parser,
            &source,
            talkbank_model::ParseValidateOptions::default(),
        ) {
            Ok(f) => f,
            Err(e) => panic!("fixture {body:?} must parse: {e:?}"),
        };

        let extracted = extract_words(&chat_file, PositionalDomain::Mor);
        let expected = extracted.first().map_or(0, |u| u.words.len());

        let mut utterance = chat_file
            .lines()
            .iter()
            .find_map(|line| match line {
                talkbank_model::model::Line::Utterance(u) => Some(u.clone()),
                _ => None,
            })
            .expect("one utterance");

        let mapping = crate::retokenize::build_word_token_mapping(&[], &[])
            .expect("no words map onto no tokens");
        let mut ctx = RetokenizeContext {
            parser: &parser,
            mapping: &mapping,
            stanza_tokens: &[],
            original_words: &[],
            mors: &[],
            expected_terminator: ".",
            word_counter: 0,
            mor_cursor: 0,
            diagnostics: Vec::new(),
            emitted_tokens: std::collections::HashSet::new(),
        };
        let old = utterance.edit_tiers().main.content.content.take();
        let mut new = Vec::with_capacity(old.len());
        rebuild_content(old, &mut ctx, &mut new);

        assert_eq!(
            ctx.word_counter, expected,
            "{body:?}: the extractor produced {expected} word(s) for Stanza but the \
             rebuild counted {}. Every %mor entry after the divergence lands on the \
             wrong word.",
            ctx.word_counter
        );
    }

    /// Rebuild `body` against `tokens` through the real extractor, mapping
    /// and walk, and return what the walk refused.
    fn rebuild_diagnostics(
        body: &str,
        tokens: &[&str],
    ) -> Vec<super::super::refusal::RebuildRefusal> {
        let source = format!("{HEADER}*CHI:\t{body}\n@End\n");
        let parser = talkbank_parser::TreeSitterParser::new().expect("parser");
        let chat_file = crate::parse_and_validate_with_parser(
            &parser,
            &source,
            talkbank_model::ParseValidateOptions::default(),
        )
        .unwrap_or_else(|e| panic!("fixture {body:?} must parse: {e:?}"));
        let words = extract_words(&chat_file, PositionalDomain::Mor)
            .remove(0)
            .words;
        let tokens: Vec<String> = tokens.iter().map(|t| (*t).to_owned()).collect();
        let mapping = crate::retokenize::build_word_token_mapping(&words, &tokens)
            .unwrap_or_else(|e| panic!("{tokens:?} must spell {body:?}: {e}"));
        let mut utterance = chat_file
            .lines()
            .iter()
            .find_map(|line| match line {
                talkbank_model::model::Line::Utterance(u) => Some(u.clone()),
                _ => None,
            })
            .expect("one utterance");
        let mut ctx = RetokenizeContext {
            parser: &parser,
            mapping: &mapping,
            stanza_tokens: &tokens,
            original_words: &words,
            mors: &[],
            expected_terminator: ".",
            word_counter: 0,
            mor_cursor: 0,
            diagnostics: Vec::new(),
            emitted_tokens: std::collections::HashSet::new(),
        };
        let old = utterance.edit_tiers().main.content.content.take();
        let mut new = Vec::with_capacity(old.len());
        rebuild_content(old, &mut ctx, &mut new);
        ctx.diagnostics
    }

    /// A merged token may join only words with nothing between them.
    ///
    /// The retraced group is not in the word list sent to the model, so the
    /// model sees `b` and the corrected `c` as neighbours and can join them.
    /// Writing that token where `b` stood would put the retrace after its own
    /// correction. Each crossing shape is refused; merges of true neighbours,
    /// on either side of the same retrace, are not. A crossing that swallows
    /// a group's only word would leave the group empty, which CHAT cannot
    /// write, and says so as well.
    ///
    /// Guards: A model token joining words across a retrace, pause, event or bracket edge refuses
    ///   the rewrite (the Cantonese reordering report), merges of true neighbours do not, and a
    ///   group emptied by such a merge is refused rather than written as `<>`.
    /// Kind: policy
    /// Not a type: The token-to-word mapping arrives from the model at run time; whether a merge
    ///   crosses other content depends on where it lands in the parsed utterance.
    /// State: Each case parses an authored utterance, extracts its words and maps the given
    ///   tokens through the real extractor and walk.
    /// Concurrency: none
    #[test]
    fn a_merged_token_never_crosses_other_main_tier_content() {
        for (body, tokens) in [
            // Across a retraced group: the Cantonese report's shape.
            ("a b <c d> [/] c d e .", &["a", "bc", "d", "e"][..]),
            // Across a single retraced word, a pause, an event.
            ("a b [/] b c .", &["ab", "c"][..]),
            ("a (.) b .", &["ab"][..]),
            ("a &=laughs b .", &["ab"][..]),
            // Into and out of a group's brackets.
            ("a <b c> [!] d .", &["ab", "c", "d"][..]),
            ("a <b c> [!] d .", &["a", "b", "cd"][..]),
        ] {
            let refused = rebuild_diagnostics(body, tokens);
            assert!(
                refused.iter().any(|d| matches!(
                    d,
                    super::super::refusal::RebuildRefusal::MergeCrossesContent { .. }
                )),
                "{body:?} with {tokens:?} must be refused, got {refused:?}"
            );
        }
        let emptied = rebuild_diagnostics("a <b> [!] c .", &["ab", "c"]);
        assert!(
            emptied.contains(&super::super::refusal::RebuildRefusal::EmptiedContainer),
            "a merge that takes the group's only word must refuse the empty group, got {emptied:?}"
        );
        for (body, tokens) in [
            ("a b <c d> [/] c d e .", &["ab", "cd", "e"][..]),
            ("a b (.) c d .", &["ab", "cd"][..]),
            // The corrected word and its neighbour, after a one-word retrace.
            ("a b [/] b c .", &["a", "bc"][..]),
        ] {
            assert_eq!(
                rebuild_diagnostics(body, tokens),
                Vec::new(),
                "{body:?} with {tokens:?} merges only neighbours"
            );
        }
    }

    #[test]
    fn word_counter_matches_the_extractor_on_plain_words() {
        assert_lockstep("dog cat .");
    }

    #[test]
    fn word_counter_matches_the_extractor_on_an_excluded_word() {
        assert_lockstep("dog [e] cat .");
    }

    #[test]
    fn word_counter_matches_the_extractor_on_an_excluded_group() {
        assert_lockstep("<dog bone> [e] cat .");
    }

    /// The shapes the fix was NOT written against, which is the point.
    ///
    /// Every case in the two tests above is one the fix was built from; these
    /// are the ones I went looking for afterwards. Each was checked against
    /// `chatter validate` first, because a fixture that is not valid CHAT
    /// tests the parser's refusal, not this walk.
    ///
    /// What is deliberately absent, having been measured rather than assumed:
    /// `[e]` does not attach to material INSIDE a group (`<dog [e] bone>` is
    /// refused), and groups do not nest (`<a <b c> d>` is refused). So the
    /// bracketed twins of the annotated-word and replaced-word gates are
    /// defensive rather than reachable from valid CHAT today. They are kept
    /// because the two levels must state the same rule, and the next
    /// construct that becomes legal must not silently reintroduce the desync.
    #[test]
    fn word_counter_matches_the_extractor_on_every_exclusion_shape() {
        for body in [
            // A replaced word carrying the exclusion, and one not carrying it,
            // so the gate cannot degenerate into "skip all replaced words".
            "dog [: cat] [e] bird .",
            "dog [: cat] bird .",
            // Quotations, bare and inside a group, which are the constructs
            // the 0.16.0 bump added arms for.
            "\u{201c}dog bone\u{201d} [e] cat .",
            "<\u{201c}dog\u{201d}> [e] cat .",
            "<\u{201c}dog\u{201d} bone> [e] cat .",
            // Exclusion last, so a desync cannot be masked by running out of
            // words before it matters.
            "cat dog [e] .",
            // Several exclusions in one utterance.
            "a [e] b c [e] d .",
        ] {
            assert_lockstep(body);
        }
    }

    /// An annotated or replaced item that is not a `%mor` word counts none
    /// on either side. Until Chatter 0.34.3 these shapes never reached the
    /// rebuild: BA3's second run walk counted them and refused the file
    /// first. With that walk deleted the rebuild sees them, so its counter
    /// must skip them exactly as the extractor does, or every later word in
    /// the utterance would take the wrong `%mor` entry.
    #[test]
    fn word_counter_matches_the_extractor_on_annotated_non_words() {
        for body in [
            "a &+b [=! laughs] .",
            "a &+b [=! laughs] c d .",
            "a b xxx [*] .",
            "a xxx [*] b c .",
            "a &-um [=! shrugs] b .",
            "a <b &+c [=! laughs]> [!] d .",
            "a &+b [: c] d .",
        ] {
            assert_lockstep(body);
        }
    }
}
