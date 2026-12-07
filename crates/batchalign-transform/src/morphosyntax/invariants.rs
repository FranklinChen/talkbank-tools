//! Grammatical-invariant rewrites over typed UD sentences.
//!
//! This module corrects specific classes of Stanza misanalysis: where the
//! entire UD output violates a universal grammatical constraint
//! (`finite_verb_main_clause`), and where Stanza assigns a word a category the
//! CHILDES lexicon does not license for it (`lexicon_category`).

mod discourse_marker;
mod english_contractions;
mod finite_verb_main_clause;
mod lexicon_category;
#[cfg(test)]
pub(crate) mod test_support;

use std::borrow::Borrow;

use crate::morphosyntax::evidence::UtteranceEvidence;
use crate::morphosyntax::{MappingContext, UdSentence, lang2, lexicon};

/// A mapping context that uses the English grammatical rewrites.
pub(super) struct EnglishGrammar(());

impl EnglishGrammar {
    pub(super) fn for_context(ctx: &MappingContext) -> Option<Self> {
        (lang2(ctx.lang.as_str()) == "en").then_some(Self(()))
    }

    pub(super) fn rewrite<E: Borrow<UtteranceEvidence>>(
        self,
        sentence: UdSentence,
        evidence: impl FnOnce() -> E,
    ) -> UdSentence {
        let verdicts = lexicon::embedded_english();
        // Tokens first: a contraction Stanza left whole becomes the
        // range it should have been, so every later rule sees the parts.
        let expanded = english_contractions::expand_english_contractions(sentence);
        let resolved = lexicon_category::rewrite_readings(expanded, verdicts, evidence);
        // The clause-level invariant outranks the word-level readings.
        finite_verb_main_clause::rescue_english_copula_progressive(resolved)
    }
}
