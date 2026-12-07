//! Shared helpers for the invariant modules' tests: a word as the analysis
//! returns it, with an explicit id, a punctuation token, and the production seam (dispatcher
//! plus mapping) rendered to `%mor` strings.

use super::EnglishGrammar;
use crate::morphosyntax::evidence::UtteranceEvidence;
use crate::morphosyntax::{
    MappingContext, UdId, UdPunctable, UdSentence, UdWord, UdWordAnalysis, UniversalPos,
    map_ud_sentence,
};

/// A word with the given UD id, as the analysis returns it.
pub fn word(
    id: usize,
    text: &str,
    lemma: &str,
    upos: UniversalPos,
    feats: Option<&str>,
    head: usize,
    deprel: &str,
) -> UdWord {
    UdWord::try_from(UdWordAnalysis {
        id: UdId::Single(id),
        text: text.to_string(),
        lemma: lemma.to_string(),
        upos: UdPunctable::Value(upos),
        xpos: None,
        feats: feats.map(str::to_string),
        head,
        deprel: deprel.to_string(),
        deps: None,
        misc: None,
    })
    .expect("test analysis carries no padding feature")
}

/// A punctuation token with the given UD id.
pub fn punct(id: usize, text: &str, head: usize) -> UdWord {
    let mut w = word(id, text, text, UniversalPos::Punct, None, head, "punct");
    w.upos = UdPunctable::Punct(text.to_string());
    w
}

/// The English mapping context.
pub fn english() -> MappingContext {
    MappingContext {
        lang: talkbank_model::model::LanguageCode::new("eng").expect("valid language code"),
    }
}

/// Run the production invariant dispatcher and mapping for English and
/// render each `%mor` item.
pub fn mor_texts(sentence: &UdSentence, evidence: UtteranceEvidence) -> Vec<String> {
    let ctx = english();
    let rewritten = EnglishGrammar::for_context(&ctx)
        .expect("English fixture")
        .rewrite(sentence.clone(), || evidence);
    let (mors, _gras) = map_ud_sentence(&rewritten, &ctx).expect("mapping succeeds");
    mors.iter()
        .map(|m| {
            let mut out = String::new();
            m.write_chat(&mut out).expect("mor renders");
            out
        })
        .collect()
}
