//! Complete, source-bound expansion of scoped words and replacement targets.

use talkbank_model::model::annotation::ReplacementWords;
use talkbank_model::model::{
    Annotated, BracketedContent, BracketedItem, Group, NonEmptyVec, ReplacedWord, UtteranceContent,
    Word, WordContent,
};

use super::{RetokenizeContext, excluded_from_mor, should_retokenize};
use crate::retokenize::{WordTokenPlacement, resolve_token_text, try_parse_token_as_word};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExpansionRefusal {
    #[error("no character-level mapping for scoped word")]
    Unmapped,
    #[error("the mapped source word does not match this scoped word")]
    WrongSource,
    #[error("a model token crosses a scoped source-word boundary")]
    CrossesScope,
    #[error("model token is not a CHAT word")]
    NotAWord,
    #[error("rewriting this decorated word cannot preserve its word-specific evidence")]
    DecoratedWord,
}

/// Nonempty by construction; consumers cannot select only the first token.
struct ExpandedWords {
    first: Word,
    rest: Vec<Word>,
}

impl ExpandedWords {
    const fn retained(word: Word) -> Self {
        Self {
            first: word,
            rest: Vec::new(),
        }
    }

    fn into_replacement_words(self) -> ReplacementWords {
        let mut words = ReplacementWords::from_word(self.first);
        for word in self.rest {
            words.push(word);
        }
        words
    }

    fn admit(word: &Word, ctx: &mut RetokenizeContext<'_>) -> Result<Self, ExpansionRefusal> {
        let original_index = ctx.word_counter;
        ctx.word_counter += 1;
        let placement = ctx
            .text
            .mapping()
            .placement(original_index)
            .ok_or(ExpansionRefusal::Unmapped)?;
        let original_words = ctx.text.source_words();
        let original = &original_words[original_index];
        if original.text.as_str() != word.cleaned_text() {
            return Err(ExpansionRefusal::WrongSource);
        }
        let WordTokenPlacement::Exclusive(row) = placement else {
            return Err(ExpansionRefusal::CrossesScope);
        };

        let mut words = Vec::with_capacity(row.indices.len());
        for index in &row.indices {
            let text =
                resolve_token_text(&ctx.text.tokens()[*index], original_index, original_words);
            if row.indices.len() == 1 && word.cleaned_text() == text {
                words.push(word.clone());
            } else {
                // Do not drop suffixes, content markings or timing in order
                // to make an expansion fit. Plain contractions are splittable.
                if word.word_id.is_some()
                    || word.category().is_some()
                    || word.suffix().is_some()
                    || word.part_of_speech.is_some()
                    || word.inline_bullet.is_some()
                    || word.content().len() != 1
                    || !word
                        .content()
                        .iter()
                        .all(|part| matches!(part, WordContent::Text(_)))
                {
                    return Err(ExpansionRefusal::DecoratedWord);
                }
                words.push(
                    try_parse_token_as_word(ctx.parser, &text, &mut ctx.diagnostics)
                        .ok_or(ExpansionRefusal::NotAWord)?,
                );
            }
        }
        let mut words = words.into_iter();
        let first = words.next().ok_or(ExpansionRefusal::Unmapped)?;
        Ok(Self {
            first,
            rest: words.collect(),
        })
    }
}

fn expand_word(word: Word, ctx: &mut RetokenizeContext<'_>) -> ExpandedWords {
    if !should_retokenize(&word) {
        return ExpandedWords::retained(word);
    }
    match ExpandedWords::admit(&word, ctx) {
        Ok(admitted) => admitted,
        Err(refused) => {
            ctx.diagnostics
                .push(crate::retokenize::refusal::RebuildRefusal::ScopedExpansion(
                    refused,
                ));
            ExpandedWords::retained(word)
        }
    }
}

pub(super) enum RebuiltScopedWord {
    Word(Box<Annotated<Word>>),
    Group(Annotated<Group>),
}

impl RebuiltScopedWord {
    pub(super) fn into_utterance_content(self) -> UtteranceContent {
        match self {
            Self::Word(word) => UtteranceContent::AnnotatedWord(word),
            Self::Group(group) => UtteranceContent::AnnotatedGroup(group),
        }
    }

    pub(super) fn into_bracketed_item(self) -> BracketedItem {
        match self {
            Self::Word(word) => BracketedItem::AnnotatedWord(word),
            Self::Group(group) => BracketedItem::AnnotatedGroup(group),
        }
    }
}

pub(super) fn rebuild_annotated_word(
    annotated: Annotated<Word>,
    ctx: &mut RetokenizeContext<'_>,
) -> RebuiltScopedWord {
    if excluded_from_mor(&annotated.scoped_annotations) {
        return RebuiltScopedWord::Word(Box::new(annotated));
    }
    // The rebuilt construct stands where the original word stood, so it keeps
    // the original's location.
    let Annotated {
        inner,
        scoped_annotations,
        location,
    } = annotated;
    let expansion = expand_word(inner, ctx);
    if expansion.rest.is_empty() {
        RebuiltScopedWord::Word(Box::new(Annotated::new(
            location,
            expansion.first,
            scoped_annotations,
        )))
    } else {
        let as_item = |word: Word| BracketedItem::Word(Box::new(word));
        let items = NonEmptyVec::new(
            as_item(expansion.first),
            expansion.rest.into_iter().map(as_item),
        );
        let group = Group::new(location, BracketedContent::new(items));
        RebuiltScopedWord::Group(Annotated::new(location, group, scoped_annotations))
    }
}

pub(super) fn rebuild_replaced_word(
    mut replaced: ReplacedWord,
    ctx: &mut RetokenizeContext<'_>,
) -> ReplacedWord {
    if excluded_from_mor(replaced.scoped_annotations.as_slice()) {
        return replaced;
    }
    // A replacement is non-empty by type: its first word starts the rewrite
    // and every later word extends it, so no "empty replacement" case exists.
    let words = &replaced.replacement.words;
    let mut rewritten = expand_word(words.first().clone(), ctx).into_replacement_words();
    for word in words.rest() {
        for expanded in expand_word(word.clone(), ctx).into_replacement_words() {
            rewritten.push(expanded);
        }
    }
    replaced.replacement.words = rewritten;
    replaced
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retokenize::MappedTokenText;

    /// Guards: An expansion mapped for `can't` is refused for a different word arriving at that slot.
    /// Kind: boundary
    /// Not a type: Scoped admission receives the live AST word from the rebuild traversal. Its text can still differ from the text extracted for the mapped position.
    /// State: One parsed `can't` utterance and its admitted two-token text exercise the source comparison against an unrelated AST word.
    /// Concurrency: none
    #[test]
    fn a_different_source_word_cannot_acquire_the_expansion() {
        let parser = talkbank_parser::TreeSitterParser::new().expect("parser");
        let source = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n\
                      @ID:\teng|test|CHI|||||Target_Child|||\n*CHI:\tcan't [= cannot] .\n@End\n";
        let chat = crate::parse_and_validate_with_parser(
            &parser,
            source,
            talkbank_model::ParseValidateOptions::default(),
        )
        .expect("valid source");
        let extracted = crate::extract::extract_words(
            &chat,
            talkbank_model::alignment::helpers::PositionalDomain::Mor,
        );
        let original = &extracted[0].words;
        let tokens = vec!["ca".to_owned(), "n't".to_owned()];
        let text =
            MappedTokenText::admit(original, tokens).expect("the tokens spell the scoped word");
        let mut ctx = RetokenizeContext {
            parser: &parser,
            text: &text,
            expected_terminator: ".",
            word_counter: 0,
            diagnostics: Vec::new(),
        };
        let wrong_word = Word::new(
            talkbank_model::Location::Unlocated,
            talkbank_model::model::WordText::from(talkbank_model::word_text!("dog")),
        );
        let refusal = ExpandedWords::admit(&wrong_word, &mut ctx)
            .err()
            .expect("refusal");
        assert!(matches!(refusal, ExpansionRefusal::WrongSource));
    }
}
