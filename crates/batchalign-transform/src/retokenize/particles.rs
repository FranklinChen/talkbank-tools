//! Particle division: split transcriber words at the particles a Universal
//! Dependencies tokenizer finds inside them, by cutting each word's TYPED
//! content, never by re-parsing text.
//!
//! Japanese transcribers often write a particle together with the word before
//! it (`ボールを`, `お母さんが`), while the Wakachi2002 convention, and the
//! UD treebanks a tagger is trained on, write it apart (`ボール を`). Under
//! `--retokenize` such words are divided before analysis; the analysis itself
//! is the ordinary pretokenized one, on the divided words.
//!
//! The division is a graph of types, each built only from the one before:
//!
//! ```text
//! Word --(candidates)--> request text
//! flat UD pieces --UdPieces::take--> UdPieces      (pieces re-spell the word)
//! UdPieces --WordCuts::from_particles--> WordCuts (independent particles, affixes kept attached)
//! WordCuts --SplitPlan::admit--> SplitPlan         (the refusal edge)
//! SplitPlan --into_words--> SplitWords             (typed content, cut)
//! ```
//!
//! A refusal is per WORD: a word that cannot be divided stays whole and is
//! analysed as written ([`WordKeptWhole`]), and the utterance's other words
//! are still divided. Only a model answer that does not spell the words, or
//! an authored tier the rewrite would make stale, withholds the division of
//! the whole utterance ([`DivisionWithheld`]), and even then the utterance is
//! analysed, undivided. [`divide_utterance`] has no error path: nothing here
//! can take an utterance's analysis away.
//!
//! It only ever splits: the worker forced a token boundary at every word
//! boundary, so no piece spans two words and nothing here can merge them.
//!
//! The walk that finds the candidate words is ONE function, run twice: once
//! over a copy of the content to collect the request's words, and once over
//! the content itself to divide them. The two passes therefore visit the same
//! words in the same order by construction, which the older retokenize walk
//! had to keep in lockstep with a separate extractor by hand.

// Wildcard matches over closed enums are denied here, as in `rebuild.rs`: the
// walk's arms are a claim about which content holds candidate words, and a
// new variant must make that claim explicitly.
#![deny(clippy::wildcard_enum_match_arm)]
#![cfg_attr(test, allow(clippy::wildcard_enum_match_arm))]

use std::fmt;

use serde::Deserialize;
use talkbank_model::model::content::BracketedItems;
use talkbank_model::model::{
    BracketedItem, ContentAnnotation, NonEmptyVec, Utterance, UtteranceContent, Word, WordContent,
    WordContents, WordShortening, WordSuffix, WordText,
};

use super::rebuild::{excluded_from_mor, should_retokenize};
use crate::inject::{AuthoredTiersWouldGoStale, RewrittenWordTiming, admit_division};
use crate::morphosyntax::UniversalPos;

// ---------------------------------------------------------------------------
// Pieces
// ---------------------------------------------------------------------------

/// One model piece with an admitted role in word division.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UdPiece {
    text: String,
    boundary: BoundaryRole,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BoundaryRole {
    IndependentParticle,
    Prefix,
    Suffix,
    Other,
    UnclassifiedParticle { xpos: Option<String> },
}

impl BoundaryRole {
    fn of(upos: UniversalPos, xpos: Option<String>) -> Self {
        // UniDic's affix class governs its stem-side boundary even when
        // UPOS is PART or when the adjacent piece is an independent particle.
        let xpos_class = xpos.as_deref().and_then(|tag| tag.split('-').next());
        match xpos_class {
            Some("接頭辞") => return Self::Prefix,
            Some("接尾辞") => return Self::Suffix,
            Some(_) | None => {}
        }
        match upos {
            UniversalPos::Adp => Self::IndependentParticle,
            UniversalPos::Part => match xpos.as_deref() {
                Some("助詞-終助詞" | "助詞-副助詞") => Self::IndependentParticle,
                Some(_) | None => Self::UnclassifiedParticle { xpos },
            },
            UniversalPos::Adj
            | UniversalPos::Adv
            | UniversalPos::Aux
            | UniversalPos::Cconj
            | UniversalPos::Det
            | UniversalPos::Pron
            | UniversalPos::Noun
            | UniversalPos::Propn
            | UniversalPos::Num
            | UniversalPos::Verb
            | UniversalPos::Sconj
            | UniversalPos::Punct
            | UniversalPos::Sym
            | UniversalPos::Intj
            | UniversalPos::X => Self::Other,
        }
    }

    fn admits_boundary(left: &Self, right: &Self) -> bool {
        !matches!(left, Self::Prefix)
            && !matches!(right, Self::Suffix)
            && (matches!(left, Self::IndependentParticle)
                || matches!(right, Self::IndependentParticle))
    }
}

/// A piece whose tag is not a Universal POS tag.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{upos:?} is not a Universal POS tag")]
pub struct UnknownUpos {
    upos: String,
}

impl UdPiece {
    /// Admit a model observation with the standard UPOS spelling and its
    /// optional treebank-specific tag. Division considers both observations.
    ///
    /// # Errors
    ///
    /// [`UnknownUpos`] when `upos` is not one of the seventeen tags.
    pub fn admit(text: String, upos: &str, xpos: Option<String>) -> Result<Self, UnknownUpos> {
        let deserializer = serde::de::value::StrDeserializer::<serde::de::value::Error>::new(upos);
        let upos = UniversalPos::deserialize(deserializer).map_err(|_| UnknownUpos {
            upos: upos.to_string(),
        })?;
        Ok(Self {
            text,
            boundary: BoundaryRole::of(upos, xpos),
        })
    }
}

/// The pieces of ONE transcriber word, in order. Built only by
/// [`UdPieces::take`], and only when the pieces' joined text is exactly the
/// word's cleaned text, so every offset a piece boundary names is an offset
/// into that text.
struct UdPieces<'source> {
    source: &'source Word,
    pieces: NonEmptyVec<UdPiece>,
}

impl<'source> UdPieces<'source> {
    /// Take from `stream` the pieces that spell `word`.
    fn take(
        source: &'source Word,
        stream: &mut std::iter::Peekable<std::vec::IntoIter<UdPiece>>,
    ) -> Result<Self, DivisionWithheld> {
        let word = source.cleaned_text();
        let mut spelled = String::new();
        let mut taken = Vec::new();
        while spelled.len() < word.len() {
            let Some(piece) = stream.next() else { break };
            spelled.push_str(&piece.text);
            taken.push(piece);
        }
        match NonEmptyVec::try_from(taken) {
            Ok(pieces) if spelled == word => Ok(Self { source, pieces }),
            Ok(_) | Err(_) => Err(DivisionWithheld::PiecesDoNotSpellWord {
                word: word.to_string(),
                pieces: spelled,
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// Cuts
// ---------------------------------------------------------------------------

/// A byte offset into a word's cleaned text. A distinct type because the
/// division also handles content-item positions and piece positions, and
/// only this one is ever compared with a cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CleanedOffset(usize);

/// One or more increasing interior UTF-8 boundaries, bound to their word.
struct WordCuts<'source> {
    source: &'source Word,
    offsets: NonEmptyVec<CleanedOffset>,
}

impl<'source> WordCuts<'source> {
    /// Admit internal boundaries beside independent particles while keeping
    /// observed affixes attached to their stems.
    ///
    /// # Errors
    ///
    /// An ambiguous PART inside a multi-piece word leaves the word whole:
    /// Japanese UD PART also covers suffixes.
    fn from_particles(pieces: UdPieces<'source>) -> Result<Option<Self>, WordKeptWhole> {
        let word = pieces.source.cleaned_text();
        if pieces.pieces.len() > 1
            && let Some((piece, xpos)) =
                pieces
                    .pieces
                    .iter()
                    .find_map(|piece| match &piece.boundary {
                        BoundaryRole::UnclassifiedParticle { xpos } => Some((piece, xpos)),
                        BoundaryRole::IndependentParticle
                        | BoundaryRole::Prefix
                        | BoundaryRole::Suffix
                        | BoundaryRole::Other => None,
                    })
        {
            return Err(WordKeptWhole::UnclassifiedParticle {
                word: word.to_owned(),
                piece: piece.text.clone(),
                xpos: xpos.clone(),
            });
        }

        let mut offsets = Vec::new();
        let mut boundary = CleanedOffset(0);
        for (left, right) in pieces.pieces.iter().zip(pieces.pieces.iter().skip(1)) {
            boundary.0 += left.text.len();
            if boundary.0 > 0
                && boundary.0 < word.len()
                && BoundaryRole::admits_boundary(&left.boundary, &right.boundary)
                && offsets.last().copied() != Some(boundary)
            {
                offsets.push(boundary);
            }
        }
        Ok(NonEmptyVec::try_from(offsets).ok().map(|offsets| Self {
            source: pieces.source,
            offsets,
        }))
    }

    /// Boundaries from a model partition must spell the original word exactly.
    /// Matching an utterance after case folding admits token ownership, but
    /// supplies no byte offsets into the source word.
    fn from_tokens<'a>(
        source: &'source Word,
        tokens: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self, WordKeptWhole> {
        let spelling = source.cleaned_text();
        let mut remaining = spelling;
        let mut offsets = Vec::new();
        let refused = || WordKeptWhole::TokensDoNotSpellWord {
            word: spelling.to_string(),
        };
        for token in tokens {
            if token.is_empty() {
                return Err(refused());
            }
            remaining = remaining.strip_prefix(token).ok_or_else(&refused)?;
            if !remaining.is_empty() {
                offsets.push(CleanedOffset(spelling.len() - remaining.len()));
            }
        }
        if !remaining.is_empty() {
            return Err(refused());
        }
        let offsets = NonEmptyVec::try_from(offsets).map_err(|_| refused())?;
        Ok(Self { source, offsets })
    }

    /// Which segment content starting at `offset` belongs to: the number of
    /// cuts at or before it.
    fn segment_of(&self, offset: CleanedOffset) -> usize {
        self.offsets
            .as_slice()
            .partition_point(|cut| *cut <= offset)
    }

    /// Whether `offset` is exactly a cut.
    fn cuts_at(&self, offset: CleanedOffset) -> bool {
        self.offsets.as_slice().binary_search(&offset).is_ok()
    }

    /// The cuts strictly inside `start..end`.
    fn strictly_inside(
        &self,
        start: CleanedOffset,
        end: CleanedOffset,
    ) -> impl Iterator<Item = CleanedOffset> + '_ {
        let offsets = self.offsets.as_slice();
        let first = offsets.partition_point(|offset| *offset <= start);
        offsets[first..]
            .iter()
            .copied()
            .take_while(move |offset| *offset < end)
    }
}

// ---------------------------------------------------------------------------
// The refusal edge
// ---------------------------------------------------------------------------

/// A marker that belongs to a whole word, or content a cut cannot divide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordMarker {
    /// A prefix category (`0`, `&-`, `&~`, `(...)` in CA).
    Category,
    /// A form type suffix (`@b`, `@c`, ...).
    FormType,
    /// A word-level language marker (`@s`, `@s:eng`).
    LanguageMarker,
    /// A transcriber's part-of-speech tag (`$n`).
    PartOfSpeech,
    /// A bullet inside the word.
    InlineBullet,
    /// A word identifier.
    WordId,
    /// Phonetic content inside the word.
    Phonetic,
    /// A paired CA delimiter.
    CaDelimiter,
    /// A paired underline marker.
    Underline,
    /// A compound join (`+`).
    Compound,
    /// A clitic boundary (`~`).
    Clitic,
    /// A linkage join (`_`).
    Linkage,
}

impl fmt::Display for WordMarker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Category => "a prefix category",
            Self::FormType => "a form type",
            Self::LanguageMarker => "a language marker",
            Self::PartOfSpeech => "a part-of-speech tag",
            Self::InlineBullet => "an inline bullet",
            Self::WordId => "a word identifier",
            Self::Phonetic => "phonetic content",
            Self::CaDelimiter => "a CA delimiter",
            Self::Underline => "an underline marker",
            Self::Compound => "a compound join",
            Self::Clitic => "a clitic boundary",
            Self::Linkage => "a linkage join",
        })
    }
}

/// What one content item contributes to the cleaned text.
enum Leaf<'a> {
    /// Spoken text, divisible at any character boundary.
    Spoken(&'a WordText),
    /// A shortening: text restored in the cleaned spelling but not spoken,
    /// one unit a cut may border but never enter.
    Unspoken(&'a WordShortening, usize),
    /// A marker with no text, kept in the piece that contains it.
    ZeroWidth,
    /// Content a cut cannot divide.
    Structural(WordMarker),
}

impl<'a> Leaf<'a> {
    fn of(item: &'a WordContent) -> Self {
        match item {
            WordContent::Text(text) => Self::Spoken(text),
            WordContent::Shortening(shortening) => {
                let mut len = 0;
                for item in shortening.body() {
                    match item {
                        talkbank_model::model::ShorteningItem::Text(text) => len += text.len(),
                        talkbank_model::model::ShorteningItem::Linkage(_) => {
                            return Self::Structural(WordMarker::Linkage);
                        }
                    }
                }
                Self::Unspoken(shortening, len)
            }
            WordContent::OverlapPoint(_)
            | WordContent::CAElement(_)
            | WordContent::StressMarker(_)
            | WordContent::Lengthening(_)
            | WordContent::SyllablePause(_) => Self::ZeroWidth,
            WordContent::Phonetic(_) => Self::Structural(WordMarker::Phonetic),
            WordContent::CADelimiter(_) => Self::Structural(WordMarker::CaDelimiter),
            WordContent::UnderlineBegin(_) | WordContent::UnderlineEnd(_) => {
                Self::Structural(WordMarker::Underline)
            }
            WordContent::CompoundMarker(_) => Self::Structural(WordMarker::Compound),
            WordContent::CliticBoundary(_) => Self::Structural(WordMarker::Clitic),
            WordContent::LinkageMarker(_) => Self::Structural(WordMarker::Linkage),
        }
    }
}

/// The word-level marker a word carries, if any.
fn word_marker(word: &Word) -> Option<WordMarker> {
    if word.category().is_some() {
        return Some(WordMarker::Category);
    }
    match word.suffix() {
        Some(WordSuffix::Form(_)) => return Some(WordMarker::FormType),
        Some(WordSuffix::Language(_)) => return Some(WordMarker::LanguageMarker),
        None => {}
    }
    if word.part_of_speech.is_some() {
        return Some(WordMarker::PartOfSpeech);
    }
    if word.inline_bullet.is_some() {
        return Some(WordMarker::InlineBullet);
    }
    word.word_id.as_ref().map(|_| WordMarker::WordId)
}

/// A producer may change the spelling of a bare lexical word during an
/// explicit expansion. It cannot use this path when a rewrite would erase
/// content or a word-level marker.
pub(super) fn is_unmarked_text_word(word: &Word) -> bool {
    matches!(word.content(), [WordContent::Text(_)]) && word_marker(word).is_none()
}

/// The cleaned spelling of some word content: its text and its shortenings'
/// text, for reports.
fn spelled_text(content: &[WordContent]) -> String {
    let mut spelled = String::new();
    for item in content {
        match item {
            WordContent::Text(text) => spelled.push_str(text),
            WordContent::Shortening(shortening) => {
                for body in shortening.body() {
                    match body {
                        talkbank_model::model::ShorteningItem::Text(text) => {
                            spelled.push_str(text);
                        }
                        talkbank_model::model::ShorteningItem::Linkage(_) => {}
                    }
                }
            }
            WordContent::Phonetic(_)
            | WordContent::OverlapPoint(_)
            | WordContent::CAElement(_)
            | WordContent::CADelimiter(_)
            | WordContent::StressMarker(_)
            | WordContent::Lengthening(_)
            | WordContent::SyllablePause(_)
            | WordContent::UnderlineBegin(_)
            | WordContent::UnderlineEnd(_)
            | WordContent::CompoundMarker(_)
            | WordContent::CliticBoundary(_)
            | WordContent::LinkageMarker(_) => {}
        }
    }
    spelled
}

/// Content of each piece cut from the source word.
struct SplitPlan<'source> {
    source: &'source Word,
    segments: NonEmptyVec<Vec<WordContent>>,
}

impl<'source> SplitPlan<'source> {
    /// Build each piece from the content of the word that owns the cuts.
    fn admit(cuts: WordCuts<'source>) -> Result<Self, WordKeptWhole> {
        let word = cuts.source;
        let name = || word.cleaned_text().to_string();
        if let Some(marker) = word_marker(word) {
            return Err(WordKeptWhole::Marked {
                word: name(),
                marker,
            });
        }
        // One segment per piece: one more than there are cuts.
        let mut segments: NonEmptyVec<Vec<WordContent>> = NonEmptyVec::new(
            Vec::new(),
            std::iter::repeat_with(Vec::new).take(cuts.offsets.as_slice().len()),
        );
        let mut spelled = String::new();
        let mut offset = CleanedOffset(0);
        for item in word.content() {
            match Leaf::of(item) {
                Leaf::Structural(marker) => {
                    return Err(WordKeptWhole::Marked {
                        word: name(),
                        marker,
                    });
                }
                Leaf::ZeroWidth => {
                    if cuts.cuts_at(offset) {
                        return Err(WordKeptWhole::MarkerAtCut { word: name() });
                    }
                    segments.as_mut_slice()[cuts.segment_of(offset)].push(item.clone());
                }
                Leaf::Unspoken(shortening, len) => {
                    let end = CleanedOffset(offset.0 + len);
                    if cuts.strictly_inside(offset, end).next().is_some() {
                        return Err(WordKeptWhole::CutInsideShortening { word: name() });
                    }
                    for body in shortening.body() {
                        match body {
                            talkbank_model::model::ShorteningItem::Text(text) => {
                                spelled.push_str(text);
                            }
                            talkbank_model::model::ShorteningItem::Linkage(_) => {}
                        }
                    }
                    segments.as_mut_slice()[cuts.segment_of(offset)].push(item.clone());
                    offset = end;
                }
                Leaf::Spoken(text) => {
                    let end = CleanedOffset(offset.0 + text.len());
                    let mut from = offset;
                    for cut in cuts
                        .strictly_inside(offset, end)
                        .chain(std::iter::once(end))
                    {
                        let part =
                            text.get(from.0 - offset.0..cut.0 - offset.0)
                                .ok_or_else(|| WordKeptWhole::ContentDisagreesWithCleanedText {
                                    word: name(),
                                })?;
                        let leaf =
                            WordText::new(part).map_err(|_| WordKeptWhole::PieceNotAWord {
                                word: name(),
                                piece: part.to_string(),
                            })?;
                        segments.as_mut_slice()[cuts.segment_of(from)]
                            .push(WordContent::Text(leaf));
                        from = cut;
                    }
                    spelled.push_str(text);
                    offset = end;
                }
            }
        }
        if spelled != word.cleaned_text() {
            return Err(WordKeptWhole::ContentDisagreesWithCleanedText { word: name() });
        }
        if let Some(unspoken) = segments.iter().find(|segment| {
            !segment
                .iter()
                .any(|item| matches!(item, WordContent::Text(_)))
        }) {
            return Err(WordKeptWhole::UnspokenPiece {
                word: name(),
                piece: spelled_text(unspoken),
            });
        }
        Ok(Self {
            source: word,
            segments,
        })
    }

    /// Build the divided words. Each keeps the source word's location; the
    /// word-level markers that would have to be shared were refused above.
    fn into_words(self) -> Result<SplitWords, WordKeptWhole> {
        let location = self.source.location;
        let refused = |piece: String| WordKeptWhole::PieceNotAWord {
            word: self.source.cleaned_text().to_string(),
            piece,
        };
        let words = self.segments.try_map(|segment| {
            let piece = spelled_text(&segment);
            let contents = WordContents::new(segment).map_err(|_| refused(piece.clone()))?;
            Word::from_content(location, contents)
                .map(Box::new)
                .map_err(|_| refused(piece))
        })?;
        Ok(SplitWords { words })
    }
}

/// The words one transcriber word became, in order, at least one. Built only
/// from a [`SplitPlan`], or as the word itself when it has no cuts.
pub struct SplitWords {
    words: NonEmptyVec<Box<Word>>,
}

impl SplitWords {
    /// Rebuild a word from a producer's exact token partition using the same
    /// typed content admission as particle division.
    pub(super) fn at_token_boundaries<'a>(
        word: &Word,
        tokens: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self, WordKeptWhole> {
        let cuts = WordCuts::from_tokens(word, tokens)?;
        SplitPlan::admit(cuts)?.into_words()
    }

    pub(super) fn into_words(self) -> NonEmptyVec<Box<Word>> {
        self.words
    }

    fn whole(word: Box<Word>) -> Self {
        Self {
            words: NonEmptyVec::new(word, []),
        }
    }
}

/// Why a proposed cut cannot be written without changing the source word's
/// content or losing its scope. The caller decides how analysis proceeds.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WordKeptWhole {
    /// The broad PART category also covers bound suffixes in Japanese UD.
    #[error(
        "Stanza tagged {piece:?} in {word:?} as PART without a recognized particle subtype (XPOS {xpos:?})"
    )]
    UnclassifiedParticle {
        /// The original word's cleaned text.
        word: String,
        /// The piece whose ability to stand alone is unknown.
        piece: String,
        /// The native POS tag as observed, if present.
        xpos: Option<String>,
    },
    /// The tokens cannot establish exact cuts in this word's spelling.
    #[error("the model's split does not spell {word:?} exactly")]
    TokensDoNotSpellWord {
        /// The word's cleaned text.
        word: String,
    },
    /// The word carries a marker that belongs to the whole word (a form
    /// type, a language marker, a category and the like), so its pieces
    /// could not each carry it.
    #[error("{word:?} carries {marker}, which belongs to the whole word")]
    Marked {
        /// The word's cleaned text.
        word: String,
        /// The marker.
        marker: WordMarker,
    },
    /// A zero-width marker inside the word sits exactly at a cut, so it
    /// belongs to neither piece.
    #[error("{word:?} has a marker exactly where it would be divided")]
    MarkerAtCut {
        /// The word's cleaned text.
        word: String,
    },
    /// A cut falls inside a shortening, whose parenthesized text belongs to
    /// one piece only.
    #[error("dividing {word:?} would cut inside a shortening")]
    CutInsideShortening {
        /// The word's cleaned text.
        word: String,
    },
    /// A piece would consist only of unspoken (shortened) text, so it would
    /// be a word nobody said.
    #[error("dividing {word:?} would leave {piece:?} as a wholly unspoken word")]
    UnspokenPiece {
        /// The word's cleaned text.
        word: String,
        /// The unspoken piece.
        piece: String,
    },
    /// An annotated or replacement word, whose annotation scopes over exactly
    /// one word, has a particle cut.
    #[error("{word:?} is annotated or a replacement, so it stays one word")]
    Scoped {
        /// The word's cleaned text.
        word: String,
    },
    /// The word's typed content does not spell its own cleaned text.
    #[error("the content of {word:?} does not spell its cleaned text")]
    ContentDisagreesWithCleanedText {
        /// The word's cleaned text.
        word: String,
    },
    /// A piece is not a CHAT word on its own.
    #[error("dividing {word:?} would leave {piece:?}, which is not a CHAT word")]
    PieceNotAWord {
        /// The word's cleaned text.
        word: String,
        /// The piece.
        piece: String,
    },
}

/// Why no word of an utterance was divided. The utterance is analysed as
/// written; its words were not touched.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DivisionWithheld {
    /// The model's pieces for a word do not spell it, so they say nothing
    /// trustworthy about where it divides, nor about the words after it.
    #[error("the model's pieces {pieces:?} do not spell the word {word:?}")]
    PiecesDoNotSpellWord {
        /// The word's cleaned text.
        word: String,
        /// What the pieces taken for it spell.
        pieces: String,
    },
    /// The model returned more pieces than the words spell.
    #[error("the model returned pieces {pieces:?} beyond the utterance's words")]
    PiecesLeftOver {
        /// The extra pieces, joined.
        pieces: String,
    },
    /// The model returned a tag outside the UPOS set.
    #[error(transparent)]
    UnknownUpos(#[from] UnknownUpos),
    /// A container would be left empty. Division only adds words, so the
    /// walk never empties one; the variant names that case should it occur.
    #[error("a group would be left empty")]
    EmptiedContainer,
    /// The division changes words an authored `%pho`, `%mod` or `%sin`
    /// annotates.
    #[error(transparent)]
    AuthoredTiers(#[from] AuthoredTiersWouldGoStale),
}

// ---------------------------------------------------------------------------
// The walk
// ---------------------------------------------------------------------------

/// What the walk does at each candidate word.
trait Visit {
    /// A bare word, which may become several.
    fn bare(&mut self, word: Box<Word>) -> Result<SplitWords, DivisionWithheld>;
    /// An annotated word or a replacement word, which must stay one.
    fn scoped(&mut self, word: &Word) -> Result<(), DivisionWithheld>;
}

/// Whether a container's words are candidates: not excluded from analysis
/// and not code-switched into another language.
fn descends(annotations: &[ContentAnnotation]) -> bool {
    !excluded_from_mor(annotations)
        && !annotations
            .iter()
            .any(|annotation| matches!(annotation, ContentAnnotation::CodeSwitch(_)))
}

fn walk_content<V: Visit>(
    content: Vec<UtteranceContent>,
    visit: &mut V,
) -> Result<Vec<UtteranceContent>, DivisionWithheld> {
    let mut out = Vec::with_capacity(content.len());
    for item in content {
        match item {
            UtteranceContent::Word(word) if should_retokenize(&word) => out.extend(
                visit
                    .bare(word)?
                    .words
                    .into_iter()
                    .map(UtteranceContent::Word),
            ),
            UtteranceContent::AnnotatedWord(annotated) => {
                if descends(&annotated.scoped_annotations) && should_retokenize(&annotated.inner) {
                    visit.scoped(&annotated.inner)?;
                }
                out.push(UtteranceContent::AnnotatedWord(annotated));
            }
            UtteranceContent::ReplacedWord(replaced) => {
                if descends(replaced.scoped_annotations.as_slice()) {
                    for word in replaced.replacement.words.iter() {
                        if should_retokenize(word) {
                            visit.scoped(word)?;
                        }
                    }
                }
                out.push(UtteranceContent::ReplacedWord(replaced));
            }
            UtteranceContent::Group(mut group) => {
                group.content.content = walk_items(group.content.content, visit)?;
                out.push(UtteranceContent::Group(group));
            }
            UtteranceContent::AnnotatedGroup(mut annotated) => {
                if descends(&annotated.scoped_annotations) {
                    annotated.inner.content.content =
                        walk_items(annotated.inner.content.content, visit)?;
                }
                out.push(UtteranceContent::AnnotatedGroup(annotated));
            }
            UtteranceContent::PhoGroup(mut pho) => {
                pho.content.content = walk_items(pho.content.content, visit)?;
                out.push(UtteranceContent::PhoGroup(pho));
            }
            UtteranceContent::SinGroup(mut sin) => {
                sin.content.content = walk_items(sin.content.content, visit)?;
                out.push(UtteranceContent::SinGroup(sin));
            }
            UtteranceContent::Quotation(mut quotation) => {
                quotation.content.content = walk_items(quotation.content.content, visit)?;
                out.push(UtteranceContent::Quotation(quotation));
            }
            UtteranceContent::AnnotatedQuotation(mut annotated) => {
                if descends(&annotated.scoped_annotations) {
                    annotated.inner.content.content =
                        walk_items(annotated.inner.content.content, visit)?;
                }
                out.push(UtteranceContent::AnnotatedQuotation(annotated));
            }
            // No candidate words: a word the morphology domain does not
            // admit, retraced material (which `%mor` skips), and every
            // non-word item.
            item @ (UtteranceContent::Word(_)
            | UtteranceContent::Retrace(_)
            | UtteranceContent::AnnotatedRetrace(_)
            | UtteranceContent::OrphanAnnotation(_)
            | UtteranceContent::Event(_)
            | UtteranceContent::AnnotatedEvent(_)
            | UtteranceContent::Pause(_)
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
            | UtteranceContent::Unreadable(_)) => out.push(item),
        }
    }
    Ok(out)
}

fn walk_items<V: Visit>(
    items: BracketedItems,
    visit: &mut V,
) -> Result<BracketedItems, DivisionWithheld> {
    let mut out = Vec::with_capacity(items.len().get());
    for item in items.into_vec() {
        match item {
            BracketedItem::Word(word) if should_retokenize(&word) => {
                out.extend(visit.bare(word)?.words.into_iter().map(BracketedItem::Word))
            }
            BracketedItem::AnnotatedWord(annotated) => {
                if descends(&annotated.scoped_annotations) && should_retokenize(&annotated.inner) {
                    visit.scoped(&annotated.inner)?;
                }
                out.push(BracketedItem::AnnotatedWord(annotated));
            }
            BracketedItem::ReplacedWord(replaced) => {
                if descends(replaced.scoped_annotations.as_slice()) {
                    for word in replaced.replacement.words.iter() {
                        if should_retokenize(word) {
                            visit.scoped(word)?;
                        }
                    }
                }
                out.push(BracketedItem::ReplacedWord(replaced));
            }
            BracketedItem::Group(mut group) => {
                group.content.content = walk_items(group.content.content, visit)?;
                out.push(BracketedItem::Group(group));
            }
            BracketedItem::AnnotatedGroup(mut annotated) => {
                if descends(&annotated.scoped_annotations) {
                    annotated.inner.content.content =
                        walk_items(annotated.inner.content.content, visit)?;
                }
                out.push(BracketedItem::AnnotatedGroup(annotated));
            }
            BracketedItem::PhoGroup(mut pho) => {
                pho.content.content = walk_items(pho.content.content, visit)?;
                out.push(BracketedItem::PhoGroup(pho));
            }
            BracketedItem::SinGroup(mut sin) => {
                sin.content.content = walk_items(sin.content.content, visit)?;
                out.push(BracketedItem::SinGroup(sin));
            }
            BracketedItem::Quotation(mut quotation) => {
                quotation.content.content = walk_items(quotation.content.content, visit)?;
                out.push(BracketedItem::Quotation(quotation));
            }
            BracketedItem::AnnotatedQuotation(mut annotated) => {
                if descends(&annotated.scoped_annotations) {
                    annotated.inner.content.content =
                        walk_items(annotated.inner.content.content, visit)?;
                }
                out.push(BracketedItem::AnnotatedQuotation(annotated));
            }
            // The bracketed twin of the passthrough above.
            item @ (BracketedItem::Word(_)
            | BracketedItem::Retrace(_)
            | BracketedItem::AnnotatedRetrace(_)
            | BracketedItem::OrphanAnnotation(_)
            | BracketedItem::Event(_)
            | BracketedItem::AnnotatedEvent(_)
            | BracketedItem::Pause(_)
            | BracketedItem::Action(_)
            | BracketedItem::AnnotatedAction(_)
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
            | BracketedItem::Unreadable(_)) => out.push(item),
        }
    }
    // Every item above yields at least one item, so a non-empty container
    // stays non-empty; CHAT has no empty group, and the refusal names that.
    NonEmptyVec::try_from(out)
        .map(BracketedItems::from)
        .map_err(|_| DivisionWithheld::EmptiedContainer)
}

/// The read pass: collects each candidate word's cleaned text.
struct Collect {
    words: Vec<String>,
}

impl Visit for Collect {
    fn bare(&mut self, word: Box<Word>) -> Result<SplitWords, DivisionWithheld> {
        self.words.push(word.cleaned_text().to_string());
        Ok(SplitWords::whole(word))
    }

    fn scoped(&mut self, word: &Word) -> Result<(), DivisionWithheld> {
        self.words.push(word.cleaned_text().to_string());
        Ok(())
    }
}

/// The write pass: regroups the pieces under each candidate word and cuts it,
/// keeping whole each word it may not divide.
struct Divide {
    pieces: std::iter::Peekable<std::vec::IntoIter<UdPiece>>,
    divided: bool,
    kept_whole: Vec<WordKeptWhole>,
}

impl Visit for Divide {
    fn bare(&mut self, word: Box<Word>) -> Result<SplitWords, DivisionWithheld> {
        let pieces = UdPieces::take(&word, &mut self.pieces)?;
        let division = match WordCuts::from_particles(pieces) {
            Ok(Some(cuts)) => SplitPlan::admit(cuts).and_then(SplitPlan::into_words),
            Ok(None) => return Ok(SplitWords::whole(word)),
            Err(refusal) => Err(refusal),
        };
        Ok(match division {
            Ok(words) => {
                self.divided = true;
                words
            }
            Err(refusal) => {
                self.kept_whole.push(refusal);
                SplitWords::whole(word)
            }
        })
    }

    fn scoped(&mut self, word: &Word) -> Result<(), DivisionWithheld> {
        let pieces = UdPieces::take(word, &mut self.pieces)?;
        match WordCuts::from_particles(pieces) {
            Ok(Some(_)) => self.kept_whole.push(WordKeptWhole::Scoped {
                word: word.cleaned_text().to_string(),
            }),
            Ok(None) => {}
            Err(refusal) => self.kept_whole.push(refusal),
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The utterance-level API
// ---------------------------------------------------------------------------

/// The words of one utterance a division may touch, in walk order: the
/// request item the dividing model receives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DivisionCandidates {
    words: Vec<String>,
}

impl DivisionCandidates {
    /// Collect the candidate words of `utterance`.
    ///
    /// The read pass runs the write pass's walk over a copy, so both visit
    /// the same words in the same order.
    ///
    /// # Errors
    ///
    /// The walk's own refusal: the collector refuses no word, so only a
    /// container the walk could not rebuild is refused.
    pub fn of(utterance: &Utterance) -> Result<Self, DivisionWithheld> {
        let mut collect = Collect { words: Vec::new() };
        walk_content(utterance.main.content.content.to_vec(), &mut collect)?;
        Ok(Self {
            words: collect.words,
        })
    }

    /// The words, as the request sends them.
    #[must_use]
    pub fn words(&self) -> &[String] {
        &self.words
    }

    /// Whether the utterance has no word to divide.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

/// What dividing one utterance did. Every outcome leaves the utterance to be
/// analysed: there is no variant in which a refusal costs it its `%mor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Division {
    /// No word was divided and nothing was written. `kept_whole` names the
    /// words that had a particle cut but were kept whole.
    Unchanged {
        /// Words kept whole, in order.
        kept_whole: Vec<WordKeptWhole>,
    },
    /// Words were divided and the main tier rewritten. Carries what the
    /// rewrite did to `%wor`, which the caller must report, and the words
    /// kept whole beside the divided ones.
    Divided {
        /// What the rewrite did to `%wor`.
        timing: RewrittenWordTiming,
        /// Words kept whole, in order.
        kept_whole: Vec<WordKeptWhole>,
    },
    /// The utterance's division as a whole was withheld; it is untouched.
    Withheld(DivisionWithheld),
}

/// Divide `utterance`'s words at the particles in `pieces`, the dividing
/// model's flat answer for the words [`DivisionCandidates::of`] collected.
///
/// A word that may not be divided is kept whole and named in the outcome;
/// the others are still divided. When the pieces do not spell the words, or
/// the rewrite would make an authored tier stale, nothing is written.
#[must_use]
pub fn divide_utterance(utterance: &mut Utterance, pieces: Vec<UdPiece>) -> Division {
    let mut divide = Divide {
        pieces: pieces.into_iter().peekable(),
        divided: false,
        kept_whole: Vec::new(),
    };
    let content = match walk_content(utterance.main.content.content.to_vec(), &mut divide) {
        Ok(content) => content,
        Err(withheld) => return Division::Withheld(withheld),
    };
    let left: Vec<String> = divide.pieces.map(|piece| piece.text).collect();
    if !left.is_empty() {
        return Division::Withheld(DivisionWithheld::PiecesLeftOver {
            pieces: left.concat(),
        });
    }
    let kept_whole = divide.kept_whole;
    if !divide.divided {
        return Division::Unchanged { kept_whole };
    }
    match admit_division(utterance, content) {
        Ok(admitted) => Division::Divided {
            timing: admitted.write(),
            kept_whole,
        },
        Err(stale) => Division::Withheld(stale.into()),
    }
}

#[cfg(test)]
mod tests;
