//! Single-word UD-to-CHAT MOR mapping.

use std::borrow::Cow;

use super::features::{
    FeatureRendering, RenderedFeatures, UdFeats, adj_features, det_features, noun_features,
    pron_features, verb_features,
};
use super::lang_ja::JapaneseReading;
use super::{
    MappingContext, MappingError, UdPunctable, UdWord, UniversalPos, lang2, sanitize_mor_text,
};
use talkbank_model::model::dependent_tier::mor::{Mor, MorStem, MorWord, PosCategory};

/// The category a `%mor` item is written with: a UD category, or Japanese
/// `cm` for a comma. Typed, so the feature handlers match on it instead of
/// searching a category name for `verb` or `sconj`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MorPos {
    Upos(UniversalPos),
    JapaneseComma,
}

impl MorPos {
    /// The written category, admitted when this crate compiles.
    const fn literal(self) -> talkbank_model::model::PosCategoryLiteral {
        match self {
            Self::Upos(upos) => upos.to_chat_pos(),
            Self::JapaneseComma => talkbank_model::pos_category!("cm"),
        }
    }

    /// The written category as the model's type.
    fn category(self) -> PosCategory {
        PosCategory::from(self.literal())
    }
}

/// A CHAT tag-marker separator that the morphosyntax payload keeps as a
/// `%mor` item: the vocative marker `‡` (U+2021) and the tag marker `„`
/// (U+201E). The payload sends them to the model like words (the parse keeps
/// its punctuation token), and the model echoes them back as tokens; this type
/// is what such a token is recognized AS, once, at [`Self::classify`].
///
/// The comma `,` is also a tag-marker separator in CHAT (Chatter's
/// `is_tag_marker_separator`, `talkbank_model::alignment::helpers`, keeps all
/// three as `%mor` items), but it is written through its own lemma branch
/// (`cm|cm`, [`comma_mor_word`]) and is not one of these. This is the
/// model-token side, keyed by the surface text the payload sent; the resting
/// shape, which needs Chatter's extractor to carry the separator kind on the
/// extracted word, is a `WordRole` decided where the word is born, as special
/// forms are. Until then the token is classified here, once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagMarker {
    /// `‡` (U+2021), the vocative or summons marker.
    Vocative,
    /// `„` (U+201E), the tag marker.
    Tag,
}

impl TagMarker {
    /// The vocative marker's one spelling in CHAT.
    const VOCATIVE: &'static str = "\u{2021}";
    /// The tag marker's one spelling in CHAT.
    const TAG: &'static str = "\u{201E}";

    /// The one classifier: the marker `text` is, or `None` for every other
    /// text. The crate spells the same two marks by hand elsewhere
    /// (`build_chat::tag_marker_separator`, `retokenize::parse_helpers`,
    /// `asr_postprocess::MOR_PUNCT`, `compare::engine`); this is the primitive
    /// those sites can be brought onto.
    #[must_use]
    pub fn of_text(text: &str) -> Option<Self> {
        match text {
            Self::VOCATIVE => Some(Self::Vocative),
            Self::TAG => Some(Self::Tag),
            _ => None,
        }
    }

    /// What a model token is to the `%mor` writer, decided once: a marker, or
    /// a lexical word the generic path may write. Classified on the text rather
    /// than the model's lemma, because the text is ours and the lemma is the
    /// model's. The only way to mint a [`Lexical`] from a model token, so the
    /// generic path cannot be handed a marker.
    #[must_use]
    pub fn classify(ud: &UdWord) -> Classified<'_> {
        match Self::of_text(&ud.text) {
            Some(marker) => Classified::Marker(marker),
            None => Classified::Lexical(Lexical(ud)),
        }
    }

    /// The marker as written in CHAT.
    #[must_use]
    pub const fn chat_text(self) -> &'static str {
        match self {
            Self::Vocative => Self::VOCATIVE,
            Self::Tag => Self::TAG,
        }
    }

    /// The `%mor` item written for this marker: the ONE place its spelling
    /// lives. The vocative marker `‡` is `beg|beg` and the tag marker `„` is
    /// `end|end`, in every language.
    ///
    /// CLAN's items, decided by the maintainer (B24) on the precedent of A19
    /// (the comma's `cm|cm`); the book's morphosyntax reference records why.
    /// Built by [`self_named_mor_word`], so it cannot fail and depends on the
    /// marker alone: no language, nothing from the model's token.
    #[must_use]
    pub fn mor(self) -> MorWord {
        use talkbank_model::model::AsciiLowercase::{B, D, E, G, N};
        match self {
            Self::Vocative => self_named_mor_word(talkbank_model::pos_category!("beg"), B, [E, G]),
            Self::Tag => self_named_mor_word(talkbank_model::pos_category!("end"), E, [N, D]),
        }
    }
}

/// A model token that is not a tag marker: the only input the generic word
/// path ([`map_ud_mor_word`]) accepts, so a marker cannot reach it and its
/// spelling cannot arise there. Minted by [`TagMarker::classify`] for a model
/// token, and by [`Self::curated`] for a reading a curated table synthesized.
#[derive(Debug, Clone, Copy)]
pub struct Lexical<'a>(&'a UdWord);

impl<'a> Lexical<'a> {
    /// A curated table's reading (`UdWord::curated_reading`): its surface
    /// comes from the table's own allowlist (Italian compound imperatives and
    /// mis-splits), never from the model, so it is lexical by provenance.
    /// Scoped to this module tree: a model token takes the classifier.
    pub(super) const fn curated(word: &'a UdWord) -> Self {
        Self(word)
    }

    /// The word.
    #[must_use]
    pub const fn word(self) -> &'a UdWord {
        self.0
    }

    /// The model's POS, with its punctuation sentinel interpreted as PUNCT.
    pub(super) const fn observed_pos(self) -> UniversalPos {
        match self.0.upos {
            UdPunctable::Value(upos) => upos,
            UdPunctable::Punct(_) => UniversalPos::Punct,
        }
    }
}

/// What one model token is to the `%mor` writer.
#[derive(Debug, Clone, Copy)]
pub enum Classified<'a> {
    /// A tag marker, written by [`TagMarker::mor`].
    Marker(TagMarker),
    /// A word, written by the generic word path.
    Lexical(Lexical<'a>),
}

/// Map a single UD word into a CHAT `%mor` item: a marker through
/// [`TagMarker::mor`], every other token through the generic word path.
pub fn map_ud_word(ud: &UdWord, ctx: &MappingContext) -> Result<Mor, MappingError> {
    match TagMarker::classify(ud) {
        Classified::Marker(marker) => Ok(Mor::new(marker.mor())),
        Classified::Lexical(word) => map_ud_mor_word(word, ctx).map(Mor::new),
    }
}

/// Map a single lexical UD word into one `%mor` word: one chunk, by type.
///
/// Takes a [`Lexical`], never a bare `UdWord`: a tag marker cannot be given
/// to this path, so its spelling belongs to [`TagMarker::mor`] alone.
pub(super) fn map_ud_mor_word(
    word: Lexical<'_>,
    ctx: &MappingContext,
) -> Result<MorWord, MappingError> {
    let ud = word.word();
    match ud.lemma.as_str() {
        "," | "$," => return Ok(comma_mor_word()),
        // The token walk drops a terminator tagged as punctuation. One that
        // arrives here carries another tag, and writing it as a stem
        // (`punct|.`) would be `%mor` that no parser reads back.
        "." | "!" | "?" => {
            return Err(MappingError::TerminatorAsWord {
                word: ud.text.clone(),
                lemma: ud.lemma.clone(),
            });
        }
        _ => {}
    }

    let feats = UdFeats::of_word(ud);
    let (written, cleaned_lemma) = if lang2(&ctx.lang) == "ja" {
        let (pos, lemma) = JapaneseReading::select(word).into_parts();
        let category = if matches!(ud.upos, UdPunctable::Value(UniversalPos::Punct))
            || ud.lemma == "\u{3001}"
        {
            MorPos::JapaneseComma
        } else {
            MorPos::Upos(pos)
        };
        (category, lemma)
    } else {
        (
            MorPos::Upos(word.observed_pos()),
            Cow::Owned(clean_lemma(&ud.lemma, &ud.text)),
        )
    };

    let features = compute_features(&ud.upos, &feats, written, ud, ctx)?.into_features();
    // A lemma Chatter's stem admission refuses (an empty one included) is
    // reported for this word, never rewritten further: the utterance is left
    // unanalysed with a note.
    let stem = admit_stem(&ud.text, &sanitize_mor_text(&cleaned_lemma))?;
    Ok(MorWord::new(written.category(), stem).with_features(features))
}

/// Chatter's `%mor` stem admission of `lemma`, the stem written for `word`:
/// the one route from text to a stem, so every refusal (an empty stem, a
/// reserved character) is reported the same way, never rewritten.
///
/// # Errors
/// [`MappingError::RefusedStem`] with Chatter's reason.
pub(crate) fn admit_stem(word: &str, lemma: &str) -> Result<MorStem, MappingError> {
    MorStem::new(lemma).map_err(|refusal| MappingError::RefusedStem {
        word: word.to_owned(),
        lemma: lemma.to_owned(),
        refusal,
    })
}

/// The `%mor` word for a comma the model analysed as a word: `cm|cm`.
fn comma_mor_word() -> MorWord {
    use talkbank_model::model::AsciiLowercase::{C, M};
    self_named_mor_word(MorPos::JapaneseComma.literal(), C, [M])
}

/// A fixed separator item whose stem repeats its category (`cm|cm`,
/// `beg|beg`, `end|end`): the one construction for the three.
///
/// Infallible by its inputs: the category is a literal Chatter admitted when
/// this crate compiled (`pos_category!`), and a stem of typed ASCII lowercase
/// letters is one every stem admits. That the letters spell the category is
/// the caller's to get right; the rendered-bytes tests pin each item.
fn self_named_mor_word(
    category: talkbank_model::model::PosCategoryLiteral,
    first: talkbank_model::model::AsciiLowercase,
    rest: impl IntoIterator<Item = talkbank_model::model::AsciiLowercase>,
) -> MorWord {
    let stem = talkbank_model::model::AsciiLowercaseText::from_letters(first, rest);
    MorWord::new(PosCategory::from(category), MorStem::from(stem))
}

/// Clean a UD lemma for use as a CHAT `%mor` stem.
///
/// # The zero-prefix branch that used to live here, and why it is gone
///
/// This function used to special-case a lemma starting with `0`: it replaced
/// the lemma with `text[1..]`, dropping the first character of the WORD, and
/// set an `is_unknown` flag no caller read. The deletion is right; the reason
/// first given for it ("a CHAT word cannot begin with a digit") is not, and it
/// is corrected here so the next reader does not inherit it.
///
/// The real reasons, in order:
///
/// - A leading `0` in CHAT is the OMISSION marker, not a digit in a word:
///   `0the` is "the word *the*, omitted by the speaker", modelled as
///   `WordCategory::Omission` (`talkbank-model`,
///   `model/content/action.rs`, which distinguishes it from the bare `0`
///   non-verbal action token).
/// - An omission never reaches a `%mor` payload. It carries no surface form to
///   tag, and the alignment rules say so directly: "Omissions never align"
///   (`talkbank-model`, `alignment/helpers/rules.rs`). So a `%mor` item whose
///   lemma begins with `0` is not a thing this code can be handed.
/// - Measured rather than assumed: no `%mor` item in the whole data tree
///   carries a zero-prefixed POS. The branch was dead in production and
///   destructive if it ever fired.
///
/// A lemma that does begin with `0` is therefore cleaned like any other, with
/// no character dropped. [`tests::clean_lemma_keeps_a_leading_zero_intact`]
/// pins that, so the deletion is a stated behaviour rather than a silent one.
#[must_use]
pub fn clean_lemma(lemma: &str, text: &str) -> String {
    let mut target = lemma.to_string();

    if target.trim() == "\u{300D}" || target.trim() == "\u{300C}" {
        target = text.to_string();
    }
    if target == "\"" {
        target = text.to_string();
    }
    if target.is_empty() {
        target = text.to_string();
    }
    target = target.replace(['\u{300D}', '\u{300C}'], "");

    if target.contains("<SOS>") {
        target = text.to_string();
    }
    target = target.replace(['$', '.'], "");
    if target.starts_with('-') && target.len() > 1 {
        target = target[1..].to_string();
    }
    if target.ends_with('-') && target.len() > 1 {
        target = target[..target.len() - 1].to_string();
    }
    target = target.replace("--", "-");
    target = target.replace("--", "-");
    target = target.replace("<unk>", "");
    target = target.replace("<SOS>", "");
    target = target.replace("/100", "");
    target = target.replace("/r", "");
    target = target.replace([',', '\'', '~', '(', ')'], "");

    if target.contains('|') {
        target = target.split('|').next().unwrap_or("").trim().to_string();
    }

    target = target.replace(['_', '+'], "");
    if target == "door zogen" {
        target = text.to_string();
    }
    target = target.replace('-', "\u{2013}");
    if target.contains('\u{201C}') {
        target = text.to_string();
    }

    let chars: Vec<char> = target.chars().collect();
    if chars.len() >= 2
        && chars[chars.len() - 2] == '@'
        && (chars[chars.len() - 1].is_alphanumeric() || chars[chars.len() - 1] == '_')
    {
        target = chars[..chars.len() - 2].iter().collect::<String>();
    }

    target = target.trim().to_string();
    if target.is_empty() && !text.is_empty() {
        target = text.to_string();
    }
    if target.is_empty() {
        target = "x".to_string();
    }

    target
}

fn compute_features(
    original_upos: &UdPunctable<UniversalPos>,
    feats: &UdFeats<'_>,
    written: MorPos,
    ud: &UdWord,
    ctx: &MappingContext,
) -> FeatureRendering {
    // Every UPOS named, so a new one fails to compile here instead of falling
    // through to "no features".
    match original_upos {
        UdPunctable::Value(UniversalPos::Verb | UniversalPos::Aux) => {
            verb_features(feats, written, ud, ctx)
        }
        UdPunctable::Value(UniversalPos::Pron) => pron_features(feats, ud, ctx),
        UdPunctable::Value(UniversalPos::Det) => det_features(feats),
        UdPunctable::Value(UniversalPos::Adj) => adj_features(feats),
        UdPunctable::Value(UniversalPos::Noun | UniversalPos::Propn) => {
            noun_features(feats, ud, ctx)
        }
        UdPunctable::Value(
            UniversalPos::Adp
            | UniversalPos::Adv
            | UniversalPos::Cconj
            | UniversalPos::Intj
            | UniversalPos::Num
            | UniversalPos::Part
            | UniversalPos::Punct
            | UniversalPos::Sconj
            | UniversalPos::Sym
            | UniversalPos::X,
        )
        | UdPunctable::Punct(_) => Ok(RenderedFeatures::default()),
    }
}

/// Return `true` if the token text represents a known clitic for the given
/// language.
#[must_use]
pub fn is_clitic(text: &str, ctx: &MappingContext) -> bool {
    match lang2(&ctx.lang) {
        "en" => text == "n't" || text == "'s" || text == "'ve" || text == "'ll",
        "fr" => text.ends_with('\'') || text == "-ce" || text == "-être" || text == "-là",
        "it" => text.ends_with('\''),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The zero-prefix branch was DELETED (see `clean_lemma`'s own docs): a
    /// leading `0` is CHAT's omission marker, omissions never reach a `%mor`
    /// payload, and no `%mor` item in the data tree carries a zero-prefixed
    /// POS. This pins what the deletion means for a lemma that does arrive
    /// with one: it is cleaned like any other lemma, and no character of
    /// either the lemma or the text is dropped. The old branch returned
    /// `text[1..]`, so it would answer "ero" here.
    #[test]
    fn clean_lemma_keeps_a_leading_zero_intact() {
        assert_eq!(clean_lemma("0zero", "zero"), "0zero");
    }

    /// A model token for one of the two markers, as Stanza echoes it: text
    /// and lemma the marker, category `PUNCT`, attached to word `head`.
    fn marker_token(id: usize, text: &str, head: usize) -> UdWord {
        UdWord::try_from(crate::morphosyntax::UdWordAnalysis {
            id: crate::morphosyntax::UdId::Single(id),
            text: text.to_string(),
            lemma: text.to_string(),
            upos: UdPunctable::Value(UniversalPos::Punct),
            xpos: None,
            feats: None,
            head,
            deprel: "punct".to_string(),
            deps: None,
            misc: None,
        })
        .expect("a marker token carries nothing the admission refuses")
    }

    fn rendered(mor: &Mor) -> String {
        let mut out = String::new();
        mor.write_chat(&mut out).expect("a %mor item writes");
        out
    }

    /// The English mapping context the separator tests map under.
    fn english() -> MappingContext {
        MappingContext {
            lang: talkbank_model::model::LanguageCode::new("eng")
                .expect("valid test language code"),
        }
    }

    /// A model token for `text` tagged `SYM`, not `PUNCT`: what a model that
    /// did not recognise the mark as punctuation would echo.
    fn sym_row(text: &str) -> UdWord {
        let mut token = marker_token(1, text, 0);
        token.upos = UdPunctable::Value(UniversalPos::Sym);
        token
    }

    /// The two markers as the model echoes them, through the real mapping
    /// path: classified by their text, written `beg|beg` and `end|end`
    /// (decision B24), while a comma is not a marker and goes to the generic
    /// path. The model token is tagged `SYM`, not `PUNCT`, to show the
    /// written category does not come from the model's tag. That the item is
    /// the same in every language needs no assertion: `TagMarker::mor` takes
    /// no language.
    /// Guards: A model token whose text is the vocative marker is written `beg|beg` and one whose text is the tag marker `end|end`, whatever the model tagged it, and a comma token is not classified as a marker.
    /// Kind: wire
    /// Not a type: TagMarker closes the set of markers and fixes each one's item, but that the two typed letter sequences spell the CLAN items is only visible in the rendered bytes.
    /// State: none
    /// Concurrency: none
    #[test]
    fn tag_markers_are_written_beg_and_end() {
        let eng = english();
        let written = |text: &str| {
            rendered(&map_ud_word(&sym_row(text), &eng).expect("a tag marker is a %mor item"))
        };
        assert_eq!(written("\u{2021}"), "beg|beg");
        assert_eq!(written("\u{201E}"), "end|end");
        assert!(matches!(
            TagMarker::classify(&marker_token(1, ",", 0)),
            Classified::Lexical(_)
        ));
    }

    /// Guards: A sentence-final mark the model tagged as something other than punctuation is refused as a word, and a comma still maps to `cm|cm`.
    /// Kind: policy
    /// Not a type: The lemma is model output; which strings are sentence-final marks is a choice made at this edge.
    /// State: Authored UD rows tagged SYM, one per mark, and one comma.
    /// Concurrency: Pure function over local values.
    #[test]
    fn a_terminator_tagged_as_a_word_is_refused_and_a_comma_is_cm() {
        let ctx = english();
        for mark in [".", "!", "?"] {
            assert!(matches!(
                map_ud_word(&sym_row(mark), &ctx),
                Err(MappingError::TerminatorAsWord { lemma, .. }) if lemma == mark
            ));
        }
        let comma = map_ud_word(&sym_row(","), &ctx).expect("a comma is a %mor item");
        assert_eq!(rendered(&comma), "cm|cm");
    }

    /// Guards: Japanese lexical verbs, genuine auxiliaries, and the copula
    /// keep their observed analysis while a curated interjection still maps.
    /// Kind: transcript
    /// Not a type: Actual model rows can share a surface or substring while
    /// providing different lemmas and categories; the written MOR must reflect them.
    /// State: Authored UD rows pass through language routing and stem admission.
    /// Concurrency: Each case owns its input and shares only an immutable context.
    #[test]
    fn japanese_mor_uses_the_observed_lexeme_for_ambiguous_endings() {
        let ctx = MappingContext {
            lang: talkbank_model::model::LanguageCode::new("jpn").expect("Japanese"),
        };
        for (surface, lemma, tag, expected) in [
            ("くれるの", "くれる", "VERB", "verb|くれる"),
            ("れる", "れる", "AUX", "aux|れる"),
            ("られる", "られる", "AUX", "aux|られる"),
            ("だ", "だ", "AUX", "aux|だ"),
            ("だった", "だ", "AUX", "aux|だ"),
            ("だ", "た", "AUX", "aux|た"),
            ("だり", "だり", "AUX", "aux|たり"),
            ("犬", "犬", "NOUN", "noun|犬"),
            ("はい", "はい", "NOUN", "intj|はい"),
            ("で", "で", "SCONJ", "sconj|で"),
        ] {
            let word: UdWord = serde_json::from_value(serde_json::json!({
                "id": 1, "text": surface, "lemma": lemma, "upos": tag,
                "head": 0, "deprel": "root"
            }))
            .expect("authored UD row");
            let written = map_ud_word(&word, &ctx).expect("admitted Japanese MOR");
            assert_eq!(rendered(&written), expected, "{surface} / {lemma} / {tag}");
        }
    }

    /// RED FIRST: the generic word path wrote `punct|„` itself from the
    /// model's lemma, so the marker's spelling lived in the same code as
    /// every word's. The generic path now takes a `Lexical`, which only the
    /// classifier mints for a model token, so it cannot be given a marker:
    /// `map_ud_mor_word(&marker_token(..), &ctx)` no longer compiles. The
    /// one place a marker can still arrive is as a component of a multi-word
    /// token, and that is refused there, by name.
    #[test]
    fn a_tag_marker_cannot_be_a_clitic() {
        use crate::morphosyntax::assemble_mors;
        let ctx = MappingContext {
            lang: talkbank_model::model::LanguageCode::new("eng")
                .expect("valid test language code"),
        };
        let main = UdWord::try_from(crate::morphosyntax::UdWordAnalysis {
            id: crate::morphosyntax::UdId::Single(1),
            text: "hello".to_string(),
            lemma: "hello".to_string(),
            upos: UdPunctable::Value(UniversalPos::Intj),
            xpos: None,
            feats: None,
            head: 0,
            deprel: "root".to_string(),
            deps: None,
            misc: None,
        })
        .expect("test analysis is admitted");
        let refused = assemble_mors(&[main, marker_token(2, "\u{201E}", 1)], &ctx);
        assert!(
            matches!(
                refused,
                Err(MappingError::TagMarkerAsClitic {
                    marker: TagMarker::Tag
                })
            ),
            "{refused:?}"
        );
    }

    #[test]
    fn clean_lemma_falls_back_from_empty_to_text() {
        let lemma = clean_lemma("'", "Claus'");
        assert_eq!(lemma, "Claus'");
    }

    #[test]
    fn is_clitic_dispatches_by_language() {
        let en = MappingContext {
            lang: talkbank_model::model::LanguageCode::new("eng")
                .expect("valid test language code"),
        };
        let fr = MappingContext {
            lang: talkbank_model::model::LanguageCode::new("fra")
                .expect("valid test language code"),
        };
        assert!(is_clitic("n't", &en));
        assert!(is_clitic("l'", &fr));
        assert!(!is_clitic("hello", &en));
    }
}
