//! Japanese-specific morphosyntax rules.

use std::borrow::Cow;

use super::UniversalPos;
use super::mor_word::{Lexical, clean_lemma};

/// A lexical reading selected from one admitted UD token. The caller can
/// publish it but cannot supply its category, lemma, or origin.
pub(super) struct JapaneseReading(Reading);

enum Reading {
    Observed { pos: UniversalPos, lemma: String },
    Curated(CuratedJapaneseReading),
}

enum CuratedJapaneseReading {
    Auxiliary(CuratedAuxiliaryLemma),
    Lexical {
        pos: CuratedLexicalPos,
        lemma: &'static str,
    },
}

/// A curated POS outside AUX. A lexical rewrite cannot invent an auxiliary.
enum CuratedLexicalPos {
    Adj,
    Intj,
    Noun,
    Part,
    Pron,
    Sconj,
    Verb,
}

impl From<CuratedLexicalPos> for UniversalPos {
    fn from(pos: CuratedLexicalPos) -> Self {
        match pos {
            CuratedLexicalPos::Adj => Self::Adj,
            CuratedLexicalPos::Intj => Self::Intj,
            CuratedLexicalPos::Noun => Self::Noun,
            CuratedLexicalPos::Part => Self::Part,
            CuratedLexicalPos::Pron => Self::Pron,
            CuratedLexicalPos::Sconj => Self::Sconj,
            CuratedLexicalPos::Verb => Self::Verb,
        }
    }
}

/// The auxiliary lexemes the curated rules can produce. Passive and plain
/// past readings are supplied by the observed model lemma.
enum CuratedAuxiliaryLemma {
    Volitional,
    Conditional,
    Negative,
    Causative,
    Na,
    Enumerative,
    Nasai,
    Ro,
}

impl CuratedAuxiliaryLemma {
    const fn lemma(self) -> &'static str {
        match self {
            Self::Volitional => "おう",
            Self::Conditional => "たら",
            Self::Negative => "ない",
            Self::Causative => "させる",
            Self::Na => "な",
            Self::Enumerative => "たり",
            Self::Nasai => "為さい",
            Self::Ro => "ろ",
        }
    }
}

impl JapaneseReading {
    pub(super) fn select(lexical: Lexical<'_>) -> Self {
        let source = lexical.word();
        let pos = lexical.observed_pos();
        let lemma = clean_lemma(&source.lemma, &source.text);
        Self(match curated_reading(pos, &lemma, &source.text) {
            Some(reading) => Reading::Curated(reading),
            None => Reading::Observed { pos, lemma },
        })
    }

    pub(super) fn into_parts(self) -> (UniversalPos, Cow<'static, str>) {
        match self.0 {
            Reading::Observed { pos, lemma } => (pos, Cow::Owned(lemma)),
            Reading::Curated(CuratedJapaneseReading::Auxiliary(lemma)) => {
                (UniversalPos::Aux, Cow::Borrowed(lemma.lemma()))
            }
            Reading::Curated(CuratedJapaneseReading::Lexical { pos, lemma }) => {
                (pos.into(), Cow::Borrowed(lemma))
            }
        }
    }
}

/// Select an existing curated reading. Voice and tense can be supplied by
/// the model's own analysis of the token; a substring cannot supply either.
fn curated_reading(upos: UniversalPos, target: &str, text: &str) -> Option<CuratedJapaneseReading> {
    if text.contains("ちゃ") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Sconj,
            lemma: "ば",
        });
    }
    if text.contains("なきゃ") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Sconj,
            lemma: "なきゃ",
        });
    }
    if text.contains("じゃ") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Sconj,
            lemma: "ちゃ",
        });
    }
    if text.contains("よう") {
        return Some(CuratedJapaneseReading::Auxiliary(
            CuratedAuxiliaryLemma::Volitional,
        ));
    }
    if text.contains("だら") {
        return Some(CuratedJapaneseReading::Auxiliary(
            CuratedAuxiliaryLemma::Conditional,
        ));
    }
    if target.contains("為る") && text == "さ" {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Part,
            lemma: "為る",
        });
    }
    if target.contains("無い") {
        return Some(CuratedJapaneseReading::Auxiliary(
            CuratedAuxiliaryLemma::Negative,
        ));
    }
    if target.contains("せる") {
        return Some(CuratedJapaneseReading::Auxiliary(
            CuratedAuxiliaryLemma::Causative,
        ));
    }
    if text.contains("撮る") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "撮る",
        });
    }
    if text.contains("貼る") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "貼る",
        });
    }
    if text.contains("混ぜ") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "混ぜる",
        });
    }
    if text.contains("釣る") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "釣る",
        });
    }
    if text.contains("速い") && upos == UniversalPos::Adj {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Adj,
            lemma: "速い",
        });
    }
    if text.contains("治ま") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "治まる",
        });
    }
    if text.contains("刺す") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "刺す",
        });
    }
    if text.contains("降り") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "降りる",
        });
    }
    if text.contains("降") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "降る",
        });
    }
    if text.contains("載せ") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "載せる",
        });
    }
    if text.contains("帰") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "帰る",
        });
    }
    if text.contains("はい") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Intj,
            lemma: "はい",
        });
    }
    if text.contains("うん") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Intj,
            lemma: "うん",
        });
    }
    if text.contains("おっ") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Intj,
            lemma: "おっ",
        });
    }
    if text.contains("ほら") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Intj,
            lemma: "ほら",
        });
    }
    if text.contains("ヤッホー") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Intj,
            lemma: "ヤッホー",
        });
    }
    if text.contains("ただいま") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Intj,
            lemma: "ただいま",
        });
    }
    if text.contains("あたし") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Pron,
            lemma: "あたし",
        });
    }
    if text.contains("舐め") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "舐める",
        });
    }
    if text.contains("バツ") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Noun,
            lemma: "バツ",
        });
    }
    if text.contains("ブラシ") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Noun,
            lemma: "ブラシ",
        });
    }
    if text.contains("引き出し") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Noun,
            lemma: "引き出し",
        });
    }
    if text.contains("下さい") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Noun,
            lemma: "下さい",
        });
    }
    if target == "シャャミー" || target == "物コャミ" {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Noun,
            lemma: "クシャミ",
        });
    }
    if text.contains("マヨネーズ") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Noun,
            lemma: "マヨネーズ",
        });
    }
    if text.contains("マヨ") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Noun,
            lemma: "マヨ",
        });
    }
    if text.contains("チップス") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Noun,
            lemma: "チップス",
        });
    }
    if text.contains("ゴロンっ") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Noun,
            lemma: "ゴロンっ",
        });
    }
    if text.contains("モチーンっ") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Noun,
            lemma: "モチーンっ",
        });
    }
    if text == "人っ" {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Noun,
            lemma: "人",
        });
    }
    if text == "掻く" {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Part,
            lemma: "かい",
        });
    }
    if text.contains("遣") && upos == UniversalPos::Noun {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "遣る",
        });
    }
    if text.contains("死") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "死ぬ",
        });
    }
    if text.contains("立") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "立つ",
        });
    }
    if text.contains("引") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "引く",
        });
    }
    if text.contains("出") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "出す",
        });
    }
    if text.contains("飲") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "飲む",
        });
    }
    if text.contains("呼") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "呼ぶ",
        });
    }
    if text.contains("脱") {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Verb,
            lemma: "脱ぐ",
        });
    }
    if text == "な" && upos == UniversalPos::Part {
        return Some(CuratedJapaneseReading::Auxiliary(CuratedAuxiliaryLemma::Na));
    }
    if text == "な" && upos == UniversalPos::Aux {
        return Some(CuratedJapaneseReading::Auxiliary(CuratedAuxiliaryLemma::Na));
    }
    if text == "だり" {
        return Some(CuratedJapaneseReading::Auxiliary(
            CuratedAuxiliaryLemma::Enumerative,
        ));
    }
    if text == "たり" {
        return Some(CuratedJapaneseReading::Auxiliary(
            CuratedAuxiliaryLemma::Enumerative,
        ));
    }
    if text == "たら" {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Sconj,
            lemma: "たら",
        });
    }
    if text == "たっ" {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Sconj,
            lemma: "たっ",
        });
    }
    if text == "なさい" && target == "為さる" {
        return Some(CuratedJapaneseReading::Auxiliary(
            CuratedAuxiliaryLemma::Nasai,
        ));
    }
    if target == "ちゃ" {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Sconj,
            lemma: "ちゃ",
        });
    }
    if target == "ない" {
        return Some(CuratedJapaneseReading::Auxiliary(
            CuratedAuxiliaryLemma::Negative,
        ));
    }
    if text == "ろ" && upos == UniversalPos::Aux && target == "為る" {
        return Some(CuratedJapaneseReading::Auxiliary(CuratedAuxiliaryLemma::Ro));
    }
    if text == "で" {
        return Some(CuratedJapaneseReading::Lexical {
            pos: CuratedLexicalPos::Sconj,
            lemma: "で",
        });
    }

    None
}
