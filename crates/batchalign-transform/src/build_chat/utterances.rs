use super::BuildChatError;
use talkbank_model::Location;
use talkbank_model::model::{
    BracketedContent, BracketedItem, ComTier, CommentContent, DependentTier, Header, LanguageCode,
    Line, NonEmptyVec, Retrace, RetraceContent, RetraceKind, Separator, Utterance,
    UtteranceContent, UtteranceLanguageWrite, Word,
};
use talkbank_parser::TreeSitterParser;

use crate::asr_postprocess;

use super::{
    DescribedTiming, EmittedWordAncestry, SynthesizedEnd, TranscriptDescription, UtteranceBody,
    WordDesc,
};

/// The built utterance lines, with every one whose terminator the
/// description's producer synthesized.
pub(super) struct BuiltUtterances {
    pub(super) lines: Vec<Line>,
    pub(super) synthesized_ends: Vec<SynthesizedEnd>,
    pub(super) ancestry: EmittedWordAncestry,
}

pub(super) fn build_utterance_lines(
    desc: &TranscriptDescription,
    parser: &TreeSitterParser,
) -> Result<BuiltUtterances, BuildChatError> {
    let primary_lang = desc.langs.primary();
    let mut lines = Vec::with_capacity(desc.utterances.len());
    let mut synthesized_ends = Vec::new();
    let mut ancestry = EmittedWordAncestry::default();

    for (described, utterance) in desc.utterances.iter().enumerate() {
        // Every record the utterance carries (lost tokens, kept seam copies),
        // rendered once: it is written on the line, or in the line's place.
        let comments = utterance.comment_texts();
        let built: Vec<Line> = match &utterance.body {
            UtteranceBody::Text { text, timing } => build_text_utterance(
                parser,
                utterance.speaker.as_str(),
                text,
                *timing,
                primary_lang,
            )?
            .into_iter()
            .collect(),
            // Nothing survived to write a main tier from, and CHAT refuses an
            // empty one; what the utterance lost stands where it would have
            // been, as comments, so the reader finds the gap in order.
            UtteranceBody::Words { words, .. } if words.is_empty() && !comments.is_empty() => {
                unwritten_utterance_comments(utterance.speaker.as_str(), &comments)?
            }
            UtteranceBody::Words { words, end } => {
                // Admit every comment as a `%com` tier before building the
                // line, so a refused one is this file's error, not a panic.
                let com_tiers = comments
                    .iter()
                    .map(|comment| {
                        ComTier::from_text(Location::Unlocated, comment.clone()).map_err(|reason| {
                            BuildChatError::UnwritableComment {
                                comment: comment.clone(),
                                reason,
                            }
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let mut sources = UtteranceWordRecorder {
                    speaker: utterance.speaker.source(),
                    output: &mut ancestry,
                };
                let built = build_word_utterance(
                    utterance.speaker.as_str(),
                    words,
                    end,
                    desc.write_wor,
                    com_tiers,
                    &mut sources,
                );
                match built {
                    Some(mut built) => {
                        if let Some(code) = &utterance.lang {
                            let language = desc.langs.declared().member(code).ok_or_else(|| {
                                BuildChatError::UndeclaredUtteranceLanguage {
                                    utterance: described + 1,
                                    speaker: utterance.speaker.as_str().to_owned(),
                                    code: code.clone(),
                                }
                            })?;
                            // Chatter's one writer takes the membership
                            // proof: another language becomes `[- code]`,
                            // and the primary gets no precode (E780). Either
                            // outcome leaves the utterance in that language.
                            let _written: UtteranceLanguageWrite = built
                                .edit_tiers()
                                .main
                                .content
                                .set_utterance_language(language);
                        }
                        if let asr_postprocess::UtteranceEnd::Synthesized(_) = end {
                            // Its position among the lines written, which is
                            // what a reader of the CHAT file counts.
                            synthesized_ends.push(SynthesizedEnd {
                                utterance: lines.len() + 1,
                                speaker: utterance.speaker.as_str().to_owned(),
                            });
                        }
                        vec![Line::utterance(built)]
                    }
                    None => Vec::new(),
                }
            }
        };
        lines.extend(built);
    }

    Ok(BuiltUtterances {
        lines,
        synthesized_ends,
        ancestry,
    })
}

/// If `text` is a tag-marker separator (comma, tag marker, vocative marker),
/// return the corresponding [`Separator`] model type. Otherwise return `None`.
#[must_use]
pub fn tag_marker_separator(text: &str) -> Option<Separator> {
    match text {
        "," => Some(Separator::Comma {
            location: Location::Unlocated,
        }),
        "\u{201E}" => Some(Separator::Tag {
            location: Location::Unlocated,
        }),
        "\u{2021}" => Some(Separator::Vocative {
            location: Location::Unlocated,
        }),
        _ => None,
    }
}

/// Build a text-level utterance by parsing through tree-sitter.
///
/// This path constructs a minimal valid CHAT document around the input text
/// and parses it with `parse_strict()`. The mini-document hack is necessary
/// because tree-sitter requires complete document context (headers, `@Begin`,
/// `@End`) to parse a single utterance correctly.
///
/// **Callers:** This function is used by the `UtteranceDesc.text` API path
/// when a caller provides a pre-formatted CHAT utterance string instead of
/// word-level tokens. It has zero production callers in the current codebase
/// (the ASR pipeline always uses word-level `WordDesc` tokens), but it
/// preserves the JSON API contract for external callers who construct
/// `TranscriptDescription` directly. The `PyO3` bridge tests exercise this path.
fn build_text_utterance(
    parser: &TreeSitterParser,
    speaker: &str,
    text: &str,
    timing: DescribedTiming,
    primary_lang: &LanguageCode,
) -> Result<Option<Line>, BuildChatError> {
    let text = text.trim();
    if text.is_empty() {
        return Ok(None);
    }

    // Only a positive interval is written; the parser then admits it.
    let bullet_str = match timing {
        DescribedTiming::Positive(interval) => {
            format!(" \x15{}_{}\x15", interval.start_ms(), interval.end_ms())
        }
        DescribedTiming::Untimed(_) => String::new(),
    };

    // The transcript's own primary language, parsed where the description was
    // built: the mini-document states the language the caller declared,
    // never an invented one.
    let lang_code = primary_lang.as_str();
    let mini_chat = format!(
        "@UTF8\n@Begin\n@Languages:\t{lang}\n@Participants:\t{speaker} Participant Participant\n\
         @ID:\t{lang}|corpus_name|{speaker}|||||Participant|||\n*{speaker}:\t{text}{bullet}\n@End\n",
        lang = lang_code,
        speaker = speaker,
        text = text,
        bullet = bullet_str,
    );

    let parsed = crate::parse::parse_strict(parser, &mini_chat).map_err(|error| {
        BuildChatError::Utterance {
            speaker: speaker.to_string(),
            message: error.to_string(),
        }
    })?;

    for parsed_line in parsed.into_lines() {
        if let Line::Utterance(utterance) = parsed_line {
            return Ok(Some(Line::Utterance(utterance)));
        }
    }

    Ok(None)
}

/// The span an utterance's timed words cover so far: none, or the positive
/// interval covering every one of them. Absence is the only "untimed" state,
/// so there is no separate has-timing flag to keep in step with it.
#[derive(Debug, Clone, Copy, Default)]
struct UtteranceSpan(Option<asr_postprocess::PositiveInterval>);

impl UtteranceSpan {
    /// Extend the span over one timed word.
    fn cover(&mut self, word: asr_postprocess::PositiveInterval) {
        self.0 = Some(match self.0 {
            Some(span) => span.covering(word),
            None => word,
        });
    }
}

/// One utterance's selected speaker follows its surviving words into the
/// output ledger, even when a word has no prepared lexical contributor.
struct UtteranceWordRecorder<'a> {
    speaker: Option<asr_postprocess::SpeakerIndex>,
    output: &'a mut EmittedWordAncestry,
}

impl UtteranceWordRecorder<'_> {
    fn record(&mut self, word: &mut Word, desc: &WordDesc) {
        if self.speaker.is_some() || !desc.ancestry.sources().is_empty() {
            let output = &mut self.output.0;
            word.word_id = Some(format!("ba3-transcribe:{}", output.len()).into());
            output.push(super::EmittedWordSource {
                tokens: desc.ancestry.clone(),
                speaker: self.speaker,
            });
        }
    }
}

/// A parsed word with its inline bullet timing, updating utterance-level
/// timing bookkeeping.
fn timed_word(
    word: &Word,
    desc: &WordDesc,
    span: &mut UtteranceSpan,
    sources: &mut UtteranceWordRecorder<'_>,
) -> Word {
    let mut word = word.clone();
    sources.record(&mut word, desc);
    if let Some(interval) = desc.timing.positive() {
        word.inline_bullet = Some(interval.bullet());
        span.cover(interval);
    }
    word
}

/// Build a word-level utterance from individual word tokens.
///
/// When `write_wor` is `true` and word-level timing is present, a `%wor`
/// dependent tier is generated. When `false`, the `%wor` tier is omitted
/// regardless of timing (BA2 default for transcribe).
///
/// Words marked with `WordKind::Retrace` are grouped into consecutive runs
/// and wrapped in proper CHAT retrace AST nodes:
/// - A single retrace word → one `[/]` annotated-word node (`word [/]`).
/// - A run of N > 1 Retrace words that are all the **same** word (unigram
///   run, e.g. `"a a a"` where the first two `a`s are marked Retrace) →
///   N separate `[/]` annotated-word nodes (`a [/] a [/]`…). In CHAT
///   convention the bracket form `<w1 w2> [/]` means a repeated *phrase*
///   (multi-word unit); a string of identical unigrams is semantically
///   N separate repetitions of the same word.
/// - A run of N > 1 Retrace words with differing text → one bracketed
///   annotated-group node (`<I want> [/] I want cookie`).
fn build_word_utterance(
    speaker: &str,
    words: &[WordDesc],
    end: &asr_postprocess::UtteranceEnd,
    write_wor: bool,
    comments: Vec<ComTier>,
    sources: &mut UtteranceWordRecorder<'_>,
) -> Option<Utterance> {
    let mut content: Vec<UtteranceContent> = Vec::new();
    let mut span = UtteranceSpan::default();

    // The description states how the utterance ends, as a field: the
    // terminator the recognizer observed, or the period a synthesized end is
    // written with. Every word is content.
    let terminator = end.terminator();

    let mut index = 0;
    while index < words.len() {
        let word = &words[index];
        match word.text.content() {
            asr_postprocess::ChatWordContent::Separator(separator) => {
                content.push(UtteranceContent::Separator(separator.clone()));
                index += 1;
            }
            asr_postprocess::ChatWordContent::Word(first)
                if word.kind == asr_postprocess::WordKind::Retrace =>
            {
                let first = timed_word(first, word, &mut span, sources);
                index = push_retrace_run(first, words, index + 1, &mut content, &mut span, sources);
            }
            asr_postprocess::ChatWordContent::Word(parsed) => {
                content.push(UtteranceContent::Word(Box::new(timed_word(
                    parsed, word, &mut span, sources,
                ))));
                index += 1;
            }
        }
    }

    if content.is_empty() {
        return None;
    }

    let mut main = talkbank_model::model::MainTier::new(
        talkbank_model::model::MainTierLocations::UNLOCATED,
        speaker,
        content,
        terminator,
    );
    // The utterance bullet covers every timed word: positive by construction.
    if let UtteranceSpan(Some(interval)) = span {
        main = main.with_bullet(interval.bullet());
    }

    let mut utterance = Utterance::new(main);
    if write_wor && span.0.is_some() {
        let wor_tier = utterance.main.generate_wor_tier();
        utterance
            .edit_tiers()
            .dependent_tiers
            .push(DependentTier::Wor(wor_tier).into());
    }
    // One `%com` per record the utterance carries (a token it lost, a window
    // seam whose copy it keeps), each rendered by the record itself, so the
    // file says what the log said and where.
    for comment in comments {
        utterance
            .edit_tiers()
            .dependent_tiers
            .push(DependentTier::Com(comment).into());
    }

    Some(utterance)
}

/// The comments that stand in for an utterance that kept no word: one
/// `@Comment` per record, prefixed with the speaker the line would have had,
/// since a header line names none.
fn unwritten_utterance_comments(
    speaker: &str,
    comments: &[String],
) -> Result<Vec<Line>, BuildChatError> {
    comments
        .iter()
        .map(|comment| {
            let content = CommentContent::try_from_text(format!("{speaker}: {comment}"))
                .map_err(|_| BuildChatError::BlankComment)?;
            Ok(Line::header(
                Location::Unlocated,
                Header::Comment { content },
            ))
        })
        .collect()
}

/// Push the run of retrace words that begins with `first` and continues
/// from `rest_index` (a separator ends the run: it is not a word, so it
/// cannot be retraced) and return the index after it. The caller has already
/// timed `first`, so the run is nonempty by construction.
fn push_retrace_run(
    first: Word,
    words: &[WordDesc],
    rest_index: usize,
    content: &mut Vec<UtteranceContent>,
    span: &mut UtteranceSpan,
    sources: &mut UtteranceWordRecorder<'_>,
) -> usize {
    let mut rest: Vec<Word> = Vec::new();
    let mut end_index = rest_index;
    while let Some(retrace_word) = words.get(end_index)
        && retrace_word.kind == asr_postprocess::WordKind::Retrace
        && let asr_postprocess::ChatWordContent::Word(word) = retrace_word.text.content()
    {
        rest.push(timed_word(word, retrace_word, span, sources));
        end_index += 1;
    }

    push_retrace_content(NonEmptyVec::new(first, rest), content);
    end_index
}

/// Push one retrace run: a run of one word, or of the same word repeated,
/// becomes one `word [/]` per word; a run of differing words becomes one
/// `<w1 w2> [/]` group.
fn push_retrace_content(parsed: NonEmptyVec<Word>, content: &mut Vec<UtteranceContent>) {
    let first_text = parsed.first().cleaned_text();
    let single_word_repeated = parsed
        .rest()
        .iter()
        .all(|word| word.cleaned_text().eq_ignore_ascii_case(first_text));

    let push = |content: &mut Vec<UtteranceContent>, retraced: RetraceContent| {
        let retrace = Retrace::new(
            Location::Unlocated,
            Location::Unlocated,
            retraced,
            RetraceKind::Repetition,
        );
        content.push(UtteranceContent::Retrace(Box::new(retrace)));
    };

    if single_word_repeated {
        for word in parsed {
            push(
                content,
                RetraceContent::Single(BracketedItem::Word(Box::new(word))),
            );
        }
    } else {
        let items = parsed.map(|word| BracketedItem::Word(Box::new(word)));
        push(content, RetraceContent::Group(BracketedContent::new(items)));
    }
}
