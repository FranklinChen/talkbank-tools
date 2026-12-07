use super::compounds::{CompoundPiece, compound_pieces};
use super::han_script::{HanScriptNormalization, NormalizationChangedLength};
use super::numeric_review::{ReviewPolicy, ReviewedElement};
use super::{
    AsrElement, AsrNormalizedText, AsrPipelineSnapshot, AsrPreparationRevision, AsrTextLanguage,
    AsrWord, PreparedTokenAncestry, RecognitionReviews, ResponseTokenOrdinal, UnwritableEndMark,
    WordKind, WordTiming, cleanup, num2text,
};

/// The marked response positions that fall in one flat-conversion monologue.
#[derive(Default)]
pub(super) struct MonologueResponseTokens<'a> {
    pub(super) start: usize,
    pub(super) tokens: &'a [ResponseTokenOrdinal],
}

impl MonologueResponseTokens<'_> {
    fn take_through(&mut self, source_end: usize) -> PreparedTokenAncestry {
        if self.tokens.is_empty() {
            return PreparedTokenAncestry::default();
        }
        let end = self.start + source_end;
        let count = self.tokens.partition_point(|token| token.as_usize() < end);
        let (matched, remaining) = self.tokens.split_at(count);
        self.tokens = remaining;
        PreparedTokenAncestry::from_response_tokens(matched.into())
    }
}

struct SourceReview<'a> {
    policy: ReviewPolicy,
    monologue: usize,
    evidence: &'a mut RecognitionReviews,
}

/// One piece of the lexical source, before the scanner admits written words.
#[derive(Clone)]
enum LexicalInput {
    Word(AsrWord),
    /// An observed hyphen stops fragment attachment. Its text and time live
    /// in source evidence, and it owns no word or word timing.
    WithheldHyphen,
}

impl LexicalInput {
    fn normalization_unit(&self) -> &str {
        match self {
            Self::Word(word) => word.text.as_str(),
            Self::WithheldHyphen => "-",
        }
    }

    fn with_normalized_text(self, text: String) -> Self {
        match self {
            Self::Word(word) => Self::Word(AsrWord {
                text: AsrNormalizedText::new(text),
                ..word
            }),
            Self::WithheldHyphen => Self::WithheldHyphen,
        }
    }
}

/// The ordered source from which lexical words can be prepared. Punctuation
/// which only serves as a join barrier has no lexical representation.
#[derive(Clone)]
pub(super) struct LexicalSource(Vec<LexicalInput>);

impl LexicalSource {
    pub(super) fn words(&self) -> impl Iterator<Item = &AsrWord> {
        self.0.iter().filter_map(|piece| match piece {
            LexicalInput::Word(word) => Some(word),
            LexicalInput::WithheldHyphen => None,
        })
    }

    pub(super) fn words_mut(&mut self) -> impl Iterator<Item = &mut AsrWord> {
        self.0.iter_mut().filter_map(|piece| match piece {
            LexicalInput::Word(word) => Some(word),
            LexicalInput::WithheldHyphen => None,
        })
    }

    fn into_words(self) -> impl Iterator<Item = AsrWord> {
        self.0.into_iter().filter_map(|piece| match piece {
            LexicalInput::Word(word) => Some(word),
            LexicalInput::WithheldHyphen => None,
        })
    }

    fn trim_word_punctuation(&mut self) {
        self.0.retain_mut(|piece| match piece {
            LexicalInput::Word(word) => {
                trim_word_boundary(word, is_strippable_separator)
                    && trim_word_boundary(word, cleanup::is_boundary_quote)
            }
            LexicalInput::WithheldHyphen => true,
        });
    }
}

/// Stages 1-3: compound merging, timed word extraction with separator strip,
/// Han-script normalization, and multi-word token splitting.
///
/// Returns words ready for number expansion. The caller is responsible for
/// expanding numbers (either via the Rust fallback tables or Python IPC)
/// before passing the words to [`super::finalize_words_to_chunks`].
///
/// Fallible for one reason: Han-script normalization hands each word back its
/// own characters, and a conversion that changed the character count is refused
/// rather than re-cut (see [`super::han_script::AlignedNormalization`]).
pub fn prepare_words_pre_expansion<'a>(
    elements: &[AsrElement],
    language: impl Into<AsrTextLanguage<'a>>,
) -> Result<Vec<AsrWord>, NormalizationChangedLength> {
    prepare_words_pre_expansion_with_snapshot(elements, language, None)
}

/// Snapshot-aware variant of [`prepare_words_pre_expansion`].
///
/// When `snapshot` is `Some`, intermediate stage outputs
/// (`after_compound_merge`, `after_timing_extract`, `after_han_script_norm`,
/// `after_multiword_split`) are populated for downstream trace
/// rendering. When `None`, behavior is identical to the bare variant
/// at zero capture cost.
///
/// Callers who want stage 4 (number expansion) captured must record
/// it themselves: this function returns BEFORE expansion runs.
pub fn prepare_words_pre_expansion_with_snapshot<'a>(
    elements: &[AsrElement],
    language: impl Into<AsrTextLanguage<'a>>,
    snapshot: Option<&mut AsrPipelineSnapshot>,
) -> Result<Vec<AsrWord>, NormalizationChangedLength> {
    prepare_words_for_monologue(
        elements,
        language.into(),
        snapshot,
        AsrPreparationRevision::CURRENT,
        0,
        &mut RecognitionReviews::empty(),
        MonologueResponseTokens::default(),
    )
}

pub(super) fn prepare_words_for_monologue(
    elements: &[AsrElement],
    language: AsrTextLanguage<'_>,
    mut snapshot: Option<&mut AsrPipelineSnapshot>,
    revision: AsrPreparationRevision,
    monologue: usize,
    evidence: &mut RecognitionReviews,
    response: MonologueResponseTokens<'_>,
) -> Result<Vec<AsrWord>, NormalizationChangedLength> {
    let source = prepare_lexical_prefix(
        elements,
        language,
        snapshot.as_deref_mut(),
        Some(SourceReview {
            policy: ReviewPolicy::for_recognition(revision, language),
            monologue,
            evidence,
        }),
        response,
    )?;
    Ok(finish_lexical_source(source, language, snapshot, revision))
}

pub(super) fn prepare_lexical_source(
    elements: &[AsrElement],
    language: AsrTextLanguage<'_>,
    snapshot: Option<&mut AsrPipelineSnapshot>,
) -> Result<LexicalSource, NormalizationChangedLength> {
    prepare_lexical_prefix(
        elements,
        language,
        snapshot,
        None,
        MonologueResponseTokens::default(),
    )
}

fn prepare_lexical_prefix(
    elements: &[AsrElement],
    language: AsrTextLanguage<'_>,
    mut snapshot: Option<&mut AsrPipelineSnapshot>,
    mut review: Option<SourceReview<'_>>,
    mut response: MonologueResponseTokens<'_>,
) -> Result<LexicalSource, NormalizationChangedLength> {
    let lang = language.rules();
    let mut words = Vec::with_capacity(elements.len());
    if let Some(ref mut s) = snapshot {
        s.after_compound_merge.clear();
    }
    for piece in compound_pieces(elements) {
        if let Some(ref mut s) = snapshot {
            s.after_compound_merge.push(piece.snapshot_element());
        }
        let ancestry = response.take_through(piece.source_end());
        if let CompoundPiece::Original(original) = &piece
            && let Some(review) = review.as_mut()
            && let Some(reviewed) =
                review
                    .policy
                    .observe(original, review.monologue, review.evidence)
        {
            match reviewed {
                ReviewedElement::Number(number) => {
                    let (word, terminator) = number.into_words(piece.timing(), ancestry);
                    words.push(LexicalInput::Word(word));
                    words.extend(terminator.map(LexicalInput::Word));
                }
                ReviewedElement::WithholdHyphen => words.push(LexicalInput::WithheldHyphen),
            }
        } else if let Some(word) =
            extract_unreviewed_word(piece.surface(), lang, ancestry, || piece.timing())
        {
            words.push(LexicalInput::Word(word));
        }
    }

    let mut words = LexicalSource(words);
    if let Some(ref mut s) = snapshot {
        s.after_timing_extract = words.words().cloned().collect();
    }

    // Trim MOR separators, then stray boundary quotes, per word. Keep case
    // for downstream CHAT and keep every source-only join boundary in place.
    words.trim_word_punctuation();

    // Stage 2d: Han-script normalization, once over the whole monologue, for
    // the languages that have one (Cantonese and Taiwanese; see
    // `HanScriptNormalization::for_language`).
    //
    // It runs HERE, before stage 3, for two reasons. The split interpolates
    // timestamps across a token's characters, so it must see final text; and
    // running after the split would normalize one character at a time, which
    // is what used to lose every multi-character replacement.
    let words = match HanScriptNormalization::for_language(lang) {
        Some(normalization) => {
            let normalized = normalize_han_script_words(words, normalization)?;
            if let Some(ref mut s) = snapshot {
                s.after_han_script_norm = Some(normalized.words().cloned().collect());
            }
            normalized
        }
        None => words,
    };

    Ok(words)
}

pub(super) fn finish_lexical_source(
    source: LexicalSource,
    language: AsrTextLanguage<'_>,
    snapshot: Option<&mut AsrPipelineSnapshot>,
    revision: AsrPreparationRevision,
) -> Vec<AsrWord> {
    let lang = language.rules();
    // Stage 3: split multi-word tokens with timestamp interpolation
    let words = split_multiword_tokens_for(source, lang, revision);

    // Stage 3c: re-run boundary-quote strip AFTER Stage 3. Stage 3 splits
    // on whitespace and `.`/`?`/`!`/`,`, a single ASR element like
    // `Ross." said.` (period+quote glued, internal whitespace) splits
    // into `["Ross", ".", "\"", "said", "."]`. The standalone `"` part
    // bypassed Stage 2c (which ran before the split). Stripping again
    // here also catches symmetric `"hello` / `world"` shapes that
    // Stage 3 produces from `He said "hello world." said.`-style
    // multi-token ASR values.
    let words = cleanup::strip_boundary_quotes(words);

    // Stage 3b: split percent-suffix tokens (`80%` → `80`, `percent`).
    // `%` is the CHAT dep-tier sigil and cannot reach the main tier in
    // any language; this stage guarantees that property for every
    // downstream consumer, including the Python-routed number-expansion
    // path used by `transcribe`.
    let result = split_percent_suffix_words(words, language);

    // NOTE: CHAT-illegal character sanitization runs in
    // `finalize_utterances`, not here, because Stage 4 number
    // expansion rewrites tokens like `$12` → "twelve dollars", the
    // raw forms don't validate as CHAT words on their own.
    if let Some(s) = snapshot {
        s.after_multiword_split = result.clone();
    }
    result
}

/// Stage 2d: normalize one monologue's words as a single run.
///
/// One conversion per monologue, not one per word. The providers hand us one
/// word per Han character, and a two-character replacement (`真系` to `真係`)
/// cannot match inside a single character; normalizing the run and handing each
/// word back its own characters keeps both the replacement and the per-word
/// timing. [`super::han_script::AlignedNormalization`] owns that proof, so the only thing left
/// here is to put the characters back on the words they came from.
fn normalize_han_script_words(
    source: LexicalSource,
    normalization: HanScriptNormalization,
) -> Result<LexicalSource, NormalizationChangedLength> {
    let aligned = normalization.admit(source.0.iter().map(LexicalInput::normalization_unit))?;
    // The proof carries one replacement per supplied unit, in source order.
    Ok(LexicalSource(
        source
            .0
            .into_iter()
            .zip(aligned.into_units())
            .map(|(piece, text)| piece.with_normalized_text(text))
            .collect(),
    ))
}

/// Extract timed words from ASR elements, converting seconds to milliseconds.
///
/// Filters out pause markers (like `<pause>`) and blank values.
#[cfg(test)]
pub(super) fn extract_timed_words(elements: &[AsrElement]) -> Vec<AsrWord> {
    elements
        .iter()
        .filter_map(|element| {
            extract_unreviewed_word(
                element.value.as_str(),
                "",
                PreparedTokenAncestry::default(),
                || WordTiming::admit_positions_or_untimed(element.ts, element.end_ts),
            )
        })
        .collect()
}

fn extract_unreviewed_word(
    raw: &str,
    lang: &str,
    ancestry: PreparedTokenAncestry,
    timing: impl FnOnce() -> WordTiming,
) -> Option<AsrWord> {
    let value = raw.trim();
    if value.is_empty() || (value.starts_with('<') && value.ends_with('>')) {
        return None;
    }
    // Match the whole raw spelling before the lexical scanner sees a period.
    let title = if lang == "eng" {
        cleanup::without_english_title_periods(raw)
    } else {
        None
    };
    let text = title.unwrap_or_else(|| value.to_owned());
    let (start_ms, end_ms) = timing().into_optional_millis();
    Some(AsrWord {
        ancestry,
        ..AsrWord::new(text, start_ms, end_ms)
    })
}

/// Strip `MOR_PUNCT` separators from the boundaries of each word token, and
/// drop words that become empty after stripping.
///
/// `ENDING_PUNCT` (`.` `?` `!` etc.) is **not** stripped, retokenize needs
/// them for sentence boundary detection. Only `MOR_PUNCT` (comma, tag `„`,
/// vocative `‡`) and RTL separators (`،` `؛`) are removed.
///
/// Case is preserved: uppercase tokens from the ASR provider (pronoun
/// "I", proper nouns like "Sarah" / "Cincinnati", sentence-initial
/// capitals) survive unchanged. Downstream components that need
/// case-insensitive comparison (disfluency lookup, retrace detection)
/// lowercase at comparison time.
const fn is_strippable_separator(c: char) -> bool {
    matches!(
        c,
        ',' | talkbank_model::chars::TAG_MARKER
            | talkbank_model::chars::VOCATIVE_MARKER
            | '\u{060C}' // ARABIC COMMA
            | '\u{061B}' // ARABIC SEMICOLON
    )
}

/// Trim characters matching `is_strip` from the boundaries of each word, and
/// drop any word whose text becomes empty.
///
/// Shared primitive behind every boundary-trim pass in
/// `prepare_words_pre_expansion` (Stage 2b separators, Stage 2c boundary
/// quotes). The text payload is rewritten only when trimming actually
/// changed the string, keeping the common no-op path allocation-free.
pub(super) fn trim_word_boundaries(
    words: Vec<AsrWord>,
    is_strip: impl Fn(char) -> bool,
) -> Vec<AsrWord> {
    words
        .into_iter()
        .filter_map(|mut word| trim_word_boundary(&mut word, &is_strip).then_some(word))
        .collect()
}

fn trim_word_boundary(word: &mut AsrWord, is_strip: impl Fn(char) -> bool) -> bool {
    if word.kind == WordKind::UnresolvedNumeric {
        return true;
    }
    let stripped = word.text.as_str().trim_matches(is_strip);
    if stripped.is_empty() {
        return false;
    }
    if stripped.len() != word.text.as_str().len() {
        word.text = AsrNormalizedText::new(stripped);
    }
    true
}

/// Split tokens containing spaces into multiple words with interpolated timestamps.
///
/// Also handles hyphen-prefixed words by joining them with the previous word.
#[cfg(test)]
pub(super) fn split_multiword_tokens(words: Vec<AsrWord>, lang: &str) -> Vec<AsrWord> {
    let source = LexicalSource(words.into_iter().map(LexicalInput::Word).collect());
    split_multiword_tokens_for(source, lang, AsrPreparationRevision::CURRENT)
}

fn split_multiword_tokens_for(
    source: LexicalSource,
    lang: &str,
    revision: AsrPreparationRevision,
) -> Vec<AsrWord> {
    match revision {
        AsrPreparationRevision::BeforeUnicodeEllipsis | AsrPreparationRevision::TypedEllipsisV1 => {
            split_with_historical_hyphens(source.into_words(), lang, revision)
        }
        AsrPreparationRevision::LexicalHyphensV2
        | AsrPreparationRevision::NumericObservationsV3
        | AsrPreparationRevision::QuotedSentenceEndV4
        | AsrPreparationRevision::StandaloneHyphenV5 => {
            join_lexical_fragments(source, lang, revision)
        }
    }
}

/// Reproduce archived prepared words under the revision that created them.
fn split_with_historical_hyphens(
    words: impl Iterator<Item = AsrWord>,
    lang: &str,
    revision: AsrPreparationRevision,
) -> Vec<AsrWord> {
    let mut result: Vec<AsrWord> = Vec::new();
    for word in words {
        if word.text.starts_with('-')
            && let Some(previous) = result.last_mut()
        {
            previous.text.push_str(word.text.as_str());
            previous.end_ms = word.end_ms;
            previous.ancestry.append_lexical_source(&word.ancestry);
        } else {
            result.extend(
                split_chunk_word(word, lang, revision)
                    .into_iter()
                    .map(TimedSplitPiece::into_word),
            );
        }
    }
    result
}

/// Only an ordinary lexical piece may serve as the left side of a join.
struct LexicalPredecessor(AsrWord);

impl LexicalPredecessor {
    fn admit(word: AsrWord) -> Result<Self, AsrWord> {
        let surface = word.text.as_str();
        if surface.starts_with(char::is_alphabetic) && surface.ends_with(char::is_alphabetic) {
            Ok(Self(word))
        } else {
            Err(word)
        }
    }
}

/// A source spelling with a leading hyphen and phonological material.
struct LeadingHyphen(AsrWord);

impl LeadingHyphen {
    fn admit(word: AsrWord) -> Result<Self, AsrWord> {
        if word
            .text
            .as_str()
            .strip_prefix('-')
            .is_some_and(|tail| tail.starts_with(char::is_alphabetic))
        {
            Ok(Self(word))
        } else {
            Err(word)
        }
    }

    fn attach_to(self, predecessor: &mut LexicalPredecessor) -> Result<(), Self> {
        match (predecessor.0.timed_interval(), self.0.timed_interval()) {
            (Some(left), Some(right))
                if left.end_millis() == right.start_millis()
                    && self.0.text.as_str().ends_with(char::is_alphabetic) =>
            {
                predecessor.0.text.push_str(self.0.text.as_str());
                predecessor.0.end_ms = self.0.end_ms;
                predecessor
                    .0
                    .ancestry
                    .append_lexical_source(&self.0.ancestry);
                Ok(())
            }
            _ => Err(self),
        }
    }

    fn into_fragment(self) -> AsrWord {
        let mut word = self.0;
        // This spelling preserves the provider's fragment without treating
        // it as a complete lexical word or moving its time to a neighbour.
        word.text = AsrNormalizedText::new(format!("&+{}", &word.text.as_str()[1..]));
        word
    }
}

fn join_lexical_fragments(
    source: LexicalSource,
    lang: &str,
    revision: AsrPreparationRevision,
) -> Vec<AsrWord> {
    let mut join = LexicalJoin::default();
    for input in source.0 {
        match input {
            LexicalInput::Word(word) => {
                for piece in split_chunk_word(word, lang, revision) {
                    join.accept(piece);
                }
            }
            LexicalInput::WithheldHyphen => join.close_predecessor(),
        }
    }
    join.finish()
}

#[derive(Default)]
struct LexicalJoin {
    words: Vec<AsrWord>,
    predecessor: Option<LexicalPredecessor>,
}

impl LexicalJoin {
    fn close_predecessor(&mut self) {
        self.words
            .extend(self.predecessor.take().map(|word| word.0));
    }

    fn accept(&mut self, piece: TimedSplitPiece) {
        match piece {
            TimedSplitPiece::Boundary(mark) => {
                self.close_predecessor();
                self.words.push(mark);
            }
            TimedSplitPiece::Lexical(word) => match LeadingHyphen::admit(word) {
                Ok(fragment) => {
                    let unjoined = match self.predecessor.as_mut() {
                        Some(previous) => fragment.attach_to(previous).err(),
                        None => Some(fragment),
                    };
                    if let Some(fragment) = unjoined {
                        self.close_predecessor();
                        self.words.push(fragment.into_fragment());
                    }
                }
                Err(word) => {
                    self.close_predecessor();
                    match LexicalPredecessor::admit(word) {
                        Ok(candidate) => self.predecessor = Some(candidate),
                        Err(nonlexical) => self.words.push(nonlexical),
                    }
                }
            },
        }
    }

    fn finish(mut self) -> Vec<AsrWord> {
        self.close_predecessor();
        self.words
    }
}

/// Lexical pieces share the input word's clock. Marks carry no lexical time.
enum SplitPiece {
    Word(String),
    Separator(&'static str),
    UnwritableEnd(UnwritableEndMark),
}

/// The final ASCII apostrophe after a sentence mark in the same lexical
/// element. This has no conversion to a lexical piece.
enum QuotedSentenceEnd {
    Period,
    Question,
    Exclamation,
}

impl QuotedSentenceEnd {
    fn admit(remaining: &str, lexical_prefix: &str) -> Option<Self> {
        let ending = match remaining {
            ".'" => Self::Period,
            "?'" => Self::Question,
            "!'" => Self::Exclamation,
            _ => return None,
        };
        lexical_prefix
            .ends_with(char::is_alphabetic)
            .then_some(ending)
    }

    fn into_boundary(self) -> SplitPiece {
        SplitPiece::Separator(match self {
            Self::Period => ".",
            Self::Question => "?",
            Self::Exclamation => "!",
        })
    }
}

enum TimedSplitPiece {
    Lexical(AsrWord),
    Boundary(AsrWord),
}

impl TimedSplitPiece {
    fn into_word(self) -> AsrWord {
        match self {
            Self::Lexical(word) | Self::Boundary(word) => word,
        }
    }
}

fn split_chunk_word(
    word: AsrWord,
    lang: &str,
    revision: AsrPreparationRevision,
) -> Vec<TimedSplitPiece> {
    if word.kind == WordKind::UnresolvedNumeric {
        return vec![TimedSplitPiece::Lexical(word)];
    }
    let mut parts = Vec::new();
    let mut current = String::new();

    let flush_current = |parts: &mut Vec<SplitPiece>, current: &mut String| {
        if !current.is_empty() {
            parts.push(SplitPiece::Word(std::mem::take(current)));
        }
    };

    // Walk the token by string slices rather than bare chars, so a
    // multi-character unit can be taken whole. A Portuguese indicator ordinal
    // (`54.ª`) owns its abbreviation period: at a token start it is recognized
    // before the generic separator split below, which would otherwise turn
    // that period into a sentence terminator. A period after the ordinal
    // (`54.ª.`) is not part of it and still splits off as a terminator.
    let mut rest = word.text.as_str();
    while let Some(ch) = rest.chars().next() {
        if revision.admits_quoted_sentence_end()
            && let Some(end) = QuotedSentenceEnd::admit(rest, &current)
        {
            flush_current(&mut parts, &mut current);
            parts.push(end.into_boundary());
            break;
        }
        if current.is_empty()
            && let Some(ordinal) = super::ordinal_por::protected_ordinal_prefix(rest, lang)
        {
            parts.push(SplitPiece::Word(ordinal.to_owned()));
            rest = &rest[ordinal.len()..];
            continue;
        }
        // An explicit CHAT trailing-off mark is observed as a whole.
        if revision.preserves_ellipsis()
            && let Some(tail) = rest.strip_prefix("+...")
            && (tail.is_empty() || tail.starts_with(char::is_whitespace))
        {
            flush_current(&mut parts, &mut current);
            parts.push(SplitPiece::Separator("+..."));
            rest = tail;
            continue;
        }
        if let Some((mark, tail)) = UnwritableEndMark::split_leading(rest, revision) {
            flush_current(&mut parts, &mut current);
            parts.push(SplitPiece::UnwritableEnd(mark));
            rest = tail;
            continue;
        }
        rest = &rest[ch.len_utf8()..];

        if ch.is_whitespace() {
            flush_current(&mut parts, &mut current);
            continue;
        }

        if let Some(separator) = normalized_split_separator(ch) {
            flush_current(&mut parts, &mut current);
            if let Some(text) = separator {
                parts.push(SplitPiece::Separator(text));
            }
            continue;
        }

        current.push(ch);
    }
    flush_current(&mut parts, &mut current);

    let mut expanded_parts = Vec::with_capacity(parts.len());
    for part in parts {
        match part {
            SplitPiece::Word(text) => expand_language_part(text, lang, &mut expanded_parts),
            mark => expanded_parts.push(mark),
        }
    }
    let parts = expanded_parts;

    if let [SplitPiece::Word(text)] = parts.as_slice()
        && text == word.text.as_str()
    {
        return vec![TimedSplitPiece::Lexical(word)];
    }

    let total_text_chars: usize = parts
        .iter()
        .map(|part| match part {
            SplitPiece::Word(text) => text.chars().count(),
            SplitPiece::Separator(_) | SplitPiece::UnwritableEnd(_) => 0,
        })
        .sum();

    let mut consumed_chars = 0usize;
    let total_span = match (word.start_ms, word.end_ms) {
        (Some(start), Some(end)) if end > start && total_text_chars > 0 => {
            Some((start, end - start))
        }
        _ => None,
    };

    parts
        .into_iter()
        .map(|part| {
            let text = match part {
                SplitPiece::Word(text) => text,
                SplitPiece::Separator(text) => {
                    return TimedSplitPiece::Boundary(AsrWord {
                        ancestry: word.ancestry.clone(),
                        ..AsrWord::new(text, None, None)
                    });
                }
                SplitPiece::UnwritableEnd(mark) => {
                    return TimedSplitPiece::Boundary(AsrWord {
                        ancestry: word.ancestry.clone(),
                        ..AsrWord::new(mark.text(), None, None)
                    });
                }
            };

            let timings = total_span.map(|(start, span)| {
                let part_chars = text.chars().count();
                let part_start = start + (span * consumed_chars as i64 / total_text_chars as i64);
                consumed_chars += part_chars;
                let part_end = start + (span * consumed_chars as i64 / total_text_chars as i64);
                (Some(part_start), Some(part_end))
            });

            let (start_ms, end_ms) = timings.unwrap_or((None, None));
            TimedSplitPiece::Lexical(AsrWord {
                ancestry: word.ancestry.clone(),
                ..AsrWord::new(text, start_ms, end_ms)
            })
        })
        .collect()
}

fn expand_language_part(text: String, lang: &str, parts: &mut Vec<SplitPiece>) {
    // Cantonese character tokenization only splits text admitted as CJK.
    if lang == "yue" && should_split_cantonese_chars(&text) {
        let tokens = super::cantonese::cantonese_char_tokens(&text);
        if tokens.len() > 1 {
            parts.extend(tokens.into_iter().map(SplitPiece::Word));
            return;
        }
    }
    parts.push(SplitPiece::Word(text));
}

fn should_split_cantonese_chars(text: &str) -> bool {
    let mut has_cjk = false;
    for ch in text.chars() {
        if ch.is_ascii_alphabetic() || ch.is_ascii_digit() {
            return false;
        }
        if is_cjk_ideograph(ch) {
            has_cjk = true;
        }
    }
    has_cjk
}

/// Whether `ch` is a CJK unified ideograph (base block, extensions A through
/// E, and both compatibility blocks).
///
/// The one owner of this range set; `FunASR` unit admission in batchalign-pyo3
/// uses it to split display text one Han character per unit.
#[must_use]
pub const fn is_cjk_ideograph(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0x2F800..=0x2FA1F
    )
}

/// The separator a character splits a token on, if any: `Some(Some(text))`
/// emits a separator token, `Some(None)` drops the character (inverted
/// Spanish marks), `None` means the character is word content.
///
/// Also the token-boundary test for `ordinal_por`, so an ordinal is only
/// protected when the tokenizer would really end the token after it.
pub(super) const fn normalized_split_separator(ch: char) -> Option<Option<&'static str>> {
    match ch {
        '.' => Some(Some(".")),
        '?' | '？' | '؟' => Some(Some("?")),
        '!' | '！' => Some(Some("!")),
        ',' | '，' | '、' | '،' => Some(Some(",")),
        '¿' | '¡' => Some(None),
        '。' => Some(Some(".")),
        _ => None,
    }
}

/// Split tokens of the form `{digits}%` into two words.
///
/// ASR providers (notably Rev.AI) sometimes emit `"80%"` as a single
/// word token. `%` is the CHAT dependent-tier sigil and cannot appear
/// as main-tier word content in *any* language, so the literal token
/// must never reach `build_chat`. This stage splits the offender into
/// two `AsrWord`s:
///
/// 1. The digit group (still a single token, timing = first portion
///    of the original span).
/// 2. The language-specific percent word (timing = remaining portion).
///
/// When the language has no mapped percent word (uncommon), the `%`
/// is stripped and the digit group is emitted alone, better than
/// producing malformed CHAT. When the language permits ASCII digits
/// in word content (yue/zho/cmn/nan/hak/min/cym/vie/tha), the digit
/// group is still emitted; the language-aware `ChatWordText`
/// validation will accept it.
///
/// Purely structural: this runs before number expansion so the digit
/// group can be expanded by the existing pipeline if the language
/// supports it.
fn split_percent_suffix_words(words: Vec<AsrWord>, language: AsrTextLanguage<'_>) -> Vec<AsrWord> {
    // The percent word is written only for text in one known language; see
    // [`AsrTextLanguage`].
    let percent_word = match language {
        AsrTextLanguage::One(lang) => num2text::language_percent_word(lang),
        AsrTextLanguage::CodeSwitched { .. } => None,
    };
    let mut result: Vec<AsrWord> = Vec::with_capacity(words.len());
    for word in words {
        let Some(digit_prefix) = word.text.as_str().strip_suffix('%') else {
            result.push(word);
            continue;
        };
        if digit_prefix.is_empty() || !digit_prefix.chars().all(|c| c.is_ascii_digit()) {
            // `%` not following a pure-digit prefix, not our case.
            result.push(word);
            continue;
        }

        let (digit_start, digit_end, percent_start, percent_end) =
            match (word.start_ms, word.end_ms) {
                (Some(start), Some(end)) if end > start => {
                    // Distribute timing proportionally by text length.
                    // The digit group already has 1-N characters; the
                    // percent suffix is the final 1 character (`%`).
                    // Roughly split the total span in that ratio so
                    // downstream FA can realign if the timing matters.
                    let total_chars = word.text.as_str().chars().count() as i64;
                    let digit_chars = digit_prefix.chars().count() as i64;
                    // Guard against div-by-zero even though total_chars
                    // is non-zero when we reach here (word.text was
                    // non-empty: the `%` alone is caught above).
                    let split = start + ((end - start) * digit_chars) / total_chars.max(1);
                    (Some(start), Some(split), Some(split), Some(end))
                }
                _ => (word.start_ms, word.end_ms, None, None),
            };

        let digit_word = AsrWord {
            ancestry: word.ancestry.clone(),
            ..AsrWord::new(digit_prefix, digit_start, digit_end)
        };
        result.push(digit_word);

        if let Some(percent_word) = percent_word {
            result.push(AsrWord {
                ancestry: word.ancestry,
                ..AsrWord::new(percent_word, percent_start, percent_end)
            });
        }
        // If no mapped percent word: we've already dropped the `%` by
        // constructing digit_word without the suffix. The main-tier
        // invariant is preserved; we just lose the "percent" semantic
        // marker until the table is extended for this language.
    }
    result
}
