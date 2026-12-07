use std::borrow::Cow;

use super::chunking::SegmentedChunk;
use super::han_script::NormalizationChangedLength;
use super::prepare::{MonologueResponseTokens, prepare_words_for_monologue};
use super::{
    AsrElement, AsrMonologue, AsrNormalizedText, AsrOutput, AsrPipelineSnapshot, AsrTextLanguage,
    AsrWord, ENDING_PUNCT, MOR_PUNCT, MonologueWords, PreparedMonologueChunk, RTL_PUNCT,
    ResponseTokenOrdinal, SeamAmbiguity, SpeakerIndex, SynthesisCause, UnwritableEndMark,
    Utterance, UtteranceEnd, cleanup, finalize_words_to_chunks_with_snapshot, write_word_forms,
};
use talkbank_model::Location;
use talkbank_model::model::Terminator;

/// Run the full ASR post-processing pipeline on raw ASR output.
///
/// Applies compound merging, timing conversion, Han-script normalization,
/// multi-word splitting, number expansion, long turn splitting,
/// punctuation-based retokenization, disfluency replacement, and n-gram retrace
/// detection. Returns speaker-attributed utterances ready for CHAT assembly via
/// `build_chat()`.
///
/// Fails only when Han-script normalization changed a monologue's character
/// count; see [`super::AlignedNormalization`].
pub fn process_raw_asr<'a>(
    output: &AsrOutput,
    language: impl Into<AsrTextLanguage<'a>>,
) -> Result<Vec<Utterance>, NormalizationChangedLength> {
    let language = language.into();
    let mut all_utterances = utterances_from_prepared_chunks(prepare_asr_chunks(output, language)?);
    finalize_utterances(&mut all_utterances, language.rules());
    Ok(all_utterances)
}

/// Normalize raw ASR monologues into pre-CHAT chunks while preserving speaker
/// boundaries.
///
/// The two steps, [`prepare_monologue_words`] then [`chunk_monologues`], with
/// nothing between them. A caller that runs a whole-monologue pass (word
/// segmentation, which needs a worker) calls the two steps itself.
pub fn prepare_asr_chunks<'a>(
    output: &AsrOutput,
    language: impl Into<AsrTextLanguage<'a>>,
) -> Result<Vec<PreparedMonologueChunk>, NormalizationChangedLength> {
    let language = language.into();
    Ok(chunk_monologues(
        prepare_monologue_words(output, language)?,
        language.rules(),
    ))
}

/// Stages 1-4 for every monologue: each monologue's words in their final CHAT
/// word forms, not yet chunked.
pub fn prepare_monologue_words<'a>(
    output: &AsrOutput,
    language: impl Into<AsrTextLanguage<'a>>,
) -> Result<Vec<MonologueWords>, NormalizationChangedLength> {
    prepare_monologue_words_with_snapshot(output, language.into(), None)
}

/// Snapshot-aware variant of [`prepare_monologue_words`].
///
/// When `snapshot` is `Some`, fills `raw_elements` and the stage 1-4 fields,
/// concatenating the monologues' stage outputs in order.
pub fn prepare_monologue_words_with_snapshot(
    output: &AsrOutput,
    language: AsrTextLanguage<'_>,
    snapshot: Option<&mut AsrPipelineSnapshot>,
) -> Result<Vec<MonologueWords>, NormalizationChangedLength> {
    prepare_monologue_words_with_revision(
        output,
        language,
        snapshot,
        super::AsrPreparationRevision::CURRENT,
    )
}

/// Prepare the ordered words with the rules named by a source receipt.
pub fn prepare_monologue_words_with_revision(
    output: &AsrOutput,
    language: AsrTextLanguage<'_>,
    snapshot: Option<&mut AsrPipelineSnapshot>,
    revision: super::AsrPreparationRevision,
) -> Result<Vec<MonologueWords>, NormalizationChangedLength> {
    let prepared = prepare_recognition(output, language, snapshot, revision)?;
    Ok(prepared.into_parts().0)
}

/// Carries the prepared words together with the source observations they
/// replaced for review. The postprocessor hands both to the writer.
pub struct PreparedRecognition {
    monologues: Vec<MonologueWords>,
    recognition_reviews: super::RecognitionReviews,
}

impl PreparedRecognition {
    /// Hand the prepared words to the chunker and the reviews to the same
    /// transcription's publication path.
    pub fn into_parts(self) -> (Vec<MonologueWords>, super::RecognitionReviews) {
        (self.monologues, self.recognition_reviews)
    }
}

/// Prepare the ordered recognition and capture English numeric review evidence.
pub fn prepare_recognition(
    output: &AsrOutput,
    language: AsrTextLanguage<'_>,
    snapshot: Option<&mut AsrPipelineSnapshot>,
    revision: super::AsrPreparationRevision,
) -> Result<PreparedRecognition, NormalizationChangedLength> {
    prepare_recognition_from_monologues(&output.monologues, language, snapshot, revision)
}

/// Prepare borrowed provider monologues in their supplied order.
pub fn prepare_recognition_from_monologues(
    monologues: &[AsrMonologue],
    language: AsrTextLanguage<'_>,
    snapshot: Option<&mut AsrPipelineSnapshot>,
    revision: super::AsrPreparationRevision,
) -> Result<PreparedRecognition, NormalizationChangedLength> {
    prepare_recognition_with_sources(monologues, language, snapshot, revision, &[])
}

/// Adjacent same-speaker runs over the ordered flat token stream. Grouping
/// leaves every input token in order and stores the original count.
pub struct GroupedFlatAsr {
    output: AsrOutput,
    count: usize,
}

impl GroupedFlatAsr {
    /// Build consecutive speaker runs while consuming the ordered stream.
    pub fn from_tokens(tokens: impl IntoIterator<Item = (SpeakerIndex, AsrElement)>) -> Self {
        let mut monologues: Vec<AsrMonologue> = Vec::new();
        let mut count = 0;
        for (speaker, element) in tokens {
            match monologues.last_mut() {
                Some(run) if run.speaker == speaker => run.elements.push(element),
                _ => monologues.push(AsrMonologue {
                    speaker,
                    elements: vec![element],
                }),
            }
            count += 1;
        }
        Self {
            output: AsrOutput { monologues },
            count,
        }
    }

    /// Hand the grouped output to a caller that uses no flat token addresses.
    #[must_use]
    pub fn into_output(self) -> AsrOutput {
        self.output
    }
}

/// A freshly produced flat response grouped without reordering, paired with
/// the response positions to track. Provider-shaped monologues have their own
/// source order and use ordinary preparation.
pub struct TrackedFlatAsr {
    output: AsrOutput,
    tokens: Vec<ResponseTokenOrdinal>,
}

/// A recorded seam points outside the corresponding flat response.
#[derive(Debug, thiserror::Error)]
#[error("Whisper seam token {token:?} is outside the {count}-token response")]
pub struct SeamTokenOutsideResponse {
    token: ResponseTokenOrdinal,
    count: usize,
}

impl TrackedFlatAsr {
    /// Enroll the producer's retained tokens in the flat conversion.
    pub fn admit(
        grouped: GroupedFlatAsr,
        seams: &[SeamAmbiguity],
    ) -> Result<Self, SeamTokenOutsideResponse> {
        let mut tokens: Vec<_> = seams
            .iter()
            .filter_map(SeamAmbiguity::observation_support)
            .flat_map(super::WindowSeamSupport::retained_tokens)
            .collect();
        tokens.sort_unstable();
        tokens.dedup();
        let GroupedFlatAsr { output, count } = grouped;
        if let Some(&token) = tokens.last().filter(|token| token.as_usize() >= count) {
            return Err(SeamTokenOutsideResponse { token, count });
        }
        Ok(Self { output, tokens })
    }

    /// Prepare the enrolled source once, carrying the token positions through
    /// the same lexical rules as ordinary preparation.
    pub fn prepare(
        self,
        language: AsrTextLanguage<'_>,
        snapshot: Option<&mut AsrPipelineSnapshot>,
        revision: super::AsrPreparationRevision,
    ) -> Result<PreparedRecognition, NormalizationChangedLength> {
        prepare_recognition_with_sources(
            &self.output.monologues,
            language,
            snapshot,
            revision,
            &self.tokens,
        )
    }
}

fn prepare_recognition_with_sources(
    source: &[AsrMonologue],
    language: AsrTextLanguage<'_>,
    mut snapshot: Option<&mut AsrPipelineSnapshot>,
    revision: super::AsrPreparationRevision,
    mut response_tokens: &[ResponseTokenOrdinal],
) -> Result<PreparedRecognition, NormalizationChangedLength> {
    let mut monologues = Vec::with_capacity(source.len());
    let mut recognition_reviews = super::RecognitionReviews::empty();
    let mut response_start = 0;
    for (index, monologue) in source.iter().enumerate() {
        // The preparation step SETS its snapshot fields, so each monologue
        // records into its own and is appended here.
        let mut sub = snapshot.is_some().then(AsrPipelineSnapshot::default);
        let response_end = response_start + monologue.elements.len();
        let count = response_tokens.partition_point(|token| token.as_usize() < response_end);
        let (local_tokens, remaining) = response_tokens.split_at(count);
        let words = prepare_words_for_monologue(
            &monologue.elements,
            language,
            sub.as_mut(),
            revision,
            index,
            &mut recognition_reviews,
            MonologueResponseTokens {
                start: response_start,
                tokens: local_tokens,
            },
        )?;
        response_start = response_end;
        response_tokens = remaining;
        // Stage 4: CHAT word forms (number words, alphanumeric linkages,
        // letter strings)
        let words = write_word_forms(words, language);
        if let (Some(s), Some(sub)) = (snapshot.as_deref_mut(), sub) {
            s.raw_elements.extend_from_slice(&monologue.elements);
            s.after_compound_merge.extend(sub.after_compound_merge);
            s.after_timing_extract.extend(sub.after_timing_extract);
            if let Some(normalized) = sub.after_han_script_norm {
                s.after_han_script_norm
                    .get_or_insert_with(Vec::new)
                    .extend(normalized);
            }
            s.after_multiword_split.extend(sub.after_multiword_split);
            s.after_number_expand.extend_from_slice(&words);
        }
        monologues.push(MonologueWords {
            speaker: monologue.speaker,
            words,
        });
    }
    Ok(PreparedRecognition {
        monologues,
        recognition_reviews,
    })
}

/// Stages 5-5b for every monologue: long-turn and pause splitting into
/// chunks, in monologue order.
#[must_use]
pub fn chunk_monologues(
    monologues: Vec<MonologueWords>,
    lang: &str,
) -> Vec<PreparedMonologueChunk> {
    chunk_monologues_with_snapshot(monologues, lang, None)
}

/// Snapshot-aware variant of [`chunk_monologues`]: fills
/// `after_long_turn_split` when `snapshot` is `Some`.
pub fn chunk_monologues_with_snapshot(
    monologues: Vec<MonologueWords>,
    lang: &str,
    mut snapshot: Option<&mut AsrPipelineSnapshot>,
) -> Vec<PreparedMonologueChunk> {
    let mut prepared = Vec::new();
    for MonologueWords { speaker, words } in monologues {
        // Chunking SETS `after_long_turn_split`, so each monologue records
        // into its own snapshot and is appended here.
        let mut sub = snapshot.is_some().then(AsrPipelineSnapshot::default);
        prepared.extend(finalize_words_to_chunks_with_snapshot(
            words,
            speaker,
            lang,
            sub.as_mut(),
        ));
        if let (Some(s), Some(sub)) = (snapshot.as_deref_mut(), sub) {
            s.after_long_turn_split.extend(sub.after_long_turn_split);
        }
    }
    prepared
}

/// Retokenize prepared chunks into utterances using punctuation boundaries.
///
/// Chunks no boundary model cut: each ends as its words do.
pub fn utterances_from_prepared_chunks(chunks: Vec<PreparedMonologueChunk>) -> Vec<Utterance> {
    utterances_from_segmented_chunks(chunks.into_iter().map(SegmentedChunk::uncut))
}

/// Retokenize the pieces a boundary model cut into utterances using
/// punctuation boundaries, closing each piece's last utterance, when the
/// recognizer left it open, with the end its cut predicted.
pub fn utterances_from_segmented_chunks(
    pieces: impl IntoIterator<Item = SegmentedChunk>,
) -> Vec<Utterance> {
    let mut utterances = Vec::new();
    for piece in pieces {
        let (chunk, predicted_end) = piece.into_parts();
        let trailing = match predicted_end {
            Some(kind) => SynthesisCause::ModelBoundary(kind),
            None => SynthesisCause::NoMark,
        };
        utterances.extend(retokenize(chunk.speaker, chunk.words, trailing));
    }
    utterances
}

/// Apply the post-retokenization cleanup passes shared by all ASR paths.
pub fn finalize_utterances(utterances: &mut Vec<Utterance>, lang: &str) {
    // Matches BA2's DisfluencyReplacementEngine which ran after ASR on all utterances.
    cleanup::apply_disfluency_replacements(utterances, lang);

    // Matches BA2's NgramRetraceEngine which ran after disfluency on all utterances.
    cleanup::apply_retrace_detection(utterances, lang);

    // 2026-04-23 transcribe-pipeline correction: utterance-initial
    // cap. The two per-word rules (I-cap, title-period strip) have
    // already run pre-retokenize in `finalize_words_to_chunks`;
    // this post-retokenize hook handles the per-utterance rule that
    // needs to see utterance boundaries. English-gated.
    cleanup::apply_english_transcribe_rules_post_retokenize(utterances, lang);

    // Final pass: strip CHAT-illegal characters (engine-emitted
    // noise like Whisper's bare `:` or exotic Unicode) that would
    // otherwise tank the transcript at the
    // `transcript_from_asr_utterances` gate. Runs AFTER number
    // expansion so `$12` etc. are already in word form by now.
    cleanup::sanitize_chat_illegal_chars_in_utterances(utterances);
}

/// Whether retokenization ends an utterance after this word: the word is, or
/// ends with, a closing mark, after the `。` normalization [`retokenize`]
/// applies. The one statement of that rule for code that must agree with
/// retokenization, such as where a long turn is cut.
pub(super) fn ends_utterance(word: &AsrWord) -> bool {
    split_closing_mark(&retokenize_text(word.text.as_str())).is_some()
}

/// The text [`retokenize`] judges a word by: Japanese `。` as `.`, and the
/// inverted Spanish marks as spaces. One function, so [`ends_utterance`]
/// cannot drift from what retokenization does.
fn retokenize_text(text: &str) -> Cow<'_, str> {
    if text.contains(['。', '¿', '¡']) {
        Cow::Owned(text.replace('。', ".").replace(['¿', '¡'], " "))
    } else {
        Cow::Borrowed(text)
    }
}

/// A mark that closes an utterance in retokenization, read once: a CHAT
/// terminator, or a mark CHAT cannot write as one.
#[derive(Debug, Clone)]
enum ClosingMark {
    Terminator(Terminator),
    Unwritable(UnwritableEndMark),
}

impl ClosingMark {
    /// The mark `text` is, whole, with right-to-left punctuation read as its
    /// ASCII equivalent; `None` when it is no closing mark.
    fn parse(text: &str) -> Option<Self> {
        if let Some(mark) = UnwritableEndMark::parse(text) {
            return Some(Self::Unwritable(mark));
        }
        let text = normalize_punct(text);
        if !ENDING_PUNCT.contains(&text) {
            return None;
        }
        Terminator::try_from_chat_str(Location::Unlocated, text).map(Self::Terminator)
    }

    /// The end this mark states.
    const fn into_end(self) -> UtteranceEnd {
        match self {
            Self::Terminator(terminator) => UtteranceEnd::Observed(terminator),
            Self::Unwritable(mark) => {
                UtteranceEnd::Synthesized(SynthesisCause::UnwritableMark(mark))
            }
        }
    }
}

/// The closing mark `text` is or ends with, and the word before it (empty
/// when the whole text is the mark): a whole mark first, then a trailing
/// `(.)` or run of periods, then a final terminator character.
fn split_closing_mark(text: &str) -> Option<(&str, ClosingMark)> {
    if let Some(mark) = ClosingMark::parse(text) {
        return Some(("", mark));
    }
    if let Some((before, mark)) = UnwritableEndMark::split_trailing(text) {
        return Some((before, ClosingMark::Unwritable(mark)));
    }
    let (last_char_boundary, _) = text.char_indices().next_back()?;
    let (before, last) = text.split_at(last_char_boundary);
    ClosingMark::parse(last).map(|mark| (before, mark))
}

/// Read right-to-left punctuation as its ASCII equivalent.
fn normalize_punct(word: &str) -> &str {
    RTL_PUNCT
        .iter()
        .find(|(rtl, _)| *rtl == word)
        .map_or(word, |(_, ascii)| ascii)
}

/// Split a word list into utterances based on punctuation boundaries.
///
/// This is the simple punctuation-based retokenizer (no BERT model), and the
/// one producer of utterances: the pre-CHAT boundary-model route cuts chunks
/// and then comes through here too. A closing mark closes the utterance and
/// becomes its [`UtteranceEnd`], never one of its words: a CHAT terminator
/// is observed, and `...` or `(.)`, which CHAT cannot write as a terminator,
/// is a synthesized end naming the mark. A chunk that ends without one is
/// closed with a synthesized end too, `trailing`: no mark, or the terminator
/// the boundary model predicted where it cut this chunk. A mark with no words
/// before it (a second mark in a row, or one opening the chunk) closes nothing
/// and emits no utterance.
pub(super) fn retokenize(
    speaker: SpeakerIndex,
    words: Vec<AsrWord>,
    trailing: SynthesisCause,
) -> Vec<Utterance> {
    let mut utterances = Vec::new();
    let mut buf: Vec<AsrWord> = Vec::new();

    for word in words {
        // Normalize Japanese period and remove inverted punctuation
        let text = retokenize_text(word.text.as_str());
        let Some((word_part, mark)) = split_closing_mark(&text) else {
            buf.push(AsrWord {
                text: AsrNormalizedText::new(text.into_owned()),
                ..word
            });
            continue;
        };
        if !word_part.is_empty() {
            buf.push(AsrWord {
                ancestry: word.ancestry,
                ..AsrWord::new(word_part, word.start_ms, word.end_ms)
            });
        }
        if !buf.is_empty() {
            utterances.push(Utterance {
                speaker,
                words: std::mem::take(&mut buf),
                end: mark.into_end(),
                lang: None,
                dropped_tokens: Vec::new(),
                seam_ambiguities: Vec::new(),
            });
        }
    }

    // Flush remaining words
    // Remove trailing MOR_PUNCT
    while buf
        .last()
        .is_some_and(|w| MOR_PUNCT.contains(&w.text.as_str()))
    {
        buf.pop();
    }
    if !buf.is_empty() {
        // The chunk ended with no ending punctuation, and CHAT requires a
        // terminator: the utterance's end is this pipeline's own.
        utterances.push(Utterance {
            speaker,
            words: buf,
            end: UtteranceEnd::Synthesized(trailing),
            lang: None,
            dropped_tokens: Vec::new(),
            seam_ambiguities: Vec::new(),
        });
    }

    utterances
}
