//! Payload collection and `%mor`/`%gra` mutation passes.
//!
//! [`collect_payloads`] walks a `ChatFile`, builds the per-utterance
//! [`MorphosyntaxBatchItem`] list that gets sent to the Stanza worker.
//! The mutation helpers ([`clear_morphosyntax`],
//! [`remove_empty_morphosyntax_placeholders`],
//! [`clear_morphosyntax_selective`], [`validate_mor_alignment`]) and
//! the small [`prepare_text`] adapter live here too because they share
//! the same iteration shape over `ChatFile.lines`.

use talkbank_model::Location;
use talkbank_model::WriteChat;
use talkbank_model::alignment::helpers::PositionalDomain;
use talkbank_model::model::Line;
use talkbank_model::model::SemanticEq;

use crate::decisions::LineIdx;
use crate::extract::{self, ExtractedWord};
use talkbank_model::GoverningMarkKind;

use super::DeclinedUtterance;
use super::evidence::UtteranceEvidence;
use super::types::MultilingualPolicy;
use crate::inject::MainTierTerminator;

mod incremental;
pub use incremental::{
    IncrementalMorphology, IncrementalSelection, PendingIncrementalMorphology, PriorMorphologyUse,
    select_incremental_morphology,
};

/// A provider request distinguishes observed text from a special-form mask.
/// A mask is protocol input, never provenance-sealed transcript text.
enum ProviderRequestWord<'a> {
    Source(&'a talkbank_model::ChatCleanedText),
    SpecialFormMask,
}

/// A source-marked secondary word still awaiting secondary-language analysis.
/// It can project the documented local unknown marker, never observed analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingSecondaryWord {
    resolution: talkbank_model::validation::LanguageResolution,
}

impl PendingSecondaryWord {
    /// The source resolver's result, including genuine ambiguity or absence.
    pub const fn resolution(&self) -> &talkbank_model::validation::LanguageResolution {
        &self.resolution
    }

    /// Staging projection of explicit missing secondary evidence. This is the
    /// existing CHAT convention, not an analysis returned by the primary model.
    pub(super) fn staged_mor(&self) -> talkbank_model::model::dependent_tier::mor::MorWord {
        use talkbank_model::model::dependent_tier::mor::{MorStem, MorWord, PosCategory};
        use talkbank_model::model::{AsciiLowercase, AsciiLowercaseText};
        let x = AsciiLowercase::X;
        MorWord::new(
            PosCategory::from(talkbank_model::pos_category!("L2")),
            MorStem::from(AsciiLowercaseText::from_letters(x, [x, x])),
        )
    }
}

impl serde::Serialize for ProviderRequestWord<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let text = match self {
            Self::Source(text) => text.as_str(),
            Self::SpecialFormMask => "xbxxx",
        };
        serializer.serialize_str(text)
    }
}

/// What one word of a batch item is to the morphosyntax pipeline.
#[derive(Debug, Clone, PartialEq)]
pub enum WordRole {
    /// The model analyses the word in the utterance's language.
    Analysed,
    /// A special form (`@c`, `@b`, ...): the model sees a placeholder, and
    /// the word's `%mor` is synthesized from its form type.
    SpecialForm(talkbank_model::model::FormType),
    /// A code-switched word (its own `@s`, or inside an `[@s:...]` span):
    /// `L2|xxx` from the primary pass, then the secondary model when its
    /// language resolved. Takes precedence over a form type the word also
    /// carries.
    CodeSwitched(PendingSecondaryWord),
}

impl WordRole {
    /// The role of a word with this form type and governing language: a
    /// code-switch wins over a form type.
    #[must_use]
    pub fn of(
        form_type: Option<talkbank_model::model::FormType>,
        language: Option<talkbank_model::validation::LanguageResolution>,
    ) -> Self {
        match (language, form_type) {
            (Some(resolution), _) => Self::CodeSwitched(PendingSecondaryWord { resolution }),
            (None, Some(form_type)) => Self::SpecialForm(form_type),
            (None, None) => Self::Analysed,
        }
    }
}

/// One source word with its role. Provider requests are derived from the role;
/// masking cannot replace the retained source text.
#[derive(Debug, Clone)]
pub struct BatchWord {
    text: talkbank_model::ChatCleanedText,
    role: WordRole,
}

impl BatchWord {
    /// Retain actual source text. Special forms become a separate protocol
    /// mask only when the worker request is serialized.
    #[must_use]
    pub const fn new(text: talkbank_model::ChatCleanedText, role: WordRole) -> Self {
        Self { text, role }
    }

    /// A word the model analyses in the utterance's language.
    #[must_use]
    pub const fn analysed(text: talkbank_model::ChatCleanedText) -> Self {
        Self::new(text, WordRole::Analysed)
    }

    /// The actual source word, independently of provider masking.
    #[must_use]
    pub const fn text(&self) -> &talkbank_model::ChatCleanedText {
        &self.text
    }

    /// The word's role.
    #[must_use]
    pub const fn role(&self) -> &WordRole {
        &self.role
    }

    const fn request_word(&self) -> ProviderRequestWord<'_> {
        match self.role {
            WordRole::SpecialForm(_) => ProviderRequestWord::SpecialFormMask,
            WordRole::Analysed | WordRole::CodeSwitched(_) => {
                ProviderRequestWord::Source(&self.text)
            }
        }
    }
}

/// Batch item for morphosyntax NLP processing: one utterance's words, each
/// with its role, its terminator and its language.
#[derive(Clone)]
pub struct MorphosyntaxBatchItem {
    words: Vec<BatchWord>,
    /// Where a tokenizer may merge the words: runs with nothing between
    /// them (`retokenize::WordRuns`). Partitions `words` exactly.
    runs: crate::retokenize::WordRuns,
    /// The terminator the model is given as the sentence-final signal: the
    /// main-tier terminator of the utterance the words come from. Model input
    /// only; serializes to its CHAT surface form (`.`, `?`, `!`, etc.) over
    /// the IPC boundary. The `%mor` writer never reads it: it takes the
    /// utterance's [`MainTierTerminator`] from the [`CollectedUtterance`].
    terminator: talkbank_model::Terminator,
    /// Language code for this utterance (ISO 639-3).
    pub lang: talkbank_model::model::LanguageCode,
}

impl MorphosyntaxBatchItem {
    /// An utterance's words in the runs Chatter put them in, each word
    /// made by `word` from its extracted form, with its terminator and
    /// language. The words are the runs' own, so the runs partition them.
    fn from_mor_runs(
        runs: &NonEmptyMorRuns,
        word: impl FnMut(&ExtractedWord) -> BatchWord,
        terminator: talkbank_model::Terminator,
        lang: talkbank_model::model::LanguageCode,
    ) -> Self {
        Self {
            words: runs.0.words().map(word).collect(),
            runs: crate::retokenize::WordRuns::from(&runs.0),
            terminator,
            lang,
        }
    }

    /// Words no tokenizer may merge (each its own run): an item with no
    /// authority to retokenize, such as a secondary-language span.
    #[must_use]
    pub fn unmergeable(
        words: Vec<BatchWord>,
        terminator: talkbank_model::Terminator,
        lang: talkbank_model::model::LanguageCode,
    ) -> Self {
        Self {
            runs: crate::retokenize::WordRuns::unmergeable(words.len()),
            words,
            terminator,
            lang,
        }
    }

    /// The words, each with its role.
    #[must_use]
    pub fn words(&self) -> &[BatchWord] {
        &self.words
    }

    /// The terminator the model is given (see the field): input to the
    /// model, never to the `%mor` writer.
    #[must_use]
    pub const fn terminator(&self) -> &talkbank_model::Terminator {
        &self.terminator
    }
}

// The batch item as the worker receives it: the words' texts, and per word
// its form type and resolved language (`special_forms`), which the worker does
// not read. The JSON Schema `ipc-schema` publishes is this shape, under the
// item's name and with the description below.
/// Batch item for morphosyntax NLP processing.
#[derive(serde::Serialize, schemars::JsonSchema)]
#[schemars(rename = "MorphosyntaxBatchItem")]
struct MorphosyntaxBatchItemWire<'a> {
    /// Provider request words: actual source text or the protocol's special-form
    /// mask. A mask never claims to be a provenance-sealed transcript word.
    #[schemars(with = "Vec<String>")]
    words: Vec<ProviderRequestWord<'a>>,
    /// Utterance terminator. Typed; serializes to its CHAT surface form
    /// (`.`, `?`, `!`, etc.) over the IPC boundary so the Stanza worker
    /// continues to receive a plain string.
    #[serde(serialize_with = "serialize_terminator_ref_as_chat_str")]
    #[schemars(with = "String")]
    terminator: &'a talkbank_model::Terminator,
    /// Special form and language per word: (`form_type`, `resolved_language`).
    #[schemars(with = "Vec<(Option<String>, Option<String>)>")]
    special_forms: Vec<(Option<String>, Option<String>)>,
    /// Run lengths partitioning `words`: a tokenizer may merge words only
    /// within one run, since something (a retrace, a pause, a bracket)
    /// stands between runs on the main tier.
    #[schemars(with = "Vec<u32>")]
    runs: Vec<usize>,
    /// Language code for this utterance (ISO 639-3).
    #[schemars(with = "String")]
    lang: &'a talkbank_model::model::LanguageCode,
}

impl<'a> MorphosyntaxBatchItemWire<'a> {
    fn of(item: &'a MorphosyntaxBatchItem) -> Self {
        Self {
            words: item.words.iter().map(BatchWord::request_word).collect(),
            terminator: &item.terminator,
            special_forms: item
                .words
                .iter()
                .map(|word| wire_role(&word.role))
                .collect(),
            runs: item.runs.lengths().collect(),
            lang: &item.lang,
        }
    }
}

/// A word's role on the wire: its form type's CHAT text and its first
/// resolved language.
fn wire_role(role: &WordRole) -> (Option<String>, Option<String>) {
    match role {
        WordRole::Analysed => (None, None),
        WordRole::SpecialForm(form_type) => {
            let mut buf = String::new();
            #[allow(clippy::expect_used)]
            form_type
                .write_chat(&mut buf)
                .expect("writing CHAT to a String should be infallible");
            (Some(buf), None)
        }
        WordRole::CodeSwitched(resolution) => (
            None,
            resolution
                .resolution()
                .languages()
                .first()
                .map(|lc| lc.to_string()),
        ),
    }
}

impl serde::Serialize for MorphosyntaxBatchItem {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        MorphosyntaxBatchItemWire::of(self).serialize(serializer)
    }
}

impl schemars::JsonSchema for MorphosyntaxBatchItem {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        MorphosyntaxBatchItemWire::schema_name()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        MorphosyntaxBatchItemWire::json_schema(generator)
    }
}

fn serialize_terminator_ref_as_chat_str<S: serde::Serializer>(
    terminator: &&talkbank_model::Terminator,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&terminator.to_string())
}

/// A request sends its items, whoever holds them: a collected utterance
/// (`CollectedUtterance`) or a bare item (a secondary-language span).
impl AsRef<MorphosyntaxBatchItem> for MorphosyntaxBatchItem {
    fn as_ref(&self) -> &MorphosyntaxBatchItem {
        self
    }
}

/// Where an utterance is in the file it was collected from: its line in
/// `ChatFile.lines`, which is where splicing writes, and its position among
/// the file's utterances, which is what a report names.
///
/// Both come from the one walk in [`collect_payloads`], so they cannot name
/// different utterances; carrying the pair spares every later reader from
/// counting utterances back from a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UtteranceAddress {
    line: LineIdx,
    utterance: talkbank_model::UtteranceIdx,
}

impl UtteranceAddress {
    fn from_walk(line: usize, ordinal: usize) -> Self {
        Self {
            line: LineIdx::new(line),
            utterance: talkbank_model::UtteranceIdx::new(ordinal),
        }
    }

    /// The utterance's line in `ChatFile.lines` AS COLLECTED: it holds for
    /// the injection that splices into that same document, and moves as
    /// soon as a header line is inserted (provenance stamps are, before
    /// notes are written). Anything written later names the utterance by
    /// [`Self::utterance`], which header edits do not move.
    #[must_use]
    pub const fn line(&self) -> LineIdx {
        self.line
    }

    /// The utterance's position among the file's utterances, from 0.
    #[must_use]
    pub const fn utterance(&self) -> talkbank_model::UtteranceIdx {
        self.utterance
    }

    /// An address from its parts, for fixtures that build positions
    /// directly.
    #[cfg(test)]
    pub(crate) fn for_test(line: usize, utterance: usize) -> Self {
        Self::from_walk(line, utterance)
    }
}

/// One utterance of a file collected for the worker: where it is, the item
/// sent for it, the words its analysis is injected into, and the main-tier
/// terminator its `%mor` and `%gra` end with.
///
/// Built by the collection walk, so its address names an utterance of the
/// file it was collected from, and only for an utterance that has a
/// terminator: an unterminated one is declined at collection
/// ([`MorphologyPreparation::Unterminated`]) and never reaches a model.
#[derive(Clone)]
pub struct CollectedUtterance {
    address: UtteranceAddress,
    item: MorphosyntaxBatchItem,
    words: Vec<ExtractedWord>,
    terminator: MainTierTerminator,
    isolation: Option<UtteranceEvidence>,
}

impl CollectedUtterance {
    /// The utterance's line in `ChatFile.lines`.
    #[must_use]
    pub const fn line(&self) -> LineIdx {
        self.address.line
    }

    /// Where the utterance is: its line and its position among utterances.
    #[must_use]
    pub const fn address(&self) -> UtteranceAddress {
        self.address
    }

    /// The utterance's 0-based ordinal among the file's utterances.
    #[must_use]
    pub fn utt_ordinal(&self) -> usize {
        self.address.utterance.raw()
    }

    /// The item sent to the worker.
    #[must_use]
    pub const fn item(&self) -> &MorphosyntaxBatchItem {
        &self.item
    }

    /// The item alone, for a caller that sends it and injects nothing.
    #[must_use]
    pub fn into_item(self) -> MorphosyntaxBatchItem {
        self.item
    }

    /// Replace a stale payload after an in-place rewrite of its main tier.
    ///
    /// The old payload is consumed. The new one can only come from the
    /// same document coordinate, through the ordinary preparation edge.
    #[must_use]
    pub fn recollect_after_rewrite(
        self,
        chat: &talkbank_model::model::ChatFile,
        languages: talkbank_model::DeclaredLanguagesRef<'_>,
    ) -> Option<Self> {
        let Line::Utterance(utterance) = chat.lines().get(self.line().raw())? else {
            return None;
        };
        match MorphologyInput::from_utterance(utterance, languages) {
            MorphologyPreparation::Ready(input) => Some(input.into_collected(self.address)),
            MorphologyPreparation::NoWords | MorphologyPreparation::Unterminated => None,
        }
    }

    /// The utterance's words, as extracted from its main tier.
    #[must_use]
    pub fn words(&self) -> &[ExtractedWord] {
        &self.words
    }

    /// The utterance's main-tier terminator: the one its `%mor` and `%gra`
    /// are written with.
    pub(crate) const fn terminator(&self) -> &MainTierTerminator {
        &self.terminator
    }

    /// Isolation already read from this input during a reuse comparison.
    pub(super) const fn isolation(&self) -> Option<&UtteranceEvidence> {
        self.isolation.as_ref()
    }
}

impl AsRef<MorphosyntaxBatchItem> for CollectedUtterance {
    fn as_ref(&self) -> &MorphosyntaxBatchItem {
        &self.item
    }
}

/// Validation warning for a single utterance.
#[derive(Debug)]
pub struct AlignmentWarning {
    /// Zero-based line index in the `ChatFile`.
    pub line_idx: usize,
    /// Main tier word count (alignable words in the Mor domain).
    pub main_count: usize,
    /// `%mor` item count.
    pub mor_count: usize,
}

impl std::fmt::Display for AlignmentWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "line {}: main tier has {} alignable words but %mor has {} items",
            self.line_idx, self.main_count, self.mor_count,
        )
    }
}

/// Result of walking a `ChatFile` for morphotag payload collection.
pub struct PayloadCollection {
    /// Utterances that will be sent to the NLP worker.
    pub batch_items: Vec<CollectedUtterance>,
    /// Utterances with words but no main-tier terminator: declined here,
    /// before any model sees them, since no `%mor` can be written for them
    /// ([`super::DeclineCause::NoMainTierTerminator`]). Reported through the same
    /// route as the declines injection makes. In utterance order.
    pub declined: Vec<DeclinedUtterance>,
    /// Total number of utterance lines in the file.
    pub total_utterances: usize,
}

/// Canonical morphology inputs bound to the utterance they were extracted from.
/// This is not CHAT admission or completed analysis. Collection and incremental
/// compatibility share this producer, including language roles and transcriber
/// evidence, rather than independent text fingerprints.
pub struct MorphologyInput<'source> {
    utterance: &'source talkbank_model::model::Utterance,
    words: Vec<ExtractedWord>,
    item: MorphosyntaxBatchItem,
    terminator: MainTierTerminator,
    isolation: Option<UtteranceEvidence>,
}

/// What one utterance offers morphology, decided once from its main tier.
pub enum MorphologyPreparation<'source> {
    /// Words to analyse, and the main-tier terminator their `%mor` ends with.
    Ready(MorphologyInput<'source>),
    /// No `%mor` word: there is nothing to analyse or to write.
    NoWords,
    /// Words, but no main-tier terminator (a CA transcript may leave an
    /// utterance unterminated). `%mor` and `%gra` need the utterance's own
    /// terminator and none is invented, so the utterance is declined before
    /// any model sees it.
    Unterminated,
}

/// Chatter's MOR partition with at least one run. Chatter guarantees every
/// run contains a word, so neither admission nor payload creation flattens
/// the runs to determine whether any words exist.
struct NonEmptyMorRuns(talkbank_transform::extract::MorRuns);

impl NonEmptyMorRuns {
    fn admit(runs: talkbank_transform::extract::MorRuns) -> Option<Self> {
        if runs.runs().is_empty() {
            return None;
        }
        Some(Self(runs))
    }
}

impl<'source> MorphologyInput<'source> {
    /// Prepare one utterance, irrespective of its existing tiers.
    ///
    /// The words are checked before the terminator: an utterance with no
    /// `%mor` word gets no `%mor` whether or not it is terminated, so it is
    /// [`MorphologyPreparation::NoWords`], never a decline.
    #[must_use]
    pub fn from_utterance(
        utterance: &'source talkbank_model::model::Utterance,
        declared_languages: talkbank_model::DeclaredLanguagesRef<'_>,
    ) -> MorphologyPreparation<'source> {
        // The words and their runs come from one Chatter walk, so the runs
        // partition exactly these words.
        let Some(mor_runs) =
            NonEmptyMorRuns::admit(extract::collect_mor_runs(&utterance.main.content.content))
        else {
            return MorphologyPreparation::NoWords;
        };
        // The one place an utterance's terminator is admitted for morphology:
        // the model is given it, and the writer later takes this proof.
        let Some(terminator) = MainTierTerminator::of(utterance) else {
            return MorphologyPreparation::Unterminated;
        };
        let lang = match &utterance.main.content.language_code {
            Some(precode) => precode.code.clone(),
            None => declared_languages.primary().clone(),
        };
        let batch_word = |word: &ExtractedWord| {
            // Dispatch and governing-mark resolution share exactly one language.
            // Own and span marks override utterance language; utterance marks do
            // not turn all words into secondary-language placeholders.
            let language = match word.language_kind() {
                GoverningMarkKind::Utterance => None,
                GoverningMarkKind::Own | GoverningMarkKind::Span => {
                    let outcome = word.resolve_language(Some(&lang), declared_languages);
                    for error in &outcome.diagnostics {
                        tracing::warn!(error = %error, "word language resolution issue");
                    }
                    Some(outcome.resolution)
                }
            };
            BatchWord::new(
                word.text.clone(),
                WordRole::of(word.form_type.clone(), language),
            )
        };
        let item = MorphosyntaxBatchItem::from_mor_runs(
            &mor_runs,
            batch_word,
            terminator.as_terminator().clone(),
            lang.clone(),
        );
        MorphologyPreparation::Ready(Self {
            utterance,
            words: mor_runs.0.words().cloned().collect(),
            item,
            terminator,
            isolation: None,
        })
    }

    fn into_collected(self, address: UtteranceAddress) -> CollectedUtterance {
        CollectedUtterance {
            address,
            item: self.item,
            words: self.words,
            terminator: self.terminator,
            isolation: self.isolation,
        }
    }

    /// Compare semantic inputs and retain any isolation read from the current
    /// utterance. This can still serve fresh writeback if reuse is refused.
    fn matches_prior(&mut self, prior: &MorphologyInput<'_>) -> bool {
        let same_input = self.item.lang == prior.item.lang
            && self
                .terminator
                .as_terminator()
                .semantic_eq(prior.terminator.as_terminator())
            && self.item.words.len() == prior.item.words.len()
            && self
                .item
                .words
                .iter()
                .zip(&prior.item.words)
                .all(|(left, right)| left.text() == right.text() && left.role() == right.role())
            // The runs decide what retokenization may merge, so a changed
            // pause or retrace makes a prior analysis not reusable.
            && self.item.runs == prior.item.runs
            && super::pos_hints::utterance_pos_hints(self.utterance)
                == super::pos_hints::utterance_pos_hints(prior.utterance);
        if !same_input {
            return false;
        }
        let current = self.isolation.get_or_insert_with(|| {
            UtteranceEvidence::from_utterance(&self.utterance.main.content.content, &self.words)
        });
        current.corroborates(&UtteranceEvidence::from_utterance(
            &prior.utterance.main.content.content,
            &prior.words,
        ))
    }
}

/// Walk utterances and collect payloads and pre-worker declines.
#[must_use]
pub fn collect_payloads(
    chat_file: &talkbank_model::model::ChatFile,
    primary_lang: &talkbank_model::model::LanguageCode,
    declared_languages: talkbank_model::DeclaredLanguagesRef<'_>,
    multilingual_policy: MultilingualPolicy,
) -> PayloadCollection {
    let mut batch_items: Vec<CollectedUtterance> = Vec::new();
    let mut declined: Vec<DeclinedUtterance> = Vec::new();
    let mut utt_idx = 0usize;

    for (line_idx, line) in chat_file.lines().iter().enumerate() {
        let utt = match line {
            Line::Utterance(u) => u,
            _ => continue,
        };

        if needs_payload(utt, primary_lang, multilingual_policy) {
            let address = UtteranceAddress::from_walk(line_idx, utt_idx);
            match MorphologyInput::from_utterance(utt, declared_languages) {
                MorphologyPreparation::Ready(input) => {
                    batch_items.push(input.into_collected(address));
                }
                MorphologyPreparation::NoWords => {}
                MorphologyPreparation::Unterminated => {
                    declined.push(DeclinedUtterance::unterminated(address));
                }
            }
        }

        utt_idx += 1;
    }

    PayloadCollection {
        batch_items,
        declined,
        total_utterances: utt_idx,
    }
}

fn needs_payload(
    utterance: &talkbank_model::model::Utterance,
    primary_language: &talkbank_model::model::LanguageCode,
    policy: MultilingualPolicy,
) -> bool {
    let skipped = policy.should_skip_non_primary()
        && utterance
            .main
            .content
            .language_code
            .as_ref()
            .is_some_and(|precode| &precode.code != primary_language);
    !skipped && !utterance.dependent_tiers.iter().any(|entry| {
        matches!(&entry.tier, talkbank_model::model::DependentTier::Mor(tier) if !tier.items().is_empty())
    })
}

/// Why the morphology input language set is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputLanguageOrigin {
    /// An admitted source header supplies the complete ordered declaration.
    SourceHeader,
    /// No header exists; the command's explicitly selected language applies.
    ConfiguredWhenAbsent,
}

/// Admitted language context with source declaration and command policy distinct.
/// Missing headers may use the configured language; malformed/repeated/empty
/// headers reject rather than silently selecting a different language.
pub struct MorphologyLanguages {
    codes: talkbank_model::DeclaredLanguages,
    origin: InputLanguageOrigin,
}

impl MorphologyLanguages {
    /// Borrow the nonempty ordered context without repeating admission.
    pub fn as_ref(&self) -> talkbank_model::DeclaredLanguagesRef<'_> {
        self.codes.as_ref()
    }

    /// Preserve whether this is source metadata or explicit command policy.
    pub const fn origin(&self) -> InputLanguageOrigin {
        self.origin
    }

    /// Inspect the ordered codes without losing nonempty evidence.
    pub fn iter(&self) -> impl Iterator<Item = &talkbank_model::LanguageCode> + Clone {
        self.codes.iter()
    }
}

/// Admit source languages or the configured language when the header is absent.
pub fn declared_languages(
    chat_file: &talkbank_model::model::ChatFile,
    primary_lang: &talkbank_model::model::LanguageCode,
) -> Result<MorphologyLanguages, talkbank_model::LanguageDeclarationError> {
    use talkbank_model::LanguageDeclarationError;
    match chat_file.language_declaration() {
        Ok(codes) => Ok(MorphologyLanguages {
            codes: codes.to_owned(),
            origin: InputLanguageOrigin::SourceHeader,
        }),
        Err(LanguageDeclarationError::Absent) => Ok(MorphologyLanguages {
            codes: talkbank_model::DeclaredLanguages::new(vec![primary_lang.clone()])?,
            origin: InputLanguageOrigin::ConfiguredWhenAbsent,
        }),
        Err(
            error @ (LanguageDeclarationError::Empty
            | LanguageDeclarationError::Rejected
            | LanguageDeclarationError::Repeated),
        ) => Err(error),
    }
}

/// Reset every existing `%mor` tier to an empty body in place, preserving
/// original dependent-tier order.
///
/// A `%gra` tier cannot be empty (it holds at least one relation), so it is
/// left where it is: injection replaces it in the same slot, and
/// [`remove_empty_morphosyntax_placeholders`] removes it together with any
/// `%mor` that stayed empty. The empty `%mor` is the one placeholder; it
/// marks the utterance as owing analysis.
pub fn clear_morphosyntax(chat_file: &mut talkbank_model::model::ChatFile) {
    for line in chat_file.lines_mut().as_mut_slice().iter_mut() {
        if let Line::Utterance(utt) = line {
            reset_mor_in_place(utt);
        }
    }
}

fn reset_mor_in_place(utterance: &mut talkbank_model::model::Utterance) {
    use talkbank_model::model::dependent_tier::MorTier;
    use talkbank_model::model::{DependentTier, Terminator};

    // Position-preserving so subsequent `replace_or_add_tier` finds
    // the same variant slot; a `retain`-removal would append the
    // re-injected tier at the end and reorder dependent tiers.
    for entry in utterance.edit_tiers().dependent_tiers.iter_mut() {
        // Assigning `entry.tier` rather than the whole entry keeps the line's
        // separator provenance, which is what "position-preserving" means
        // for a DependentTierEntry.
        if let DependentTier::Mor(_) = &entry.tier {
            entry.tier = DependentTier::Mor(MorTier::new_mor(
                Location::Unlocated,
                Vec::new(),
                Terminator::Period {
                    location: Location::Unlocated,
                },
            ));
        }
    }
}

/// Remove every `%mor` that is still empty after the inject pass, and with
/// it the utterance's `%gra`, which describes the analysis that was cleared.
pub fn remove_empty_morphosyntax_placeholders(chat_file: &mut talkbank_model::model::ChatFile) {
    use talkbank_model::model::DependentTier;

    for line in chat_file.lines_mut().as_mut_slice().iter_mut() {
        if let Line::Utterance(utt) = line {
            let owes_analysis = utt.dependent_tiers.iter().any(
                |tier| matches!(&tier.tier, DependentTier::Mor(mor) if mor.items().is_empty()),
            );
            if owes_analysis {
                utt.edit_tiers().dependent_tiers.retain(|tier| {
                    !matches!(&tier.tier, DependentTier::Mor(_) | DependentTier::Gra(_))
                });
            }
        }
    }
}

/// Clear `%mor`/`%gra` tiers only from utterances at specific ordinals.
pub fn clear_morphosyntax_selective(
    chat_file: &mut talkbank_model::model::ChatFile,
    utterance_ordinals: &std::collections::HashSet<usize>,
) {
    let mut utt_idx = 0usize;
    for line in chat_file.lines_mut().as_mut_slice().iter_mut() {
        if let Line::Utterance(utt) = line {
            if utterance_ordinals.contains(&utt_idx) {
                reset_mor_in_place(utt);
            }
            utt_idx += 1;
        }
    }
}

/// Validate that every utterance's `%mor` word count equals the main-tier
/// alignable word count.
#[must_use]
pub fn validate_mor_alignment(
    chat_file: &talkbank_model::model::ChatFile,
) -> Vec<AlignmentWarning> {
    use talkbank_model::alignment::helpers::count_tier_positions;
    use talkbank_model::model::DependentTier;

    let mut warnings = Vec::new();

    for (line_idx, line) in chat_file.lines().iter().enumerate() {
        let utt = match line {
            Line::Utterance(u) => u,
            _ => continue,
        };

        let mor_tier = utt.dependent_tiers.iter().find_map(|t| match &t.tier {
            DependentTier::Mor(m) => Some(m),
            _ => None,
        });

        let Some(mor) = mor_tier else {
            continue;
        };

        let main_count = count_tier_positions(&utt.main.content.content, PositionalDomain::Mor);
        let mor_count = mor.len();

        if main_count != mor_count {
            warnings.push(AlignmentWarning {
                line_idx,
                main_count,
                mor_count,
            });
        }
    }

    warnings
}

/// Join words with spaces and strip parentheses for morphosyntax inference.
#[must_use]
pub fn prepare_text(words: &[String]) -> String {
    let joined = words.join(" ");
    joined.replace(['(', ')'], "").trim().to_string()
}
