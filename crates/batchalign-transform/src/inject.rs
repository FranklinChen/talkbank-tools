//! Inject morphosyntax data into a CHAT AST utterance.
//!
//! After parsing %mor and %gra strings into typed Rust structures,
//! this module adds full tier structs to the utterance's dependent tiers.
//!
//! [`inject_morphosyntax`] validates alignment before injecting:
//! - MOR item count must match alignable word count (Mor domain).
//! - GRA relation count must match MOR chunk count.
//!
//! A count mismatch is always a bug in one of the three stages that
//! together make the 1-to-1 invariant hold (CHAT extraction via
//! `counts_for_tier`, Stanza tokenizer realignment via
//! `tok_ctx.original_words`, UD→Mor mapping with MWT reassembly).
//! The typed [`MisalignmentDiagnostic`] error carries the input words
//! and the expected/actual counts so the caller can triage without
//! re-running. The morphotag pipeline reports the resulting utterance decline.

use talkbank_model::Location;
use talkbank_model::WriteChat;
use talkbank_model::alignment::helpers::{
    MorAlignableWordCount, MorItemCount, PositionalDomain, count_tier_positions,
};
use talkbank_model::model::{
    DependentTier, GraTier, GrammaticalRelation, Mor, MorTier, SemanticEq, TierContentItems,
    Utterance, UtteranceContent,
};

use crate::extract::collect_utterance_content;

pub use crate::dependent_tiers::replace_or_add_tier;

/// Diagnostic data for a misalignment bug, enough to triage the failing stage
/// without re-running the pipeline.
#[derive(Debug, Clone, thiserror::Error)]
#[error(
    "morphotag misalignment: class={} expected={expected} actual={actual} \
     chat_words={chat_words:?} stanza_tokens={stanza_tokens_after_mapping:?}",
    suspected_class.as_str()
)]
pub struct MisalignmentDiagnostic {
    /// The Mor-alignable words extracted from the CHAT main tier.
    pub chat_words: Vec<String>,
    /// The tokens produced after tokenizer realignment and mapping.
    pub stanza_tokens_after_mapping: Vec<String>,
    /// Expected count: CHAT Mor-alignable words.
    pub expected: MorAlignableWordCount,
    /// Actual count: `%mor` items produced by mapping.
    pub actual: MorItemCount,
    /// Best-effort classification of the likely failing stage.
    pub suspected_class: MisalignmentClass,
}

impl MisalignmentDiagnostic {
    /// The model's tokens could not be placed on the transcript's words: no
    /// word owns them, so the words and the tokens are reported side by side.
    #[must_use]
    pub fn unplaced(words: &[crate::extract::ExtractedWord], tokens: Vec<String>) -> Self {
        Self {
            chat_words: words
                .iter()
                .map(|word| word.text.as_str().to_owned())
                .collect(),
            expected: MorAlignableWordCount::new(words.len()),
            actual: MorItemCount::new(tokens.len()),
            stanza_tokens_after_mapping: tokens,
            suspected_class: MisalignmentClass::TokensDivergeFromWords,
        }
    }
}

/// Which stage a morphotag misalignment came from, set by the code that
/// observed it. Only classes some producer sets exist: a class reached by
/// guessing named the wrong stage (every retokenize refusal was once
/// "`mwt_reassembly_bug`").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MisalignmentClass {
    /// `%mor` chunk count and `%gra` relation count disagreed at injection
    /// time. Upstream sentence-mapping likely failed to append a terminator
    /// PUNCT relation (or appended one for an utterance that doesn't have a
    /// terminator chunk). dona@s bug class.
    MorGraCountMismatch,
    /// Retokenization: a model token joins words that other main-tier
    /// content (a retrace, a pause, a bracket edge) separates.
    MergeCrossesContent,
    /// The model's tokens do not spell the transcript's words, so no word
    /// can be said to own any token.
    TokensDivergeFromWords,
    /// Diagnostic data is insufficient to classify more precisely.
    Unknown,
}

impl MisalignmentClass {
    /// Stable label for tracing and structured decision evidence.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::MorGraCountMismatch => "mor_gra_count_mismatch",
            Self::MergeCrossesContent => "merge_crosses_content",
            Self::TokensDivergeFromWords => "tokens_diverge_from_words",
            Self::Unknown => "unknown",
        }
    }
}

/// Evidence that an utterance's main tier ends in a terminator, carrying that
/// terminator: the one a `%mor` written for the utterance must end with, and
/// that its `%gra`'s final `PUNCT` relation annotates.
///
/// `%mor` and `%gra` require a terminator (Chatter's `MorTier` holds one, and
/// `MorGraTerminatorSlot` pairs it with its relation), and an utterance whose
/// main tier has none (a CA transcript may leave one unterminated) carries no
/// `%mor` or `%gra`: Chatter flags them there. So morphology is written only for an
/// utterance that has its own terminator, and never with one invented for it.
///
/// The only constructor is [`MainTierTerminator::of`], which reads the
/// utterance's main tier; there is no conversion from a bare `Terminator`.
/// Every writer here ([`inject_morphosyntax`], [`admit_morphosyntax`],
/// [`admit_rewrite`] and, through it, `retokenize_utterance`) takes this
/// value, so the only route for an unterminated utterance is to be declined
/// before its morphology is analysed, and no caller can hand the writer a
/// terminator the transcript does not have.
///
/// A terminator invented for an utterance cannot be passed:
/// ```compile_fail
/// use batchalign_transform::inject::MainTierTerminator;
/// let invented = MainTierTerminator(talkbank_model::Terminator::Period {
///     location: talkbank_model::Location::Unlocated,
/// });
/// ```
#[derive(Debug, Clone)]
pub struct MainTierTerminator(talkbank_model::Terminator);

impl MainTierTerminator {
    /// The terminator of `utterance`'s main tier, or `None` when it has none.
    #[must_use]
    pub fn of(utterance: &Utterance) -> Option<Self> {
        utterance.main.content.terminator.clone().map(Self)
    }

    /// The terminator itself, to read: as the sentence-final input a model
    /// is given, or to compare. A copy taken from here is a bare
    /// `Terminator`, which no writer accepts.
    #[must_use]
    pub const fn as_terminator(&self) -> &talkbank_model::Terminator {
        &self.0
    }
}

/// Inject parsed Mor items and GRA relations into an utterance: admit them
/// against its content ([`admit_morphosyntax`]), then write them. Atomic by
/// construction: on a refusal the utterance is unchanged.
///
/// # Errors
///
/// The [`MisalignmentDiagnostic`] [`admit_morphosyntax`] returns.
#[tracing::instrument(
    level = "info",
    skip_all,
    fields(utterance = %utterance.main.to_chat_string()),
)]
pub fn inject_morphosyntax(
    utterance: &mut Utterance,
    mors: Vec<Mor>,
    terminator: MainTierTerminator,
    gra_relations: Vec<GrammaticalRelation>,
) -> Result<(), MisalignmentDiagnostic> {
    admit_morphosyntax(utterance, mors, terminator, gra_relations)?.write();
    Ok(())
}

/// Morphology admitted for one utterance, holding that utterance: the
/// `%mor` item count equals the Mor-alignable word count of the main-tier
/// content it will annotate, and a `%gra` tier, when there is one, pairs one
/// relation with every `%mor` chunk.
///
/// Built only by [`admit_morphosyntax`] (against the utterance's own content)
/// or, inside an [`AdmittedRewrite`], by [`admit_rewrite`] (against the
/// content that will replace it), neither of which modifies anything, and
/// written only by [`AdmittedMorphology::write`] or [`AdmittedRewrite::write`],
/// which cannot fail and write the utterance they were admitted for. Every
/// refusal therefore happens before the one write, admitted tiers cannot be
/// written to another utterance, and rewritten content and its tiers are
/// installed together: a caller that declines one utterance leaves it exactly
/// as it was.
#[must_use = "admitted morphology does nothing until it is written"]
pub struct AdmittedMorphology<'u> {
    utterance: &'u mut Utterance,
    tiers: Admitted,
}

/// What admission produced. Private, so the only route to a variant is
/// admission itself.
enum Admitted {
    /// No items, for content with no Mor-alignable word.
    Nothing,
    /// A `%mor` tier alone. Some paths legitimately produce `%mor` without a
    /// paired `%gra` (e.g. utseg).
    Mor(MorTier),
    /// A `%mor` and `%gra` pair, co-constructed so their alignment holds.
    MorGra(MorTier, GraTier),
}

impl AdmittedMorphology<'_> {
    /// Install the admitted tiers. A tier the admission did not produce is
    /// removed rather than left beside new ones: a `%gra` from an earlier run
    /// indexes the earlier `%mor`'s items.
    pub fn write(self) {
        let Self { utterance, tiers } = self;
        let tiers_of = &mut utterance.edit_tiers().dependent_tiers;
        match tiers {
            Admitted::Nothing => {
                tiers_of.retain(|entry| {
                    !matches!(entry.tier, DependentTier::Mor(_) | DependentTier::Gra(_))
                });
            }
            Admitted::Mor(mor) => {
                tiers_of.retain(|entry| !matches!(entry.tier, DependentTier::Gra(_)));
                replace_or_add_tier(tiers_of, DependentTier::Mor(mor));
            }
            Admitted::MorGra(mor, gra) => {
                replace_or_add_tier(tiers_of, DependentTier::Mor(mor));
                replace_or_add_tier(tiers_of, DependentTier::Gra(gra));
            }
        }
    }
}

/// A rewrite of one utterance's main tier, admitted with the morphology that
/// annotates the new words and with what the rewrite does to the utterance's
/// other word-aligned tiers.
///
/// A rewrite is legitimate only if every tier aligned to the main tier's
/// words can follow it. [`admit_rewrite`] decides that once, for every tier
/// the utterance carries ([`WordAlignment`]): `%mor` and `%gra` follow by
/// being replaced with this admission's own tiers; a `%wor` whose words the
/// rewrite changes follows by being removed, so align regenerates it (word
/// timings below the utterance bullet are unknown after a split or merge and
/// are never invented); an authored tier (`%pho`, `%mod`, `%sin`) whose words
/// the rewrite changes cannot follow, so the rewrite is refused
/// ([`RewriteRefused::AuthoredTiers`]).
///
/// The decision travels in this value and [`AdmittedRewrite::write`] is the
/// only way to install the new main tier, so new words cannot be written
/// beside a `%wor` that still times the old ones: a stale word-aligned tier is
/// not a state the output path can reach.
#[must_use = "an admitted rewrite does nothing until it is written"]
pub struct AdmittedRewrite<'u> {
    words: AdmittedWordChange<'u>,
    morphology: Admitted,
}

impl AdmittedRewrite<'_> {
    /// Install the rewritten main tier, apply the word-timing decision made at
    /// admission, and install the admitted morphology. Returns that decision,
    /// which the caller must report: a removed `%wor` means align owes the
    /// utterance its word timing.
    pub fn write(self) -> RewrittenWordTiming {
        self.words.write(MorphologyChange::Install(self.morphology))
    }
}

/// What a written rewrite did to the utterance's word timing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use = "a removed %wor must be reported: align owes the utterance its word timing"]
pub enum RewrittenWordTiming {
    /// No `%wor` changed: the utterance had none, or the rewrite left the
    /// words it times exactly as they were.
    Unaffected,
    /// The rewrite changed the words a `%wor` timed, so the `%wor` was
    /// removed. The utterance bullet is kept; running align regenerates the
    /// word timing.
    Removed,
}

/// Why an admitted rewrite was refused. The utterance is left exactly as it
/// was.
#[derive(Debug, Clone, thiserror::Error)]
pub enum RewriteRefused {
    /// The morphology does not align with the rewritten words, or the
    /// rewrite itself could not be built.
    #[error(transparent)]
    Misaligned(#[from] MisalignmentDiagnostic),
    /// A split would change or ambiguously redistribute authored word content.
    #[error(transparent)]
    UnsafeSplit(crate::retokenize::WordKeptWhole),
    /// The rewrite changes words that authored tiers annotate.
    #[error(transparent)]
    AuthoredTiers(#[from] AuthoredTiersWouldGoStale),
}

/// The rewrite changes the words that these authored tiers annotate. They
/// were written by a person against the old words and no tool regenerates
/// them, so following the rewrite would leave them describing words the
/// main tier no longer has.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("authored_tiers={}", self.labels())]
pub struct AuthoredTiersWouldGoStale {
    /// The tiers, each once, in the order the utterance carries them.
    tiers: Vec<AuthoredWordTier>,
}

impl AuthoredTiersWouldGoStale {
    /// The tiers, each once, in the order the utterance carries them.
    #[must_use]
    pub fn tiers(&self) -> &[AuthoredWordTier] {
        &self.tiers
    }

    /// The tier labels joined by commas, as in `%pho,%mod`.
    fn labels(&self) -> String {
        self.tiers
            .iter()
            .map(|tier| tier.label())
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// An authored dependent tier aligned to the main tier's words by position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthoredWordTier {
    /// `%pho`, actual phonology, aligned in Chatter's Pho domain.
    Pho,
    /// `%mod`, model phonology, aligned in the same Pho domain as `%pho`.
    Mod,
    /// `%sin`, gesture and sign, aligned in Chatter's Sin domain.
    Sin,
}

impl AuthoredWordTier {
    /// The tier's CHAT label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pho => "%pho",
            Self::Mod => "%mod",
            Self::Sin => "%sin",
        }
    }
}

/// What one dependent tier is to the main tier's words, for deciding whether
/// a rewrite of those words can be followed.
///
/// The classification matches Chatter's tier enum exhaustively, with no
/// catch-all, so a tier Chatter adds must be classified here before this
/// crate compiles again. Chatter's `AlignmentSet` is the reference for which
/// tiers align to the main tier: `%mor` (and `%gra` through it), `%pho`,
/// `%mod`, `%sin` and the `%wor` timing sidecar. The Phon companions
/// (`%modsyl`, `%phosyl`, `%phoaln`, `%phoint`) align to the words of `%mod`
/// and `%pho`, not to the main tier, and a rewrite never touches those.
enum WordAlignment {
    /// `%mor` and `%gra`: replaced by the admission's own tiers.
    Morphology,
    /// `%wor`: generated by align from the main tier and the recording, so
    /// it can be removed and regenerated.
    DerivedTiming,
    /// Written by a person against the words; nothing regenerates it.
    Authored(AuthoredWordTier),
    /// Not aligned to the main tier's words.
    Independent,
}

impl WordAlignment {
    /// The one classification of a dependent tier. A recovered (unparsed)
    /// tier is classified as its parsed form would be.
    const fn of(tier: &DependentTier) -> Self {
        match tier {
            DependentTier::Mor(_)
            | DependentTier::UnparsedMor(_)
            | DependentTier::Gra(_)
            | DependentTier::UnparsedGra(_) => Self::Morphology,
            DependentTier::Wor(_) | DependentTier::UnparsedWor(_) => Self::DerivedTiming,
            DependentTier::Pho(_) | DependentTier::UnparsedPho(_) => {
                Self::Authored(AuthoredWordTier::Pho)
            }
            DependentTier::Mod(_) | DependentTier::UnparsedMod(_) => {
                Self::Authored(AuthoredWordTier::Mod)
            }
            DependentTier::Sin(_) | DependentTier::UnparsedSin(_) => {
                Self::Authored(AuthoredWordTier::Sin)
            }
            DependentTier::Modsyl(_)
            | DependentTier::UnparsedModsyl(_)
            | DependentTier::Phosyl(_)
            | DependentTier::UnparsedPhosyl(_)
            | DependentTier::Phoaln(_)
            | DependentTier::UnparsedPhoaln(_)
            | DependentTier::Phoint(_)
            | DependentTier::UnparsedPhoint(_)
            | DependentTier::UnreadableText(_)
            | DependentTier::Act(_)
            | DependentTier::Cod(_)
            | DependentTier::Add(_)
            | DependentTier::Com(_)
            | DependentTier::Exp(_)
            | DependentTier::Gpx(_)
            | DependentTier::Int(_)
            | DependentTier::Sit(_)
            | DependentTier::Spa(_)
            | DependentTier::Alt(_)
            | DependentTier::Coh(_)
            | DependentTier::Def(_)
            | DependentTier::Eng(_)
            | DependentTier::Err(_)
            | DependentTier::Fac(_)
            | DependentTier::Flo(_)
            | DependentTier::Gls(_)
            | DependentTier::Ort(_)
            | DependentTier::Par(_)
            | DependentTier::Tim(_)
            | DependentTier::UserDefined(_)
            | DependentTier::Unsupported(_) => Self::Independent,
        }
    }
}

/// The replacement content and its tier decision, bound to the utterance
/// that was inspected. Installation edits only the content field, retaining
/// the original main tier's metadata and parser recovery evidence.
struct AdmittedWordChange<'u> {
    utterance: &'u mut Utterance,
    content: TierContentItems,
    timing: RewrittenWordTiming,
}

impl<'u> AdmittedWordChange<'u> {
    fn admit(
        utterance: &'u mut Utterance,
        replacement: Vec<UtteranceContent>,
    ) -> Result<Self, AuthoredTiersWouldGoStale> {
        let timing = word_tier_requirements(
            &utterance.dependent_tiers,
            &utterance.main.content.content,
            &replacement,
        )?;
        let original = &utterance.main;
        let content = TierContentItems::new(replacement);
        let (content, timing) = match timing {
            TimingComparison::Absent => (content, RewrittenWordTiming::Unaffected),
            TimingComparison::Required => {
                let proposed = original.clone_with_content(content);
                let timing = if original
                    .wor_projection()
                    .generate_tier()
                    .semantic_eq(&proposed.wor_projection().generate_tier())
                {
                    RewrittenWordTiming::Unaffected
                } else {
                    RewrittenWordTiming::Removed
                };
                (proposed.content.content, timing)
            }
        };
        Ok(Self {
            utterance,
            content,
            timing,
        })
    }

    fn write(self, morphology: MorphologyChange) -> RewrittenWordTiming {
        let tiers = self.utterance.edit_tiers();
        tiers.main.content.content = self.content;
        if matches!(&morphology, MorphologyChange::Clear)
            || matches!(self.timing, RewrittenWordTiming::Removed)
        {
            tiers
                .dependent_tiers
                .retain(|entry| match WordAlignment::of(&entry.tier) {
                    WordAlignment::Morphology => {
                        matches!(&morphology, MorphologyChange::Install(_))
                    }
                    WordAlignment::DerivedTiming => {
                        matches!(self.timing, RewrittenWordTiming::Unaffected)
                    }
                    WordAlignment::Authored(_) | WordAlignment::Independent => true,
                });
        }
        if let MorphologyChange::Install(tiers) = morphology {
            AdmittedMorphology {
                utterance: self.utterance,
                tiers,
            }
            .write();
        }
        self.timing
    }
}

enum MorphologyChange {
    Install(Admitted),
    Clear,
}

enum TimingComparison {
    Absent,
    Required,
}

/// Authored tiers must follow the same words. Phonology and sign use
/// different Chatter positional domains, and both phonology tiers share
/// one comparison of these exact content slices.
struct AuthoredWordComparison<'source> {
    before: &'source [UtteranceContent],
    after: &'source [UtteranceContent],
    phonology: Option<WordCorrespondence>,
    sign: Option<WordCorrespondence>,
}

#[derive(Clone, Copy)]
enum WordCorrespondence {
    Same,
    Changed,
}

impl<'source> AuthoredWordComparison<'source> {
    fn new(before: &'source [UtteranceContent], after: &'source [UtteranceContent]) -> Self {
        Self {
            before,
            after,
            phonology: None,
            sign: None,
        }
    }

    fn for_tier(&mut self, tier: AuthoredWordTier) -> WordCorrespondence {
        let (compared, domain) = match tier {
            AuthoredWordTier::Pho | AuthoredWordTier::Mod => {
                (&mut self.phonology, PositionalDomain::Pho)
            }
            AuthoredWordTier::Sin => (&mut self.sign, PositionalDomain::Sin),
        };
        *compared.get_or_insert_with(|| compare_positional_words(self.before, self.after, domain))
    }
}

/// Reject a rewrite that would orphan an authored tier before inspecting
/// derived timing. The refusal keeps the affected labels in source order.
fn word_tier_requirements(
    tiers: &[talkbank_model::model::DependentTierEntry],
    before: &[UtteranceContent],
    after: &[UtteranceContent],
) -> Result<TimingComparison, AuthoredTiersWouldGoStale> {
    let mut authored = AuthoredWordComparison::new(before, after);
    let mut stale = Vec::new();
    let mut timing = TimingComparison::Absent;
    for entry in tiers {
        match WordAlignment::of(&entry.tier) {
            WordAlignment::Morphology | WordAlignment::Independent => {}
            WordAlignment::DerivedTiming => timing = TimingComparison::Required,
            WordAlignment::Authored(tier) => {
                if matches!(authored.for_tier(tier), WordCorrespondence::Changed)
                    && !stale.contains(&tier)
                {
                    stale.push(tier);
                }
            }
        }
    }
    if stale.is_empty() {
        Ok(timing)
    } else {
        Err(AuthoredTiersWouldGoStale { tiers: stale })
    }
}

fn compare_positional_words(
    before: &[UtteranceContent],
    after: &[UtteranceContent],
    domain: PositionalDomain,
) -> WordCorrespondence {
    let words = |content: &[UtteranceContent]| {
        let mut words = Vec::new();
        collect_utterance_content(content, domain, &mut words);
        words
    };
    let (before, after) = (words(before), words(after));
    if before.len() == after.len()
        && before
            .iter()
            .zip(&after)
            .all(|(old, new)| old.text.as_str() == new.text.as_str())
    {
        WordCorrespondence::Same
    } else {
        WordCorrespondence::Changed
    }
}

/// Admit Mor items and GRA relations against the utterance's own main-tier
/// content, without modifying anything.
///
/// # Errors
///
/// The [`MisalignmentDiagnostic`] of [`admit_tiers`].
pub fn admit_morphosyntax(
    utterance: &mut Utterance,
    mors: Vec<Mor>,
    terminator: MainTierTerminator,
    gra_relations: Vec<GrammaticalRelation>,
) -> Result<AdmittedMorphology<'_>, MisalignmentDiagnostic> {
    let tiers = admit_tiers(
        &utterance.main.content.content,
        mors,
        terminator,
        gra_relations,
    )?;
    Ok(AdmittedMorphology { utterance, tiers })
}

/// Admit a rewrite of the utterance's main-tier content to `content`, with
/// the Mor items and GRA relations that annotate it, and decide what the
/// rewrite does to the utterance's other word-aligned tiers. Modifies
/// nothing.
///
/// # Errors
///
/// [`RewriteRefused::Misaligned`] with the diagnostic of [`admit_tiers`], or
/// [`RewriteRefused::AuthoredTiers`] when the rewrite changes words an
/// authored tier annotates.
pub fn admit_rewrite(
    utterance: &mut Utterance,
    content: Vec<UtteranceContent>,
    mors: Vec<Mor>,
    terminator: MainTierTerminator,
    gra_relations: Vec<GrammaticalRelation>,
) -> Result<AdmittedRewrite<'_>, RewriteRefused> {
    let morphology = admit_tiers(&content, mors, terminator, gra_relations)?;
    let words = AdmittedWordChange::admit(utterance, content)?;
    Ok(AdmittedRewrite { words, morphology })
}

/// A division of an utterance's words, admitted against its dependent tiers.
///
/// A division rewrites the main tier BEFORE any analysis: it splits words at
/// particle boundaries, and the morphology for the divided words comes later,
/// from the ordinary pretokenized request. So unlike [`AdmittedRewrite`] it
/// carries no morphology, and it removes the `%mor` and `%gra` the utterance
/// already had, which annotate the old words: written beside the new words
/// they would misalign if the later analysis declined the utterance. `%wor`
/// follows by removal exactly as for a rewrite, and an authored tier refuses.
///
/// [`AdmittedDivision::write`] is the only way to install the divided main
/// tier, so no path writes divided words beside stale tiers.
#[must_use = "an admitted division does nothing until it is written"]
pub struct AdmittedDivision<'u>(AdmittedWordChange<'u>);

impl AdmittedDivision<'_> {
    /// Install the divided main tier, remove the morphology tiers that
    /// annotated the old words, and apply the word-timing decision made at
    /// admission. Returns that decision, which the caller must report.
    pub fn write(self) -> RewrittenWordTiming {
        self.0.write(MorphologyChange::Clear)
    }
}

/// Admit a division of the utterance's main-tier content to `content`:
/// decide what it does to the utterance's word-aligned tiers. Modifies
/// nothing.
///
/// # Errors
///
/// [`AuthoredTiersWouldGoStale`] when the division changes words an authored
/// tier (`%pho`, `%mod`, `%sin`) annotates.
pub fn admit_division(
    utterance: &mut Utterance,
    content: Vec<UtteranceContent>,
) -> Result<AdmittedDivision<'_>, AuthoredTiersWouldGoStale> {
    AdmittedWordChange::admit(utterance, content).map(AdmittedDivision)
}

/// Admit parsed Mor items and GRA relations against the main-tier content they
/// will annotate. Private: the public entries bind the result to its utterance.
///
/// Validates alignment at the point of corruption rather than deferring to
/// pre-serialization validation.
///
/// # Errors
///
/// Returns a [`MisalignmentDiagnostic`] when the 1-to-1 invariant is
/// violated (Mor count differs from the Mor-alignable CHAT word count, or the
/// `%gra` relations do not pair with the `%mor` chunks). The diagnostic
/// carries `chat_words`, `expected`, `actual`, and a `suspected_class`;
/// callers with more context (the model's tokens) may enrich it.
///
/// # Instrumentation contract
///
/// Every call emits at least one `tracing` event so an operator running with
/// `--verbose` (filter at least info) can reconstruct the path taken for any
/// utterance:
///
/// | Branch                                   | Level | Target message                        |
/// |------------------------------------------|-------|---------------------------------------|
/// | Entry (always)                           | info  | `inject_morphosyntax: enter`          |
/// | mors empty (skip)                        | info  | `inject_morphosyntax: skip empty`     |
/// | word/mor count mismatch (returns Err)    | warn  | `MOR count mismatch ...`              |
/// | %mor-only (no %gra) install              | info  | `inject_morphosyntax: mor-only`       |
/// | %mor/%gra count mismatch (returns Err)   | warn  | `%mor/%gra count mismatch ...`        |
/// | aligned (success)                        | info  | `inject_morphosyntax: aligned`        |
///
/// At the daemon's default filter (`warn`), only the two error events fire.
fn admit_tiers(
    content: &[UtteranceContent],
    mors: Vec<Mor>,
    terminator: MainTierTerminator,
    gra_relations: Vec<GrammaticalRelation>,
) -> Result<Admitted, MisalignmentDiagnostic> {
    tracing::info!(
        mor_count = mors.len(),
        gra_count = gra_relations.len(),
        "inject_morphosyntax: enter",
    );

    // The canonical N applies the CHAT manual's alignment rules
    // (`talkbank-model`'s `count_tier_positions` over the Mor domain, which
    // `Utterance::mor_alignable_word_count` also reads). Typed counts keep
    // the two sides from being swapped at this boundary.
    let word_count =
        MorAlignableWordCount::new(count_tier_positions(content, PositionalDomain::Mor));
    let mor_count = MorItemCount::new(mors.len());
    tracing::debug!(
        word_count = word_count.get(),
        mor_count = mor_count.get(),
        "inject_morphosyntax: alignment check"
    );
    if word_count.get() != mor_count.get() {
        // The 1-to-1 invariant (CHAT extraction, tokenizer realignment and
        // UD-to-Mor mapping each keep N) is violated: always a bug in one of
        // them, never an expected divergence. The word list is built only for
        // the diagnostic.
        let mut extracted = Vec::new();
        collect_utterance_content(content, PositionalDomain::Mor, &mut extracted);
        tracing::warn!(
            word_count = word_count.get(),
            mor_count = mor_count.get(),
            "MOR count mismatch: returning MisalignmentDiagnostic"
        );
        return Err(MisalignmentDiagnostic {
            chat_words: extracted
                .iter()
                .map(|w| w.text.as_ref().to_string())
                .collect(),
            // The injector sees only the mapped Mors, not the model's tokens;
            // the caller enriches with those when it has them.
            stanza_tokens_after_mapping: Vec::new(),
            expected: word_count,
            actual: mor_count,
            suspected_class: MisalignmentClass::Unknown,
        });
    }

    // Counts agree, so no items means no Mor-alignable words: content with
    // nothing to annotate, never an analysed utterance reported complete.
    if mors.is_empty() {
        tracing::info!("inject_morphosyntax: skip empty");
        return Ok(Admitted::Nothing);
    }

    // The terminator's PUNCT relation is the last of `gra_relations` (the
    // upstream AppendTrailingPunct policy); it fills the typed terminator
    // slot. No relations at all means a `%mor` alone.
    let mut item_relations = gra_relations;
    let Some(terminator_relation) = item_relations.pop() else {
        tracing::info!(mor_count = mors.len(), "inject_morphosyntax: mor-only");
        return Ok(Admitted::Mor(MorTier::new_mor(
            Location::Unlocated,
            mors,
            terminator.0,
        )));
    };
    let slot = talkbank_model::alignment::MorGraTerminatorSlot {
        terminator: terminator.0,
        relation: terminator_relation,
    };
    match talkbank_model::alignment::try_align_mor_gra(
        mors,
        item_relations,
        slot,
        Location::Unlocated,
    ) {
        Ok((mor_tier, gra_tier)) => {
            tracing::info!(
                mor_chunks = mor_tier.count_chunks(),
                gra_relations = gra_tier.relations().len(),
                "inject_morphosyntax: aligned",
            );
            Ok(Admitted::MorGra(mor_tier, gra_tier))
        }
        Err(talkbank_model::alignment::MorGraConstructionError::CountMismatch {
            mor_chunks,
            gra_relations,
        }) => {
            // dona@s bug class: upstream produced misaligned counts. The
            // chunk and relation counts travel in the typed count fields.
            tracing::warn!(
                mor_chunks,
                gra_relations,
                "%mor/%gra count mismatch: returning MisalignmentDiagnostic",
            );
            Err(MisalignmentDiagnostic {
                chat_words: Vec::new(),
                stanza_tokens_after_mapping: Vec::new(),
                expected: MorAlignableWordCount::new(mor_chunks),
                actual: MorItemCount::new(gra_relations),
                suspected_class: MisalignmentClass::MorGraCountMismatch,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use talkbank_model::model::{ChatFile, Line};
    use talkbank_parser::TreeSitterParser;

    const HELLO_CHAT: &str = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n\
@ID:\teng|test|CHI||female|||Target_Child|||\n*CHI:\thello .\n@End\n";

    fn parse_chat(text: &str) -> ChatFile {
        let parser = TreeSitterParser::new().unwrap();
        talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(text))
            .expect("fixture parses without errors")
            .into_document()
    }

    fn get_utterance(chat: &mut ChatFile, idx: usize) -> &mut Utterance {
        let mut utt_idx = 0;
        for line in chat.lines_mut() {
            if let Line::Utterance(utt) = line {
                if utt_idx == idx {
                    return utt;
                }
                utt_idx += 1;
            }
        }
        panic!("Utterance {idx} not found");
    }

    #[test]
    fn test_replace_or_add_tier_user_defined() {
        use talkbank_model::model::{NonEmptyString, UserDefinedDependentTier};

        let mut tiers = smallvec::smallvec![];

        // Add %xtra
        let xtra1 = DependentTier::UserDefined(UserDefinedDependentTier {
            label: talkbank_model::UserDefinedDependentTierLabel::new("xtra").unwrap(),
            content: Some(NonEmptyString::new("first").unwrap().into()),
            location: Location::Unlocated,
        });
        replace_or_add_tier(&mut tiers, xtra1);
        assert_eq!(tiers.len(), 1);

        // Replace %xtra with new content
        let xtra2 = DependentTier::UserDefined(UserDefinedDependentTier {
            label: talkbank_model::UserDefinedDependentTierLabel::new("xtra").unwrap(),
            content: Some(NonEmptyString::new("second").unwrap().into()),
            location: Location::Unlocated,
        });
        replace_or_add_tier(&mut tiers, xtra2);
        assert_eq!(tiers.len(), 1); // replaced, not appended

        // Verify content was replaced
        if let DependentTier::UserDefined(ud) = &tiers[0].tier {
            assert_eq!(ud.content.as_ref().map(|c| c.as_str()), Some("second"));
        } else {
            panic!("Expected UserDefined tier");
        }

        // Add %xcod (different label), should NOT replace %xtra
        let xcod = DependentTier::UserDefined(UserDefinedDependentTier {
            label: talkbank_model::UserDefinedDependentTierLabel::new("xcod").unwrap(),
            content: Some(NonEmptyString::new("code").unwrap().into()),
            location: Location::Unlocated,
        });
        replace_or_add_tier(&mut tiers, xcod);
        assert_eq!(tiers.len(), 2); // appended, not replaced
    }

    #[test]
    fn test_replace_or_add_tier_replaces_existing_wor() {
        use talkbank_model::model::WorTier;

        let mut tiers = smallvec::smallvec![talkbank_model::model::DependentTierEntry::new(
            DependentTier::Wor(WorTier::from_words(Location::Unlocated, Vec::new()))
        )];
        let replacement = DependentTier::Wor(WorTier::from_words(
            Location::Unlocated,
            vec![talkbank_model::model::Word::new(
                Location::Unlocated,
                talkbank_model::WordText::new("hello").expect("nonempty fixture word"),
            )],
        ));

        replace_or_add_tier(&mut tiers, replacement);

        assert_eq!(tiers.len(), 1);
        let DependentTier::Wor(wor) = &tiers[0].tier else {
            panic!("expected %wor tier");
        };
        assert_eq!(wor.words().count(), 1);
    }

    /// No items for an utterance that has words is a misalignment, refused
    /// with the utterance untouched: it used to be admitted as "nothing to
    /// write", so an analysed utterance could report completed morphology
    /// while keeping none, or a stale `%mor`.
    ///
    /// Guards: the word-count check runs before the empty-items shortcut, so
    ///   zero `%mor` items against one Mor-alignable word is refused with a
    ///   diagnostic naming the transcript's word and both counts, and the
    ///   document text is unchanged.
    /// Kind: boundary
    /// Not a type: the items are model output in a plain `Vec<Mor>` whose
    ///   length is only compared with the content's alignable word count at
    ///   admission; `AdmittedMorphology` already makes a partial write
    ///   unrepresentable, so what remains is the comparison and its order.
    /// State: none; the one-word `HELLO_CHAT` transcript parsed in memory.
    /// Concurrency: none; the refusal is read from a document this test owns.
    #[test]
    fn no_items_for_an_utterance_with_words_is_refused_and_leaves_it_untouched() {
        let mut chat = parse_chat(HELLO_CHAT);
        let output_before = chat.unvalidated_text().into_unvalidated_string();

        let utt = get_utterance(&mut chat, 0);
        let terminator = MainTierTerminator::of(utt).expect("`hello .` is terminated");
        let refused = inject_morphosyntax(utt, Vec::new(), terminator, Vec::new())
            .expect_err("one word, no items");
        assert_eq!((refused.expected.get(), refused.actual.get()), (1, 0));
        assert_eq!(refused.chat_words, vec!["hello".to_owned()]);
        assert_eq!(
            output_before,
            chat.unvalidated_text().into_unvalidated_string()
        );
    }
}
