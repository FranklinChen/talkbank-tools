//! Select prior morphology or fresh work against one prepared current input.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use talkbank_model::model::{ChatFile, DependentTier, GraTier, LanguageCode, MorTier, Utterance};
use talkbank_model::{DeclaredLanguagesRef, LanguageDeclarationError};

use super::{
    CollectedUtterance, MorphologyInput, MorphologyPreparation, MultilingualPolicy,
    UtteranceAddress, declared_languages, needs_payload,
};
use crate::AdmittedSourceChat;
use crate::dependent_tiers::replace_or_add_tier;
use crate::diff::UtteranceDelta;
use crate::morphosyntax::{
    AdmittedUdResponse, DeclinedUtterance, InjectionError, InjectionResult,
    MatchedMorphosyntaxResponses, MwtDict, TokenizationMode,
};

/// The exact admitted prior that contributed installed morphology.
pub struct PriorMorphologyUse<'prior> {
    source: &'prior ChatFile,
    copied: NonZeroUsize,
}

impl<'prior> PriorMorphologyUse<'prior> {
    /// The number of utterances that received a pair from this source.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.copied.get()
    }

    /// Consume the proof of reuse into its actual attribution source.
    #[must_use]
    pub const fn into_source(self) -> &'prior ChatFile {
        self.source
    }
}

/// What one incremental selection walk decided: the prior that contributed
/// reused morphology, the plan for the rest, and the utterances declined
/// because their main tier has no terminator. Named, because the three come
/// from one walk and each has its own consumer.
pub struct IncrementalSelection<'prior> {
    /// The admitted prior, when at least one utterance reused its tiers.
    pub reused: Option<PriorMorphologyUse<'prior>>,
    /// The working document, ready or with work outstanding.
    pub plan: IncrementalMorphology,
    /// Utterances with words but no main-tier terminator. Neither reused nor
    /// sent to a model: a `%mor` on such an utterance is invalid, whatever
    /// produced it. In utterance order.
    pub declined: Vec<DeclinedUtterance>,
}

/// Reuse selection over an owned working document.
pub enum IncrementalMorphology {
    /// No worker is needed: every owed analysis was reused from the prior,
    /// or declined ([`IncrementalSelection::declined`]).
    Ready(ChatFile),
    /// Work is outstanding and still owns its collected document.
    Inference(PendingIncrementalMorphology),
}

/// The collected line addresses remain coupled to their unmodified document
/// until response binding and primary injection consume the plan.
pub struct PendingIncrementalMorphology {
    document: ChatFile,
    work: Vec<CollectedUtterance>,
}

impl PendingIncrementalMorphology {
    /// Read the source document for auxiliary evidence without changing its layout.
    pub const fn document(&self) -> &ChatFile {
        &self.document
    }

    /// Borrow the nonempty inputs to dispatch.
    pub fn work(&self) -> &[CollectedUtterance] {
        &self.work
    }

    /// Consume the plan and bind responses to the document that supplied it.
    pub fn inject(
        self,
        parser: &talkbank_parser::TreeSitterParser,
        responses: Vec<AdmittedUdResponse>,
        tokenization: TokenizationMode,
        mwt: &MwtDict,
    ) -> Result<(ChatFile, InjectionResult), InjectionError> {
        let Self { mut document, work } = self;
        let batch = MatchedMorphosyntaxResponses::from_admitted(work, responses)?;
        let outcome = batch.inject(parser, &mut document, tokenization, mwt)?;
        Ok((document, outcome))
    }
}

struct PriorPair<'a> {
    utterance: &'a Utterance,
    mor: &'a MorTier,
    gra: &'a GraTier,
}

impl<'a> PriorPair<'a> {
    fn from_utterance(utterance: &'a Utterance) -> Option<Self> {
        let mor = utterance
            .dependent_tiers
            .iter()
            .find_map(|entry| match &entry.tier {
                DependentTier::Mor(tier) => Some(tier),
                _ => None,
            })?;
        let gra = utterance
            .dependent_tiers
            .iter()
            .find_map(|entry| match &entry.tier {
                DependentTier::Gra(tier) => Some(tier),
                _ => None,
            })?;
        Some(Self {
            utterance,
            mor,
            gra,
        })
    }

    fn install(self, destination: &mut Utterance) {
        replace_or_add_tier(
            &mut destination.edit_tiers().dependent_tiers,
            DependentTier::Mor(self.mor.clone()),
        );
        replace_or_add_tier(
            &mut destination.edit_tiers().dependent_tiers,
            DependentTier::Gra(self.gra.clone()),
        );
    }
}

enum Selection {
    Reused,
    NeedsAnalysis(CollectedUtterance),
    ReusedWhileOwed(CollectedUtterance),
    NoAnalysis,
    /// Morphology is owed, but the main tier has no terminator: declined,
    /// and no prior pair is installed either.
    Unterminated,
}

fn select(
    current: &mut Utterance,
    address: UtteranceAddress,
    prior: Option<PriorPair<'_>>,
    current_languages: DeclaredLanguagesRef<'_>,
    prior_languages: DeclaredLanguagesRef<'_>,
    needs_payload: bool,
) -> Selection {
    if prior.is_none() && !needs_payload {
        return Selection::NoAnalysis;
    }
    let input = match MorphologyInput::from_utterance(current, current_languages) {
        MorphologyPreparation::Ready(input) => input,
        MorphologyPreparation::NoWords => return Selection::NoAnalysis,
        MorphologyPreparation::Unterminated => return Selection::Unterminated,
    };
    if let Some(prior) = prior
        && let MorphologyPreparation::Ready(previous) =
            MorphologyInput::from_utterance(prior.utterance, prior_languages)
        && previous.equivalent_to(&input)
    {
        let has_morphology = !prior.mor.items().is_empty();
        if !needs_payload || has_morphology {
            prior.install(current);
            return Selection::Reused;
        }
        // Retain the compatible pair as before, but its empty MOR does not
        // discharge the analysis obligation. Move the already-prepared item
        // out before installing the pair.
        let work = input.into_collected(address);
        prior.install(current);
        return Selection::ReusedWhileOwed(work);
    }
    if needs_payload {
        Selection::NeedsAnalysis(input.into_collected(address))
    } else {
        Selection::NoAnalysis
    }
}

/// Install compatible prior pairs and collect outstanding work in one walk.
/// Diff ranks only admit candidates. Reuse still requires complete source
/// tiers and equivalent prepared morphology input.
pub fn select_incremental_morphology<'prior>(
    prior: &'prior AdmittedSourceChat<'_>,
    mut after: ChatFile,
    deltas: &[UtteranceDelta],
    primary_language: &LanguageCode,
    policy: MultilingualPolicy,
) -> Result<IncrementalSelection<'prior>, LanguageDeclarationError> {
    let prior_languages = declared_languages(prior.document(), primary_language)?;
    let current_languages = declared_languages(&after, primary_language)?;
    let before_utterances: Vec<_> = prior.document().utterances().collect();
    let candidates: BTreeMap<_, _> = deltas
        .iter()
        .filter_map(|delta| match delta {
            UtteranceDelta::Unchanged {
                before_idx,
                after_idx,
            }
            | UtteranceDelta::SpeakerChanged {
                before_idx,
                after_idx,
            }
            | UtteranceDelta::TimingOnly {
                before_idx,
                after_idx,
            } => Some((*after_idx, *before_idx)),
            UtteranceDelta::WordsChanged { .. }
            | UtteranceDelta::Inserted { .. }
            | UtteranceDelta::Deleted { .. } => None,
        })
        .collect();
    let mut reused = 0;
    let mut work = Vec::new();
    let mut declined = Vec::new();
    let rows = after
        .lines_mut()
        .as_mut_slice()
        .iter_mut()
        .enumerate()
        .filter_map(|(line, entry)| match entry {
            talkbank_model::model::Line::Utterance(utterance) => Some((line, utterance)),
            _ => None,
        });
    for (ordinal, (line, utterance)) in rows.enumerate() {
        let address = UtteranceAddress::from_walk(line, ordinal);
        let prior = candidates
            .get(&address.utterance())
            .and_then(|prior| before_utterances.get(prior.raw()))
            .and_then(|utterance| PriorPair::from_utterance(utterance));
        let needs_payload = needs_payload(utterance, primary_language, policy);
        match select(
            utterance,
            address,
            prior,
            current_languages.as_ref(),
            prior_languages.as_ref(),
            needs_payload,
        ) {
            Selection::Reused => reused += 1,
            Selection::NeedsAnalysis(item) => work.push(item),
            Selection::ReusedWhileOwed(item) => {
                reused += 1;
                work.push(item);
            }
            Selection::NoAnalysis => {}
            Selection::Unterminated => declined.push(DeclinedUtterance::unterminated(address)),
        }
    }
    let selection = if work.is_empty() {
        IncrementalMorphology::Ready(after)
    } else {
        IncrementalMorphology::Inference(PendingIncrementalMorphology {
            document: after,
            work,
        })
    };
    Ok(IncrementalSelection {
        reused: NonZeroUsize::new(reused).map(|copied| PriorMorphologyUse {
            source: prior.document(),
            copied,
        }),
        plan: selection,
        declined,
    })
}
