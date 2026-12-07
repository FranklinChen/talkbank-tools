//! UD deprel newtype and deprel→POS constraint mapping.
//!
//! Provides typed distinction between UD-convention deprel labels (lowercase,
//! colon-separated) and CHAT GRA labels (uppercase, dash-separated), with a
//! single conversion boundary via [`UdDeprel::to_chat_gra`].

use talkbank_model::model::dependent_tier::GrammaticalRelationType;

use crate::morphosyntax::UniversalPos;
use crate::morphosyntax::alignment::CaseMarking;

// ---------------------------------------------------------------------------
// UdDeprel newtype
// ---------------------------------------------------------------------------

/// A Universal Dependencies dependency relation label in lowercase convention.
///
/// This is the representation Stanza produces (e.g., `"advmod"`, `"nsubj:pass"`,
/// `"flat"`). It is **not** interchangeable with CHAT GRA labels, which use
/// uppercase with dashes (e.g., `"ADVMOD"`, `"NSUBJ-PASS"`, `"FLAT"`).
///
/// Use [`to_chat_gra`](Self::to_chat_gra) to convert to the CHAT representation
/// at the serialization boundary.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UdDeprel(String);

impl UdDeprel {
    /// Wrap a raw UD deprel string. The caller is responsible for ensuring
    /// the value is in UD lowercase convention.
    pub fn new(deprel: impl Into<String>) -> Self {
        Self(deprel.into())
    }

    /// The raw UD label (lowercase, colon-separated subtypes).
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The base relation (before the first colon), e.g., `"obl"` from `"obl:arg"`.
    #[must_use]
    pub fn base(&self) -> &str {
        self.0.split(':').next().unwrap_or(&self.0)
    }

    /// Whether the primary relation can be carried onto a secondary span.
    /// The parser's `flat` fallback calls for an inference attempt even
    /// though it places no constraint on the word's category.
    pub(super) fn licenses_attachment(&self, pos: UniversalPos) -> bool {
        let base = self.base();
        base != "flat" && PosConstraint::for_base(base).contains(&pos)
    }

    /// Convert to CHAT GRA convention: uppercase, colons replaced by dashes.
    ///
    /// This is the single conversion boundary between UD and CHAT deprel
    /// representations. All GRA tier construction should go through this method.
    pub fn to_chat_gra(
        &self,
    ) -> Result<GrammaticalRelationType, crate::morphosyntax::MappingError> {
        crate::morphosyntax::mapping_helpers::normalize_deprel(&self.0, || {
            "secondary dependency projection".to_owned()
        })
    }
}

impl std::fmt::Display for UdDeprel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

// ---------------------------------------------------------------------------
// POS constraint
// ---------------------------------------------------------------------------

/// A set of valid Universal POS tags inferred from a UD dependency relation.
///
/// The mapping is cross-linguistically valid by UD design: a word functioning
/// as `advmod` must be an adverb in any language, a word functioning as `det`
/// must be a determiner, etc.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PosConstraint(AllowedPos);

/// The admitted category sets in the relation policy. None can be empty
/// and callers cannot construct a constraint independently of a relation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AllowedPos {
    Exact(UniversalPos),
    NominalArgument,
    NounOrPronoun,
    NounOrProperNoun,
    VerbOrAdjective,
    Root,
    Unconstrained,
}

impl PosConstraint {
    /// Check whether a POS tag satisfies this constraint.
    #[must_use]
    pub fn contains(&self, pos: &UniversalPos) -> bool {
        use UniversalPos::{Adj, Noun, Pron, Propn, Verb};

        match self.0 {
            AllowedPos::Exact(p) => p == *pos,
            AllowedPos::NominalArgument => matches!(pos, Noun | Pron | Propn),
            AllowedPos::NounOrPronoun => matches!(pos, Noun | Pron),
            AllowedPos::NounOrProperNoun => matches!(pos, Noun | Propn),
            AllowedPos::VerbOrAdjective => matches!(pos, Verb | Adj),
            AllowedPos::Root => matches!(pos, Verb | Noun | Adj),
            AllowedPos::Unconstrained => true,
        }
    }

    fn for_base(base: &str) -> Self {
        use AllowedPos::Exact;

        Self(match base {
            "det" => Exact(UniversalPos::Det),
            "amod" => Exact(UniversalPos::Adj),
            "advmod" => Exact(UniversalPos::Adv),
            "case" => Exact(UniversalPos::Adp),
            "mark" => Exact(UniversalPos::Sconj),
            "cc" => Exact(UniversalPos::Cconj),
            "ccomp" | "advcl" => Exact(UniversalPos::Verb),
            "aux" | "cop" => Exact(UniversalPos::Aux),
            "nummod" => Exact(UniversalPos::Num),
            "discourse" => Exact(UniversalPos::Intj),
            "punct" => Exact(UniversalPos::Punct),
            "nsubj" | "obj" | "iobj" => AllowedPos::NominalArgument,
            "obl" => AllowedPos::NounOrPronoun,
            "nmod" | "appos" | "vocative" => AllowedPos::NounOrProperNoun,
            "xcomp" | "acl" => AllowedPos::VerbOrAdjective,
            "root" => AllowedPos::Root,
            // Fallbacks, unknown labels and language-specific labels place
            // no constraint on the model's category.
            _ => AllowedPos::Unconstrained,
        })
    }
}

// ---------------------------------------------------------------------------
// Deprel → POS constraint mapping
// ---------------------------------------------------------------------------

/// Map a UD dependency relation to the set of valid UPOS tags.
///
/// This mapping encodes cross-linguistic constraints from the Universal
/// Dependencies annotation scheme. A word with deprel `advmod` must be an
/// adverb in any language; a word with deprel `det` must be a determiner.
///
/// The L2 merge uses it in one direction only: to notice that the primary's
/// relation contradicts the category the secondary model assigned, so the
/// relation is corrected. It never chooses a category.
#[must_use]
pub fn deprel_to_pos_constraint(deprel: &UdDeprel) -> PosConstraint {
    PosConstraint::for_base(deprel.base())
}

/// A category observed on the primary governor and the dependent-case
/// evidence on the word it governs. Root words cannot carry this evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ObservedGovernor {
    pub(super) pos: UniversalPos,
    pub(super) case_marking: CaseMarking,
}

impl ObservedGovernor {
    /// Infer a replacement relation when the primary label calls for one.
    pub(super) fn infer_relation(self, resolved_pos: UniversalPos) -> Option<UdDeprel> {
        match (resolved_pos, self.pos) {
            (UniversalPos::Adv, UniversalPos::Verb | UniversalPos::Adj | UniversalPos::Adv) => {
                Some(UdDeprel::new("advmod"))
            }
            (UniversalPos::Adj, UniversalPos::Noun | UniversalPos::Propn) => {
                Some(UdDeprel::new("amod"))
            }
            (UniversalPos::Det, UniversalPos::Noun | UniversalPos::Propn) => {
                Some(UdDeprel::new("det"))
            }
            (UniversalPos::Noun | UniversalPos::Propn, UniversalPos::Verb) => {
                match self.case_marking {
                    CaseMarking::Observed(_) => Some(UdDeprel::new("obl")),
                    CaseMarking::Absent => Some(UdDeprel::new("obj")),
                }
            }
            (
                UniversalPos::Noun | UniversalPos::Propn,
                UniversalPos::Noun | UniversalPos::Propn,
            ) => Some(UdDeprel::new("nmod")),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use UniversalPos::{Adj, Adp, Adv, Det, Noun, Pron, Propn, Verb};

    /// Guards: Dependency labels and their subtypes license only the prescribed
    /// categories. The `flat` fallback still prompts inference with any category.
    /// Kind: policy
    /// Not a type: The relation-to-category policy determines which actual UD
    /// labels and categories may keep their primary attachment.
    /// State: Authored relation spellings and model categories enter the real policy.
    /// Concurrency: Each relation and constraint belongs to its own case.
    #[test]
    fn primary_relation_policy_preserves_its_category_and_fallback_distinctions() {
        let constrained: &[(&str, &[UniversalPos])] = &[
            ("det", &[Det]),
            ("amod", &[Adj]),
            ("advmod", &[Adv]),
            ("case", &[Adp]),
            ("obj", &[Noun, Pron, Propn]),
            ("nsubj", &[Noun, Pron, Propn]),
            ("root", &[Verb, Noun, Adj]),
            ("obl", &[Noun, Pron]),
            ("obl:arg", &[Noun, Pron]),
            ("nmod", &[Noun, Propn]),
            ("xcomp", &[Verb, Adj]),
        ];
        for (label, allowed) in constrained {
            let relation = UdDeprel::new(*label);
            let constraint = deprel_to_pos_constraint(&relation);
            for pos in [Adp, Adj, Adv, Det, Noun, Pron, Propn, Verb] {
                let expected = allowed.contains(&pos);
                assert_eq!(constraint.contains(&pos), expected, "{label} with {pos:?}");
                assert_eq!(
                    relation.licenses_attachment(pos),
                    expected,
                    "{label} with {pos:?}"
                );
            }
        }
        for (label, can_keep) in [("flat", false), ("flat:foreign", false), ("xyzzy", true)] {
            let relation = UdDeprel::new(label);
            assert!(
                deprel_to_pos_constraint(&relation).contains(&Det),
                "{label}"
            );
            assert_eq!(relation.licenses_attachment(Det), can_keep, "{label}");
        }
    }

    /// Guards: Inference selects the relation from the resolved category and
    /// the governor evidence, with no correction for unsupported combinations.
    /// Kind: policy
    /// Not a type: The model's observed categories and case dependent determine
    /// the inferred relation by policy, including the direct/oblique distinction.
    /// State: Authored category pairs and case evidence enter real inference.
    /// Concurrency: The inference cases share no mutable model state.
    #[test]
    fn secondary_relation_inference_uses_governor_and_case_evidence() {
        use CaseMarking::Absent;
        let case = CaseMarking::Observed(
            crate::morphosyntax::UdWordId::range(1, 1)
                .next()
                .expect("case word"),
        );
        for (pos, head, marking, expected) in [
            (Adv, Adj, Absent, Some("advmod")),
            (Adv, Verb, Absent, Some("advmod")),
            (Adj, Noun, Absent, Some("amod")),
            (Det, Noun, Absent, Some("det")),
            (Noun, Verb, Absent, Some("obj")),
            (Noun, Verb, case, Some("obl")),
            (Noun, Noun, Absent, Some("nmod")),
            (Verb, Noun, Absent, None),
        ] {
            let inferred = ObservedGovernor {
                pos: head,
                case_marking: marking,
            }
            .infer_relation(pos);
            assert_eq!(
                inferred.as_ref().map(UdDeprel::as_str),
                expected,
                "{pos:?} under {head:?}, case={marking:?}"
            );
        }
    }
}
