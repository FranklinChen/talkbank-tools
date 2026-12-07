//! Prepare CHAT morphology inputs and admit UD analyses for writeback.
//!
//! Wordless utterances stop at [`MorphologyPreparation::NoWords`]. Inputs
//! with words also need their own main-tier terminator before dispatch.
//! Installation yields [`WrittenPrimary`] or a [`DeclinedUtterance`].
//! The latter carries the cause used in the file's review and job reports.
//!
//! See `book/src/batchalign/architecture/morphotag-invariants.md` for the
//! CHAT-to-morphology correspondence and its admission checks.
//!
//! # Module layout
//!
//! The morphosyntax surface is large enough that it lives in submodules:
//!
//! - [`types`]: small mapping types: `MwtDict`, `MappingContext`, `lang2`,
//!   `MappingError`, `TokenizationMode`, `MultilingualPolicy`.
//! - [`ud_types`]: UD value types: `UniversalPos`, `DepRel`, `VerbForm`,
//!   `UdId`, `UdPunctable`, `UdWord` (and its wire record `UdWordAnalysis`),
//!   the typed features `WordFeatures` with their `FeatSource` and the
//!   curated-table bundle `CuratedFeats`, `UdSentence`, `UdResponse`, the
//!   admission refusal `UdWordAdmissionError`, plus `sanitize_mor_text`.
//! - [`payload`]: payload collection (`collect_payloads`, `declared_languages`,
//!   `MorphosyntaxBatchItem`, `CollectedUtterance`, `AlignmentWarning`,
//!   `PayloadCollection`) and `%mor`/`%gra` mutation passes
//!   (`clear_morphosyntax`, `validate_mor_alignment`, `prepare_text`, etc.).
//! - [`pos_hints`]: `apply_pos_hints` + `HintOutcome`. Which languages
//!   Stanza can analyze is not decided here: the server's runtime registry
//!   (`batchalign::stanza_registry`) is the one authority.
//!
//! Every public item in those submodules is re-exported below so existing
//! consumers (`batchalign`, `batchalign-chat-ops`, the CLI, `PyO3`) keep
//! their `talkbank_transform::morphosyntax::<name>` import paths working.

pub use crate::inject::{MisalignmentClass, MisalignmentDiagnostic};

pub mod alignment;
pub mod evidence;
mod features;
mod gra_validate;
mod injection;
mod invariants;
pub mod l2;
mod lang_en;
mod lang_fr;
mod lang_it;
mod lang_ja;
pub mod lexicon;
mod mapping_helpers;
mod mapping_provenance;
mod mor_word;
mod payload;
mod pos_hints;
mod responses;
mod sentence_mapping;
mod stanza_raw;
mod synthesis;
#[cfg(test)]
mod tests;
mod types;
mod ud_types;

pub use crate::retokenize::RetokenizationInfo;
pub use evidence::{UtteranceEvidence, WordIsolation};
pub use gra_validate::validate_generated_gra;
pub use injection::{
    DeclineCause, DeclinedUtterance, InjectionError, InjectionParts, InjectionResult,
    WrittenPrimary, inject_results,
};
pub use lang_en::is_irregular;
pub use lang_fr::{FrenchPronounCase, french_pronoun_case, is_apm_noun};
pub use lang_it::{try_handle_italian_range_override, try_handle_italian_single_override};
pub use mapping_helpers::{assemble_mors, normalize_deprel, provenance_for_ud_word};
pub use mapping_provenance::{ChunkHead, ChunkProvenance, MappedItem, MorProvenance};
pub use mor_word::{Classified, Lexical, TagMarker, clean_lemma, is_clitic, map_ud_word};
pub use payload::{
    AlignmentWarning, BatchWord, CollectedUtterance, IncrementalMorphology, IncrementalSelection,
    MorphologyInput, MorphologyLanguages, MorphologyPreparation, MorphosyntaxBatchItem,
    PayloadCollection, PendingIncrementalMorphology, PriorMorphologyUse, UtteranceAddress,
    WordRole, clear_morphosyntax, clear_morphosyntax_selective, collect_payloads,
    declared_languages, prepare_text, remove_empty_morphosyntax_placeholders,
    select_incremental_morphology, validate_mor_alignment,
};
pub use pos_hints::{
    HintOutcome, PlacedPosHints, PosHintEvidence, apply_pos_hint_evidence, apply_pos_hints,
    collect_pos_hints,
};
pub use responses::{
    AdmittedUdResponse, MatchedMorphosyntaxResponses, PrimaryResponse, ResponseAdmissionError,
    ResponseCountMismatch, UdAnalysis, UnexpectedSentenceCount,
};
pub use sentence_mapping::{is_terminator_punct, map_ud_sentence};
pub use stanza_raw::*;
pub use synthesis::synthesize_special_form_mor;
pub use types::{
    MappingContext, MappingError, MultilingualPolicy, MwtDict, TokenizationMode, lang2,
};
pub(crate) use ud_types::FeatName;
pub use ud_types::{
    CuratedFeats, DepRel, FeatSource, FeatValue, UdHead, UdId, UdPunctable, UdResponse, UdSentence,
    UdWord, UdWordAdmissionError, UdWordAnalysis, UdWordId, UniversalPos, VerbForm, WordFeatures,
    sanitize_mor_text, ud_pair_value,
};
