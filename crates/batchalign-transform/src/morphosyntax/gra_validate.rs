//! Validation of generated `%gra` structures.

use crate::morphosyntax::MappingError;
use std::collections::HashSet;
use talkbank_model::alignment::{GraHeadRef, SemanticWordIndex1};
use talkbank_model::model::GrammaticalRelation;

/// Whether a self-headed relation (`head == index`) counts as a valid
/// structural root. Mirrors `talkbank_model`'s `is_valid_root_relation`:
/// a self-loop is a root only when the deprel is literally `ROOT`
/// (case-insensitive). Self-loops with any other deprel are cycles
/// per the wider validator's rule, and the L2 splice's post-validation
/// gate must agree, or a spliced utterance could pass this gate with a
/// relation shaped `N|N|DISCOURSE` (a word headed by itself under a non-root
/// label) that the validator then refuses.
fn is_self_loop_a_valid_root(rel: &GrammaticalRelation) -> bool {
    rel.head() == GraHeadRef::Word(rel.index())
        && rel.relation().as_str().eq_ignore_ascii_case("ROOT")
}

/// Whether this relation is a root: headed by ROOT, or a ROOT self-loop.
fn is_root(rel: &GrammaticalRelation) -> bool {
    rel.head() == GraHeadRef::Root || is_self_loop_a_valid_root(rel)
}

/// Validate that generated `%gra` relations form a valid dependency tree.
pub fn validate_generated_gra(gras: &[GrammaticalRelation]) -> Result<(), MappingError> {
    if gras.is_empty() {
        return Ok(());
    }

    // The last relation is the terminator's; a root there does not count as
    // the utterance's root.
    let last = gras.len();
    let non_terminator_roots: Vec<SemanticWordIndex1> = gras
        .iter()
        .filter(|rel| is_root(rel))
        .map(GrammaticalRelation::index)
        .filter(|index| index.as_usize() != last)
        .collect();

    if non_terminator_roots.is_empty() {
        return Err(MappingError::InvalidRoot {
            details: format!("no ROOT relation. GRA: {:?}", gras),
        });
    }

    if non_terminator_roots.len() > 1 {
        return Err(MappingError::InvalidRoot {
            details: format!(
                "multiple ROOT relations: {:?}. GRA: {:?}",
                non_terminator_roots
                    .iter()
                    .map(|index| index.get())
                    .collect::<Vec<_>>(),
                gras
            ),
        });
    }

    if let Some(word) = has_any_cycle_generated(gras) {
        return Err(MappingError::CircularDependency {
            details: format!("involving word {}. GRA: {:?}", word.get(), gras),
        });
    }

    for rel in gras {
        if let GraHeadRef::Word(head) = rel.head()
            && head.as_usize() > last
        {
            return Err(MappingError::InvalidHeadReference {
                details: format!(
                    "word {} points to non-existent word {}. GRA: {:?}",
                    rel.index().get(),
                    head.get(),
                    gras
                ),
            });
        }
    }

    Ok(())
}

fn has_any_cycle_generated(gras: &[GrammaticalRelation]) -> Option<SemanticWordIndex1> {
    let mut safe: HashSet<SemanticWordIndex1> = HashSet::new();
    for rel in gras {
        if safe.contains(&rel.index()) {
            continue;
        }
        let mut path: HashSet<SemanticWordIndex1> = HashSet::new();
        let mut current = rel.index();
        loop {
            if safe.contains(&current) {
                safe.extend(&path);
                break;
            }
            if path.contains(&current) {
                return Some(current);
            }
            path.insert(current);
            let Some(r) = gras.iter().find(|r| r.index() == current) else {
                safe.extend(&path);
                break;
            };
            match r.head() {
                GraHeadRef::Word(next) if !is_self_loop_a_valid_root(r) => current = next,
                // ROOT, or a ROOT self-loop: this path ends at a root.
                GraHeadRef::Root | GraHeadRef::Word(_) => {
                    safe.extend(&path);
                    break;
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One fixture relation: `index|head|label`, with the head spelled as the
    /// typed reference so the root is never a bare zero.
    fn rel(index: u32, head: GraHeadRef, label: &str) -> GrammaticalRelation {
        GrammaticalRelation::new(
            SemanticWordIndex1::new(index).expect("fixture index"),
            head,
            talkbank_model::GrammaticalRelationType::new(label).expect("valid fixture relation"),
        )
    }

    /// A head on word `index`.
    fn word(index: u32) -> GraHeadRef {
        GraHeadRef::Word(SemanticWordIndex1::new(index).expect("fixture head"))
    }

    /// Wild shape from a production run's validation log (a Cantonese
    /// utterance with an L2 splice):
    /// `1|5|NSUBJ 2|5|PUNCT 3|4|CASE 4|5|NSUBJ 5|5|DISCOURSE 6|5|DISCOURSE 7|5|PUNCT`
    /// : chunk 5 is `head=5/DISCOURSE`, a self-loop with non-ROOT
    /// deprel. The wider `chatter validate` flags this as E724;
    /// `validate_generated_gra` must agree.
    /// Guards: A spliced tree whose only candidate root is a word headed by itself under DISCOURSE is refused before it is written, matching the model validator's refusal of the same shape.
    /// Kind: policy
    /// Not a type: A self-headed relation is representable in `GrammaticalRelation` because the model admits a ROOT-labelled self-loop as a root; whether any other label on a self-loop is a cycle is a labelling rule decided over the relation string.
    /// State: none
    /// Concurrency: none
    #[test]
    fn self_loop_with_non_root_deprel_is_a_cycle() {
        let gras = vec![
            rel(1, word(5), "NSUBJ"),
            rel(2, word(5), "PUNCT"),
            rel(3, word(4), "CASE"),
            rel(4, word(5), "NSUBJ"),
            rel(5, word(5), "DISCOURSE"),
            rel(6, word(5), "DISCOURSE"),
            rel(7, word(5), "PUNCT"),
        ];
        let err = validate_generated_gra(&gras)
            .expect_err("self-loop with non-ROOT deprel must fail validation");
        assert!(
            matches!(
                err,
                MappingError::InvalidRoot { .. } | MappingError::CircularDependency { .. }
            ),
            "expected cycle/root error; got {err:?}",
        );
    }

    /// `TalkBank` variant: a self-headed relation explicitly labelled
    /// ROOT is the structural root (see `talkbank_model::GrammaticalRelation::is_root`).
    /// Must continue to validate.
    /// Guards: A word headed by itself under the label ROOT is accepted as the utterance root, so legacy TalkBank-shaped trees that the model accepts are not refused by the generation gate.
    /// Kind: policy
    /// Not a type: The self-loop root is a TalkBank convention beside UD's head-zero root; accepting both spellings is a compatibility choice made on the label text, which the relation type leaves open.
    /// State: none
    /// Concurrency: none
    #[test]
    fn self_loop_with_root_deprel_is_accepted_as_structural_root() {
        let gras = vec![
            rel(1, word(2), "DET"),
            rel(2, word(2), "ROOT"),
            rel(3, word(2), "PUNCT"),
        ];
        validate_generated_gra(&gras)
            .expect("self-headed ROOT must be accepted as structural root");
    }
}
