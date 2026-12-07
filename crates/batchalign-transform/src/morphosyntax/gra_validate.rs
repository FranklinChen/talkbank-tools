//! Validation of generated `%gra` structures.

use crate::morphosyntax::MappingError;
use std::collections::HashMap;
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
fn is_self_loop_a_valid_root(rel: &GrammaticalRelation, head: SemanticWordIndex1) -> bool {
    head == rel.index() && rel.relation().as_str().eq_ignore_ascii_case("ROOT")
}

/// Validate that generated `%gra` relations form a valid dependency tree.
pub fn validate_generated_gra(gras: &[GrammaticalRelation]) -> Result<(), MappingError> {
    match IndexedRelations::admit(gras)? {
        Some(indexed) => indexed.validate(),
        None => Ok(()),
    }
}

/// An observed head-range violation, diagnosed after checking for cycles.
struct OutOfRangeHead {
    source: SemanticWordIndex1,
    head: SemanticWordIndex1,
}

enum RelationNumbering {
    Consecutive,
    Bounded,
    Sparse,
}

/// An offset into the relation list and its parallel visit state.
#[derive(Clone, Copy)]
struct RelationSlot(usize);

enum RelationOrder {
    /// Every relation's one-based word index is its one-based slot.
    Consecutive,
    /// Word indices fit the relation count. A missing entry means that no
    /// row supplied the corresponding word, and repeats keep the first row.
    Bounded(Vec<Option<RelationSlot>>),
    /// At least one word index is beyond the relation count. Store observed
    /// numbers and their first slots without allocating up to a word index.
    Sparse(HashMap<SemanticWordIndex1, RelationSlot>),
}

/// A nonempty graph with one structural root outside the terminator.
/// The index and deferred head-range finding describe the exact same slice.
struct IndexedRelations<'a> {
    relations: &'a [GrammaticalRelation],
    order: RelationOrder,
    out_of_range: Option<OutOfRangeHead>,
}

#[derive(Clone, Copy)]
enum Visit {
    Unseen,
    Active,
    Resolved,
}

impl<'a> IndexedRelations<'a> {
    fn admit(relations: &'a [GrammaticalRelation]) -> Result<Option<Self>, MappingError> {
        if relations.is_empty() {
            return Ok(None);
        }

        let last = relations.len();
        let mut numbering = RelationNumbering::Consecutive;
        let mut out_of_range = None;
        // The root scan already visits every row for an admissible graph.
        // Observe numbering and the first range failure on that same pass.
        let mut roots = relations.iter().enumerate().filter_map(|(slot, relation)| {
            let index = relation.index();
            let number = index.as_usize();
            if number != slot + 1 {
                numbering = match numbering {
                    RelationNumbering::Sparse => RelationNumbering::Sparse,
                    _ if number > last => RelationNumbering::Sparse,
                    _ => RelationNumbering::Bounded,
                };
            }
            let root = match relation.head() {
                GraHeadRef::Root => true,
                GraHeadRef::Word(head) => {
                    if out_of_range.is_none() && head.as_usize() > last {
                        out_of_range = Some(OutOfRangeHead {
                            source: index,
                            head,
                        });
                    }
                    is_self_loop_a_valid_root(relation, head)
                }
            };
            (number != last && root).then_some(index)
        });

        let Some(root) = roots.next() else {
            return Err(MappingError::InvalidRoot {
                details: format!("no ROOT relation. GRA: {:?}", relations),
            });
        };
        if let Some(second) = roots.next() {
            let indices = [root, second]
                .into_iter()
                .chain(roots)
                .map(|index| index.get())
                .collect::<Vec<_>>();
            return Err(MappingError::InvalidRoot {
                details: format!("multiple ROOT relations: {indices:?}. GRA: {relations:?}"),
            });
        }

        let order = match numbering {
            RelationNumbering::Consecutive => RelationOrder::Consecutive,
            RelationNumbering::Bounded => {
                let mut first = vec![None; last];
                for (slot, rel) in relations.iter().enumerate() {
                    first[rel.index().as_usize() - 1].get_or_insert(RelationSlot(slot));
                }
                RelationOrder::Bounded(first)
            }
            RelationNumbering::Sparse => {
                let mut first = HashMap::with_capacity(last);
                for (slot, rel) in relations.iter().enumerate() {
                    first.entry(rel.index()).or_insert(RelationSlot(slot));
                }
                RelationOrder::Sparse(first)
            }
        };
        Ok(Some(Self {
            relations,
            order,
            out_of_range,
        }))
    }

    fn validate(self) -> Result<(), MappingError> {
        let relations = self.relations;
        if let Some(word) = self.cycle_witness() {
            return Err(MappingError::CircularDependency {
                details: format!("involving word {}. GRA: {relations:?}", word.get()),
            });
        }
        if let Some(OutOfRangeHead { source, head }) = self.out_of_range {
            return Err(MappingError::InvalidHeadReference {
                details: format!(
                    "word {} points to non-existent word {}. GRA: {relations:?}",
                    source.get(),
                    head.get(),
                ),
            });
        }
        Ok(())
    }

    fn cycle_witness(&self) -> Option<SemanticWordIndex1> {
        match &self.order {
            RelationOrder::Consecutive => {
                let row_count = self.relations.len();
                self.walk_cycles(
                    |slot, _| Some(slot),
                    |word| {
                        let slot = word.as_usize() - 1;
                        (slot < row_count).then_some(RelationSlot(slot))
                    },
                )
            }
            RelationOrder::Bounded(first) => {
                self.cycle_witness_indexed(|word| first.get(word.as_usize() - 1).copied().flatten())
            }
            RelationOrder::Sparse(first) => {
                self.cycle_witness_indexed(|word| first.get(&word).copied())
            }
        }
    }

    fn cycle_witness_indexed(
        &self,
        slot_of: impl Fn(SemanticWordIndex1) -> Option<RelationSlot>,
    ) -> Option<SemanticWordIndex1> {
        // Seeds and heads resolve through the same first-occurrence index.
        self.walk_cycles(|_, word| slot_of(word), &slot_of)
    }

    fn walk_cycles(
        &self,
        seed_slot: impl Fn(RelationSlot, SemanticWordIndex1) -> Option<RelationSlot>,
        slot_of: impl Fn(SemanticWordIndex1) -> Option<RelationSlot>,
    ) -> Option<SemanticWordIndex1> {
        let mut visits = vec![Visit::Unseen; self.relations.len()];
        let mut path = Vec::new();
        for (offset, relation) in self.relations.iter().enumerate() {
            // Only the first occurrence can have been reached via the
            // index. A resolved row needs no seed lookup. An unvisited
            // duplicate still resolves through its first occurrence.
            if matches!(visits[offset], Visit::Resolved) {
                continue;
            }
            let mut next = seed_slot(RelationSlot(offset), relation.index());
            while let Some(slot) = next {
                let relation = &self.relations[slot.0];
                match visits[slot.0] {
                    Visit::Active => return Some(relation.index()),
                    Visit::Resolved => break,
                    Visit::Unseen => {
                        visits[slot.0] = Visit::Active;
                        path.push(slot);
                    }
                }
                next = match relation.head() {
                    GraHeadRef::Word(head) if !is_self_loop_a_valid_root(relation, head) => {
                        slot_of(head)
                    }
                    GraHeadRef::Root | GraHeadRef::Word(_) => None,
                };
            }
            for slot in path.drain(..) {
                visits[slot.0] = Visit::Resolved;
            }
        }
        None
    }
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

    /// Guards: Root and cycle refusals precede range refusals. The first
    /// out-of-range head is reported in supplied order, and a ROOT-labelled
    /// self-loop is accepted.
    /// Kind: policy
    /// Not a type: The number of structural roots and the first cycle witness
    /// depend on the entire graph assembled from the model's relations.
    /// State: Authored in-memory relations with distinct and overlapping faults.
    /// Concurrency: None.
    #[test]
    fn generated_gra_preserves_refusal_order_and_self_root_policy() {
        #[derive(PartialEq, Eq, Debug)]
        enum Refusal {
            Root,
            Cycle,
            Head,
        }

        let rooted = [
            rel(1, word(2), "DET"),
            rel(2, word(2), "ROOT"),
            rel(3, word(2), "PUNCT"),
        ];
        validate_generated_gra(&rooted).expect("self-headed ROOT is a structural root");

        let cases: &[(&[GrammaticalRelation], Refusal, &str)] = &[
            (
                &[
                    rel(1, word(1), "DISCOURSE"),
                    rel(2, GraHeadRef::Root, "PUNCT"),
                ],
                Refusal::Root,
                "no ROOT relation",
            ),
            (
                &[
                    rel(1, GraHeadRef::Root, "ROOT"),
                    rel(2, word(2), "ROOT"),
                    rel(3, word(99), "PUNCT"),
                ],
                Refusal::Root,
                "multiple ROOT relations: [1, 2]",
            ),
            (
                &[
                    rel(1, word(99), "NSUBJ"),
                    rel(2, word(2), "DISCOURSE"),
                    rel(3, GraHeadRef::Root, "ROOT"),
                    rel(4, word(3), "PUNCT"),
                ],
                Refusal::Cycle,
                "involving word 2",
            ),
            (
                &[
                    rel(1, word(2), "DEP"),
                    rel(2, word(3), "FLAT"),
                    rel(3, word(2), "APPOS"),
                    rel(4, GraHeadRef::Root, "ROOT"),
                    rel(5, word(4), "PUNCT"),
                ],
                Refusal::Cycle,
                "involving word 2",
            ),
            (
                &[
                    rel(2, word(99), "NSUBJ"),
                    rel(1, word(98), "DET"),
                    rel(3, GraHeadRef::Root, "ROOT"),
                    rel(4, word(3), "PUNCT"),
                ],
                Refusal::Head,
                "word 2 points to non-existent word 99",
            ),
        ];
        for (relations, expected_kind, expected_detail) in cases {
            let error = validate_generated_gra(relations).expect_err("malformed GRA is refused");
            let (kind, details) = match error {
                MappingError::InvalidRoot { details } => (Refusal::Root, details),
                MappingError::CircularDependency { details } => (Refusal::Cycle, details),
                MappingError::InvalidHeadReference { details } => (Refusal::Head, details),
                other => panic!("unexpected refusal: {other}"),
            };
            assert_eq!(kind, *expected_kind, "{details}");
            assert!(details.starts_with(expected_detail), "{details}");
        }
    }

    /// Guards: Both bounded and sparse numbering use the first edge at a
    /// repeated index and stop at an absent word. Choosing a cyclic first
    /// edge takes precedence over any out-of-range head.
    /// Kind: policy
    /// Not a type: A second edge can conflict with the first. The result
    /// depends on which one appears first in the supplied slice.
    /// State: Authored repeated edges in and beyond the relation count,
    /// with each ordering exercising the same missing-head control.
    /// Concurrency: None.
    #[test]
    fn indexed_gra_keeps_the_first_relation_at_a_repeated_index() {
        for repeated in [2, u32::MAX] {
            let mut relations = [
                rel(repeated, word(3), "OBJ"),
                rel(1, GraHeadRef::Root, "ROOT"),
                rel(repeated, word(repeated), "DISCOURSE"),
                rel(4, word(1), "PUNCT"),
            ];
            let first = validate_generated_gra(&relations);
            if repeated == 2 {
                first.expect("the first edge ends at an unrepresented word in range");
            } else {
                assert!(matches!(
                    first,
                    Err(MappingError::InvalidHeadReference { .. })
                ));
            }
            relations.swap(0, 2);
            assert!(matches!(
                validate_generated_gra(&relations),
                Err(MappingError::CircularDependency { details })
                    if details.starts_with(&format!("involving word {repeated}."))
            ));
        }
    }
}
