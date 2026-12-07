//! Conservative checkpoint storage and representation-specific work admission.

use super::*;
#[cfg(test)]
use std::num::NonZeroUsize;

/// Geometry preparation consumes the literal input exactly once. Row
/// alternatives retain this owner rather than rebuilding the graph survey.
#[derive(Debug)]
pub(super) struct SurveyedLiteralSearch<'g, 's> {
    prepared: PreparedLiteralSearch<'g, 's>,
    survey: GraphSurvey,
}

impl<'g, 's> SurveyedLiteralSearch<'g, 's> {
    pub(super) fn observe<C: WorkControl + ?Sized>(
        prepared: PreparedLiteralSearch<'g, 's>,
        control: &C,
    ) -> Result<Result<Self, LocalInterleavingRefusal>, C::Error> {
        Ok(
            GraphSurvey::observe(prepared.graph(), control)?
                .map(|survey| Self { prepared, survey }),
        )
    }

    pub(super) const fn prepared(&self) -> &PreparedLiteralSearch<'g, 's> {
        &self.prepared
    }

    /// A declared test stride enters before the survey and admission, never
    /// by mutating a plan whose work/storage were computed for another stride.
    #[cfg(test)]
    pub(super) fn testing<C: WorkControl + ?Sized>(
        prepared: PreparedLiteralSearch<'g, 's>,
        block: NonZeroUsize,
        control: &C,
    ) -> Result<Result<Self, LocalInterleavingRefusal>, C::Error> {
        Ok(
            GraphSurvey::observe_strides(prepared.graph(), Strides::Declared(block), control)?
                .map(|survey| Self { prepared, survey }),
        )
    }

    pub(super) fn into_prepared(self) -> PreparedLiteralSearch<'g, 's> {
        self.prepared
    }

    pub(super) fn project<C: WorkControl + ?Sized>(
        &self,
        representation: Representation,
        control: &C,
    ) -> Result<Result<Geometry, LocalInterleavingRefusal>, C::Error> {
        self.survey.project(
            self.prepared.reference().len(),
            self.prepared.preparation(),
            representation,
            control,
        )
    }
}

#[derive(Clone, Copy)]
pub(super) enum Representation {
    Full,
    Viable { span: usize },
}

pub(super) struct Geometry {
    pub(super) block: usize,
    pub(super) work: usize,
    pub(super) cells: usize,
}

pub(super) const fn work_refusal(required_at_least: usize) -> LocalInterleavingBudget {
    LocalInterleavingBudget::WorkBudgetExceeded {
        phase: LocalInterleavingWorkPhase::PackedSearch,
        required_at_least,
    }
}

/// Representation-independent graph preparation, observed once and retained
/// with its input owner while full and viable rows are considered.
#[derive(Debug)]
struct GraphSurvey {
    strides: Strides,
    /// Number of forward rows alive immediately before each graph slot.
    forward_live: Vec<isize>,
    peak: usize,
    word_edges: usize,
    epsilon_edges: usize,
    merges: usize,
}

#[derive(Debug)]
enum Strides {
    Automatic,
    #[cfg(test)]
    Declared(NonZeroUsize),
}

impl GraphSurvey {
    fn observe<C: WorkControl + ?Sized>(
        graph: &Graph,
        control: &C,
    ) -> Result<Result<Self, LocalInterleavingRefusal>, C::Error> {
        Self::observe_strides(graph, Strides::Automatic, control)
    }

    fn observe_strides<C: WorkControl + ?Sized>(
        graph: &Graph,
        strides: Strides,
        control: &C,
    ) -> Result<Result<Self, LocalInterleavingRefusal>, C::Error> {
        let count = graph.order.len();
        if count.saturating_add(1) > SCORE_CELLS {
            return Ok(Err(memory_refusal()));
        }
        // Survey the reverse frontier first. The forward survey then reuses
        // this buffer and leaves the actual per-slot liveness in it.
        let mut changes = vec![0isize; count + 1];
        for (slot, &node) in graph.order.iter().enumerate() {
            control.check()?;
            let first = graph.incoming[node]
                .iter()
                .map(|edge| graph.rank[edge.to])
                .min()
                .unwrap_or(slot);
            if first < slot {
                changes[first] += 1;
                changes[slot] -= 1;
            }
        }
        let peak_backward = accumulate_liveness(&mut changes, control)?;
        changes.fill(0);

        let mut word_edges = 0usize;
        let mut epsilon_edges = 0usize;
        let mut merges = 0usize;
        for (slot, &node) in graph.order.iter().enumerate() {
            control.check()?;
            let last = graph.edges[node]
                .iter()
                .map(|edge| graph.rank[edge.to])
                .max()
                .unwrap_or(slot);
            if last > slot {
                changes[slot + 1] += 1;
                changes[last + 1] -= 1;
            }
            merges = merges.saturating_add(graph.incoming[node].len().saturating_sub(1));
            for edge in &graph.edges[node] {
                if edge.word.is_some() {
                    word_edges += 1;
                } else {
                    epsilon_edges += 1;
                }
            }
        }
        changes.truncate(count);
        let peak_forward = accumulate_liveness(&mut changes, control)?;
        Ok(Ok(Self {
            strides,
            forward_live: changes,
            peak: peak_forward.max(peak_backward).saturating_add(1),
            word_edges,
            epsilon_edges,
            merges,
        }))
    }

    /// Find the lowest-storage feasible spacing over the completed survey.
    /// No candidate can resurvey the graph, change the budgets, or run proof.
    fn project<C: WorkControl + ?Sized>(
        &self,
        n: usize,
        preparation: usize,
        representation: Representation,
        control: &C,
    ) -> Result<Result<Geometry, LocalInterleavingRefusal>, C::Error> {
        control.check()?;
        let costs = LayoutCosts::new(self, n, preparation, representation);
        let slots = self.forward_live.len();
        let candidates = match self.strides {
            Strides::Automatic => {
                // Block reconstruction alone costs block_cells per slot.
                // Every larger spacing exceeds storage even with no checkpoints.
                let maximum = slots
                    .max(1)
                    .min(SCORE_CELLS.saturating_sub(costs.fixed_cells) / costs.block_cells);
                1..=maximum
            }
            #[cfg(test)]
            Strides::Declared(block) => block.get()..=block.get(),
        };
        let mut best: Option<Geometry> = None;
        let mut least_work = None;
        for block in candidates {
            control.check()?;
            let base = costs.base_cells(slots, block);
            if base > SCORE_CELLS || best.as_ref().is_some_and(|best| base > best.cells) {
                continue;
            }
            let mut retained = 0usize;
            for (index, &live) in self.forward_live.iter().step_by(block).enumerate() {
                if index.is_multiple_of(1024) {
                    control.check()?;
                }
                retained = retained.saturating_add(live as usize);
            }
            let cells = base.saturating_add(retained.saturating_mul(costs.checkpoint_cells));
            if cells > SCORE_CELLS {
                continue;
            }
            let work = costs
                .fixed_work
                .saturating_add(retained.saturating_mul(costs.checkpoint_work));
            least_work = Some(least_work.map_or(work, |old: usize| old.min(work)));
            if work <= WORK_CELLS
                && best
                    .as_ref()
                    .is_none_or(|best| (cells, work) < (best.cells, best.work))
            {
                best = Some(Geometry { block, work, cells });
            }
        }
        Ok(match best {
            Some(geometry) => Ok(geometry),
            None => Err(least_work.map_or_else(memory_refusal, |work| {
                LocalInterleavingRefusal::Budget(work_refusal(work))
            })),
        })
    }
}

fn accumulate_liveness<C: WorkControl + ?Sized>(
    changes: &mut [isize],
    control: &C,
) -> Result<usize, C::Error> {
    let mut live = 0;
    let mut peak = 0;
    for (slot, change) in changes.iter_mut().enumerate() {
        if slot.is_multiple_of(1024) {
            control.check()?;
        }
        live += *change;
        *change = live;
        peak = peak.max(live as usize);
    }
    Ok(peak)
}

const fn memory_refusal() -> LocalInterleavingRefusal {
    LocalInterleavingRefusal::Budget(LocalInterleavingBudget::MemoryBudgetExceeded)
}

/// Shared bounds for all spacings of one row representation. The block-only
/// lower bound permits pruning without summing the actual checkpoints.
struct LayoutCosts {
    fixed_cells: usize,
    fixed_work: usize,
    block_cells: usize,
    checkpoint_cells: usize,
    checkpoint_work: usize,
}

impl LayoutCosts {
    fn new(
        survey: &GraphSurvey,
        n: usize,
        preparation: usize,
        representation: Representation,
    ) -> Self {
        let width = match representation {
            Representation::Full => n,
            Representation::Viable { span } => span,
        }
        .div_ceil(64);
        let row = width.saturating_mul(BIT_WORDS);
        let row_scratch = row.saturating_add(width).saturating_add(32);
        let slots = survey.forward_live.len();
        // Initial forward, reconstruction, traceback and backward propagation.
        let passes = survey
            .word_edges
            .saturating_mul(11)
            .saturating_add(survey.epsilon_edges.saturating_mul(4))
            .saturating_add(survey.merges.saturating_mul(4))
            .saturating_add(slots.saturating_mul(3));
        let full_width = match representation {
            Representation::Full => width,
            Representation::Viable { .. } => 0,
        };
        Self {
            fixed_cells: survey
                .peak
                .saturating_mul(6)
                .saturating_add(8)
                .saturating_mul(row_scratch)
                .saturating_add(n.saturating_mul(24)),
            fixed_work: preparation
                .saturating_add(passes.saturating_mul(full_width))
                .saturating_add(slots.saturating_mul(24))
                .saturating_add(
                    survey
                        .word_edges
                        .saturating_add(survey.epsilon_edges)
                        .saturating_mul(16),
                )
                .saturating_add(n.saturating_mul(6)),
            block_cells: 2usize.saturating_mul(row_scratch),
            checkpoint_cells: row.saturating_add(8),
            checkpoint_work: full_width
                .saturating_mul(5)
                .saturating_add(survey.peak.ilog2() as usize + 2),
        }
    }

    fn base_cells(&self, slots: usize, block: usize) -> usize {
        self.fixed_cells
            .saturating_add(block.saturating_mul(self.block_cells))
            .saturating_add(slots.div_ceil(block).saturating_mul(3))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guards: Automatic admission finds the same minimum storage as the
    /// complete stride enumeration for an authored linear episode and can
    /// admit a reference that four sampled spacings refuse.
    /// Kind: policy
    /// Not a type: The actual live frontier and row width determine which
    /// stride fits and how much storage it needs.
    /// State: The real graph materializer supplies the episode geometry.
    /// Concurrency: Inputs and proof accounting are local to this test.
    #[test]
    fn searches_checkpoint_strides_the_old_samples_missed() {
        let words = vec!["word".to_owned(); 63];
        let turns = [SpeakerTurn::new("A", &words)];
        let materialized = PreparedGraph::admit(&turns)
            .expect("fixture turn")
            .materialize(&Uninterrupted)
            .expect("fixture graph");
        let graph = materialized.graph();
        let survey =
            uninterrupted(GraphSurvey::observe(graph, &Uninterrupted)).expect("graph fits");
        let automatic = uninterrupted(survey.project(256, 0, Representation::Full, &Uninterrupted))
            .expect("automatic geometry");
        let best = (1..=graph.order.len())
            .map(|block| {
                let declared = uninterrupted(GraphSurvey::observe_strides(
                    graph,
                    Strides::Declared(NonZeroUsize::new(block).expect("positive stride")),
                    &Uninterrupted,
                ))
                .expect("fixture graph fits");
                uninterrupted(declared.project(256, 0, Representation::Full, &Uninterrupted))
                    .expect("fixture stride fits")
            })
            .min_by_key(|geometry| geometry.cells)
            .expect("materialized graph has a checkpoint");
        assert_eq!(
            automatic.cells, best.cells,
            "automatic stride {} missed {}",
            automatic.block, best.block
        );

        // Find the first reference length that exhausts the old sample's
        // storage. The boundary depends on the platform's score-cell width.
        let old_stride = Strides::Declared(NonZeroUsize::new(8).expect("positive stride"));
        let sampled_survey = uninterrupted(GraphSurvey::observe_strides(
            graph,
            old_stride,
            &Uninterrupted,
        ))
        .expect("sample's graph fits");
        let mut fits = 256;
        let mut refuses = SCORE_CELLS / 24 + 1;
        while refuses - fits > 1 {
            let midpoint = fits + (refuses - fits) / 2;
            if uninterrupted(sampled_survey.project(
                midpoint,
                0,
                Representation::Full,
                &Uninterrupted,
            ))
            .is_ok()
            {
                fits = midpoint;
            } else {
                refuses = midpoint;
            }
        }
        let reference = vec!["word".to_owned(); refuses];
        let relation = Relation::new(
            materialized
                .addresses()
                .iter()
                .map(|address| turns[address.utterance].words[address.word].as_str())
                .collect(),
            &reference,
            MatchMode::Exact,
        );
        for sampled in [8, 16, 32, 64] {
            let survey = uninterrupted(SurveyedLiteralSearch::testing(
                PreparedLiteralSearch::testing(graph, &relation),
                NonZeroUsize::new(sampled).expect("positive sample"),
                &Uninterrupted,
            ))
            .expect("graph fits");
            assert!(matches!(
                uninterrupted(survey.project(Representation::Full, &Uninterrupted)),
                Err(LocalInterleavingRefusal::Budget(
                    LocalInterleavingBudget::MemoryBudgetExceeded
                ))
            ));
        }
        let survey = uninterrupted(SurveyedLiteralSearch::observe(
            PreparedLiteralSearch::testing(graph, &relation),
            &Uninterrupted,
        ))
        .expect("graph fits");
        let recovered = uninterrupted(survey.project(Representation::Full, &Uninterrupted))
            .expect("an unsampled stride fits this exact reference");
        assert!(recovered.block < 8);
    }
}
