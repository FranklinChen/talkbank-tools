//! Authored inputs for measuring the production generated-GRA validator.

use std::hint::black_box;
use std::io::Write;
use std::num::NonZeroU32;
use std::time::Instant;

use batchalign_transform::morphosyntax::validate_generated_gra;
use serde::Serialize;
use talkbank_model::GrammaticalRelationType;
use talkbank_model::model::GrammaticalRelation;

use super::Error;

const RELATION_COUNTS: [u32; 5] = [16, 64, 256, 1_024, 4_096];
const SAMPLE_COUNT: usize = 7;

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Order {
    Consecutive,
    Reversed,
}

/// Timing can only use one of the authored inputs accepted by the validator.
struct AdmittedChain {
    order: Order,
    relations: Vec<GrammaticalRelation>,
}

impl AdmittedChain {
    fn prepare(relation_count: u32, order: Order) -> Result<Self, Error> {
        // The penultimate relation is the root. Its predecessor chain and
        // final punctuation both reach it.
        let root = relation_count - 1;
        let dependency = GrammaticalRelationType::new("DEP")?;
        let punctuation = GrammaticalRelationType::new("PUNCT")?;
        let mut relations = (1..=relation_count)
            .map(|index| match index {
                _ if index == root => {
                    GrammaticalRelation::from_numbers(index, 0, GrammaticalRelationType::root())
                }
                _ if index == relation_count => {
                    GrammaticalRelation::from_numbers(index, root, punctuation.clone())
                }
                _ => GrammaticalRelation::from_numbers(index, index + 1, dependency.clone()),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if matches!(order, Order::Reversed) {
            relations.reverse();
        }
        validate_generated_gra(&relations)?;
        Ok(Self { order, relations })
    }

    fn measure(&self, iterations: NonZeroU32) -> Result<Measurement, Error> {
        let mut elapsed_ns = [0; SAMPLE_COUNT];
        for sample in &mut elapsed_ns {
            let start = Instant::now();
            for _ in 0..iterations.get() {
                black_box(validate_generated_gra(black_box(&self.relations)))?;
            }
            *sample = start.elapsed().as_nanos();
        }
        let mut ordered = elapsed_ns;
        ordered.sort_unstable();
        Ok(Measurement {
            relation_count: self.relations.len(),
            order: self.order,
            elapsed_ns,
            median_ns_per_validation: ordered[SAMPLE_COUNT / 2] / u128::from(iterations.get()),
        })
    }
}

#[derive(Serialize)]
struct Measurement {
    relation_count: usize,
    order: Order,
    elapsed_ns: [u128; SAMPLE_COUNT],
    median_ns_per_validation: u128,
}

#[derive(Serialize)]
struct Report {
    fixture: &'static str,
    validator_source_blake3: String,
    cargo_lock_blake3: String,
    debug_assertions: bool,
    iterations_per_sample: NonZeroU32,
    measurements: Vec<Measurement>,
}

pub(super) fn run(iterations: NonZeroU32, mut output: impl Write) -> Result<(), Error> {
    let mut measurements = Vec::with_capacity(RELATION_COUNTS.len() * 2);
    for count in RELATION_COUNTS {
        for order in [Order::Consecutive, Order::Reversed] {
            let chain = AdmittedChain::prepare(count, order)?;
            measurements.push(chain.measure(iterations)?);
        }
    }
    let report = Report {
        fixture: "dependency_chain_v1",
        validator_source_blake3: blake3::hash(include_bytes!(
            "../../src/morphosyntax/gra_validate.rs"
        ))
        .to_string(),
        cargo_lock_blake3: blake3::hash(include_bytes!("../../../../Cargo.lock")).to_string(),
        debug_assertions: cfg!(debug_assertions),
        iterations_per_sample: iterations,
        measurements,
    };
    serde_json::to_writer_pretty(&mut output, &report)?;
    writeln!(output)?;
    Ok(())
}
