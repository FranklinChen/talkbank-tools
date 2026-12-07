# %gra Structural Safeguards

**Last updated:** 2026-12-06

Primary morphology builds the relations while mapping UD into CHAT. The
secondary-language path offers the exact proposed relations of a prepared
Chatter splice. Both call `validate_generated_gra` before publishing the
generated grammar. A mapping refusal leaves the affected utterance unchanged.
A secondary refusal retains the primary analysis.

## Generated relation admission

One scan of a nonempty relation list checks for a single structural root
outside the terminator and records the numbering and first head beyond the
list length. A cycle takes precedence over the recorded range violation.
A head-zero relation or a self-headed relation labelled ROOT can
be a structural root. A different self-headed label is a cycle when the walk
reaches it. The mapper also checks the `%mor` chunk count against the number
of grammatical relations.

```mermaid
flowchart TD
    Primary["Primary mapper relations"] --> Root["Observe roots, numbering and first out-of-range head"]
    Secondary["Prepared secondary splice"] --> Root
    Root -->|"One non-terminator root"| Order{"Consecutive relation indices?"}
    Order -->|"Yes"| Direct["Admit direct slot lookup"]
    Order -->|"Reordered or repeated within range"| Table["Build slot table sized to the relation list"]
    Order -->|"Word index beyond range"| Sparse["Map observed word numbers to first slots"]
    Direct --> Walk["Walk each dependency path"]
    Table --> Walk
    Sparse --> Walk
    Walk -->|"Acyclic"| Range["Consume recorded head-range finding"]
    Range -->|"Admitted"| Write["Release mapping or commit splice"]
    Root -->|"Refused"| Decline["Return mapping error"]
    Walk -->|"Cycle"| Decline
    Range -->|"Refused"| Decline
```

Only a list with one non-terminator root produces an index. That index
owns a borrow of the exact relation slice and keeps the first out-of-range
head from admission. Each head resolves to a slot in that slice and its
parallel visit state. Consecutive indices use direct lookup without an
index allocation. Reordered or repeated numbers within the relation count
use a table with one optional slot per possible word. A number beyond
that range selects a sparse lookup whose allocation depends on the row
count. Both lookups retain the first occurrence of a repeated number and
preserve an absent entry. The lookup strategy is selected before the cycle
walk. Indexed paths resolve their seeds and heads through the same lookup.
The walk starts paths in supplied order.

The visit states distinguish a slot that has never been reached, a slot
active on the current path, and a resolved slot. A repeated active slot
provides the cycle witness. A path ending at a root, a resolved slot, or
a missing lookup is resolved at the cycle stage. The saved first head-range
finding determines the range refusal afterward. The walk skips resolved
rows before looking up the next seed and reuses its path buffer. An unvisited
duplicate still looks up its first occurrence.

This is the generated-grammar check. Chatter's authored CHAT validator
has a separate policy for repeated indices and observes every authored
edge. These structural checks leave linguistic judgments to the
annotation and its review.

## Verification

The validator's tests cover refusal precedence, the first cycle witness,
the first out-of-range head, self-headed roots, and reordered duplicate
indices. The mapper and L2
splice tests exercise the callers that install the resulting tiers.

```bash
cargo test --locked -p batchalign-transform --lib -- morphosyntax::gra_validate morphosyntax::l2
```

## Repeatable validator measurement

The morphology render harness can time the production validator on
authored dependency chains. The same graph runs in consecutive and
reversed order. The harness prepares and validates each chain before
timing it.

```bash
cargo run --locked --release -p batchalign-transform --example mor_render_harness -- bench-gra 1000
```

The JSON report gives the fixture revision, relation counts, order,
iterations per sample, seven raw elapsed samples per case, and median
nanoseconds per validation. It also records BLAKE3 fingerprints for
the validator source and the lockfile and reports whether debug
assertions were enabled. For a before-and-after comparison, use the
same host, profile, fixture revision, and iteration count. Changes
elsewhere in the build may still affect timing, so record the build
revision with the report. The mode exercises only generated grammar
validation.
