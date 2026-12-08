# BUG-031 reproducer fixtures: 2026-05-07

**Status:** Reference
**Last updated:** 2026-12-08 15:30 EST

## Provenance

External bug report on 2026-05-07 against Batchalign3 utterance
segmentation for Mandarin and Cantonese: model splits cohesive
disyllabic words across utterance boundaries.

## Files

| File | Purpose |
|---|---|
| `02-input.cha` | Mandarin (`@Languages: zho`) input. Already-checked transcript with two long unsegmented utterances. |
| `02-bad-output.cha` | The current BA3 output for `02-input.cha`, byte-stable. Contains the documented bad splits (耳/朵 and 李/明). **Pinned to make BUG-031 fixes show as a diff, NOT a desired snapshot.** |
| `40517d-input.cha` | Cantonese (`@Languages: yue`) input, 283 lines. |
| `40517d-bad-output.cha` | The current BA3 output for `40517d-input.cha`, byte-stable. Contains the documented bad splits (原/來, 呢手/機, 正/確圈, etc.). **Pinned to make BUG-031 fixes show as a diff, NOT a desired snapshot.** |

## Verification

The two `*-bad-output.cha` files are byte-identical to the outputs
attached to the original bug report. Reproducible by running:

```bash
batchalign3 utseg 02-input.cha 40517d-input.cha -o /tmp/utseg-out
diff /tmp/utseg-out/02.cha       02-bad-output.cha    # → empty
diff /tmp/utseg-out/40517d.cha   40517d-bad-output.cha # → empty
```

## Status, December 2026

The `*-bad-output.cha` files stay as the May evidence; they are not
regenerated. Rerun on a December 2026 build, neither input reproduces the
documented cuts: the boundary normalization and adjacency policy added since
May changed what the model is asked and how its answer is decided. To run
them at all, the inputs needed three edits in a scratch copy, none touching
segmentation: the corrupt `@ID` corpus field (control characters and
replacement characters) written as `corpus_name`, the file named after its
`@Media`, and `unlinked` added to `@Media`, since the transcripts have no
timing.

Cuts inside a word still occur on conversational Mandarin written one
character per word, at a low rate. Mandarin utseg now removes any cut inside
a word of jieba's dictionary (`crates/batchalign-transform/src/utseg_lexical.rs`,
whose unit tests take their characters from `02-input.cha`). Names the
dictionary lacks, such as 李明, are not protected, and Cantonese is not
guarded; the reasons are in the utterance segmentation reference.
