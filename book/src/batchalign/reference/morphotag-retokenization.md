# Morphotag Retokenization

**Status:** Current
**Last updated:** 2026-12-01 22:16 EST

## Purpose and audience

This page is the single entry point for understanding the retokenization
subsystem of `batchalign3 morphotag`. By the end you should know which mode
does what, how CHAT tokens flow through Stanza and back, where MWT hints
survive the round-trip, and how the BA3 pipeline differs from BA2. It is
aimed at a newcomer who has never read the Python or Rust morphosyntax code
before, and it links out to the deeper companion pages rather than repeating
them.

For deeper detail:

- [`reference/mwt-handling.md`](./mwt-handling.md), MWT mechanics in full.
- [`reference/stanza-limitations.md`](./stanza-limitations.md), Defect 2
  (MWT hint preservation) is the root cause of the Preserve-mode MWT
  regression discussed below.
- [`reference/l2-morphotag-status.md`](./l2-morphotag-status.md), L2 preserves
  CHAT word boundaries while retaining MWT expansion within each word.
- [`developer/commands/morphotag.md`](../developer/commands/morphotag.md),
  CLI wiring and dispatch sketch.

## The problem: CHAT tokenization vs UD tokenization don't match

CHAT transcripts and Universal Dependencies treebanks disagree on what a
"word" is, and neither disagreement is wrong in its own domain.

CHAT tokenization is defined by the CLAN manual and is conservative about
word boundaries. A transcriber writes one token per word they heard:

- **Underscore-joined fillers.** `&-you_know`, `&-sort_of`, `&-I_mean`.
- **Hyphenated compounds.** `daddy-o`, `ice-cream`. Still one token.
- **Contractions kept whole.** `don't`, `gonna`, `it's`: one CHAT word each.
- **`@s` words.** `hola@s:spa` tags an utterance-internal language switch
  without splitting the token.
- **Special forms.** `xxx`, `yyy`, `www`, `&+`, `&~` all carry semantics that
  are invisible to a UD tokenizer.

Stanza's UD tokenizer, by contrast, aims at treebank conventions:

- `don't` → `do` + `n't` (two UD words inside one Multi-Word Token, "MWT").
- `gonna` → `gon` + `na`.
- French `au` → `à` + `le`.
- Italian `lei`, when mis-split by the model, must be re-merged to match
  treebank convention.

The tension is structural, not a bug: CHAT is a transcript-preserving
convention owned by the TalkBank manual; UD is a syntactic-annotation
convention owned by the treebank community. `morphotag` exists to marry
them, and retokenization is where we decide which side wins when they
disagree.

## The two modes

`morphotag` exposes the tension as a user choice, controlled by the
`--retokenize` CLI flag and the `TokenizationMode` enum defined in
`crates/batchalign-transform/src/morphosyntax/types.rs`:

```rust
pub enum TokenizationMode {
    Preserve,           // default: CHAT main tier wins
    StanzaRetokenize,   // --retokenize: Stanza main tier wins
}
```

Request preparation resolves the effective analysis mode for the batch's
language once. `MorphosyntaxRequestMode` keeps the language and resolved mode
together through chunking and attachment preparation. The V2 encoder writes
the `retokenize` boolean from that pair. For Japanese, `--retokenize` runs
particle division first and the later morphosyntax request preserves those
tokens. For English, the same option requests Stanza retokenization directly.

```mermaid
flowchart LR
    A[Requested mode and batch language] --> B[Resolve effective analysis mode]
    B --> C[Language-bound request mode]
    C --> D[Prepare each chunk and its attachment]
    D --> E[Encode worker language and retokenize flag]
```

### Preserve mode (default, `--keeptokens`)

The CHAT main tier is the source of truth. Stanza still analyses the text
and may internally produce MWTs; when it does, BA3 merges the MWT components
back into one MOR item with clitic syntax (`~`) so that the CHAT main tier
and `%mor` stay 1:1.

- Main tier stays untouched: `*PAR: I don't know .`
- `%mor` emits a single clitic-joined item:
  `aux|do-Fin-Ind-Pres-S3~part|not`
- Mapped by `map_preserved()` in
  `crates/batchalign-transform/src/morphosyntax/sentence_mapping.rs`.

### Retokenize mode (`--retokenize`)

Stanza's tokenization is authoritative. The CHAT main tier is rewritten so
each UD word is its own CHAT word, and each UD word gets its own MOR item.

- Main tier rewritten: `*PAR: I do n't know .`
- `%mor` emits two items: `pro:sub|I aux|do-Fin-Ind-Pres-S3 part|not v|know .`
- Driven by `map_retokenized()` (same file) for the MOR side,
  and by `retokenize_utterance()` in
  `crates/batchalign-transform/src/retokenize.rs` for the main tier
  rewrite (with `parse_helpers.rs` and `rebuild.rs` as siblings under
  `crates/batchalign-transform/src/retokenize/`).
- The main tier is rebuilt from the model's own tokens: the words of the
  analysis as the model returned it, before the grammatical invariants
  rewrite it. A rewrite that adds items (the English contraction table
  expanding a `hafta` the model left whole into `have` + `to`) leaves the
  items and the tokens different in number, and the utterance is reported
  as a retokenization failure and left as it was
  (`SurfaceItems::pair` in `morphosyntax/injection.rs`): the main tier
  never gains a word the transcriber did not write.
- A special form was sent to the model as its placeholder (`xbxxx`), so its
  token is written back as the CHAT word: the text mapping holds and the
  rebuild keeps the word as written (`gumma@c`). When the model's tokens do
  not stand one per CHAT word, an utterance with a special form is reported
  instead. The rebuild and the placement read one mapping.
- The mapping exists only when the model's tokens spell the transcript's
  words exactly (after case folding): `build_word_token_mapping` in
  `retokenize.rs` returns `TextDiverged` otherwise, and the utterance is
  reported and keeps its transcript. There is no positional or length-based
  fallback: spreading words over tokens that do not spell them gives a word
  its neighbour's text.
- A merge never crosses other main-tier content. A token that joins the word
  before a retraced group, pause, event or bracket edge to the word after it
  would be written where its first word stood, moving the content between
  them; the rewrite is refused instead (`RetokenizeContext::at_boundary` in
  `retokenize/rebuild.rs`), reported with class `merge_crosses_content`.
  This also applies when the lexicon expands a shared token into several
  pieces. For an admitted merge, the first source word that owns a piece
  writes it. A later word sharing that piece writes only the pieces it first
  owns.
- So that a segmenter cannot produce such a token in the first place, every
  batch item carries the utterance's **word runs** (`retokenize::WordRuns`,
  the `runs` field of the IPC item): run lengths partitioning its words,
  where a run is a stretch of plain words with nothing between them on the
  main tier. Retraces, untranscribed material (`xxx`), pauses, events and
  bracket edges end a run; an annotated word, each word of a replacement and
  a tag separator stand alone. Cantonese retokenize hands PyCantonese one run
  at a time, so `a b [/] b c` can never segment as a token over `a` and `b c`.
  Chatter decides the runs (`talkbank_transform::extract::collect_mor_runs`,
  Chatter 0.34.3) in the same walk that decides which items are `%mor`
  words, and BA3 takes both the words and the run lengths from that one
  value (`WordRuns::from(&MorRuns)`), so the runs partition the words by
  construction. Until 2026-11-11 BA3 walked the main tier a second time with
  its own copy of the word rules and stopped the file when the two counts
  disagreed; that second walk counted an annotated non-word such as
  `&+w [=! laughs]` or `xxx [*]` and refused every file holding one.
  The walk, its refusal and `ServerError::WordRunsDisagree` are deleted.
  Items with no authority to retokenize (secondary-language spans) send
  every word as its own run.
- BA3 applies the `--lexicon` MWT dictionary once per token. A missing
  or empty entry keeps the token. An entry with one piece supplies its spelling
  and keeps the same item position. When an entry splits a token, the first
  piece keeps the token's analysis and relation. Each later piece repeats
  the analysis and attaches to the first as `FIXED`. BA3 renumbers the
  affected `%gra` positions and heads, including the terminator's. When every
  token still takes one item, BA3 uses the original positions and relations.

### Splits of one source word

A split is exclusive when its tokens belong to exactly one original word.
BA3 admits the token boundaries against that word's typed content before it
writes the pieces. For Mandarin, the cuts in `去(看)电影` can produce
`去(看) 电影` while keeping the shortening. A cut that would break a
shortening, create a wholly unspoken word, or redistribute a word-level
marker declines that utterance's split analysis with a reason. BA3 writes the
original utterance with a review note. Keep-tokens mode analyzes the
original boundaries.

Tokens shared between words use the merge path. An explicit multiword
expansion retains its source-token ownership through the mapping. It can
admit a spelling change for a plain unmarked word, as in Spanish
`decírmelo` becoming `decir me lo`.

### What happens to the other word-aligned tiers

A rewrite of the main tier is legitimate only if every tier aligned to the
main tier's words can follow it. `admit_rewrite` in
`crates/batchalign-transform/src/inject.rs` decides this once per
utterance, before anything is written, by classifying each dependent tier
exhaustively against Chatter's tier enum (`WordAlignment`). Chatter's
`AlignmentSet` is the reference for which tiers align to the main tier's
words: `%mor` (and `%gra` through it), `%pho`, `%mod`, `%sin` and `%wor`.

| Tier | Kind | When the rewrite changes its words |
| --- | --- | --- |
| `%mor`, `%gra` | derived | Replaced by the new morphology, as always. |
| `%wor` | derived (made by `align` from the main tier and the recording) | Removed. The utterance bullet is kept. Timings for the new words are unknown (a split word's sub-word timing was never measured), so none are invented; the utterance owes `align` its word timing. |
| `%pho`, `%mod`, `%sin` | authored | The rewrite is refused. The utterance is declined (`authored_tier_blocks_rewrite`, detail `authored_tiers=%pho`) and left exactly as it was, main tier and tiers alike. |
| `%modsyl`, `%phosyl`, `%phoaln`, `%phoint` | authored, aligned to `%mod`/`%pho` words rather than the main tier | Kept: a rewrite never touches the tiers they align to. |
| every other tier | not word-aligned | Kept. |

"Changes its words" is measured per tier, in the domain the tier aligns in:
`%wor` by comparing the `%wor` Chatter's projection generates from the old
and new main tiers, `%pho` and `%mod` by the Pho-domain units, `%sin` by
the Sin-domain units. A rewrite whose tokens are the transcript's own words
changes nothing, so a timed or phonologically transcribed utterance keeps
its `%wor` and its `%pho` and still gets its `%mor`.

When a `%wor` tier needs comparison, Chatter's `MainTier::clone_with_content`
takes the already-built replacement body and retains the source tier's
metadata. The comparison uses that candidate with the original tier still
in place. The replacement body travels forward with its timing decision.

The decision travels in the admitted rewrite (`AdmittedRewrite`), and its
`write()` is the only way to install the new main tier: it applies the
decision and returns it (`RewrittenWordTiming`), so new words cannot be
written beside a `%wor` that still times the old ones. The injection
collects the utterances whose `%wor` was removed (`InjectionParts::align_owed`),
and the job reports them as a `word_timing_removed` shortfall: the count,
and the first utterances with their positions and main tiers, under the
review line "word timing removed: --retokenize rewrote the words of N
utterance(s) and removed their %wor; run align to regenerate it".

So `--retokenize` naturally precedes `align`. Run after `align`, it costs an
`align` rerun for every utterance whose words it rewrote.

We chose this split because the two goals, "preserve the transcript" and
"produce UD-shaped morphology", are legitimate for different downstream
tasks. CLAN-style workflows want Preserve; UD-trained parsers and treebank
comparisons want Retokenize. Neither is a default "for everyone."

### Scoped annotations and complete expansion

An annotation belongs to its entire source word, not just the first token of
a model split. Retokenizing `I can't [= cannot] go .` produces
`I <ca n't> [= cannot] go .`. The original explanation scopes over both output
words. Existing group and quotation boundaries remain intact; an annotation
inside a group may become an inner annotated group.

Replacement targets use the same complete-expansion operation. For example,
`I cannot [: can't] go .` becomes `I cannot [: ca n't] go .`: the transcriber's
displayed `cannot` is retained, and only the selected target is expanded.
Alignment-excluded `[e]` material consumes no model positions and is unchanged.
Preserve mode does not make these main-tier changes.

`retokenize/rebuild/scoped.rs` admits all mapped words before committing any
model position. Its admitted expansion owns a nonempty set of output words
and borrows its producing context; a consumer cannot redirect its indices or
replace it with a first-token approximation. Main-tier and bracketed callers
consume that same operation. New model words use the existing grammar-backed
word-fragment constructor, not a second CHAT parser or a whole-file reparse.

The admitted UD walk retains each MWT range's surface spelling and component
ownership. A text-bound source mapping follows those components through any
lexicon expansion; it is not reconstructed from their concatenated spellings.
For example, `decírmelo [= infinitive] .` can become
`<decir me lo> [= infinitive] .` even though the component spelling loses the
accent. This does not license accent stripping or arbitrary spelling changes:
the source must match the model's surface token, and every expansion position
must be admitted before rewriting. Ordered expansion never upgrades a
length-guessed mapping into a text-bound one.

Length-guessed correspondences and tokens crossing the source annotation's
word boundary cannot establish scope and are refused. A word whose suffix,
content markings, identity or timing cannot be retained during a changed
expansion is also refused rather than stripped or copied onto a guessed token.
An unchanged single word keeps all its original structured evidence.

Any refused rebuild restores the original main tier and returns a typed
injection failure, even when counts happen to match. Final tier admission must
also succeed before the main-tier rewrite is retained. No partial expansion
certifies `InjectionResult`; the file's output boundary remains fail-closed.

## Pipeline diagram (end-to-end, both modes)

The flowchart below traces a single CHAT utterance from Rust parse to CHAT
write for both modes on the same page, so the divergence is visible at a
glance. Every node labels its source file.

```mermaid
flowchart TD
    Cha["CHAT file on disk"] --> Parse["ParsedFile::parse()\nsource-bound admission"]
    Parse --> Extract["extract_words()\n(talkbank-transform/src/extract.rs)"]
    Extract --> Collect["collect_payloads()\n(talkbank-transform/src/morphosyntax/payload.rs)"]
    Collect --> Worker["Python worker\n(batchalign/worker/_protocol.py)"]
    Worker --> Load["load_stanza_model(lang)\n(batchalign/worker/_stanza_loading.py)"]
    Load --> Infer["batch_infer_morphosyntax()\n(batchalign/inference/morphosyntax.py)"]
    Infer --> Postproc["tokenize_postprocessor\n(batchalign/inference/_tokenizer_realign.py)"]
    Postproc --> Stanza["Stanza Pipeline\n(tokenize + mwt + pos + lemma + depparse)"]
    Stanza --> Raw["UdSentence JSON\n(ipc-schema/generated)"]
    Raw --> Mode{"TokenizationMode\n(talkbank-transform/src/morphosyntax/types.rs:106)"}

    Mode -->|"Preserve"| MapMerge["map_preserved()\n(talkbank-transform/src/morphosyntax/sentence_mapping.rs)"]
    MapMerge --> InjectP["inject_morphosyntax()\n(talkbank-transform/src/inject.rs)"]
    InjectP --> Serial["validate, then WriteChat\n(the valid file's writer)"]

    Mode -->|"StanzaRetokenize"| MapExp["map_retokenized()\n(batchalign-transform/src/morphosyntax/sentence_mapping.rs)"]
    MapExp --> Retok["retokenize_utterance()\n(batchalign-transform/src/retokenize.rs)"]
    Retok --> Rebuild["rebuild_content()\n(talkbank-transform/src/retokenize/rebuild.rs)"]
    Rebuild --> InjectR["(no separate inject step)"]
    InjectR --> Serial

    Serial --> Out["CHAT file with %mor / %gra"]

    Retok -.->|"on refusal"| Refuse["Utterance left as it was\nDeclined and reported\n(batchalign-transform/src/retokenize.rs)"]
```

Both branches end with `inject_morphosyntax()`: the tier-insertion machinery is mode-agnostic.
The difference is upstream:
- **Preserve**: `map_preserved()` merges MWT components into clitics
- **StanzaRetokenize**: `map_retokenized()` expands each component into a separate MOR item, then `retokenize_utterance()` rewrites the main tier to match Stanza's tokenization before calling `inject_morphosyntax()`

## Character-DP realignment (the Python layer)

Stanza's output does not line up cleanly with CHAT words, because Stanza's
tokenizer may split, merge, or drop characters in ways that a naive 1:1
index cannot recover. `batchalign/inference/_tokenizer_realign.py` runs as
Stanza's `tokenize_postprocessor` callback and reconciles the two.

We delegate the character-level alignment itself to
`batchalign_core.align_tokens()` (a Rust function, called from the Python
postprocessor). The Python wrapper supplies two extra things:

1. A thread-local `TokenizerContext` holding `original_words` for the
   current batch. This is populated in `batch_infer_morphosyntax()` in
   `batchalign/inference/morphosyntax.py` (around line 346) and cleared
   immediately after `nlp()` returns.
2. MWT hint preservation. Stanza's tokenizer natively emits
   `(text, True)` tuples to ask its MWT processor to expand a token
   (English contractions, French `au`, Italian `dal`, etc.). When we flatten
   tuples into plain strings to hand them to the Rust char-DP aligner, that
   hint is temporarily erased. `_realign_sentence()` re-overlays the
   original tuples onto the aligner's output when lengths match and no
   merging happened, so the downstream Stanza MWT processor can still see
   the hint and fire. See Defect 2 in
   [`stanza-limitations.md`](./stanza-limitations.md) for the full story.

The sequence below shows one `nlp()` call start-to-finish. It spans a
single Python process; "Rust server" and "Stanza MWT" are in-process
components, not remote services.

```mermaid
sequenceDiagram
    participant R as "Rust server\n(batchalign)"
    participant W as "Python worker\n(batchalign/worker)"
    participant PP as "tokenize_postprocessor\n(_tokenizer_realign.py)"
    participant Align as "align_tokens (Rust)\n(batchalign_core)"
    participant MWT as "Stanza MWT processor"
    participant Tail as "pos/lemma/depparse"

    R->>W: infer_morphosyntax(words, lang)
    W->>W: set ctx.original_words = word_lists
    W->>PP: Stanza tokenize emits\n[[(don't, True), ...]]
    PP->>PP: _conform() flattens tuples to strings
    PP->>Align: align_tokens(original_words, flat_tokens, alpha2)
    Align-->>PP: merged tokens (may add MWT patches)
    PP->>PP: overlay stanza's (text,True) tuples\nwhere len(merged)==len(stanza) and text matches
    PP-->>MWT: [(don't, True), know, ...]
    MWT->>MWT: expand (don't, True) into Range(id=2-3)\nwith component words do + n't
    MWT->>Tail: UD words with Range parents
    Tail-->>W: doc.to_dict()
    W-->>R: UdSentence with Range + components

    Note over PP,MWT: If the realign step strips the<br/>tuple, MWT never fires and all<br/>contractions stay as single tokens.<br/>The overlay below prevents this.
```

The "overlay" step in `_realign_sentence()` is what keeps the hint
intact. When `len(merged) == len(stanza_tokens)` and the aligner
returned a plain string for a token whose original was a tuple with
the same text, the tuple is put back. This is not a cosmetic change:
without it Stanza's MWT processor sees a plain string and silently
skips expansion.

## MWT handling across the two modes

Both modes see the same UD output. They differ only in how they turn
`UdSentence.words` (which contains `Range(start, end)` parent tokens
followed by their components) into `Vec<Mor>`.

```mermaid
flowchart LR
    UD["UdSentence\nwith Range + components"] --> Branch{"TokenizationMode?"}

    Branch -->|"Preserve"| Merge["map_preserved()\n(crates/batchalign-transform/src/morphosyntax/sentence_mapping.rs)"]
    Merge --> Assemble["assemble_mors()\n(crates/batchalign-transform/src/morphosyntax/mapping_helpers.rs)"]
    Assemble --> OneMor["One Mor per CHAT word\naux|do~part|not"]

    Branch -->|"StanzaRetokenize"| Expand["map_retokenized()\n(crates/batchalign-transform/src/morphosyntax/sentence_mapping.rs)"]
    Expand --> PerComp["One Mor per UD component\n(skip Range parent)\naux|do + part|not"]
    PerComp --> Rewrite["retokenize_utterance()\n(crates/batchalign-transform/src/retokenize.rs)\nrewrites main tier"]

    OneMor --> Inject["inject_morphosyntax()\n(crates/batchalign-transform/src/inject.rs:119)"]
    Rewrite --> Inject
```

`map_retokenized()` skips the Range parent and returns one MOR
item per component word, in order. Retokenization admits the item count
against the surface tokens before applying the lexicon. During writeback,
the ordered token mapping gives each source word the pieces it can emit.
The rebuilt content and its dependent tiers are admitted together.

`map_preserved()` assembles the MWT components into one clitic-joined
Mor via `assemble_mors()`, so the returned vector length matches the
original CHAT word count.

## Contrast: BA2 vs BA3

BA2 is a useful oracle for **semantic** correctness of the retokenize
output, but its architecture is not an oracle we want to reproduce. The
table and diagram below report what BA2 actually does, confirmed by
reading `~/batchalign2-master/batchalign/pipelines/morphosyntax/ud.py`.

| Concern | BA2 (`ud.py`) | BA3 |
|---|---|---|
| Stanza mode | `tokenize_no_ssplit=True`, free tokenizer (NOT pretokenized). Config built in `_build_nlp()` at line 1004. | Mixed: `tokenize_pretokenized=True` for non-MWT languages and Japanese; free tokenizer with `tokenize_postprocessor` for English and other MWT languages. Config in `batchalign/worker/_stanza_loading.py` line 102-140. |
| Preserve vs retokenize branch | Single `morphoanalyze()` function at line 713 branches on the `retokenize` boolean parameter at line 833. | Typed `TokenizationMode` enum in `morphosyntax/mod.rs`; dispatch branch in `morphosyntax/inject.rs` at line 158. |
| MWT contraction fix | Inline regex on emitted %mor string at line 826: `re.sub(r"~part\|s verb\|(\w+)-Ger-S", r"~aux|is verb|\1-Part-Pres-S", mor)`. | MWT handling is type-level, not textual: `UdId::Range` parent tokens are detected in `map_preserved()` / `map_retokenized()` and mapped at the AST layer. |
| Character-DP aligner | Internal `align()` function from `batchalign.utils.dp` operating on `PayloadTarget`/`ReferenceTarget` lists, called at line 872. | Rust `align_tokens()` exposed via `batchalign_core`, called from the Python `_tokenizer_realign.py` postprocessor. Hirschberg divide-and-conquer (`crates/batchalign-transform/src/dp_align/`). |
| Main-tier rewrite | Text surgery: 14+ chained `.replace()` and `re.sub()` calls at lines 925-942, then a sanity-check reparse of the result. | AST rewrite: `rebuild_content()` walks the parsed `UtteranceContent` and splices Stanza tokens in place (`retokenize/rebuild.rs`), re-using the tree-sitter fragment parser. No string surgery. |
| `%wor` preservation | Not handled, BA2 had no `%wor` tier concept at this layer. | Retokenize-mode invalidates `%wor` bullets; FA must be re-run. See the Known Limitations section. |
| Cross-language routing | `MultilingualPipeline` with all lang alpha-2 codes (line 1058). | Per-language pipelines, with per-utterance `lang_code` dispatch in `batch_infer_morphosyntax()`. |

```mermaid
flowchart TD
    subgraph BA2 ["BA2 (Python-only, ud.py)"]
        B_In["Utterance text\n(str)"] --> B_Nlp["stanza.Pipeline\ntokenize_no_ssplit=True\nfree tokenizer"]
        B_Nlp --> B_Parse["parse_sentence()\nline 825"]
        B_Parse --> B_Regex["re.sub %mor patch\nline 826"]
        B_Regex --> B_Branch{"retokenize?"}
        B_Branch -->|"no"| B_Merge["chat_parse_utterance(line, mor, gra)\nline 956"]
        B_Branch -->|"yes"| B_Align["align() DP on chars\nline 872"]
        B_Align --> B_Surgery["14+ string replace / re.sub\nlines 925-942"]
        B_Surgery --> B_Reparse["chat_parse_utterance sanity check\nline 947"]
        B_Merge --> B_Doc["Document.content[idx] = ..."]
        B_Reparse --> B_Doc
    end

    subgraph BA3 ["BA3 (Rust + thin Python)"]
        R_In["Utterance AST\n(talkbank-model::Utterance)"] --> R_Extract["extract_words()\n(../chatter/crates/talkbank-transform/src/extract.rs)"]
        R_Extract --> R_Worker["Python worker\n(infer_morphosyntax)"]
        R_Worker --> R_Stanza["stanza.Pipeline\npretokenized or postprocessor"]
        R_Stanza --> R_Map{"TokenizationMode"}
        R_Map -->|"Preserve"| R_Merge["map_preserved()\n(crates/batchalign-transform/src/morphosyntax/sentence_mapping.rs)"]
        R_Map -->|"StanzaRetokenize"| R_Exp["map_retokenized()\n(crates/batchalign-transform/src/morphosyntax/sentence_mapping.rs)"]
        R_Exp --> R_Retok["retokenize_utterance()\n(crates/batchalign-transform/src/retokenize.rs)"]
        R_Merge --> R_Inject["inject_morphosyntax()\n(crates/batchalign-transform/src/inject.rs)"]
        R_Retok --> R_Inject
        R_Inject --> R_Ser["validate, then WriteChat\n(the valid file's writer)"]
    end
```

What BA2 got wrong that BA3 got right:

- BA2 does 14 text-surgery passes on the already-serialized utterance
  string. Each was a band-aid for a specific bug, and several interact
  with CHAT annotations (brackets, `⁎` creaky markers, `@wp` prefixes).
  BA3 never serializes in the middle of the pipeline; the main tier is
  rewritten at the AST layer.
- BA2's `re.sub` on the `%mor` string (line 826) is an ad-hoc patch for a
  specific Stanza wrong-analysis of `'s Ger-S`. BA3 addresses this at the
  UD layer in `map_ud_sentence` and `assemble_mors`.

What BA3 got wrong that BA2 got right (or at least, did simply):

- BA2 always runs the free tokenizer + postprocessor path. BA3's mix of
  `tokenize_pretokenized=True` for some languages and the postprocessor for
  others means the MWT hint preservation described above is load-bearing
  for English and other MWT languages, and a regression there silently
  disables MWT expansion without crashing. Defect 2 in
  [`stanza-limitations.md`](./stanza-limitations.md) covers the failure mode.

## Code map

| File | Role |
|---|---|
| `crates/batchalign-transform/src/morphosyntax/types.rs` | `TokenizationMode` enum (`:106`); top-level morphosyntax types |
| `crates/batchalign-transform/src/inject.rs` | Top-level `inject_morphosyntax()`: tier insertion, shared by both modes |
| `crates/batchalign-transform/src/morphosyntax/payload.rs` | Per-utterance payload collection sent to Python |
| `crates/batchalign-transform/src/retokenize.rs` | `retokenize_utterance()` entry point (`:195`); `build_word_token_mapping()` (`:67`); inline `#[cfg(test)]` tests |
| `crates/batchalign-transform/src/retokenize/rebuild.rs` | `rebuild_content()` (`:47`): AST walk that splices Stanza tokens into the `UtteranceContent` |
| `crates/batchalign-transform/src/retokenize/parse_helpers.rs` | Fragment-parser helpers (re-uses tree-sitter fragment parsing) |
| `crates/batchalign-transform/src/morphosyntax/sentence_mapping.rs` | `map_preserved()` (merge) and `map_retokenized()` (per-component) |
| `crates/batchalign-transform/src/morphosyntax/mapping_helpers.rs` | `assemble_mors()` (`:60`): clitic-join MOR construction |
| `batchalign/inference/_tokenizer_realign.py` | `TokenizerContext`, `make_tokenizer_postprocessor`, `_realign_sentence`, `_conform` |
| `batchalign/inference/morphosyntax.py` | `batch_infer_morphosyntax()`: dispatches Stanza per language, sets `original_words` |
| `batchalign/worker/_stanza_loading.py` | Per-language Stanza pipeline construction (pretokenized vs postprocessor) |

## Known limitations

- **Retokenizing removes `%wor` from the utterances it rewrites.** `%wor`
  timing is per CHAT word, and a split or merged word has no measured
  timing, so its `%wor` is removed and the job reports the utterance as
  owing `align` (see "What happens to the other word-aligned tiers" above
  and [`reference/wor-tier.md`](./wor-tier.md)). Run `--retokenize` before
  `align`.
- **Authored phonology blocks retokenization.** An utterance with `%pho`,
  `%mod` or `%sin` whose words the model would split or merge gets no
  `%mor` under `--retokenize`; it is declined and reported. `--keeptokens`
  analyses it without rewriting.
- **Phrasal-verb MWTs.** Cases like `wake@s up@s` produce
  `verb|wake part|up` with `COMPOUND-PRT` GRA deprel: the L2 merge writes
  a word the secondary attached `compound:prt` to a VERB as PART
  (`crates/batchalign-transform/src/morphosyntax/l2/merge.rs`,
  `SecondaryUdContext::is_phrasal_verb_particle`). See
  [L2 Morphotag: Phrasal verbs](l2-morphotag.md#phrasal-verbs) for the
  mechanism.
- **Pretokenized-mode languages never run the postprocessor.** For
  non-MWT languages and Japanese, `tokenize_pretokenized=True` is used and
  `_tokenizer_realign.py` is not wired in. Any future MWT additions for
  those languages must either switch to the postprocessor path or add
  equivalent Rust-side handling.
- **Mandarin retokenize uses a separate pipeline.** When `req.retokenize`
  is true and the job language is `zho`/`cmn`, `batch_infer_morphosyntax`
  lazy-loads a second pipeline with `tokenize_pretokenized=False` so
  Stanza's neural segmenter can resegment Latin+CJK mixed text. See
  [`reference/chinese-word-segmentation.md`](./chinese-word-segmentation.md).

## Testing

Rust unit tests (inline `#[cfg(test)]` blocks):

- `crates/batchalign-transform/src/retokenize.rs`: the span-join mapping
  (exact match, split and merge, diverged text and one empty side, each
  refused as `TextDiverged`), rebuild walk, diagnostics, and taint marking
  on mismatch.
- `crates/batchalign-transform/src/retokenize/rebuild.rs`: a merged token
  never crosses other main-tier content
  (`a_merged_token_never_crosses_other_main_tier_content`).
- `crates/batchalign-transform/src/morphosyntax/tests/retokenization_word_tiers.rs`:
  a split of timed Mandarin words removes `%wor` and owes `align`, an
  authored `%pho` refuses the rewrite, and a rewrite that keeps the words
  keeps `%wor` and `%pho`.
- `crates/batchalign/src/pipeline/morphosyntax/tests.rs`
  (`a_removed_wor_is_reported_as_owing_align`): the removed `%wor` reaches
  the job record and the review lines.

Rust ML golden tests:

- `crates/batchalign/tests/ml_golden/morphotag/golden.rs:158::golden_morphotag_retokenize_eng`
 , end-to-end Stanza call + retokenize on an English fixture;
  asserts specific MOR items.
- `crates/batchalign/tests/ml_golden/morphotag/golden_l2.rs:121::golden_l2_morphotag_eng_contractions`
 , L2 secondary dispatch with contractions; load-bearing for the
  MWT-hint preservation fix.

Python tests:

- `batchalign/tests/pipelines/morphosyntax/test_tokenizer_realign.py`: 25
  tests covering `_conform`, `_is_contraction`, `_realign_sentence`, and
  the MWT-hint overlay.
- `batchalign/tests/pipelines/morphosyntax/test_preserve_mwt.py`: 3 tests
  pinning the Preserve-mode MWT contract end to end.
- Adjacent files `test_preserve_mwt_end_to_end.py`, `test_retokenize_mwt.py`,
  `test_retokenize_retrace_e2e.py`, `test_retokenize_retrace_regression.py`,
  `test_retokenize_vs_engines.py` cover longer-running regressions.

To run the Rust side locally:

```bash
cargo test -p batchalign retokenize::tests
```

The ML goldens require real Stanza models and only run on a
Large/Fleet-tier host (≥ 256 GB RAM). See
[`developer/testing.md`](../developer/testing.md) for the safety rules.

## Sources verified

The diagrams and function references on this page were verified against the
following source files, read during authoring:

- `crates/batchalign-transform/src/morphosyntax/types.rs:106`: `TokenizationMode`
  enum definition.
- `crates/batchalign-transform/src/inject.rs`: top-level
  `inject_morphosyntax()` shared by both modes.
- `crates/batchalign-transform/src/retokenize.rs:195`: `retokenize_utterance`
  entry point; sibling helpers under
  `crates/batchalign-transform/src/retokenize/{parse_helpers,rebuild}.rs`.
- `crates/batchalign-transform/src/morphosyntax/sentence_mapping.rs`:
  `map_ud_sentence` (`:81`) and `map_retokenized` (`:24`).
- `batchalign/inference/_tokenizer_realign.py`: `_conform`,
  `_is_contraction` (`:120`), `_realign_sentence` (`:148`), and the
  MWT-hint overlay block.
- `batchalign/inference/morphosyntax.py`: `batch_infer_morphosyntax`
  (`:201`) and the `ctx.original_words` dispatcher around it.
- `batchalign/worker/_stanza_loading.py`: per-language Stanza pipeline
  construction; `language_capability` (the catalog entry, MWT included) and
  `load_stanza_models`.
- `crates/batchalign/tests/ml_golden/morphotag/golden.rs:158` and
  `crates/batchalign/tests/ml_golden/morphotag/golden_l2.rs:121`,
  retokenize and L2 contractions golden tests respectively.
- BA2 comparison points (`morphoanalyze`, retokenize branch, text-surgery
  block, `%mor` regex patch, `_build_nlp`, tokenizer_processor rules) were
  read against a private archive copy of
  `batchalign2-master/batchalign/pipelines/morphosyntax/ud.py`; the
  archive is not part of this public repo.
