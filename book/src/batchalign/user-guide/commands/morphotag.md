# morphotag

**Status:** Current
**Last modified:** {{git-dates:page}}

Add morphosyntactic analysis (`%mor` POS/lemma tiers and `%gra` dependency
tiers) to existing CHAT transcripts. Text-only, no audio involved.

---

## Language is per-file, not job-level

Morphotag has **no `--lang` flag**. Every input file's processing language
is read from that file's own `@Languages:` header at the start of the
per-file pipeline (`pipeline/morphosyntax.rs::resolve_per_file_lang`).
A single morphotag invocation can therefore process a heterogeneous
corpus, English files routed to Stanza English, Spanish files to Stanza
Spanish, Cantonese files to Stanza Chinese with the PyCantonese POS
overlay, etc., all from one command. The job's wire-level language
spec is `LanguageSpec::PerFile`, surfaced on the dashboard and JSON API
as `"per-file"`. No English placeholder is ever stored.

If a file's `@Languages:` header is missing, malformed, or names a
language that Stanza does not support, morphotag does **not** silently
fall back to English. The file is reported in the job's status with a
typed error; no new output is written for that file. Other invalid retained
CHAT also refuses the file before inference. Corrupt `%mor` or `%gra` may be
accepted only when the selected plan removes and regenerates them. Default CA
pass-through preserves those tiers and therefore requires them to be valid.
See [the complete admission contract](../../architecture/morphotag-invariants.md#input-admission-and-replacement-ownership).

Secondary-language analysis is recoverable. If analysis requested for an `@s`
span fails, the valid output is still written with successful primary/secondary
analysis and `L2|xxx` placeholders for the affected span. The file is reported
as **diagnosed**, with the number of affected spans/words, their first locations
and producer causes in the CLI/dashboard diagnostics. This is not a retryable
file failure. When the runtime explicitly reports a secondary language as
unsupported, its spans are instead listed as **exclusions**; exclusions alone
do not diagnose the file. `--no-l2-morphotag` remains an explicit opt-out, not
an analysis failure. These reports describe the current run, not past failures
that may have produced reused tiers.

---

## Quick start

```bash
# Tag one file in place, language is read from the file's @Languages header
batchalign3 morphotag file.cha

# Tag a corpus directory
batchalign3 morphotag corpus/ -o tagged/

# Retokenize main lines to match UD tokenization (expands contractions)
batchalign3 morphotag corpus/ -o out/ --retokenize

# Use remote server
batchalign3 --server http://your-server:8001 morphotag corpus/ -o out/

# Deliberately analyze CA transcripts while preserving @Options: CA
batchalign3 morphotag corpus/ -o out/ --ca-policy analyze
```

Retokenization retains an explanation over the full expanded word:
`can't [= cannot]` becomes `<ca n't> [= cannot]`. An unsafe scope or evidence
rewrite leaves that utterance as it was rather than writing incomplete
morphology. See
[the retokenization contract](../../reference/morphotag-retokenization.md#scoped-annotations-and-complete-expansion).

Japanese `--retokenize` [can divide beside independently tagged particles](../../reference/japanese-morphosyntax.md#particle-division-under---retokenize).
An unsafe cut keeps the affected word whole, and morphology still runs.
Check the job diagnostics or `%xbatchalign` for the reason. Use a full run
for Japanese division. Combining `--retokenize` with `--before` refuses a
file that requires this pass.

When the model's analysis of one utterance cannot be used (no analysis came
back, the worker could not analyse it, it does not map to `%mor`, it does not
match the utterance's words, or its tokens cannot be placed on them), that
utterance is left exactly as it was, with no `%mor` or `%gra`, and every other utterance is analysed. The file
is written and reported as needing review, naming each such utterance and
why, and the utterance itself carries a
[`%xbatchalign` note](../../reference/xbatchalign-notes.md) saying the same.
One utterance never fails the file.

To "override" the language, edit the file's `@Languages:` line. There is
no CLI shortcut, and there cannot be, because a single command may span
many languages.

---

## Pipeline

Files are processed independently under the managed worker limit; each file's
admitted utterances are batched and grouped by language for Stanza inference.
Completed files are written independently. Repeated `morphotag` runs on the same input run the full
Stanza pipeline again, text-NLP results are not cached
(`CacheTaskName` at `crates/batchalign/src/chat_ops/cache_key.rs:58`
covers only `ForcedAlignment` and `UtrAsr`).

```mermaid
flowchart TD
    start([morphotag invoked]) --> admit[One source-bound parse\nHeader-aware admission]
    admit --> ca{Honor CA pass-through?}
    ca -->|Yes: all tiers valid| decline[Strip legacy decision tiers\nPreserve ordinary comments and morphology]
    decline --> done
    ca -->|No: MOR/GRA replaced| before_check{--before path?}
    before_check -->|Yes| combination{"Requires Japanese particle division?"}
    combination -->|Yes| refused["File refused with flag guidance"]
    combination -->|No| incremental["Admit prior file, diff, reuse valid tiers"]
    before_check -->|No| collect
    incremental --> collect[collect_payloads\nOnly material requiring analysis]

    collect --> retok_check{--retokenize?}
    retok_check -->|Yes: --retokenize| stanza_retok[TokenizationMode::StanzaRetokenize\nStanza may split/merge words]
    retok_check -->|No: --keeptokens| preserve[TokenizationMode::Preserve\nKeep original tokenization]

    stanza_retok --> lang_check
    preserve --> lang_check

    lang_check{--skipmultilang?}
    lang_check -->|Yes| skip_non_primary[MultilingualPolicy::SkipNonPrimary\nSkip utterances in non-primary language]
    lang_check -->|No: --multilang| process_all[MultilingualPolicy::ProcessAll\nProcess all utterances regardless of language]

    skip_non_primary --> division
    process_all --> division
    division{"Japanese particle division selected?"}
    division -->|Yes| prepared["Divide and refresh rewritten payloads"]
    division -->|No| worker
    prepared --> worker

    worker[execute_v2(task='morphosyntax')\nprepared_text batch → Stanza NLP pipeline\nper-language semaphore-bounded dispatch]
    worker --> inject_results[inject_results → insert %mor/%gra tiers]
    inject_results --> validate[Alignment validation\n%mor word count must match main tier]

    validate --> done([Output .cha files])
```

---

## Options

### Path options

| Option | Meaning |
| --- | --- |
| `PATHS...` | Input `.cha` files or directories |
| `-o`, `--output DIR` | Output directory (omit to overwrite in place) |
| `--file-list FILE` | Read input paths from a text file |
| `--in-place` | Explicit in-place flag |

If you combine `--file-list` with in-place processing on a large corpus, do
not expect the `.cha` files on disk to rewrite one by one during the run.
`morphotag` batches and stages text-NLP work internally; the visible in-place
file updates may land only when the current invocation finishes. For long
repair runs where you want output to appear incrementally, split the file list
into smaller chunks and run those chunks sequentially.

### Morphotag options

There is **no `--lang` flag**. Each file's processing language is read
from its own `@Languages:` header. Passing `--lang` to morphotag is a
clap parse error, the CLI surface deliberately rejects it. See the
"Language is per-file, not job-level" section above for the rationale.

| Option | Default | Meaning |
| --- | --- | --- |
| `--retokenize` / `--keeptokens` | `--keeptokens` | Retokenize main lines to UD tokenization (may split/merge words), or preserve existing tokenization |
| `--skipmultilang` / `--multilang` | `--multilang` | Skip utterances in non-primary languages, or process all |
| `--lexicon FILE` |: | Comma-separated manual lexicon override file (read on client, injected as typed options) |
| `--no-l2-morphotag` | off | Opt out of L2 dispatch. With this flag, `@s` code-switched words emit `L2\|xxx` placeholders instead of real POS/lemma/deprel annotations (legacy behavior, kept for reproducibility of older analyses) |
| `--no-pos-hints` | off | Opt out of transcriber `$POS` hint respect. By default, after morphotag the pipeline overrides any `%mor` POS that disagrees with the CLAN→UD-mapped hint on main-tier words carrying `$POS` suffixes. Lemma and features from Stanza are preserved. Pass `--no-pos-hints` to skip the override pass and keep Stanza's POS as-is. See [Transcriber `$POS` Hints](../../reference/pos-hints.md) for the mechanism and coverage table |
| `--ca-policy honor\|analyze` | `honor` | Honor `@Options: CA` pass-through, or explicitly run morphotag while preserving that header. Use `analyze` only when the corpus reconstruction record calls for an analyzed CA edition |
| `--before PATH` |: | Previous version of the file for incremental processing (skip unchanged utterances) |

A declared `--before` input must be readable UTF-8. If that read fails, the
file reports `Failed to read declared prior input` with the IO reason and stops
before inference. Correct the prior path or contents and retry. Each readable
current/prior pair is retained through its file's inference and publication.

## `@Options: CA` files pass through by default

Under the default `--ca-policy honor`, a valid transcript declaring
`@Options: CA` passes through without regenerating `%mor` / `%gra` or adding
processing provenance. The parsed header and submitted policy make this
choice; per-utterance CA notation does not independently disable morphology.
`--ca-policy analyze` selects normal analysis while retaining the header.

A CA transcript may leave an utterance without a terminator. `%mor` and `%gra`
end with the utterance's own terminator, so under `--ca-policy analyze` an
utterance whose main tier has no terminator gets no `%mor` or `%gra`: it is
not sent to the model, it is left exactly as it was, and it is reported as
declined ("the main tier has no terminator, and %mor and %gra need one";
`no_main_tier_terminator` in the job record), with a
[`%xbatchalign` note](../../reference/xbatchalign-notes.md) on the utterance.
No terminator is ever invented for it. Every terminated utterance is analysed
as usual, and its `%mor` ends with its own terminator (`?`, `!`, `+...` and
so on), never a substituted period. The default `honor` policy is
unchanged: the transcript passes through as submitted.

This is current compatibility behavior, not a claim that CA-marked speech
cannot benefit from morphology. CA notation alone does not require this option.
For a reconstruction that does not need its format exceptions, do not add it
merely because an older edition did. Preserve meaning and validate any removal.
See the [Options reference](../../reference/chat-options.md) for the separate
`NoAlign` behavior, historical assumptions and current align-side `%wor` effect.

---

## What changes in the `.cha` file

- `%mor` tier added or replaced with POS tags and lemmas per word
- `%gra` tier added or replaced with dependency relations
- A provenance `@Comment` naming the Stanza models that ran, and counting any
  values that had to be repaired because Stanza produced a label outside
  Universal Dependencies, padding as a feature value (`Case=<PAD>`), a
  misspelled feature name, or punctuation alone as a word's lemma
  (`ud_repairs=`, absent when there were none).
  See [Provenance](../provenance.md#repaired-relations)
- Main tier text may be retokenized when `--retokenize` is set
- Special `@Options: dummy` notation is auto-detected and preserved
- No audio is involved; this is a text-only transform

---

## Language routing

The language for each file is read from its `@Languages:` header (first
declared language). Individual utterances tagged with a `[- lang]` precode
are routed to the appropriate language-specific Stanza model regardless of
the file-level language. There is no CLI override, see the "Language is
per-file, not job-level" section at the top of this page.

For Cantonese, files declared with primary `@Languages: yue` route to
Stanza's Chinese (`zh`) pipeline with a PyCantonese POS overlay applied
after Stanza finishes (Stanza zh scores ~50% on Cantonese vocabulary;
PyCantonese ~94%, only `upos` is replaced; lemma and dependency parse
from Stanza are preserved). Mandarin files (`zho` / `cmn`) use Stanza zh
without the PyCantonese overlay. See
[Cantonese language details](../../reference/languages/cantonese.md) and
[Mandarin](../../reference/languages/mandarin.md).

See [Language Routing](../../../architecture/language-and-multilingual/language-routing.md#per-utterance-routing-into-stanza).

## `--retokenize` warning

`--retokenize` allows Stanza to split or merge words on the main tier to match
UD tokenization (e.g. expanding "don't" → "do n't"). What that does to the
utterance's other tiers:

- `%wor`: when the words it times change, it is removed (the utterance
  bullet stays) and the job reports "word timing removed ... run align to
  regenerate it", naming the utterances. Run `--retokenize` before `align`;
  run after it, it costs an `align` rerun for the rewritten utterances.
- `%pho`, `%mod`, `%sin`: these are written by a person and nothing
  regenerates them, so an utterance carrying one whose words would change is
  not rewritten. It is left as it was, without new `%mor`, and reported as
  declined ("retokenizing would change words its %pho, %mod or %sin
  annotates").
- An utterance whose words the model leaves as they are keeps every tier.

See [the retokenization reference](../../reference/morphotag-retokenization.md#what-happens-to-the-other-word-aligned-tiers).

## Reading the server log

If you see ``WARN Stripped N Stanza control-token leak(s) ...`` lines
in ``~/.batchalign3/server.log``, those are working-as-designed
signals from a known-upstream-defect workaround firing, not errors.
See the troubleshooting page section
[Stripped N upstream-library warnings](../troubleshooting.md#stripped-n-upstream-library-warnings-in-the-server-log)
for the full explanation and what to do.

## L2 dispatch for code-switched words (default: on)

`@s` (code-switched) words are routed to secondary-language Stanza
models and annotated with real POS tags, lemmas, and dependency
relations, including proper handling of contractions
(`it's@s:eng` → `pron|it~aux|be`) and phrasal verbs
(`wake@s up@s` → `verb|wake part|up` with `COMPOUND-PRT` GRA deprel).
This is the default behavior. Mandarin-marked words (`@s:cmn` /
`@s:zho`) route through the Chinese `zh` morphosyntax path, and
Cantonese-marked words (`@s:yue`) use the same secondary-dispatch
surface as other supported Stanza languages. Unresolved or unsupported
targets still fall back to `L2|xxx`.

To opt out and emit legacy `L2|xxx` placeholders (e.g. for
reproducibility of older analyses), pass `--no-l2-morphotag`:

```bash
batchalign3 morphotag bilingual.cha --no-l2-morphotag
```

**Historical evaluation (April 2026).** The retained evaluation covers 19
language pairs and ~17K `@s` words, well above 99% dispatch to a
secondary-language Stanza model on most pairs, with 100% dispatch on
the majority of evaluated language pairs. The remaining cases fall
back to `L2|xxx`. Those results do not qualify the current build or establish
recognition or morphology accuracy.

### Unsupported non-primary languages

An unsupported inline `@s:LANG` span retains `L2|xxx` while the surrounding
utterance keeps its successful morphology. A saved availability `@Comment`
names unsupported languages and counts. Job diagnostics distinguish unsupported
language exclusions from failed or incomplete analysis and identify affected
spans. Ambiguous or unresolved markers do not choose one model arbitrarily.

Whole-utterance `[- LANG]` precodes and the file's primary language require
model capability for their requested analysis. If that required capability is
unavailable, file analysis is refused before inference with a typed diagnostic.
The inline placeholder rule does not supply a whole-utterance analysis.

`L2|xxx` means lexical analysis was unavailable. Its contextual dependency links
come from the primary model and do not certify secondary-language syntax.
See [L2 and language switching](../../reference/l2-handling.md) for the full policy.

**Example.** German-English code-switching:

```text
*EVA:   was ich jetzt machen möchte ist film@s studies@s .
%mor:   ... noun|film noun|study-Plur .     ← default (L2 dispatch on)
%mor:   ... L2|xxx L2|xxx .                 ← with --no-l2-morphotag
```

See also:
- [L2 Morphotag: Per-Word Code-Switching Analysis](../../reference/l2-morphotag.md)
 , full design, merge algorithm, phrasal-verb diagram

## Validation and repair for `@s` input

- Whole-utterance same-language runs written as `word@s word@s ...` are
  rejected by pre-validation (E255). The canonical CHAT form is
  `[- lang]`, and `chatter debug fix-s` rewrites the qualifying
  whole-utterance pattern in place.
- Explicit `@s:LANG` words still dispatch to `LANG` even if `LANG` is
  missing from `@Languages`, but validation emits warn-only E254 so the
  header drift is visible. `chatter debug fix-s` appends those missing
  explicit languages to `@Languages`.
- `chatter debug fix-s` is a true no-op on already-correct files: it
  only rewrites a file when it can prove a `[- lang]` conversion or
  `@Languages` repair is needed.

### When `fix-s` will and will not rewrite

The rewrite predicate is conservative on purpose: an incorrect
`[- LANG]` insertion silently changes the language scope of an entire
utterance, including fillers and nonwords. The predicate only fires
when **every** word-bearing item in the utterance, words, fillers
(`&~`, `&-`, `&+`), nonwords, AND retraced material, carries an
explicit language attribution that resolves to the **same** target
language. A single unmarked token (e.g. a filler `&~dang3` with no
`@s:` marker) blocks the rewrite, even if every other word would
qualify.

When the rewrite fires, `fix-s` clears bare `@s` shortcuts from
fillers and nonwords as well as from regular words. This is critical:
a bare `@s` resolves relative to the surrounding tier language, so
adding a `[- LANG]` precode without clearing the shortcut would *flip*
the filler's resolved language to the precode target. (A previous
version of the tool skipped fillers and corrupted a corpus this way;
the fix-s predicate now walks all word-bearing items.)

---

## Failure modes

Primary morphotag analysis fails fast on engine failures rather than emitting
partial primary analysis. When the primary Stanza worker reports a per-utterance error (model
runtime error, Stanza output parse failure, protocol violation), the
affected file is marked failed with a typed `ItemErrors` message
naming the first few offending items and the total count. Other
files in the same batch continue normally, one bad file does not
poison the rest (BA2-parity multi-file semantics). The output `.cha`
for a failed file is **not** written; there is no silent path where
the job appears successful but the `%mor` tier is missing.

Secondary `@s` analysis failures instead retain the valid primary analysis
and report a diagnosed output, as described above. A failure to locate
secondary words during primary injection is reported at utterance level,
without inventing an exact word position.

Note: items in languages Stanza does not support (code-switches into
`@s:<lang>` for unsupported languages) are an intentional fallback,
not a failure, those items keep their `L2|xxx` placeholders in
`%mor` and the file still succeeds.

---

## Related documentation

- [Morphosyntax Pipeline](../../reference/morphosyntax.md), %mor/%gra format, Stanza model details
- [Language Routing](../../../architecture/language-and-multilingual/language-routing.md), `[- lang]` precodes, auto-detection, per-word routing limits
- [L2 & Language Switching](../../reference/l2-handling.md), `@s` annotation, code-switching
- [Multi-Word Tokens](../../reference/mwt-handling.md), MWT expansion and `--retokenize`
- [Command I/O: morphotag](../../reference/command-io.md#4-morphotag), I/O patterns and mutation behavior
- [Command Flowcharts: morphotag](../../architecture/command-flowcharts.md#morphotag), full architecture flowchart
- [Incremental Processing](../../architecture/incremental-processing.md), `--before` flag mechanics
