# Japanese Morphosyntax Pipeline

**Last modified:** {{git-dates:page}}

## Which words does BA3 analyze?

By default, `morphotag` treats the transcriber's Japanese words as the
analysis units. Use `--retokenize` when a transcript needs particle division.
The command can add a boundary inside a word. It keeps all existing word
boundaries, including ones a transcriber chose to put inside a compound.

For TalkBank analysis, the target is the JCHAT convention used with
Wakachi2002. The Japanese CHILDES guidelines separate case and sentence-final
particles and keep inflections and affixes with their stems. Japanese
Universal Dependencies uses a different target, the Short Unit Word. Both
conventions define meaningful units. Writing every Stanza boundary into CHAT
would change the units counted by word-based corpus measures and the units
that `%mor`, `%gra` and `%wor` refer to. [Miyata and MacWhinney, *CHILDES for
Japanese*, §2.1](https://media.talkbank.org/open/years/2017/MiyataMacW.pdf#page=7) ·
[Universal Dependencies for Japanese](https://universaldependencies.org/ja/index.html)

For example, Stanza can analyze `お母さんが 来た` as the short units
`お 母 さん が 来 た`. In Japanese CHAT retokenization, the useful new
boundary is beside `が`. BA3 writes `お母さん が 来た`, then analyzes those
three written words. Particle division approximates the transcription
convention. The authored examples here establish the specific decisions
BA3 reproduces with the current model.

## Stanza configuration

Both modes use the Japanese `ja` models from Stanza's `combined` package.
In the analysis pass, BA3 supplies pretokenized words and Stanza runs POS
tagging, lemmatization, and dependency parsing on them. The Stanza
capability catalog for Japanese has no MWT processor. The division pass
uses the package's tokenizer and POS tagger to propose internal cuts.
It needs neither lemmatization nor dependency parsing.

## Particle division under `--retokenize`

The division model considers each utterance in context. BA3 forces the
tokenizer to respect the transcriber's original boundaries before POS
tagging. Rust then groups the observed pieces by source word and admits the
partition only if the pieces spell that word exactly. This retains the
context for interpreting a particle while establishing ownership of every
proposed cut.

```mermaid
flowchart TD
    start["Admitted CHAT and payloads"] --> mode{"Divide Japanese?"}
    mode -->|"Keep existing boundaries"| ready["Original prepared inputs"]
    mode -->|"Full retokenize"| observe["Stanza tokenizes and tags"]
    observe --> admitted["Rust admits pieces and roles"]
    admitted --> decide["Check cuts and dependent tiers"]
    decide -->|"Main tier reused"| ready
    decide -->|"Main tier rewritten"| refresh["Refresh rewritten payloads"]
    ready --> analyze["Analyze admitted words"]
    refresh --> analyze
    analyze --> writer["Validate and write CHAT"]
```

The stages have different responsibilities. The first pass observes
possible boundaries. It supplies text, UPOS, and optional treebank-specific
POS (XPOS). Rust decides which observations authorize a CHAT rewrite. The
second pass analyzes the words that will actually be written. Combining the
short-unit dependency outputs by position would lose the connection between
a relation and the CHAT word it describes.

### Which pieces authorize a cut?

UPOS and XPOS are evidence from the model. The same surface spelling can be
tagged differently in different contexts. Japanese UD describes `ADP` as a
class of postpositional particles, including case and binding particles.
Japanese UD `PART` includes final and adverbial particles as well as some
derivational suffixes. A raw `PART` tag therefore needs finer evidence.
[Japanese UD ADP](https://universaldependencies.org/ja/pos/ADP.html) ·
[Japanese UD PART](https://universaldependencies.org/ja/pos/PART.html) ·
[Stanza POS and XPOS](https://stanfordnlp.github.io/stanza/pos.html)

| Observed piece | BA3 boundary decision |
|---|---|
| `ADP` with no conflicting affix observation | Eligible independent particle, even if XPOS is absent |
| `PART` with UniDic `助詞-終助詞` or `助詞-副助詞` | Eligible final or adverbial particle |
| UniDic prefix `接頭辞` or suffix `接尾辞`, including their subtypes | Keep the affix attached on its stem side. This takes precedence over a neighboring particle's proposed cut. |
| `PART` inside a multi-piece word with missing or unrecognized subtype | Keep the whole word and report the uncertain boundary. |
| Other UPOS, such as `AUX`, `CCONJ` or `SCONJ` | This piece supplies no new boundary. |

Each eligible particle proposes a cut at each side that lies inside the
source word. A word edge already exists and needs no cut. Adjacent particles
can share a single boundary. A particle already written as its own word
keeps those boundaries even if its subtype is unavailable.

These observations were measured with Stanza 1.15.1 and the `combined`
package. A model upgrade can change the proposed boundaries. Check it
against the same controls.

| Transcriber words | Relevant model evidence | Written words with Japanese division |
|---|---|---|
| `ボールを とって` | `を/ADP`, `て/SCONJ` | `ボール を とって` |
| `お母さんが 来た` | `が/ADP`, `た/AUX` | `お母さん が 来た` |
| `これ 食べたい` | `たい/AUX` | `これ 食べたい` |
| `これは 何ですか` | `は/ADP`, `か/PART/助詞-終助詞` | `これ は 何です か` |
| `経済的 だ` | `的/PART/接尾辞-形状詞的` | `経済的 だ` |
| `また バナナ くれるの` | `の/PART` without XPOS in this input | `また バナナ くれるの`, with a review finding for the uncertain cut |
| `は(し)ごを 持って` | `を/ADP` | `は(し)ご を 持って` |
| `ころ(けど)` | `けど/SCONJ` | `ころ(けど)` |

This policy can leave a genuine final particle attached when the subtype is
absent. That is preferable to detaching a suffix on the same observation.
There is a second source of uncertainty. Stanza tagged `と` as `ADP` in both
`本と ペンを 買った` and `行こうと 言った` in the measured context.
Japanese UD also uses `CCONJ` for coordinating `と`. BA3 applies the observed
tag and reports ambiguity it can detect. Linguistic accuracy remains
dependent on the model.

### From admitted cuts to written CHAT

`UdPieces` binds the admitted pieces to the source word. A nonempty set
of eligible boundaries becomes `WordCuts`, which carries that same word.
`SplitPlan` consumes the cuts and checks them against the carried word's
typed content. Only the plan can produce newly divided `SplitWords`.
The rewrite admits the main tier and dependent tiers together.

```mermaid
flowchart TD
    partition["Exact source-bound pieces"] --> roles{"Internal cut admitted?"}
    roles -->|"No candidate boundary"| whole["Keep the original word"]
    roles -->|"PART subtype uncertain"| warning["Keep this word and record a finding"]
    roles -->|"Yes"| plan{"Can content follow the cut?"}
    plan -->|"Yes"| split["Keep content with its pieces"]
    plan -->|"No"| warning
    whole --> gather["Collect the word outcomes"]
    warning --> gather
    split --> gather
    gather --> tiers{"Authored tier goes stale?"}
    tiers -->|"Yes"| original["Analyze original words with finding"]
    tiers -->|"No"| finalWords["Analyze admitted words with findings"]
```

A word-local refusal keeps the word whole while eligible neighbors can
still split. The utterance goes to morphology with its resulting words.

| Authored content | Why the proposed cut can be refused |
|---|---|
| `ボー(ルを)` | A cut inside the shortening would change which piece carries the unspoken material. |
| `ボール(を)` | A cut would turn entirely unspoken material into a separate word. |
| `ボールを@o` or `ボールを@s:eng` | A form or language marker belongs to the original word. BA3 has no authority to assign it to a particular piece. |
| `ボールを [*]` or a replacement word | The annotation or replacement has an existing one-word scope. |

A piece sequence that cannot be bound to the word spelling or an unknown
UPOS withholds the utterance's division. Failure to execute the worker
request is a worker error. An authored `%pho`, `%mod`, or `%sin` also
withholds a rewrite that would invalidate it. The latter case still sends
the original words for analysis. If a successful rewrite makes a `%wor`
tier stale, BA3 removes that tier, keeps the utterance bullet, and reports
that it needs `align` to regenerate word timing.

Word and utterance findings appear as `particle_division_incomplete` in
the job diagnostics. A single [`%xbatchalign` note](xbatchalign-notes.md)
summarizes the findings at each affected utterance. These findings
describe the division decision. An actual morphology decline has its own
diagnostic. Both Stanza passes contribute progress in processing units, so
an utterance can count once in each pass.

### Incremental runs and language routing

Use a full run with `--retokenize` for Japanese particle division. When
`--before` and `--retokenize` are combined on a file that requires Japanese
division, BA3 refuses the file with flag guidance. Use `--before` by itself
to reuse prior morphology against the transcriber's word boundaries. The
incremental route has no division stage at which to bind changed words to
their prepared payloads.

Morphotag reads the language from the transcript and applicable utterance
precodes. BA3 preserves word-level language markers and the scope of
code-switched groups during division. Secondary morphology uses the existing
`@s` dispatch and may retain `L2|xxx` where that analysis is unavailable or
explicitly disabled. For `@Options: CA`, the default honor policy passes the
file through. Use `--ca-policy analyze` to request analysis.

## From analysis to tiers

The normal Japanese analysis path writes a `%mor` item per morphology-alignable
written word. The dependency tier refers to the admitted analyses of those
words. Japanese uses the same tier format in both modes. A tokenizer piece
retained inside its source word does not become a separate clitic item.

### Lemmas and categories

After pretokenized analysis, the mapper cleans the observed lemma. A
standalone Japanese corner quote (`「` or `」`) in the model lemma uses the
surface text before quote characters are removed. If cleanup leaves the
lemma empty, it tries the surface text. Chatter's stem constructor
checks the candidate before it can become a written `%mor` stem.

The Japanese mapper selects a reading from one admitted UD token. A
curated rule can supply a POS and lemma, as for the interjection
`はい`. Otherwise the written reading carries the model's POS and cleaned
lemma. Both go through CHAT stem admission. A substring such as `れる` or
`だ` supplies no voice or tense evidence. For example, lexical `くれる`
keeps `verb|くれる`. Surface `だ` writes `aux|だ` for an observed copular
lemma and `aux|た` for an observed past lemma. Observed auxiliary lemmas
`れる` and `られる` remain distinct. The curated auxiliary type lists the
forms a rule can produce, and the other curated rules use a POS type
without AUX. The writer can therefore get the passive and plain past
auxiliary spellings only from an observed reading.

```mermaid
flowchart LR
    token["Admitted lexical UD token"] --> decision{"Curated rule matches?"}
    decision -->|Yes| curated["Curated POS and lemma"]
    decision -->|No| observed["Observed POS and cleaned lemma"]
    curated --> stem["Admit CHAT stem and write MOR"]
    observed --> stem
```

Other inherited lexical overrides still apply after the words have been
chosen. Their decisions are separate from particle division.

At the lexical mapping stage, Japanese UD `PUNCT` and Japanese commas
can write the `cm` category. CHAT's utterance terminator is handled in
tier assembly. Japanese does not create MWT clitic chains from the
pieces observed during boundary detection.

| Boundary | Implementation |
|---|---|
| Model selection and package | `batchalign/worker/_stanza_loading.py` |
| Original boundaries forced during detection | `batchalign/inference/ud_pieces.py`, `ForcedWordCuts` |
| Piece admission, particle roles, and typed content cuts | `crates/batchalign-transform/src/retokenize/particles.rs` |
| Division and reuse of prepared inputs | `crates/batchalign/src/pipeline/morphosyntax/division.rs` and `states.rs` |
| Final morphology categories and lemma mapping | `crates/batchalign-transform/src/morphosyntax/lang_ja.rs` and `mor_word.rs` |
| Measured model observations | `batchalign/tests/pipelines/morphosyntax/test_ud_pieces_golden.py` |

See the [morphotag command guide](../user-guide/commands/morphotag.md) for
flags and the [worker protocol](../developer/worker-protocol-v2.md) for the
wire contract.
