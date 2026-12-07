# `%xbatchalign` notes

**Status:** Current
**Last modified:** {{git-dates:page}}

A localized problem never fails a whole file. When Batchalign cannot finish
part of its work on an utterance, it keeps the affected material and continues
the rest of the work. The reason appears in two places:

- a warning in the job record (the file is reported as written with
  diagnostics), and
- a `%xbatchalign` dependent tier on that utterance, so the spot is visible in
  the CHAT itself, in CLAN or any editor, without the job record.

```text
*CHI:	hello good world .
%xbatchalign:	morphotag: not analysed; the worker could not analyse this utterance (token realignment: native token 0 does not fit word 0)
```

## Format

`%xbatchalign` is a user-defined (`%x`) tier: CHAT treats its content as
unparsed text, so it never affects validation or analysis by CLAN.

- One `%xbatchalign` tier per utterance. Each command labels its own
  section, such as `morphotag:`. When two commands have findings, their
  sections are separated by ` || `.
- Each command's section is limited to 500 characters of detail. The job
  record reports individual findings and how many it counted.

## Reruns

Each run of a command replaces the notes that command wrote before, and leaves
every other command's notes alone. A rerun that has nothing to note removes
that command's old notes, so a note never describes an earlier run. To remove
all notes by hand, delete the `%xbatchalign` lines.

## What writes a note

| Command | Note | Meaning |
|---|---|---|
| `morphotag` | `not analysed; <cause> (<detail>)` | The utterance has no new `%mor` or `%gra`. |
| `morphotag` | `word kept whole during particle division` | This word keeps its boundaries. Eligible words can still divide, and morphology is still attempted. |
| `morphotag` | `particle division withheld` | The utterance keeps its original boundaries for morphology. |

## Not the same as decision tiers

Older versions wrote `%xalign` and `%xrev` tiers recording routine pipeline
decisions. Those are provenance; Batchalign now keeps them in run evidence and
strips them from output. `%xbatchalign` marks an utterance for which some requested work could not be done.

## Implementation

`batchalign_transform::notes::replace_notes` admits the report addresses
and groups findings by utterance before editing the CHAT model. It writes a
single tier and replaces only the current command's section. Morphotag
builds its notes and job records from the same division and analysis reports.
