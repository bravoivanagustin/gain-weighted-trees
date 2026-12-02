---
doc: conventions
conventions_version: 1
---

# Project conventions

These conventions are shared by every skill in the research-project suite
(project-kickoff, research-framing, literature-scout, data-audit,
experiment-design, experiment-log, results-review). Each skill reads this file
from `docs/project/CONVENTIONS.md` before touching any project document.

The underlying idea: the project documents are a *spec* in the sense of
spec-driven development, but treated like a *preregistration*. They are the
source of truth the agent works against, they can change, and every change
after a document is frozen is recorded and justified. What we protect is the
line between what was planned before seeing results and what was found after.

## Layout

```
docs/project/
├── CONVENTIONS.md     # this file
├── 00-brief.md        # project-kickoff
├── 01-questions.md    # research-framing
├── 02-literature.md   # literature-scout (+ references.bib)
├── 03-data.md         # data-audit
├── 04-design.md       # experiment-design
├── log.md             # experiment-log (append-only)
├── chronicle.md       # project-chronicle (day-to-day narrative)
├── decisions/         # D001-short-title.md, one file per decision
└── reviews/           # results-review, review-YYYY-MM-DD.md
```

## IDs

Everything that other documents need to point at gets an ID. IDs are never
reused and never renumbered. If an item is dropped, mark it `[dropped]` with a
one-line reason instead of deleting it, so old references stay valid.

| Prefix | What | Example | Defined in |
|---|---|---|---|
| `Q` | Research question | `Q2` | 01-questions.md |
| `H` | Hypothesis, numbered under its question | `H2.1` | 01-questions.md |
| `R` | Reference | `R14` | 02-literature.md |
| `F` | Data finding | `F05` | 03-data.md |
| `E` | Experiment / run | `E031` | log.md |
| `D` | Decision | `D007` | decisions/ |
| `DEV` | Deviation from a frozen document | `DEV03` | the frozen document |

When writing, cite IDs inline ("E031 tests H2.1 using the baseline from R14").

## Frontmatter

Every document in `docs/project/` (except `log.md` and this file) starts with:

```yaml
---
doc: questions          # brief | questions | literature | data | design | review
status: draft           # draft | active | frozen | superseded
version: "0.3"
updated: 2026-11-28
---
```

Status meanings:

- `draft`: being written; anything goes.
- `active`: usable by later phases, still allowed to change freely.
- `frozen`: the phase is closed. The body is not edited anymore; changes go to
  the `## Deviations` section and bump the minor version.
- `superseded`: replaced by a newer document; keep it, link the replacement.

Only the user freezes a document. A skill may propose freezing when its gate
is met, but it asks first.

## Deviations

Frozen documents end with a `## Deviations` section. Each entry:

```markdown
### DEV03 — 2026-12-04 — Switched primary metric from accuracy to QWK
- Changes: H2.1 operationalization (04-design.md §H2.1)
- Why: labels are ordinal; accuracy ignores distance between grades
- Seen before deciding: E012–E015 results (yes/no and which)
- Consequence: H2.1 results are now **exploratory** unless re-run on fresh data
```

The "seen before deciding" line is the important one: a deviation made after
looking at results can't produce confirmatory evidence for the hypothesis it
touches.

## Confirmatory vs exploratory

- **Confirmatory**: tests a hypothesis exactly as specified in a frozen
  `04-design.md`, on data not used to make design choices.
- **Exploratory**: everything else, including analyses suggested by earlier
  results, post-hoc subgroups, and anything after a deviation that saw results.

Exploratory is not second-class; it's where new questions come from. It just
can't be presented as confirmation. Every logged result carries one of the two
labels.

## log.md

Append-only, newest at the bottom. Never edit past entries; correct them with
a new entry that references the old one. Entry format is defined by the
experiment-log skill; other skills may append short `NOTE` entries:

```markdown
## 2026-11-28 NOTE (project-kickoff)
Project initialized. Brief v0.1 drafted.
```

## chronicle.md

The day-to-day narrative, written by project-chronicle: one `## YYYY-MM-DD`
heading per day, one `### Category — summary` entry per event, follow-ups as
`- [ ]` checkboxes. Entries are never rewritten; ticking a follow-up is the
only edit allowed. Structured facts (runs, decisions) live in their own
records and are referenced from the chronicle by ID.

## Decisions

One file per non-obvious decision in `decisions/`, ADR-style: context, options
considered, decision, consequences. Use them for choices that are not
hypotheses (tooling, scope cuts, which dataset version) but that someone would
later ask "why did we do this?".

## Commits

Conventional Commits, short form: `type(scope): summary`, imperative,
lowercase, at most 50 characters, one logical change per commit. Commit
messages describe the change; research IDs (H, E, DEV…) stay in these
documents, not in messages, code or file names. (Full rules: the repo
plugin's `shared/git-practices.md`.)

## Language

Documents are written in the language set in the brief (`docs_language`).
IDs, frontmatter keys and status values stay in English.
