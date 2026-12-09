# Tasks

Owner: Neurothèque team · Last checked on the equipment: not yet (draft, 9 December 2026)

> **Draft.** The labels, trigger numbers and notebooks are those in this
> repository. Durations and the way each program is launched are missing: see
> "To confirm". A task whose name is a link has its own page.

This table lists the tasks that have something in this repository: event
names in the converter, analysis notebooks, or both.

| Task | What the participant does | Label in the file name | Trigger numbers | Conversion names its events | Analysis notebooks |
|---|---|---|---|---|---|
| [Go/No-Go](go-nogo.md) | Presses a button for frequent Go stimuli and holds back for rare NoGo stimuli | `gonogo` | 16 to 30 | Yes | [`go_nogo/`](../../notebooks/analysis/go_nogo/) |
| [Lexical decision](lexical-decision.md) | Decides whether each item on screen is a real word: frequent words, rare words and pseudowords | `lexical` | 41 to 60 | Yes | [`lexical_decision/`](../../notebooks/analysis/lexical_decision/) |
| Pareidolia | Looks at fractal noise images and reports anything meaningful seen in them | `pareidolia` | 1 to 15 | Yes | [`pareidolia/`](../../notebooks/analysis/pareidolia/) |
| [Five-point](five-point.md) | Draws as many different designs as possible by connecting dots | `5pt` | Not listed yet | No | [`five_point/`](../../notebooks/analysis/five_point/), which stop where the trials are cut |
| Finger tapping | Taps with a finger, with rest periods | `tapping` | 31 to 40 | Yes | None yet |
| Stroop | Responds to a target shown after a prime. Targets are congruent, incongruent or neutral | `stroop` | 61 to 75 | Yes | None yet |

## Running a task

The task programs are not in this repository. Ask the team for the one you
need: contacts are on the
[Neurothèque page](https://unfmontreal.github.io/en/neurotheque).

## After the recording

1. Name the file with the label from the table, for example
   `sub-01_ses-001_task-gonogo_run-01_raw.edf`.
2. Convert it: [Naming files and converting to BIDS](../your-data/naming-and-bids.md).
3. Run the three notebooks of the task, in order:
   [From a recording to a first ERP](../your-data/first-analysis.md).

## Trigger numbers

Each task has its own range, so that a number means one thing only. The
numbers and the event names are listed at the top of
[`bidsify.py`](../../tools/bidsify/bidsify.py). Ask the team before choosing
numbers for a new task: some ranges are held by tasks that are not in this
table. The steps for a new task are in [Adding a task](adding-a-task.md).

## To confirm

- How long each task takes.
- Which program the operator opens for each task, and on which computer.
- The trigger numbers and event names of the five-point task.
