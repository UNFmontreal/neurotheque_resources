# Five-point test

Owner: Neurothèque team · Last checked: not yet (draft, 11 December 2026)

> **Draft, and not usable from start to finish yet.** A recording of this task
> can be converted, but its events come out as bare numbers, and `preprocess`
> stops at its first step because it finds no trials. See "What is missing".

## What it measures

The participant draws as many different designs as possible by connecting
dots (Regard et al., 1982). It is a test of non-verbal fluency and executive
function.

| In the EEG | When and where | What to expect |
|---|---|---|
| Readiness potential (Bereitschaftspotential) | 500 ms before the movement up to the movement, at Cz | A slow negative build-up before a voluntary movement |
| Lateralised readiness potential | C3 against C4 | Preparation of one hand |
| Movement monitoring potential | 0 to 200 ms after the movement, at Cz | Feedback from the movement |

In the behaviour: the number of unique designs, repeated designs, the share of
unique designs, and how fluency changes over the session.

## What is missing

The converter has no trigger numbers or event names for this task. The
notebooks expect two event names, `design_onset` and `touch_on`, and nothing
in this repository produces them.

Until that is added, the file-name label is `5pt`, the conversion works, and
each event is named after its number. Both notebooks ran to the end on a
made-up recording once its two kinds of event were given those names by hand
in the events file.

## What the notebooks need from a recording

- `design_onset` and `touch_on` events in the converted events file. Trials
  are cut from 500 ms before to 1000 ms after each one, with a baseline from
  500 to 200 ms before it, so that the slow build-up is not removed.
- The number of designs over the session comes from the `design_onset`
  events.
- To know which designs were new, the CSV file written by the task, with the
  columns `is_unique` (1 or 0) and `block`. Other column names can be set in
  the last section of `analysis`.

## Notebooks

The two notebooks in [`notebooks/analysis/`](../../notebooks/analysis/), with
`TASK = '5pt'`:

| Notebook | What it does for this task | What it writes in `results/` |
|---|---|---|
| `preprocess` | Cleans one recording and cuts the trials. The epochs are filtered from 0.01 Hz, lower than for the other tasks, to keep the slow build-up | `sub-XX_ses-XXX_task-5pt_run-01_clean-epo.fif`, the list of trials and the quality tables |
| `analysis` | Readiness potential, the potential after the movement, left against right (C3 minus C4), scalp maps, amplitude and latency. Then the designs over the session and, with the file of the task, the share of new designs | `task-5pt_erp_measures.csv`, `task-5pt_behaviour.csv` |

How to set them up: [From a recording to a first ERP](../your-data/first-analysis.md).

The task program itself is not in this repository. Ask the team for it.

## To confirm

- The trigger numbers the task sends, and the name of each one.
- How long the task takes.
- Whether the participant draws on a touch screen or with a mouse.
