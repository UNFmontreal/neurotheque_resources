# Five-point test

Owner: Neurothèque team · Last checked: not yet (draft, 9 December 2026)

> **Draft, and not usable from start to finish yet.** A recording of this task
> can be converted, but its events come out as bare numbers, and the notebooks
> stop where the trials are cut. See "What is missing".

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
each event is named after its number.

## What the notebooks need from a recording

- `design_onset` and `touch_on` events in the converted events file. Trials
  are cut from 500 ms before to 1000 ms after each one, with a baseline from
  500 to 200 ms before it, so that the slow build-up is not removed.
- For the behaviour, the CSV file written by the task, with these columns:
  `participant`, `trial_number`, `block`, `is_unique` (1 or 0), `design_id`,
  `n_lines` and `response_time` in seconds.

## Notebooks

In [`notebooks/analysis/five_point/`](../../notebooks/analysis/five_point/),
run in this order:

| Notebook | What it does | What it writes |
|---|---|---|
| `01_preprocess_eeg` | Filters from 0.01 Hz, lower than for the other tasks, to keep the slow build-up. Rejects bad segments, removes eye and muscle activity, cuts the trials | `results/sub-XX_task-5pt_clean-epo.fif` |
| `02_erp_analysis` | Readiness potential, lateralised readiness potential, scalp maps, mean amplitude | Figures and a table, shown in the notebook |
| `03_behavioral` | Fluency measures and their change over time | Figures and a table, shown in the notebook |

The task program itself is not in this repository. Ask the team for it.

## To confirm

- The trigger numbers the task sends, and the name of each one.
- How long the task takes.
- Whether the participant draws on a touch screen or with a mouse.
