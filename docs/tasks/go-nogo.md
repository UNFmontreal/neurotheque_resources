# Go/No-Go

Owner: Neurothèque team · Last checked: not yet (draft, 9 December 2026)

> **Draft.** Written from the converter and the notebooks in this repository.
> Notebooks 01 and 02 ran to the end on a made-up recording. Nothing was
> checked against the task program or a recording of a real session. What is
> missing is listed under "To confirm".

## What it measures

The participant presses a button for frequent Go stimuli and holds back for
rare NoGo stimuli. Holding back takes effort, so the task measures response
inhibition.

| In the EEG | When and where | What to expect |
|---|---|---|
| N2 | 200 to 300 ms, fronto-central | Larger for NoGo than for Go |
| P3 | 300 to 500 ms, centro-parietal | Larger for NoGo than for Go |

In the behaviour: hit rate, false-alarm rate, d-prime and the reaction time on
correct Go trials.

## Trigger numbers

File-name label: `gonogo`. Range: 16 to 30.

| Number | Event name | Before 20 April 2026 |
|---|---|---|
| 16 | `rest_start` | 26 |
| 17 | `rest_end` | 27 |
| 18 | `test_start` | 28 |
| 19 | `test_end` | 29 |
| 20 | `go_onset` | 30 |
| 21 | `nogo_onset` | 31 |
| 22 | `correct` | 32 |
| 23 | `wrong` | 33 |

## What the notebooks need from a recording

- `go_onset` and `nogo_onset` events in the converted events file. Trials are
  cut from 200 ms before to 800 ms after each one.
- For the behaviour, the CSV file written by the task, with these columns:
  `participant`, `trial_type` (`go` or `nogo`), `response`, `correct` (1 or 0)
  and `rt` in seconds. Other column names can be set at the top of the
  notebook.

## Notebooks

In [`notebooks/analysis/go_nogo/`](../../notebooks/analysis/go_nogo/), run in
this order:

| Notebook | What it does | What it writes |
|---|---|---|
| `01_preprocess_eeg` | Filters at 0.1 to 30 Hz, rejects bad segments, removes eye and muscle activity, cuts the trials | `results/sub-XX_task-gonogo_clean-epo.fif` |
| `02_erp_analysis` | N2, P3, the NoGo minus Go difference, scalp maps, mean amplitudes | Figures and a table, shown in the notebook |
| `03_behavioral` | Hit rate, false alarms, d-prime, reaction times | Figures and a table, shown in the notebook |

How to set them up: [From a recording to a first ERP](../your-data/first-analysis.md).

A worked example of adding markers to a Go/No-Go task in PsychoPy is in
[`notebooks/tutorials/`](../../notebooks/tutorials/). Its numbers are
examples and may differ from the table above.

The task program itself is not in this repository. Ask the team for it.

## To confirm

- How long the task takes, how many trials it has and how rare NoGo is.
- Which key the participant presses.
- Whether a `correct` or `wrong` marker follows every trial.
