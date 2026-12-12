# Go/No-Go

Owner: Neurothèque team · Last checked: not yet (draft, 11 December 2026)

> **Draft.** Written from the converter and the notebooks in this repository.
> Both notebooks ran to the end on two made-up recordings of this task.
> Nothing was checked against the task program or a recording of a real
> session. What is missing is listed under "To confirm".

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
- For the behaviour, the `correct` and `wrong` events. The first one after
  each stimulus says how the trial ended. The time from the stimulus to that
  marker is the response time on Go trials.

No file written by the task is needed.

## Notebooks

The two notebooks in [`notebooks/analysis/`](../../notebooks/analysis/), with
`TASK = 'gonogo'`:

| Notebook | What it does for this task | What it writes in `results/` |
|---|---|---|
| `preprocess` | Cleans one recording and cuts the trials. The epochs are filtered from 0.1 to 30 Hz | `sub-XX_ses-XXX_task-gonogo_run-01_clean-epo.fif`, the list of trials and the quality tables |
| `analysis` | N2, P3, NoGo minus Go, scalp maps, amplitude and latency, from correct trials. Then hit rate, false alarms, d-prime and response time | `task-gonogo_erp_measures.csv` and `task-gonogo_behaviour.csv` |

How to set them up: [From a recording to a first ERP](../your-data/first-analysis.md).

A worked example of adding markers to a Go/No-Go task in PsychoPy is in
[`notebooks/tutorials/`](../../notebooks/tutorials/). Its numbers are
examples and may differ from the table above.

The task program itself is not in this repository. Ask the team for it.

## To confirm

- How long the task takes, how many trials it has and how rare NoGo is.
- Which key the participant presses.
- Whether a `correct` or `wrong` marker follows every trial, and whether it is
  sent at the key press. The behaviour part of `analysis` relies on both.
