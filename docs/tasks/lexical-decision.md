# Lexical decision

Owner: Neurothèque team · Last checked: not yet (draft, 11 December 2026)

> **Draft.** Written from the converter and the notebooks in this repository.
> Both notebooks ran to the end on a made-up recording of this task, and on
> two real DSI-24 recordings of a lexical decision task: those of the
> preprocessing tutorial, with their markers rewritten as the trigger numbers
> of this task. Nothing was checked against the task program or a recording
> of a session in the Neurothèque room. What is missing is listed under "To
> confirm".

## What it measures

The participant sees one item at a time and decides whether it is a real word.
There are three kinds of item: frequent words, rare words and pseudowords.

| In the EEG | When and where | What to expect |
|---|---|---|
| N400 | 300 to 500 ms, centro-parietal | Larger for rare words than for frequent ones, largest for pseudowords |
| P200 | 150 to 250 ms, frontal | Linked to reading the letters |
| Late positive complex | 500 to 800 ms, parietal | Linked to the decision |

In the behaviour: accuracy and reaction time for each kind of item. Frequent
words are usually answered fastest and pseudowords slowest.

## Trigger numbers

File-name label: `lexical`. Range: 41 to 60.

| Number | Event name | Meaning | Before 20 April 2026 |
|---|---|---|---|
| 41 | `task_start` | | 61 |
| 42 | `pre_rest_start` | | 62 |
| 43 | `pre_rest_end` | | 63 |
| 44 | `block_onset` | | 64 |
| 45 | `fixation_onset` | | 65 |
| 46 | `stim_hf` | Frequent word | 66 |
| 47 | `stim_lf` | Rare word | 67 |
| 48 | `stim_pseudo` | Pseudoword | 68 |
| 49 | `resp_correct` | Correct answer | 69 |
| 50 | `resp_incorrect` | Wrong answer | 70 |
| 51 | `resp_miss` | No answer in time | 71 |
| 52 | `post_rest_start` | | 72 |
| 53 | `post_rest_end` | | 73 |
| 60 | `task_end` | | 90 |

## What the notebooks need from a recording

- `stim_hf`, `stim_lf` and `stim_pseudo` events in the converted events file.
  Trials are cut from 200 ms before to 800 ms after each one.
- For the behaviour, the `resp_correct`, `resp_incorrect` and `resp_miss`
  events. The first one after each item says how the trial ended, and the time
  from the item to that marker is the response time.

No file written by the task is needed.

## Notebooks

The two notebooks in [`notebooks/analysis/`](../../notebooks/analysis/), with
`TASK = 'lexical'`:

| Notebook | What it does for this task | What it writes in `results/` |
|---|---|---|
| `preprocess` | Cleans one recording and cuts the trials. The epochs are filtered from 0.1 to 30 Hz | `sub-XX_ses-XXX_task-lexical_run-01_clean-epo.fif`, the list of trials and the quality tables |
| `analysis` | P200, N400 and the late positive complex by kind of item, pseudowords minus frequent words, scalp maps, amplitude and latency, from correct trials. Then accuracy and response time by kind of item | `task-lexical_erp_measures.csv` and `task-lexical_behaviour.csv` |

How to set them up: [From a recording to a first ERP](../your-data/first-analysis.md).

To see each preprocessing step explained on a lexical decision recording, read
`00_preprocessing_teaching_seated` in
[`notebooks/tutorials/`](../../notebooks/tutorials/).

The task program itself is not in this repository. Ask the team for it.

## To confirm

- How long the task takes, and how many items of each kind it has.
- Which keys the participant presses.
- The language of the items.
- Whether the response markers are sent at the key press. The response times
  of `analysis` rely on it.
