# Lexical decision

Owner: Neurothèque team · Last checked: not yet (draft, 9 December 2026)

> **Draft.** Written from the converter and the notebooks in this repository.
> Notebooks 01 and 02 ran to the end on a made-up recording. Nothing was
> checked against the task program or a recording of a real session. What is
> missing is listed under "To confirm".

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
- For the behaviour, the CSV file written by the task, with these columns:
  `condition` (`HF`, `LF` or `pseudo`), `key_resp.corr` (1 or 0) and
  `key_resp.rt` in seconds. Other column names can be set at the top of the
  notebook.

## Notebooks

In [`notebooks/analysis/lexical_decision/`](../../notebooks/analysis/lexical_decision/),
run in this order:

| Notebook | What it does | What it writes |
|---|---|---|
| `01_preprocess_eeg` | Filters, rejects bad segments, removes eye and muscle activity, cuts the trials | `results/sub-XX_task-lexical_clean-epo.fif` and a preview figure |
| `02_erp_analysis` | N400 by kind of item, the word-frequency effect, scalp maps, mean amplitudes | Figures and `erp_amplitudes.csv` in `results/` |
| `03_behavioral` | Accuracy and reaction time by kind of item | Figures and `behavioral_summary.csv` in `results/` |

How to set them up: [From a recording to a first ERP](../your-data/first-analysis.md).

To see each preprocessing step explained on a lexical decision recording, read
`00_preprocessing_teaching_seated` in
[`notebooks/tutorials/`](../../notebooks/tutorials/).

The task program itself is not in this repository. Ask the team for it.

## To confirm

- How long the task takes, and how many items of each kind it has.
- Which keys the participant presses.
- The language of the items.
