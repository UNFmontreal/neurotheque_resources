# From a recording to a first ERP

Owner: Neurothèque team · Last checked: 9 December 2026, on made-up recordings. Not yet checked on a recording of a real session.

> **What was checked.** Notebooks 01 and 02 of Go/No-Go, lexical decision and
> pareidolia ran to the end on made-up recordings converted with
> `tools/bidsify/`. Notebook 03 was not run, and nothing was run on a recording
> of a real session.

This page takes one recording of one task to its first ERP figure. It uses the
three notebooks of that task in
[`notebooks/analysis/`](../../notebooks/analysis/). Go/No-Go is the example.

## What you need

- A recording converted to BIDS: [Naming files and converting to BIDS](naming-and-bids.md)
- Python. Version 3.12 was used for the check
- The packages, installed once:

```bash
pip install -r notebooks/analysis/requirements.txt
```

- Something that opens notebooks. The line above installs JupyterLab, started
  with `jupyter lab`.

## 1. Preprocess: `01_preprocess_eeg`

Open `notebooks/analysis/go_nogo/01_preprocess_eeg.ipynb` and change two lines
in the setup cell:

```python
DATA_ROOT = Path(r"C:\path\to\data")   # the folder that holds eeg/bids
SUBJECT   = "01"                       # the participant to process
```

Then run every cell. The notebook goes through these steps and prints one line
for each:

| Step | What happens |
|---|---|
| Load | Reads the recording and keeps the 18 scalp channels |
| Filter | Average reference, 60 Hz notch, 0.1 to 30 Hz |
| First cleaning | AutoReject marks the worst stretches so that they do not disturb the next step |
| ICA | Splits the signal into components. ICLabel finds those that are eye or muscle activity, and they are removed |
| Cut the trials | 200 ms before to 800 ms after each stimulus |
| Second cleaning | AutoReject drops the remaining bad trials |
| Save | `results/sub-01_task-gonogo_clean-epo.fif`, next to the notebook |

The notebook gives 10 to 20 minutes for a full session.

Read the last line it prints. It gives the number of clean trials and the
number of components removed. Few clean trials, or many removed components,
mean the recording was noisy.

## 2. ERPs: `02_erp_analysis`

Change one line in the setup cell, then run every cell:

```python
SUBJECTS = ["01"]   # the participants you preprocessed
```

It loads the saved trials and shows the ERP of each condition, the difference
between conditions, scalp maps and a table of mean amplitudes.

## 3. Behaviour: `03_behavioral`

This notebook does not use the EEG. It reads the CSV file the task wrote. Put
that file in `DATA_ROOT/data_bank/gonogo/`, with the participant number in its
name. Set `DATA_ROOT` and `SUBJECTS_BEH` in the setup cell and run every cell.
If your file has other column names, set them in the same cell.

## The other tasks

The steps are the same. What differs is in each task's page:
[Go/No-Go](../tasks/go-nogo.md),
[lexical decision](../tasks/lexical-decision.md),
[five-point](../tasks/five-point.md). The five-point notebooks cannot cut
trials from a newly converted recording yet.

## To learn what each step does

`notebooks/tutorials/00_preprocessing_teaching_seated.ipynb` explains the same
steps one at a time, with figures before and after each. It can be read
without being run.

## Known problems

| What you see | Cause | Fix |
|---|---|---|
| The load step finds no file | `DATA_ROOT`, `SUBJECT` or `SESSION` does not match the converted dataset | The file must exist at `DATA_ROOT/eeg/bids/sub-01/ses-001/eeg/` |
| The trial step finds no events | The events have no names | See the checks in [Naming files and converting to BIDS](naming-and-bids.md) |
| `results/` appears next to the notebook | That is where the notebooks write | Nothing to do. Git ignores that folder |

Every known problem, from the session to the analysis, is in
[Troubleshooting](../session/troubleshooting.md).
