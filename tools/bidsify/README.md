# bidsify

Converts DSI-24 recordings (`.edf` files saved by DSI-Streamer) into a BIDS
dataset that the notebooks in
[`notebooks/analysis/`](../../notebooks/analysis/) can read.

It is one script, [`bidsify.py`](bidsify.py). It depends on nothing else in
this repository.

## Use

```bash
pip install mne mne-bids pybv numpy
python bidsify.py --raw_dir path/to/recordings --bids_dir path/to/data/eeg/bids
```

Every `.edf` file in `raw_dir` is converted.

Name each recording like this before converting:

```
sub-01_ses-001_task-gonogo_run-01_raw.edf
```

Subject, session, task and run are read from the name. The task label decides
what the events are called:

| Task | Label in the file name | Trigger codes |
|---|---|---|
| Pareidolia | `pareidolia` | 1 to 15 |
| Go/No-Go | `gonogo` | 16 to 30 |
| Finger tapping | `tapping` | 31 to 40 |
| Lexical decision | `lexical` | 41 to 60 |
| Stroop | `stroop` | 61 to 75 |

The codes and their names are listed at the top of the script. A recording of
any other task is still converted, and its events keep their trigger number as
their name. That includes the five-point task, which has no event names here
yet.

A `.csv` file with the same name as the recording is optional. If its first
line holds settings written by the task, they go into the BIDS description.

| Option | When to use it |
|---|---|
| `--overwrite` | Convert again over an existing result |
| `--legacy_codes` | The recordings were made before 20 April 2026, when the trigger numbers changed. Use it only then: it renumbers every marker found in its table of old numbers |

## What it writes

For each recording: the signal in BrainVision format, the list of channels,
the events (`onset`, `duration`, `trial_type`, `value`, `sample`) and a
description file. Channel names are cleaned (`EEG P3-Pz` becomes `P3`) and the
older names T3, T4, T5 and T6 become T7, T8, P7 and P8.

## Where to put the result

Outside this repository. The analysis notebooks look for the dataset at
`DATA_ROOT/eeg/bids`, where `DATA_ROOT` is set at the top of each notebook.

## Tests

```bash
python -m pytest tools/bidsify
```

These check the file-name parsing and the trigger tables. They need no
recording.
