# Naming files and converting to BIDS

Owner: Neurothèque team · Last checked: 9 December 2026, by converting a made-up recording and eight real ones. The real ones carry older trigger numbers, so their events got no names: see [Known problems](#known-problems).

BIDS is a standard way to name and arrange the files of a study. The analysis
notebooks in this repository only read recordings arranged that way. One
script does the conversion: [`tools/bidsify/`](../../tools/bidsify/).

## 1. Name the recording

Give the `.edf` file saved by DSI-Streamer a name of this form:

```
sub-01_ses-001_task-gonogo_run-01_raw.edf
```

| Part | Meaning | Example |
|---|---|---|
| `sub-` | Participant number, two digits | `sub-01` |
| `ses-` | Session number, three digits | `ses-001` |
| `task-` | Task label, from the [task table](../tasks/index.md) | `task-gonogo` |
| `run-` | Which recording of that task in that session | `run-01` |

Never put a name, initials or a date of birth in a file name.

The converter reads these four parts from the name. A part that is missing is
replaced by a default (`sub-01`, `ses-001`, `run-01`), so two badly named files
can end up with the same name.

## 2. Convert

```bash
pip install mne mne-bids pybv numpy
python tools/bidsify/bidsify.py --raw_dir recordings --bids_dir data/eeg/bids
```

Every `.edf` file in `recordings` is converted. The original files are not
changed.

| Option | When to use it |
|---|---|
| `--overwrite` | You convert a recording that was already converted |
| `--legacy_codes` | The recordings were made before 20 April 2026, when the trigger numbers changed. Use it only then: it renumbers every marker found in its table of old numbers |

## 3. What you get

```text
data/eeg/bids/
├── dataset_description.json
├── participants.tsv
├── participants.json
├── README
└── sub-01/
    └── ses-001/
        ├── sub-01_ses-001_scans.tsv
        └── eeg/
            ├── sub-01_ses-001_task-gonogo_run-01_eeg.vhdr      the signal, in three
            ├── sub-01_ses-001_task-gonogo_run-01_eeg.vmrk      BrainVision files that
            ├── sub-01_ses-001_task-gonogo_run-01_eeg.eeg       stay together
            ├── sub-01_ses-001_task-gonogo_run-01_eeg.json      description of the recording
            ├── sub-01_ses-001_task-gonogo_run-01_channels.tsv  one line per channel
            ├── sub-01_ses-001_task-gonogo_run-01_events.tsv    one line per event
            └── sub-01_ses-001_task-gonogo_run-01_events.json
```

The events file is the one to look at first:

```text
onset   duration   trial_type   value   sample
8.0     0.0        go_onset     20      2400
9.0     0.0        correct      22      2700
11.0    0.0        nogo_onset   21      3300
```

`onset` is the time in seconds from the start of the recording, `trial_type`
the name of the event and `value` its trigger number.

## 4. Check the result

- [ ] The events have names, not bare numbers and not `unmapped_trigger_…`
- [ ] The number of stimulus events is the number of trials you ran
- [ ] The first and last events are the start and the end of the task
- [ ] `channels.tsv` lists the 18 scalp channels the notebooks use: Fp1, Fp2, F3, F4, F7, F8, Fz, C3, C4, Cz, P3, P4, P7, P8, O1, O2, T7, T8

## Known problems

| What you see | Cause | Fix |
|---|---|---|
| `Failed to convert … already exists` | The recording was converted before | Add `--overwrite` |
| Events are called `unmapped_trigger_…` | The recording holds numbers the converter does not know for that task. Often it was made before 20 April 2026 | Convert again with `--legacy_codes --overwrite` |
| Events are still called `unmapped_trigger_…` with `--legacy_codes` | The recording uses numbers older than the two sets the converter knows. This was seen on real recordings from February and March 2026 | Convert once more with `--overwrite` and without `--legacy_codes`: that option renumbers every marker found in its table of old numbers, whichever task the file is from, so the `value` column no longer holds what was recorded. Then ask the team which numbers the task sent |
| Events are called `11`, `12`, … | The task label in the file name is not one the converter knows. This is always the case for the five-point task | Check the label against the [task table](../tasks/index.md) |
| No events file | The recording has no `Trigger` channel, or no marker was sent | See [Trigger hub](../equipment/trigger-hub.md) |
| `channels.tsv` counts 19 or 20 EEG channels | `Pz`, the reference, is listed too, and so is an auxiliary input that has a label, such as ECG | Nothing to do: the notebooks pick the 18 scalp channels by name |

Every known problem, from the session to the analysis, is in
[Troubleshooting](../session/troubleshooting.md).

## Where to keep the result

Outside this repository. Recordings never go into git. The notebooks look for
the dataset at `DATA_ROOT/eeg/bids`, where `DATA_ROOT` is a folder you choose
and set at the top of each notebook. Next:
[From a recording to a first ERP](first-analysis.md).
