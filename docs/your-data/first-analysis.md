# From a recording to a first ERP

Owner: Neurothèque team · Last checked: 11 December 2026, on made-up recordings of the four tasks and on two real lexical decision recordings whose markers were rewritten. Not yet checked on a real recording with its own markers.

> **What was checked.** Both notebooks ran to the end on made-up recordings of
> Go/No-Go, lexical decision, pareidolia and the five-point test, converted
> with `tools/bidsify/`. For the five-point test the events were named by
> hand. They also ran on two real DSI-24 recordings of a lexical decision
> task: those of the preprocessing tutorial, joined into one file each, with
> their markers rewritten as the current trigger numbers. Nothing was run on a
> real recording with its own markers, and on no real recording of Go/No-Go,
> pareidolia or the five-point test.

This page takes the recordings of one task to their first ERP figures. It uses
the two notebooks in [`notebooks/analysis/`](../../notebooks/analysis/), which
serve every task. Go/No-Go is the example.

## What you need

- A recording converted to BIDS: [Naming files and converting to BIDS](naming-and-bids.md)
- Python. Version 3.12 was used for the check
- The packages, installed once:

```bash
pip install -r notebooks/analysis/requirements.txt
```

- Something that opens notebooks. The line above installs JupyterLab, started
  with `jupyter lab`.

## 1. Preprocess each recording: `preprocess`

Open `notebooks/analysis/preprocess.ipynb` and set the lines under "Your
recording":

```python
BIDS_DIR = Path('../../data/eeg/bids')   # the folder given to --bids_dir when converting
SUBJECT = '01'
SESSION = '001'
RUN = '01'
TASK = 'gonogo'                          # 'gonogo', 'lexical', 'pareidolia' or '5pt'
```

Then run every cell. The notebook goes through these steps and prints a line
or shows a figure for each:

| Step | What happens |
|---|---|
| 1. Load | Reads the recording and its events, lists the trials, keeps the part of the recording that holds the task |
| 2. Bad channels | Marks the channels that are flat or noisy. They stay marked and are never rebuilt |
| 3. Quality check | Looks at the signal 5 s at a time and lists the suspicious periods |
| 4. Filter and reference | 0.1 to 100 Hz, then the average of the good channels as reference |
| 5. ICA | Splits the signal into components |
| 6. Decide | Proposes to remove a component when two pieces of evidence say it is eye or muscle activity. The others it doubts are listed for you to review |
| 7. Clean | Removes those components and checks the suspicious periods again |
| 8. Epochs | Cuts the trials, then leaves a channel out of a single trial where it misbehaves |
| 9. Save | Writes to `results/`, next to the notebook |

A recording of 25 minutes took a little over one minute on the computer used
for the check.

Read the summary at the end:

- **Bad channels.** More than three means the headset did not sit well:
  [fitting and checking the signal](../equipment/dsi-24.md).
- **Components removed.** Usually one or two for the eyes and a few for the
  muscles. None, or many, is worth a look at the maps of step 6.
- **Epochs kept.** An ERP of fewer than 20 epochs is noisy.

Run the notebook once for each recording of the task: change `SUBJECT`, run
every cell again.

### What it writes

For a recording named `sub-01_ses-001_task-gonogo_run-01`:

| File in `results/` | What it holds |
|---|---|
| `…_clean-epo.fif` | The clean epochs, with for each one its condition, how the trial ended, the response time and the channels left out |
| `…_trials.csv` | Every trial, also those whose epoch was dropped: for the behaviour |
| `…_quality.csv` | The suspicious periods of step 3 and what became of them |
| `…_components.csv` | The evidence of step 6 for each component |
| `…_summary.json` | The summary shown at the end |

## 2. ERPs and behaviour: `analysis`

Open `notebooks/analysis/analysis.ipynb`, set the task, and run every cell:

```python
TASK = 'gonogo'
PARTICIPANTS = 'all'             # or a list, for example ['01', '02']
```

It reads every recording of the task that `preprocess` saved, and shows:

| Section | What it shows |
|---|---|
| 1. Load | How many epochs each condition has, for each recording |
| 2. ERPs | The waveform of each condition, in the region of each component |
| 3. Difference | One condition minus another: NoGo minus Go |
| 4. Scalp maps | Where on the head each component is |
| 5. Amplitude and latency | One row per recording, condition and component, saved as `task-gonogo_erp_measures.csv` |
| 6. Left against right | Only for a task with a movement of one hand: the five-point test |
| 7. Behaviour | From the markers of the recording. For Go/No-Go: hit rate, false alarms, d-prime, response time. Saved as `task-gonogo_behaviour.csv` |
| 8. The file of the task | Only for what the markers do not hold: what was seen in a pareidolia image, which five-point designs were new |

With one participant, or a few, the numbers describe the recordings. They are
not a statistical test.

## The other tasks

Change `TASK`. What each task's entry holds is in its page:
[Go/No-Go](../tasks/go-nogo.md),
[lexical decision](../tasks/lexical-decision.md),
[five-point](../tasks/five-point.md). For the five-point test, `preprocess`
finds no trials in a newly converted recording yet.

To change a time window, a channel list or a filter, change the entry of the
task in the table at the top of the notebook. To add a task, add an entry:
[Adding a task](../tasks/adding-a-task.md).

## To learn what each step does

`notebooks/tutorials/00_preprocessing_teaching_seated.ipynb` explains the
steps of `preprocess` one at a time, with figures before and after each. It
can be read without being run. One step of the tutorial is left out of
`preprocess`: the filter against muscle activity spread over the scalp
(Auto-CCA).

## Known problems

| What you see | Cause | Fix |
|---|---|---|
| `preprocess` stops with `… does not exist` | `BIDS_DIR`, `SUBJECT`, `SESSION`, `RUN` or `TASK` does not match the converted dataset | The file must exist at `BIDS_DIR/sub-01/ses-001/eeg/` |
| `preprocess` stops with `No trial of the task …` | The events have no names, or other names than the table at the top of the notebook expects. The message lists the names it found | See the checks in [Naming files and converting to BIDS](naming-and-bids.md) |
| Many components are listed "to review" | One piece of evidence only, or ICLabel also sees brain activity in them | Look at their maps. To remove one, add its name to `ALSO_REMOVE` in the setup and run again |
| `analysis` stops with `No clean epochs of the task …` | `preprocess` was not run for that task, or `RESULTS_DIR` points elsewhere | Run `preprocess` first. Both notebooks write and read `results/` next to themselves |
| `results/` appears next to the notebooks | That is where they write | Nothing to do. Git ignores that folder |

Every known problem, from the session to the analysis, is in
[Troubleshooting](../session/troubleshooting.md).

## To confirm

- The thresholds of `preprocess` come from seated lexical decision recordings.
  They were not checked on real recordings of the other tasks.
- Whether each task sends its response marker at the key press. The response
  times of `analysis` rely on it.
