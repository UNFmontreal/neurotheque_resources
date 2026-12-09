# Notebooks

Two folders: `tutorials/` to learn, `analysis/` to process a recording of one
of the tasks.

## Tutorials

### Sending event markers to the DSI-24

| Notebook | What it covers |
|---|---|
| [`DSI24_EEG_Triggering_Concepts_BestPractices`](tutorials/DSI24_EEG_Triggering_Concepts_BestPractices.ipynb) | Start here. Sustained (tonic) and brief (phasic) triggers, sending a trigger at once or on the screen refresh, opening and managing the serial connection |
| [`DSI24_EEG_Triggering_CodeSnippets_QuickReference`](tutorials/DSI24_EEG_Triggering_CodeSnippets_QuickReference.ipynb) | The same ideas as short pieces of code to copy |
| [`DSI24_GoNoGoDemo_PsychoPy_TriggerImplementation`](tutorials/DSI24_GoNoGoDemo_PsychoPy_TriggerImplementation.ipynb) | Adding triggers to a Go/No-Go task in the PsychoPy Builder, with screenshots |
| [`full_guide`](tutorials/full_guide.ipynb) | One long guide over the same ground: the hardware, tonic and phasic triggers, timing, and a Go/No-Go example |

These four come from
[hyruuk/neurotheque_tutorials](https://github.com/hyruuk/neurotheque_tutorials)
under the MIT licence:
[`LICENSE-triggering-tutorials.txt`](tutorials/LICENSE-triggering-tutorials.txt).

### EEG preprocessing, step by step

| Notebook | What it covers |
|---|---|
| [`00_preprocessing_teaching_seated`](tutorials/00_preprocessing_teaching_seated.ipynb) | One seated participant doing a lexical decision task: bad channels, filtering, re-referencing, ICA, epochs and ERPs before and after cleaning |
| [`00_preprocessing_teaching_walking`](tutorials/00_preprocessing_teaching_walking.ipynb) | The same steps for one walking participant, with AMICA (`jamica`) for the ICA step |

These two come from the PSY2007 course at the Université de Montréal and keep
their figures, so they can be read without being run. The first time one runs,
it installs the packages it is missing and downloads the course recordings
(2.4 GB) into `tasks/` next to itself. Git ignores that folder.

## Analysis

One folder per task, three notebooks in each, run in this order:

| Notebook | What it does |
|---|---|
| `01_preprocess_eeg` | Loads one recording from a BIDS dataset, filters it, rejects bad segments with AutoReject, removes eye and muscle activity with ICA and ICLabel, and saves the epochs |
| `02_erp_analysis` | Plots and measures the ERPs from the saved epochs |
| `03_behavioral` | Accuracy and reaction times from the CSV file the task wrote |

| Folder | Task | BIDS task label |
|---|---|---|
| [`analysis/go_nogo/`](analysis/go_nogo/) | Go/No-Go | `gonogo` |
| [`analysis/five_point/`](analysis/five_point/) | Five Point Test | `5pt` |
| [`analysis/lexical_decision/`](analysis/lexical_decision/) | Lexical decision | `lexical` |
| [`analysis/pareidolia/`](analysis/pareidolia/) | Pareidolia | `pareidolia` |

Install the packages once with `pip install -r notebooks/analysis/requirements.txt`.
Before the EEG notebooks, convert the recording to BIDS with
[`tools/bidsify/`](../tools/bidsify/). Then set `DATA_ROOT`, `SUBJECT` and
`SESSION` in the setup cell of each notebook. The notebooks read the dataset at
`DATA_ROOT/eeg/bids` and write to `results/` next to themselves. Git ignores
that folder.

A walk-through is in
[From a recording to a first ERP](../docs/your-data/first-analysis.md).

These notebooks come from the PSY3008 course analyses and hold no saved output.

> **Five-point:** the converter has no event names for this task yet, so its
> notebooks cannot build epochs from a newly converted recording.
