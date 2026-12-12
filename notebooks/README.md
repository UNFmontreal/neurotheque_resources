# Notebooks

Two folders: `tutorials/` to learn, `analysis/` to process the recordings of a
task.

## Tutorials

### Sending event markers to the DSI-24

| Notebook | What it covers |
|---|---|
| [`DSI24_EEG_Triggering_Concepts_BestPractices`](tutorials/DSI24_EEG_Triggering_Concepts_BestPractices.ipynb) | Start here. Sustained (tonic) and brief (phasic) triggers, sending a trigger at once or on the screen refresh, opening and managing the serial connection |
| [`DSI24_EEG_Triggering_CodeSnippets_QuickReference`](tutorials/DSI24_EEG_Triggering_CodeSnippets_QuickReference.ipynb) | The same ideas as short pieces of code to copy |
| [`DSI24_GoNoGoDemo_PsychoPy_TriggerImplementation`](tutorials/DSI24_GoNoGoDemo_PsychoPy_TriggerImplementation.ipynb) | Adding triggers to a Go/No-Go task in the PsychoPy Builder, with screenshots |
| [`full_guide`](tutorials/full_guide.ipynb) | One long guide over the same ground: the hardware, tonic and phasic triggers, timing, and a Go/No-Go example |

How the devices are wired, with figures, is in the handbook:
[Trigger hub and event markers](../docs/equipment/trigger-hub.md).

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

Two notebooks serve every task. You pick the task at the top of each one, and a
table in the notebook holds what differs between tasks.

| Notebook | What it does |
|---|---|
| [`preprocess`](analysis/preprocess.ipynb) | One converted recording in, clean epochs out: bad channels, a quality check every 5 s, filter, average reference, ICA, removal of eye and muscle components, epochs with a check of each channel in each epoch |
| [`analysis`](analysis/analysis.ipynb) | The clean epochs of every participant of a task in: the ERP of each condition, the difference between two conditions, scalp maps, amplitude and latency, and the behaviour from the markers of the recording |

| Task | Task label | What the tables hold for it |
|---|---|---|
| Go/No-Go | `gonogo` | Go and NoGo trials; N2 and P3; hit rate, false alarms, d-prime, response time |
| Lexical decision | `lexical` | Frequent words, rare words and pseudowords; P200, N400 and the late positive complex; accuracy and response time |
| Pareidolia | `pareidolia` | Images of two fractal dimensions; P1, N1, EPN and the late positive complex; how often and how fast something was seen |
| Five-point test | `5pt` | The start of each design and each touch; the readiness potential, left against right; designs over the session |

To add a task, add an entry to the table of each notebook.

Install the packages once with `pip install -r notebooks/analysis/requirements.txt`.
Before `preprocess`, convert the recording to BIDS with
[`tools/bidsify/`](../tools/bidsify/). Then set `BIDS_DIR`, `SUBJECT`, `SESSION`
and `TASK` in its setup. Both notebooks write to `results/` next to themselves.
Git ignores that folder.

A walk-through is in
[From a recording to a first ERP](../docs/your-data/first-analysis.md).

The method of `preprocess` is the one the two preprocessing tutorials above
explain. The settings of each task come from the PSY3008 course analyses. The
notebooks hold no saved output.

> **Five-point:** the converter has no event names for this task yet, so
> `preprocess` finds no trials in a newly converted recording of it.
