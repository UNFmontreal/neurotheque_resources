# Neurothèque handbook

Practical documentation for the Neurothèque, the EEG acquisition platform of the
Unité de Neuroimagerie Fonctionnelle (UNF) in Montréal.

Where the room is, how to get access, what it costs and who to contact are on the
UNF website: [English](https://unfmontreal.github.io/en/neurotheque) ·
[français](https://unf-montreal.ca/neurotheque).

> **Status:** the handbook is being written. Thirteen pages under `docs/` exist as
> drafts. None has been checked on the equipment, and only the conversion to
> BIDS has been tried on real recordings. Each page says at the top what was
> checked and lists what is still to confirm.

## Start here

| If you want to | Read |
|---|---|
| Know what to do before recording alone | [Your first visit](docs/first-visit.md) |
| Fit, check and clean the headset | [DSI-24 headset](docs/equipment/dsi-24.md) |
| Connect the devices and send event markers, with figures | [Trigger hub and event markers](docs/equipment/trigger-hub.md) |
| See which tasks exist, and read about one | [Tasks](docs/tasks/index.md) |
| Run a session | [Session checklist](docs/session/checklist.md) |
| Name a recording and convert it | [Naming files and converting to BIDS](docs/your-data/naming-and-bids.md) |
| Get a first ERP from it | [From a recording to a first ERP](docs/your-data/first-analysis.md) |
| Fix something that is not working | [Troubleshooting](docs/session/troubleshooting.md) |
| Replace a worn part, or send the headset for repair | [Care and repair of the headset](docs/equipment/care-and-repair.md) |
| Prepare a new task | [Adding a task](docs/tasks/adding-a-task.md) |

## What is here

| Folder | What it holds |
|---|---|
| [`docs/`](docs/) | The handbook pages listed above |
| [`notebooks/tutorials/`](notebooks/tutorials/) | Six teaching notebooks: sending event markers to the DSI-24, and EEG preprocessing step by step |
| [`notebooks/analysis/`](notebooks/analysis/) | Two notebooks for every task: one preprocesses a recording, one analyses the ERPs and the behaviour. They hold the settings of Go/No-Go, lexical decision, pareidolia and the five-point test |
| [`tools/bidsify/`](tools/bidsify/) | One script that converts a DSI-24 recording to BIDS, the layout the analysis notebooks read. It has its own [README](tools/bidsify/README.md). |
| [`tools/dsi-lsl/`](tools/dsi-lsl/) | For the rare session recorded through LSL and not with DSI-Streamer: live plot, record, markers, impedance. It has its own [README](tools/dsi-lsl/README.md). |

[`notebooks/README.md`](notebooks/README.md) says what each notebook is for and
in what order to run them.

The task programs themselves are not in this repository.

## No participant data

Recordings, and result files made from them, do not go in this repository.
`.gitignore` blocks the usual file types and the folders the notebooks write
to. Some notebooks keep their figures, so they can be read without being run.

## Fixing or adding a page

Open the page on GitHub, click the pencil, and propose the change. No software
is needed.

Maintained by the Neurothèque team. Code is under the BSD 3-Clause license, see
[LICENSE](LICENSE), except where a folder has its own licence file.
