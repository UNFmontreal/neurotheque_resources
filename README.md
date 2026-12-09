# Neurothèque handbook

Practical documentation for the Neurothèque, the EEG acquisition platform of the
Unité de Neuroimagerie Fonctionnelle (UNF) in Montréal.

Where the room is, how to get access, what it costs and who to contact are on the
UNF website: [English](https://unfmontreal.github.io/en/neurotheque) ·
[français](https://unf-montreal.ca/neurotheque).

> **Status:** the handbook is being written. Pages are added under `docs/` as
> they are ready.

## What is here

| Folder | What it holds |
|---|---|
| [`notebooks/tutorials/`](notebooks/tutorials/) | Six teaching notebooks: sending event markers to the DSI-24, and EEG preprocessing step by step |
| [`notebooks/analysis/`](notebooks/analysis/) | Preprocessing, ERP and behavioural notebooks for four tasks: Go/No-Go, five-point, lexical decision and pareidolia |
| [`tools/bidsify/`](tools/bidsify/) | One script that converts a DSI-24 recording to BIDS, the layout the analysis notebooks read. It has its own [README](tools/bidsify/README.md). |
| [`tools/dsi-lsl/`](tools/dsi-lsl/) | For the rare session recorded through LSL and not with DSI-Streamer: live plot, record, markers, impedance. It has its own [README](tools/dsi-lsl/README.md). |
| [`pipeline/`](pipeline/) | Older EEG preprocessing code built on MNE-Python, with its own [README](pipeline/README.md). Kept for reference: it is not actively maintained and its tests do not all pass. |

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
