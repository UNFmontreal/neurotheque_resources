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
| [`notebooks/tutorials/`](notebooks/tutorials/) | Sending event markers to the DSI-24: concepts and best practices |
| [`pipeline/`](pipeline/) | EEG preprocessing code built on MNE-Python, with its own [README](pipeline/README.md). Kept for reference: it is not actively maintained and its tests do not all pass. |

## No participant data

Recordings, and anything derived from them, do not go in this repository.
`.gitignore` blocks the usual file types.

## Fixing or adding a page

Open the page on GitHub, click the pencil, and propose the change. No software
is needed.

Maintained by the Neurothèque team. Code is under the BSD 3-Clause license, see
[LICENSE](LICENSE).
