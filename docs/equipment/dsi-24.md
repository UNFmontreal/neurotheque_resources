# DSI-24 headset

Owner: Neurothèque team · Last checked on the equipment: not yet (draft, 9 December 2026)

> **Draft.** The facts come from the vendor's product page, the UNF website and
> one recording made in the room. The steps have not been checked on the
> headset. What is missing is listed under "To confirm".

## What it is

| | |
|---|---|
| Sensors | 19 dry electrodes at the 10-20 positions, plus 2 ear clips (A1, A2) |
| Extra inputs | 3 auxiliary inputs on the headset, usable for EOG or ECG |
| Sampling rate | 300 Hz |
| Link to the computer | Bluetooth, about 10 m |
| Batteries | Hot-swappable. The vendor gives more than 24 hours of run time |
| Recording software | DSI-Streamer, which saves `.edf` and `.csv` files |
| Maker's page | [wearablesensing.com/dsi-24](https://wearablesensing.com/dsi-24/) |

The headset needs no gel. The vendor gives under three minutes to put it on.

## Fitting and checking the signal

1. Seat the headset so that the front sensors sit on the forehead and the
   headset is centred left to right.
2. Tighten it with its three adjustment points until it sits firmly without
   hurting.
3. Clip the two ear sensors to the earlobes.
4. In DSI-Streamer, open the signal-quality view. It shows impedance, baseline
   offset and noise for each sensor.
5. Where a sensor reads poorly, move the hair under it aside and reseat it.
   Do not start until every sensor is good.

## Recording

Record in DSI-Streamer and save the `.edf` file under a name of this form:

```
sub-01_ses-001_task-gonogo_run-01_raw.edf
```

The converter reads subject, session, task and run from that name:
[Naming files and converting to BIDS](../your-data/naming-and-bids.md). Task
labels are in the [task table](../tasks/index.md).

## What is in the file

- EEG channels are named after their position and the reference, for example
  `EEG P3-Pz`. Recordings are referenced to Pz. The vendor gives the ground as
  Fpz.
- Four positions carry their older names: T3, T4, T5 and T6. The converter
  renames them T7, T8, P7 and P8.
- `Trigger` holds the event markers: see [Trigger hub](trigger-hub.md).
- `A1` and `A2` are the ear clips. `X1` to `X3` are the auxiliary inputs, for
  example `EEG X1:ECG-Pz` when the first one carries an ECG.

## Cleaning

After each participant, clean the sensors with 70% isopropyl alcohol and the
cleaning brush. The vendor gives about one minute to clean and three to dry.

## Known problems

| What you see | Cause | Fix |
|---|---|---|
| A tool from [`tools/dsi-lsl/`](../../tools/dsi-lsl/) cannot open the headset's port | DSI-Streamer is open and holds the port | Close DSI-Streamer first |
| After conversion, a labelled auxiliary input such as ECG is listed as an EEG channel | The converter only recognises auxiliary inputs that have no label | Leave that channel out when you pick the EEG channels |

Every known problem, from the session to the analysis, is in
[Troubleshooting](../session/troubleshooting.md).

## To confirm

- What is in the case, and where the case is kept.
- How many batteries there are, where the charger is, and how long a charge takes.
- Which computer runs DSI-Streamer, and which version.
- What the team counts as a good enough signal in the signal-quality view.
- Where the alcohol and the brush are kept.
