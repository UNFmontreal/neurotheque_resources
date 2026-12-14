# DSI-24 headset

Owner: Neurothèque team · Last checked on the equipment: not yet (draft, 11 December 2026)

> **Draft.** The facts come from the vendor's product page, the UNF website,
> one recording made in the room, and exchanges with the manufacturer's support
> in 2025 and 2026. The steps have not been checked on the headset. What is
> missing is listed under "To confirm".

## What it is

| | |
|---|---|
| Sensors | 19 dry electrodes at the 10-20 positions, plus 2 ear clips (A1, A2) |
| Extra inputs | 3 auxiliary inputs on the headset, usable for EOG or ECG |
| Sampling rate | 300 Hz. 600 Hz is a paid option: see "Paid options" |
| Link to the computer | Bluetooth, about 10 m |
| Batteries | Type NB-4L, hot-swappable. The vendor gives more than 24 hours of run time |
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

If one sensor stays red whatever you do, it may have failed: see
[Troubleshooting](../session/troubleshooting.md#the-headset).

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

## Paid options

Three features of the headset stay locked until the manufacturer gives an
activation key. DSI-Streamer lists them in the Features dialog of its Advanced
tab. The keys are not kept in this repository: ask the team.

| Option | What to know |
|---|---|
| 3D accelerometer | A key is enough |
| 600 Hz sampling | The highest rate the manufacturer offers. A key may be enough, depending on the serial number and the firmware of the headset. If not, the headset must be sent in. Once unlocked: connect the headset without streaming, set the rate in the Advanced tab, record for 10 minutes and check that no data is lost. The manufacturer advises recording at 600 Hz in wired mode only, because packets get lost over the wireless link |
| Internal storage | Needs a memory card inside the headset. A headset bought without this option must be sent in |

## Recording eye movements

The manufacturer sells an [EOG sensor](https://wearablesensing.com/eog/) that
plugs into an auxiliary input. It is recorded as one more channel, in step with
the EEG. There are two kinds: a pair of sensors referenced to each other, suited
to horizontal eye movements, and a single sensor, referenced for example to Fp1
or Fp2, for vertical ones. The headset takes up to three auxiliary sensors at a
time.

How an eye tracker is synchronised with the headset is in
[Trigger hub](trigger-hub.md#passing-markers-on-to-other-equipment).

## Cleaning

After each participant, clean the sensors with 70% isopropyl alcohol and the
cleaning brush. The vendor gives about one minute to clean and three to dry.

The electrode tips wear out, and so do batteries and straps:
[Care and repair of the headset](care-and-repair.md).

## Known problems

| What you see | Cause | Fix |
|---|---|---|
| A tool from [`tools/dsi-lsl/`](../../tools/dsi-lsl/) cannot open the headset's port | DSI-Streamer is open and holds the port | Close DSI-Streamer first |
| After conversion, a labelled auxiliary input such as ECG is listed as an EEG channel | The converter only recognises auxiliary inputs that have no label | Leave that channel out when you pick the EEG channels |
| One sensor stays red and its trace is flat | A worn tip, a loose connector inside the headset, or a sensor that has failed | Replace its tip. If nothing changes, tell the team: [Care and repair](care-and-repair.md#when-a-sensor-stops-working) |
| DSI-Streamer does not connect although the headset is paired | Not known | See [Troubleshooting](../session/troubleshooting.md#the-headset) |

Every known problem, from the session to the analysis, is in
[Troubleshooting](../session/troubleshooting.md).

## To confirm

- What is in the case, and where the case is kept.
- How many batteries there are, where the charger is, and how long a charge takes.
- Which computer runs DSI-Streamer, and which version.
- What the team counts as a good enough signal in the signal-quality view.
- Where the alcohol and the brush are kept.
- Whether the accelerometer and 600 Hz are unlocked on the headset of the room,
  and whether the 10-minute test at 600 Hz passed. The converter and the
  notebooks read the rate from the file, but no 600 Hz recording was tried
  with them.
- Whether the room has an EOG sensor.
