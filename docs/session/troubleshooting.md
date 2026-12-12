# Troubleshooting

Owner: Neurothèque team · Last checked: 11 December 2026, on made-up recordings (draft)

> **Draft.** The rows on converting and analysing were reproduced on made-up
> recordings. One row, on recordings with older trigger numbers, comes from
> converting real recordings. The rows on the headset and on the hub come from
> the manuals and from exchanges with the manufacturer's support in 2025 and
> 2026. They were not tried again on the equipment. Add a row each time something goes
> wrong.

Go to the section for the moment when it went wrong. Each row says what you
see, why, and what fixes it.

## During the session

### The headset

| What you see | Cause | Fix |
|---|---|---|
| One sensor stays red in DSI-Streamer whatever you do, and its trace is flat while the others move | A worn tip, a loose connector inside the headset, or a sensor that has failed | Replace its tip, or swap it with the tip of a sensor that works. If nothing changes, stop there and tell the team: [Care and repair](../equipment/care-and-repair.md#when-a-sensor-stops-working) |
| A sensor turns green only while you push it in | The same causes | The same steps |
| A strap no longer stays tight | Its cord lock, the small black piece that holds the elastic, is lost or broken | Tell the team. The manufacturer sends a new strap and cord lock, and they are fitted on site |
| The headset is paired in Windows and has a COM port, but DSI-Streamer does not connect, or the Bluetooth link drops when you click Connect | Not known | Remove the headset from the Bluetooth devices in Windows and pair it again. The manufacturer's [downloads page](https://support.wearablesensing.com/help/downloads/index.html) has the driver of its Bluetooth dongle. In February 2026 this was not enough. What fixed it is still to be written here |

Never open the headset yourself.

### Recording through LSL

For the rare session recorded through LSL, the tools in
[`tools/dsi-lsl/`](../../tools/dsi-lsl/) come with a check: run `doctor.bat`.
It tells you which fix to apply.

| What you see | Cause | Fix |
|---|---|---|
| `port-open: Access is denied` | DSI-Streamer or another program holds the headset's port | Close it |
| `port-open: device which does not exist` | The headset is off or asleep | Press its power button and wait about 10 seconds |
| `serial: no serial ports visible at all` | The Bluetooth dongle is not plugged in or not paired | Pair it again in the Windows Bluetooth settings |

The other cases are in the tool's own
[installation guide](../../tools/dsi-lsl/INSTALL.md).

## Markers

| What you see | Cause | Fix |
|---|---|---|
| No events after conversion | The recording has no `Trigger` channel, or the line never left 0 | Check the cable and the port the task opens, then redo the check in [Trigger hub](../equipment/trigger-hub.md) |
| A marker of 128 or more does not come out as the number you sent | The task sends it with `ser.write(str.encode(chr(code)))`, which writes two bytes from 128 up | Send it with `ser.write(bytes([code]))` |
| The photodetector sends no marker | It is in the wrong socket, the threshold knob is on position 10, or it is broken | It goes into switch input 1 or 5, at the back of the hub. Turn the threshold knob down. Then turn on AutoTrigger, and try the push button in the same socket: if both show in DSI-Streamer and the photodetector does not, it is broken. Tell the team |
| No marker shows in DSI-Streamer, not even with AutoTrigger on | The hub is not linked to the headset | By cable: the trigger cable goes from the parallel port on the front of the hub to the trigger port of the headset. Wireless: the receiver is in the trigger port of the headset, and charged (a red light on it means a low battery). If nothing shows after that, tell the team: the manufacturer's support handles this case by call |
| Markers come out 1, 2 or 16 higher than the task sent | Another input of the hub is on at the same moment: a photodetector, a push button, or AutoTrigger | [Trigger hub](../equipment/trigger-hub.md#known-problems) |
| Markers sent to DSI-Streamer over TCP are counted as received but are not in the recording | DSI-Streamer cannot take markers over TCP | Send them through the hub, or record through LSL: [Trigger hub](../equipment/trigger-hub.md#what-does-not-work) |

## Converting to BIDS

| What you see | Cause | Fix |
|---|---|---|
| `Failed to convert … already exists` | The recording was converted before | Add `--overwrite` |
| `Failed to convert … pybv … is required` | A package is missing | `pip install -r notebooks/analysis/requirements.txt` |
| ``Failed to convert … Unallowed `-`, `_`, or `/` found`` | A part of the file name holds one of these characters, for example `task-go-nogo` | Rename the file. Each part takes letters and digits only: `task-gonogo` |
| The task label is cut short: `task-odd_ball` becomes `odd` | An underscore inside the label | Same fix |
| Events are called `unmapped_trigger_…` | The recording holds numbers the converter does not know for that task. Often it was made before 20 April 2026, when the numbers changed | Convert again with `--legacy_codes --overwrite` |
| Events are still called `unmapped_trigger_…` with `--legacy_codes` | The recording uses numbers older than the two sets the converter knows. This was seen on real recordings from February and March 2026 | Convert once more with `--overwrite` and without `--legacy_codes`: that option renumbers every marker found in its table of old numbers, whichever task the file is from, so the `value` column no longer holds what was recorded. Then ask the team which numbers the task sent |
| Events are called `11`, `12`, … | The task label in the file name is not one the converter knows. This is always the case for the five-point task | Check the label against the [task table](../tasks/index.md) |
| `channels.tsv` counts 19 or 20 EEG channels, not 18 | `Pz`, the reference, is listed too, and so is an auxiliary input that has a label, such as ECG | Nothing to do: `preprocess` picks the scalp channels by name, and gives `Pz` a signal again when it re-references |

## Analysing

| What you see | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named …` | A package is missing | `pip install -r notebooks/analysis/requirements.txt` |
| `preprocess` stops with `… does not exist` | `BIDS_DIR`, `SUBJECT`, `SESSION`, `RUN` or `TASK` does not match the converted dataset | The file must exist at `BIDS_DIR/sub-01/ses-001/eeg/` |
| `preprocess` stops with `No trial of the task …` | The events have no names, or other names than the table at the top of the notebook expects. The message lists the names it found | See the rows on event names under "Converting to BIDS" |
| Many components are listed "to review" | One piece of evidence only, or ICLabel also sees brain activity in them | Look at their maps. To remove one, add its name to `ALSO_REMOVE` in the setup and run again |
| `analysis` stops with `No clean epochs of the task …` | `preprocess` was not run for that task, or `RESULTS_DIR` points elsewhere | Run `preprocess` first. Both notebooks write and read `results/` next to themselves |
| `results/` appears next to the notebooks | That is where they write | Nothing to do. Git ignores that folder |

## If your problem is not here

Write down what you were doing, the exact message (copy it or photograph the
screen) and the name of the file. Then write to the team: contacts are on the
[Neurothèque page](https://unfmontreal.github.io/en/neurotheque).

For a fault of the headset itself, the team writes to the manufacturer.
[Care and repair](../equipment/care-and-repair.md#what-support-needs-to-see)
lists what its support needs to see.

## Adding a row

Once the problem is solved, open this page on GitHub, click the pencil, and add
one line to the right table: what you saw, why, and what fixed it.
