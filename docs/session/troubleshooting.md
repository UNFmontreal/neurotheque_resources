# Troubleshooting

Owner: Neurothèque team · Last checked: 9 December 2026, on made-up recordings (draft)

> **Draft.** The rows on converting and analysing were reproduced on made-up
> recordings. One row, on recordings with older trigger numbers, comes from
> converting real recordings. No row comes from a session in the room yet:
> add one each time something goes wrong.

Go to the section for the moment when it went wrong. Each row says what you
see, why, and what fixes it.

## During the session

No problem with the headset or the room is listed yet.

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
| `channels.tsv` counts 19 or 20 EEG channels, not 18 | `Pz`, the reference, is listed too, and so is an auxiliary input that has a label, such as ECG | Nothing to do: the notebooks pick the 18 scalp channels by name |

## Analysing

| What you see | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named …` | A package is missing | `pip install -r notebooks/analysis/requirements.txt` |
| The load step finds no file | `DATA_ROOT`, `SUBJECT` or `SESSION` does not match the converted dataset | The file must exist at `DATA_ROOT/eeg/bids/sub-01/ses-001/eeg/` |
| The trial step finds no events | The events have no names | See the rows on event names under "Converting to BIDS" |
| `plot_topomap() got an unexpected keyword argument 'title'` | An older copy of the lexical ERP notebook | Take the notebook from this repository again |
| `results/` appears next to the notebook | That is where the notebooks write | Nothing to do. Git ignores that folder |

## If your problem is not here

Write down what you were doing, the exact message (copy it or photograph the
screen) and the name of the file. Then write to the team: contacts are on the
[Neurothèque page](https://unfmontreal.github.io/en/neurotheque).

## Adding a row

Once the problem is solved, open this page on GitHub, click the pencil, and add
one line to the right table: what you saw, why, and what fixed it.
