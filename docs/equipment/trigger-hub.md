# Trigger hub and event markers

Owner: Neurothèque team · Last checked on the equipment: not yet (draft, 9 December 2026)

> **Draft.** The facts come from the vendor's product page, the UNF website,
> the trigger tutorials in this repository and the converter. The wiring in the
> room and the timing test have not been checked. What is missing is listed
> under "To confirm".

## What a marker is

A marker is a number the task sends at the moment something happens: a
stimulus appears, a key is pressed. The trigger hub passes it to the headset,
and it is saved in the recording next to the EEG, in a channel called
`Trigger`. Without markers the recording cannot be cut into trials.

- A marker is a number from 1 to 255. The line stays at 0 when nothing happens.
- Each task has its own range of numbers: see the [task table](../tasks/index.md).

## The hub

| | |
|---|---|
| Inputs, as listed by the UNF | DB-25 parallel port, TTL, 3.5 mm audio |
| Other inputs, from the vendor | Analog inputs, two switch inputs, a photodetector and a push button |
| Output to the headset | 8 bits, wireless or by cable |
| Maker's page | [wearablesensing.com/wireless-trigger-hub](https://wearablesensing.com/wireless-trigger-hub/) |

## How a task sends a marker

The four trigger notebooks in
[`notebooks/tutorials/`](../../notebooks/tutorials/) explain this with
PsychoPy examples. In short:

1. The task opens a serial port once, at the start, and sets the line to 0.
2. For each event it writes the number, waits about 10 ms, and writes 0 again.
3. A marker for something that appears on screen is sent on the screen refresh
   (`win.callOnFlip`), so that it lines up with the image. A marker for a key
   press is sent at once.

## Check before every session

1. Start a recording in DSI-Streamer.
2. Start the task and let it send its first markers.
3. Stop, and convert the file with [`tools/bidsify/`](../../tools/bidsify/).
4. Open the `events.tsv` file it wrote. The expected event names are there,
   in the expected order.

## Known problems

| What you see | Cause | Fix |
|---|---|---|
| A marker of 128 or more does not come out as the number you sent | The tutorials send a number with `ser.write(str.encode(chr(code)))`, which writes two bytes from 128 up | Send it with `ser.write(bytes([code]))`. The five tasks in the task table use 1 to 75 and are not affected |
| Events are called `unmapped_trigger_…` after conversion | The recording holds numbers the converter does not know for that task. Most often it was made before 20 April 2026, when the numbers changed | Convert again with `--legacy_codes --overwrite`. If the names are still missing, the recording uses older numbers still: see [Troubleshooting](../session/troubleshooting.md#converting-to-bids) |
| Events are called `11`, `12`, … after conversion | The task label in the file name is not one the converter knows | Check the label against the [task table](../tasks/index.md) |
| No events at all after conversion | The recording has no `Trigger` channel, or the line never left 0 | Check the cable and the port the task opens, then redo the check above |

Every known problem, from the session to the analysis, is in
[Troubleshooting](../session/troubleshooting.md).

## To confirm

- The wiring in the room: which cable goes from the stimulus computer to the
  hub, into which input, and whether the hub talks to the headset by cable or
  wirelessly.
- The name of the serial port on the stimulus computer.
- Whether DSI-Streamer shows the marker live, so that the check can be done
  without converting a file.
- The timing test: how the delay between the screen and the marker is measured
  with the photodetector, and the delay found.
