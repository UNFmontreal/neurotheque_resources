# Trigger hub and event markers

Owner: Neurothèque team · Last checked on the equipment: not yet (draft, 11 December 2026)

> **Draft.** The facts come from the vendor's product page, the UNF website,
> the trigger tutorials in this repository, the converter, and exchanges with
> the manufacturer's support in 2025 and 2026. The wiring in the room and the
> timing test have not been checked. What is missing is listed under
> "To confirm".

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
| Output to the headset | 8 bits, wireless or by cable. By cable, the trigger cable goes from the output side of the hub to the headset |
| Photodetector | Plugs into input 1 or 5, on the input side of the hub |
| Built-in tests | An auto-trigger and a push button. Both send markers without any task |
| Outputs to other equipment | Outputs 3 and 6 are BNC connectors, according to the hub's manual. Not working here yet: see "To confirm" |
| Maker's page | [wearablesensing.com/wireless-trigger-hub](https://wearablesensing.com/wireless-trigger-hub/) |

## How a task sends a marker

The four trigger notebooks in
[`notebooks/tutorials/`](../../notebooks/tutorials/) explain this with
PsychoPy examples. In short:

1. The task opens a serial port once, at the start, and sets the line to 0.
2. For each event it writes the number, waits at least 20 ms, and writes 0
   again.
3. A marker for something that appears on screen is sent on the screen refresh
   (`win.callOnFlip`), so that it lines up with the image. A marker for a key
   press is sent at once.

In the tutorials the serial port is a small USB box, the Neurospec MMBT-S. It
passes the number on to the parallel input of the hub. The manufacturer of the
headset advises two settings for it:

- **Simple mode.** The line keeps the number until the task writes 0, as in
  step 2.
- **A marker held for at least 20 ms.** In the tutorials, `send_trigger_phasic`
  holds it for 10 ms unless told otherwise: call it with `dur=0.02` or more.
  `send_trigger_onflip_phasic` holds it for 50 ms.

## Check before every session

First the hub alone. Turn on its auto-trigger, or press its push button, and
watch the trigger channel in DSI-Streamer. According to the manufacturer's
support, the markers show there. If they do not, the link between the hub and
the headset is at fault, not the task. This step has not been tried here yet.

Then the whole chain:

1. Start a recording in DSI-Streamer.
2. Start the task and let it send its first markers.
3. Stop, and convert the file with [`tools/bidsify/`](../../tools/bidsify/).
4. Open the `events.tsv` file it wrote. The expected event names are there,
   in the expected order.

## What does not work

**Markers over the network.** DSI-Streamer cannot take markers over TCP. Its
TCP socket sends data out and accepts three recording commands: start, stop and
set up file. A program that sends markers to it sees them counted as received,
but they never reach the recording. The manufacturer confirmed in November 2025
that no version of DSI-Streamer does it. The `Trigger` channel only takes
markers that come through the hub.

To send markers without a hub, record through LSL: see
[`tools/dsi-lsl/`](../../tools/dsi-lsl/) and the manufacturer's
[LSL guide](https://support.wearablesensing.com/examples/lsl/index.html).
According to the manufacturer, markers sent through LSL carry a constant
delay. Its [photodiode experiment](https://support.wearablesensing.com/examples/tooling/diode/index.html)
shows how to measure it.

## Synchronising other equipment

- An eye tracker with a trigger input can receive the markers of the hub.
  Support named the EyeLink 1000, the Tobii Pro Spectrum, and the Tobii Pro
  Glasses 3 with a cable the manufacturer makes.
- An eye tracker without one can only be synchronised through LSL. Support
  named GazePoint, EyeLogic and Pupil Labs Neon.
- A pulse to another system can leave by the BNC outputs of the hub. This was
  not working in January 2026: see "To confirm".

## Known problems

| What you see | Cause | Fix |
|---|---|---|
| A marker of 128 or more does not come out as the number you sent | The tutorials send a number with `ser.write(str.encode(chr(code)))`, which writes two bytes from 128 up | Send it with `ser.write(bytes([code]))`. The five tasks in the task table use 1 to 75 and are not affected |
| Events are called `unmapped_trigger_…` after conversion | The recording holds numbers the converter does not know for that task. Most often it was made before 20 April 2026, when the numbers changed | Convert again with `--legacy_codes --overwrite`. If the names are still missing, the recording uses older numbers still: see [Troubleshooting](../session/troubleshooting.md#converting-to-bids) |
| Events are called `11`, `12`, … after conversion | The task label in the file name is not one the converter knows | Check the label against the [task table](../tasks/index.md) |
| No events at all after conversion | The recording has no `Trigger` channel, or the line never left 0 | Check the cable and the port the task opens, then redo the check above |
| The photodiode sends no marker | It is in the wrong input, or it is broken | The checks are in [Troubleshooting](../session/troubleshooting.md#markers) |

Every known problem, from the session to the analysis, is in
[Troubleshooting](../session/troubleshooting.md).

## To confirm

- The wiring in the room: which cable goes from the stimulus computer to the
  hub, into which input, and whether the hub talks to the headset by cable or
  wirelessly.
- The name of the serial port on the stimulus computer.
- Where DSI-Streamer shows the trigger channel, and what a marker looks like
  there. Support says that it shows markers live.
- The mode the MMBT-S is set to, and how long the tasks used in the room hold a
  marker.
- Whether the photodiode works. In May 2026 it sent no marker.
- The BNC outputs. The manual of the hub ties outputs 3 and 6 to the lines D3
  and D6 of its parallel output. Which marker numbers set those two lines was
  not tested by support, and in January 2026 a marker sent from a task did not
  come out of them.
- The timing test: how the delay between the screen and the marker is measured
  with the photodetector, and the delay found.
