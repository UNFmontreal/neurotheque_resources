# Trigger hub and event markers

Owner: Neurothèque team · Last checked on the equipment: not yet (draft, 11 December 2026)

> **Draft.** The facts come from the manuals of the trigger hub (version 0.9)
> and of the MMBT-S (version 2.1), from exchanges with the manufacturer's
> support in 2025 and 2026, and from the trigger tutorials in this repository.
> The figures are drawings made from the manuals, not photos of the room.
> Nothing on this page was checked on the equipment yet. What is missing is
> listed under "To confirm".

This page shows how to connect the devices and how to send a marker, with
every method the trigger hub supports. Read the first four sections once. After
that, go straight to the method you need.

## What a marker is

A marker is a number the task sends at the moment something happens: a
stimulus appears, a key is pressed. The trigger hub passes it to the headset,
and it is saved in the recording next to the EEG, in a channel called
`Trigger`. Without markers the recording cannot be cut into trials.

- A marker is a number from 1 to 255. The line stays at 0 when nothing happens.
- Each task has its own range of numbers: see the [task table](../tasks/index.md).

## The path of a marker

![Five stations in a row: stimulus computer, MMBT-S box, trigger hub, DSI-24 headset, recording computer](images/trigger-chain.svg)

1. **Stimulus computer.** The task writes the number to a serial port.
2. **MMBT-S box**, made by Neurospec. A small USB box that the computer sees as
   a serial port (COM). It puts the number on the eight lines of its 25-pin
   socket.
3. **Trigger hub**, made by Wearable Sensing. It takes the eight lines on its
   parallel port, adds what its other inputs see, and passes the result on.
4. **DSI-24 headset.** It reads the eight lines through its trigger port and
   stores the number with each sample of EEG.
5. **Recording computer.** DSI-Streamer receives the EEG and the markers over
   Bluetooth and saves them in one file. It can be the same computer as the
   stimulus computer.

## The eight lines

![The lines D1 to D8 are worth 1, 2, 4, 8, 16, 32, 64 and 128. A marker of 12 raises D3 and D4](images/trigger-values.svg)

The number travels as eight lines, D1 to D8. Each line is worth a number, and
the marker is the sum of the lines that are up. Two things follow:

- Every other input of the hub raises one line. What it sees is **added** to
  the number the task sends.
- Apart from the parallel port, each output socket follows one line, not the
  whole number.

DSI-Streamer draws the eight lines as eight diamonds at the bottom left of its
window, D1 on the left.

## The hub, back and front

![Back panel with eight sockets numbered 1 to 8, front panel with two controls and ten sockets numbered 9 to 20](images/trigger-hub-panels.svg)

**Back: the inputs**

| No. | Socket | What plugs in | What it adds to the marker |
|---|---|---|---|
| 1 | Audio, channel 4 (3.5 mm) | Sound: the line output of a computer or a tablet | 8 |
| 2 | Analog, channel 6 (BNC) | A signal of 0 to 20 V from another device | 32 |
| 3 | Switch, channel 5 (3.5 mm) | The push button or the photodetector | 16 |
| 4 | Switch, channel 1 (3.5 mm) | The push button or the photodetector | 1 |
| 5 | Parallel port (25 pins) | The MMBT-S | The number the task sends |
| 6 | Analog, channels 7 and 8 (3.5 mm stereo) | Two signals on one plug | 64 for the tip, 128 for the ring |
| 7 | Analog, channel 3 (BNC) | A signal of 0 to 20 V from another device | 4 |
| 8 | Power (micro-USB) | A computer or a USB charger. A green light shows that the hub is on | Nothing |

**Front: the outputs and the controls**

| No. | Part | What it does |
|---|---|---|
| 9 | AutoTrigger switch | Sends one marker a second, worth 2, to the headset and to every output |
| 10 | Trigger threshold | A knob with 10 positions, for all inputs at once: how strong a signal must be to count. In position 10 the two switch inputs give nothing |
| 11 | Charging light | Orange while the wireless receiver charges |
| 12 | Charger for the wireless receiver | The receiver plugs in here to charge, while the hub is on |
| 13 | Trigger light | Marked "Trigger" on the panel |
| 14 | Analog output, channel 3 (BNC) | Follows line D3, worth 4 |
| 15 | Analog output, channels 7 and 8 (3.5 mm stereo) | Follows lines D7 and D8 |
| 16 | Parallel port output (25 pins) | All eight lines. The trigger cable to the headset plugs in here |
| 17 | Switch output, channel 1 (3.5 mm) | Follows line D1, worth 1 |
| 18 | Switch output, channel 5 (3.5 mm) | Follows line D5, worth 16 |
| 19 | Analog output, channel 6 (BNC) | Follows line D6, worth 32 |
| 20 | Audio output, channel 4 (3.5 mm) | Follows line D4, worth 8 |

Every output gives 0 V at rest and 5 V during a marker.

The hub comes with a power cable, a trigger cable (25 pins to the plug of the
headset), a wireless receiver, a wireless repeater, a push-button cable, a
photodetector cable and a stereo cable.

## Step 1: link the hub to the headset

![Left: a trigger cable from the front of the hub to the headset. Right: the hub sends by radio to a receiver plugged into the headset](images/trigger-headset-link.svg)

Power the hub first, through its micro-USB socket (8).

**By cable.** Plug the trigger cable into the parallel port on the front of the
hub (16), and its small plug into the trigger port of the headset.

**Wireless.** Plug the wireless receiver into the trigger port of the headset.
It turns on by itself.

- Tick the wireless trigger option in DSI-Streamer. A marker sent by radio
  always arrives 12 ms late, and this option shifts it back.
- The receiver lasts about 5 hours. A red light on it means that its battery is
  low. To charge it, plug it into the front of the hub (12) while the hub is
  on: the orange light (11) goes out when it is full.
- The repeater is for a participant who moves or turns away from the hub. Plug
  it into a USB charger between the hub and the participant. The range goes
  from 9 m to 18 m.
- The receiver and the repeater are paired with their hub when they leave the
  factory. To pair a receiver again: headset on, AutoTrigger on, then press the
  button inside the small hole of the receiver with a paperclip. Its red light
  blinks when it is paired.

## Step 2: check the link with AutoTrigger

1. Open DSI-Streamer and connect the headset.
2. Turn on AutoTrigger (9). The switch lights up.
3. The hub now sends a marker worth 2 once a second. In DSI-Streamer the second
   diamond blinks.
4. Turn AutoTrigger off again. Left on, it mixes with the markers of the task.

If nothing blinks, the fault is between the hub and the headset, not in the
task: see [Troubleshooting](../session/troubleshooting.md#markers).

## Step 3: choose where the marker comes from

| Method | Use it for | Plugs into | The recording shows |
|---|---|---|---|
| [A. The task, through the MMBT-S](#a-the-task-through-the-mmbt-s) | Any task. This is the standard way | Parallel port (5) | The number the task sends, 1 to 255 |
| [B. Photodetector](#b-photodetector) | The exact moment an image appears, on a screen or a tablet | Switch 1 or 5 (4 or 3) | 1 or 16 |
| [C. Push button](#c-push-button) | Marking a moment by hand | Switch 1 or 5 (4 or 3) | 1 or 16 |
| [D. Sound](#d-sound) | The exact moment a sound plays | Audio (1) | 8 |
| [E. A signal from another device](#e-a-signal-from-another-device) | A device that gives an electric pulse | Analog 3, 6, or 7 and 8 (7, 2, 6) | 4, 32, 64 or 128 |
| [F. AutoTrigger](#f-autotrigger) | Checking the link, or lining up two recordings | Nothing | 2, once a second |
| [G. LSL, without the hub](#g-lsl-without-the-hub) | A task and a recording on one computer | Nothing | Markers in their own stream |

Several methods can run at once. The numbers add up, so plan them together:
see "The eight lines" above.

### A. The task, through the MMBT-S

1. Set the small switch on the MMBT-S, next to its USB socket, to **S** (simple
   mode). Do it while the box is unplugged: it reads the switch when it is
   plugged in. A new box comes set to P.
2. Plug the MMBT-S into the stimulus computer. On Windows it shows in the
   Device Manager under "Ports (COM & LPT)". Note its name, for example `COM4`.
   The first time, install its driver from the Neurospec support page.
3. Link the 25-pin socket of the MMBT-S to the parallel port at the back of the
   hub (5).
4. In the task, open the port once at the start, at 9600 baud. For each event
   write the number, wait at least 20 ms, and write 0 again.

```python
import serial
from psychopy import core

ser = serial.Serial('COM4', 9600)   # the port name of the MMBT-S
ser.write(bytes([0]))               # line at rest


def send_marker(code):
    ser.write(bytes([code]))        # a number from 1 to 255
    core.wait(0.02)                 # hold it for 20 ms
    ser.write(bytes([0]))           # back to rest
```

A marker for something that appears on screen is sent on the screen refresh
(`win.callOnFlip`), so that it lines up with the image. The four trigger
notebooks in [`notebooks/tutorials/`](../../notebooks/tutorials/) show how. In
those notebooks, `send_trigger_phasic` holds a marker for 10 ms unless told
otherwise: call it with `dur=0.02` or more.

![Three timelines: a good marker held 20 ms, a marker of 8 ms that is too short, and the same marker 12 ms late over the wireless link](images/trigger-timing.svg)

- **Hold each marker for 20 ms or more.** The manual of the hub gives 20 ms as
  the shortest marker. In pulse mode (P) the MMBT-S drops the line by itself
  after 8 ms, which is why the manufacturer of the headset advises simple mode.
- **Leave 40 ms or more between the starts of two markers.**
- **Always 9600 baud.** Another speed can reset the box.
- The socket of the MMBT-S stays off until the task opens the port.
- The green light on the MMBT-S follows line D1: it lights for odd numbers
  only. Sending 1 is a quick test.

### B. Photodetector

![A photodetector stuck on a white square in the corner of the screen goes to switch input 1 of the hub. The marker of the task comes first, the light a little later](images/trigger-photodetector.svg)

The task tells the hub when it *asks* for an image. The photodetector tells
when the image *is* on the screen. The gap between the two is the delay of the
screen.

1. In the task, draw a white square in a corner of the screen together with
   each image, and leave that corner black the rest of the time.
2. Stick the photodetector on that corner and plug it into switch input 1 or 5
   (4 or 3). It only works on these two sockets.
3. Turn the threshold knob (10) until the marker appears with the square and
   goes away without it. Not position 10: there the switch inputs give nothing.
4. The recording shows 1 for switch input 1, or 16 for switch input 5, for as
   long as the square is lit.

With the MMBT-S plugged in too, the numbers add up. Keep the line of the
photodetector free:

- photodetector on switch input 1: use even numbers for the task;
- photodetector on switch input 5: avoid 16 to 31, 48 to 63, and so on.

Two photodetectors, one on each switch input and one on each top corner of the
screen, can tell two kinds of images apart with no computer marker at all.

A photodetector also works on a device that cannot drive an MMBT-S, such as a
tablet. This was not tried here.

### C. Push button

Plug the push-button cable into switch input 1 or 5 (4 or 3). The recording
shows 1 or 16 for as long as the button is held.

- Use it to mark by hand the start and the end of a task, or an incident.
- DSI-Streamer can start and stop a recording on a marker: in its Record tab,
  tick "Record by Trigger" and choose the value.

Never plug a device that gives its own voltage into a switch input. The hub
puts 5 V on these two sockets and can damage it.

### D. Sound

Link the line output of the computer to the audio input of the hub (1) with the
stereo cable. The hub raises line D4, worth 8, while the sound plays.

- By default it listens to the left channel.
- The delay is under 1 ms.
- Leave more than 30 ms between two sounds.
- Turn the threshold knob (10) until the marker comes with the sound and not
  without it.
- If the participant must hear the sound too, split the output of the computer:
  one side to the hub, one to the speakers or headphones.

### E. A signal from another device

The two BNC inputs (7 for channel 3, 2 for channel 6) take a positive signal up
to 20 V. A marker starts when the signal passes the threshold, which is 0.63 V
at its lowest. Channel 3 adds 4 to the marker and channel 6 adds 32.

Channels 7 and 8 share one 3.5 mm stereo socket (6): the tip is channel 7,
worth 64, and the ring is channel 8, worth 128. A mono plug joins the two.

### F. AutoTrigger

The switch on the front (9) makes the hub send a marker worth 2 once a second,
to the headset and to every output socket.

- **Checking the link:** see step 2.
- **Lining up two recordings** that run on two clocks, for example the EEG and
  an eye tracker. Start both recordings first, then turn AutoTrigger on: the
  first pulse is then the same one in both files.
- Do not use it together with another input.

### G. LSL, without the hub

![The headset sends the EEG by Bluetooth to one computer, where the task pushes markers and a recorder saves both streams](images/trigger-lsl.svg)

With LSL, the task and the recording run on one computer and the markers never
leave it. Use the tools in [`tools/dsi-lsl/`](../../tools/dsi-lsl/) and the
manufacturer's
[LSL guide](https://support.wearablesensing.com/examples/lsl/index.html).

According to the manufacturer, markers sent through LSL carry a constant delay.
Its [photodiode experiment](https://support.wearablesensing.com/examples/tooling/diode/index.html)
shows how to measure it.

## Passing markers on to other equipment

![The parallel port of the hub carries the full number to the headset. The BNC outputs of channels 3 and 6 follow lines D3 and D6 and go to equipment with a trigger input](images/trigger-outputs.svg)

Each output socket on the front follows one line. Equipment with a trigger
input, such as an eye tracker or a motion capture system, takes one of them.

- A number sent by the task comes out of BNC output 3 (14) only if it contains
  4, and out of BNC output 6 (19) only if it contains 32. To pulse output 3 and
  nothing else, send 4.
- Eye trackers with a trigger input can be synchronised this way. Support named
  the EyeLink 1000, the Tobii Pro Spectrum, and the Tobii Pro Glasses 3 with a
  cable the manufacturer makes.
- An eye tracker without a trigger input can only be synchronised through LSL.
  Support named GazePoint, EyeLogic and Pupil Labs Neon.

In January 2026 a marker sent from a task did not come out of the BNC outputs,
while AutoTrigger did. It was not tried again. Check two things first: the
MMBT-S is in simple mode, and the number contains 4 or 32.

## Check before every session

1. Do step 2: the link between the hub and the headset works.
2. Start a recording in DSI-Streamer.
3. Start the task and let it send its first markers. The diamonds blink.
4. Stop, and convert the file with [`tools/bidsify/`](../../tools/bidsify/).
5. Open the `events.tsv` file it wrote. The expected event names are there,
   in the expected order.

## What does not work

**Markers over the network.** DSI-Streamer cannot take markers over TCP. Its
TCP socket sends data out and accepts three recording commands: start, stop and
set up file. A program that sends markers to it sees them counted as received,
but they never reach the recording. The manufacturer confirmed in November 2025
that no version of DSI-Streamer does it. The `Trigger` channel only takes
markers that come through the hub.

**A task in the browser of a tablet, straight into the MMBT-S.** Such a task
cannot write to a serial port. Three ways around it, none tried here yet: a
photodetector on the screen of the tablet (method B), its sound output (method
D), or a message over the network to a computer that writes to the MMBT-S.

## Known problems

| What you see | Cause | Fix |
|---|---|---|
| A marker of 128 or more does not come out as the number you sent | The tutorials send a number with `ser.write(str.encode(chr(code)))`, which writes two bytes from 128 up | Send it with `ser.write(bytes([code]))`. The five tasks in the task table use 1 to 75 and are not affected |
| Markers come out 1 or 16 higher than the task sent | A photodetector or a push button on a switch input is on at the same moment | Keep that line free: see [method B](#b-photodetector) |
| A marker worth 2 comes every second | AutoTrigger was left on | Turn it off (9) |
| The photodetector or the push button gives nothing | The threshold knob is on position 10, or the plug is mono | Turn the knob down. These two inputs need a stereo plug |
| Events are called `unmapped_trigger_…` after conversion | The recording holds numbers the converter does not know for that task. Most often it was made before 20 April 2026, when the numbers changed | Convert again with `--legacy_codes --overwrite`. If the names are still missing, the recording uses older numbers still: see [Troubleshooting](../session/troubleshooting.md#converting-to-bids) |
| Events are called `11`, `12`, … after conversion | The task label in the file name is not one the converter knows | Check the label against the [task table](../tasks/index.md) |
| No events at all after conversion | The recording has no `Trigger` channel, or the line never left 0 | Do step 2, then check the cable and the port the task opens |

Every known problem, from the session to the analysis, is in
[Troubleshooting](../session/troubleshooting.md).

## To confirm

- The wiring in the room: by cable or wireless, one computer or two, and into
  which USB socket the MMBT-S goes.
- The name of the serial port on the stimulus computer, and the position of the
  switch on the MMBT-S.
- Where the wireless trigger option is in DSI-Streamer.
- Which accessories are in the room: wireless receiver, repeater,
  photodetector, push button, stereo cable.
- Whether the photodetector works. In May 2026 it sent no marker.
- The BNC outputs: try again with the MMBT-S in simple mode and the number 4
  or 32.
- How long the tasks used in the room hold a marker.
- The timing test: the delay found between the screen and the marker.
- Which other devices were tried in the room, such as a tablet or a VR headset,
  and how each sends its markers.
- Photos of the room's own setup, to go next to the drawings.
