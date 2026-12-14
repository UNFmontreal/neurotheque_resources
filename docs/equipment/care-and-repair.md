# Care and repair of the headset

Owner: Neurothèque team · Last checked on the equipment: not yet (draft, 11 December 2026)

> **Draft.** The facts come from exchanges with the manufacturer's support in
> 2025 and 2026, and from two repairs of the headset in 2026. The steps were
> not tried again on the equipment. What is missing is listed under
> "To confirm".

This page is for the team that looks after the headset. If you only record
with it, remember two things: tell the team as soon as a sensor misbehaves, and
never open the headset yourself.

## Parts that wear

| Part | What to know |
|---|---|
| Electrode tips | The manufacturer advises replacing them about every 100 uses. With new tips the impedance settles faster, so the headset is quicker to fit. They are sold on the [manufacturer's site](https://wearablesensing.com/replacement-electrode-tips/) |
| Batteries | Type NB-4L: rechargeable lithium-ion, 3.7 V, at most 1600 mAh, with a CE or UL mark. A battery of lower capacity works and only lasts less long. Batteries can be changed while the headset is on. In September 2026 the manufacturer advised buying them locally, because its own shipments of batteries abroad were being flagged as dangerous goods |
| Elastic straps and cord locks | The cord lock is the small black piece that holds a strap tight. Both are replaced on site, with a procedure the manufacturer sends |

## When a sensor stops working

A sensor that has failed stays red in DSI-Streamer and gives a flat trace while
the others look normal. In October 2026 the faulty sensor read about 0.2 µV RMS
when the others read tens of µV.

1. Replace the sensor's tip, or swap it with the tip of a sensor that works.
2. If nothing changes, write to the manufacturer's support with what is listed
   in the next section. The sensor's connector inside the headset may have come
   loose. Support sends the procedure to open the access panel and press the
   connector back in. Only the team does this.
3. If the sensor is still flat, it cannot be repaired on site. The headset goes
   back to the manufacturer.

## What support needs to see

Send all of it with the first message. It saves a round of e-mails.

- The serial number of the headset and the version of DSI-Streamer.
- What you see, since when, and what you already tried.
- Close-up photos of the sensor and of the housing around it.
- A video of DSI-Streamer while the fault shows, with the colour of each
  sensor and the impedance values in view.
- A short recording in the `.dsi` format, made **with the impedance monitor
  on**. In June 2026 support found that it was off in the recording it
  received, and could not be fully sure of its diagnosis.

It helps to start the recording with the headset on a head, and to take the
headset off while it still runs. The working sensors change at that moment and
the faulty one does not.

The manufacturer's technical documentation is at
[support.wearablesensing.com](https://support.wearablesensing.com/). Its
[contact page](https://support.wearablesensing.com/help/index.html) says how to
reach support.

## Sending the headset for repair

Plan for about a month without the headset. In June 2026 the manufacturer gave
one to two weeks for the repair and about a week and a half for shipping both
ways. That repair went faster: the headset left on 2 July 2026 and was shipped
back on 14 July.

1. Ask support to open a return. It gives a return number and sends a shipping
   label, a commercial invoice, a customs form and packing instructions.
2. Ask in the same message for a headset on loan. One is not always free: none
   was in June 2026, and one was lent in October 2026.
3. Ask whether the headset is under warranty before you agree to the repair. A
   repair outside the warranty is charged. The warranty can be renewed by the
   year.
4. Print one copy of each form, except the instructions. Sign the commercial
   invoice and fill in the contact details at the bottom.
5. Fix the forms to the case or to the parcel.
6. Have the carrier collect the parcel, or drop it at one of its service
   points.
7. Keep a copy of every form. The invoice states that the headset travels for
   repair. The institution may ask for proof that it left the country for a
   repair and was not a new purchase.
8. When the headset comes back, the manufacturer sends the list of what it
   replaced. Add it to the log below.
9. Make a short test recording and look at every sensor before you book
   participants. In 2026 the same fault came back within three months of the
   repair. Tell support at once if that happens: in October 2026 it covered
   the repair of a fault that had returned within 90 days, and gave it
   priority.

## Log of faults and repairs

One line per event. Add a line each time, even for a small fault: the next
person looks here first.

| When | What happened | What was done |
|---|---|---|
| January 2026 | A small piece on the side of the headset was missing. Support identified it as the cord lock of an elastic strap | The manufacturer sent a strap and a cord lock, with the procedure to fit them |
| February 2026 | DSI-Streamer did not connect, although the headset was paired and had a COM port | Removing the headset in Windows and pairing it again did not help, with two different Bluetooth dongles. A call with support followed. The fix is still to be written here |
| May 2026 | The photodetector sent no marker | Support gave the checks that are now in [Troubleshooting](../session/troubleshooting.md#markers). The outcome is still to be written here |
| June 2026 | Sensor T5 made contact only when pushed in | Support diagnosed a failing sensor. The headset was sent for repair on 2 July and shipped back on 14 July. Replaced: both elastic straps, both battery doors, the outer left side piece, and the cables of sensors T5 and P4 |
| October 2026 | Sensor T5 was flat again, and red in DSI-Streamer | A new tip and a check of the connector changed nothing. A second return was arranged, with a headset on loan. The outcome is still to be written here |

**If you analyse recordings from these periods.** Around June 2026, and from
September 2026 until the second repair, sensor T5 may be flat. It is called
`P7` after conversion. The `preprocess` notebook marks a flat channel as bad by
itself, and its second step shows which channels it marked.

## To confirm

- What fixed the DSI-Streamer connection in February 2026.
- Whether the photodetector was broken, and whether it was replaced.
- How the second repair ended, and whether the headset in the room today is
  the room's own or the one on loan.
- Whether the headset is under warranty today.
- How many uses the current electrode tips have, and who keeps count.
- Where spare tips, spare batteries and spare straps are kept.
- Who writes to support, and who must be told before the headset leaves the
  country.
