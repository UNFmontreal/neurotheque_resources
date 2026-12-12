# Adding a task

Owner: Neurothèque team · Last checked: 9 December 2026, on a copy of the converter (draft)

> **Draft.** The list is a proposal for the team to confirm. Step 4 was tried
> on a copy of the converter. The timing test in step 3 is not written yet.

A new task is ready for participants when every box below is ticked. The task
program itself does not go in this repository.

- [ ] 1. It has its own trigger numbers
- [ ] 2. It sends its markers the same way as the other tasks
- [ ] 3. Its timing has been tested
- [ ] 4. The converter knows its events
- [ ] 5. One pilot recording has gone through conversion
- [ ] 6. It writes a results file
- [ ] 7. It has a row in the task table
- [ ] 8. It is covered by your ethical approval

## 1. Trigger numbers

Ask the team for a range of numbers before you write anything. A number means
one thing only across all tasks, and most of the 255 are taken, some by tasks
that are not listed in this repository.

Inside your range, give a number to each of these:

- the start and the end of the task
- each kind of stimulus, one number per condition you want to compare
- each kind of response, if you want them in the EEG file

Give each number a short name in lower case with underscores, such as
`go_onset`. The analysis cuts trials by these names.

## 2. Sending markers

Follow the trigger notebooks in
[`notebooks/tutorials/`](../../notebooks/tutorials/):

- Open the port once, at the start, and set the line to 0.
- For each event, write the number, wait at least 20 ms, write 0 again.
- Leave at least 40 ms between the starts of two markers.
- Send the marker of anything shown on screen on the screen refresh
  (`win.callOnFlip`), not before.
- For a number of 128 or more, write it with `ser.write(bytes([code]))`.

## 3. Timing

Measure the delay between the image on the screen and its marker before the
first participant. The method uses the photodetector:
[Trigger hub](../equipment/trigger-hub.md#b-photodetector). It was not tried in
the room yet.

## 4. The converter

Choose the label that goes in the file name. Letters and digits only, no
underscore and no hyphen, and it must not contain the label of another task:
`oddball`, not `odd_ball`.

Then add the task to [`tools/bidsify/bidsify.py`](../../tools/bidsify/bidsify.py)
in four places, and to its tests in one:

```python
# 1. In RANGES: the range the team gave you
    "oddball":          (246, 255),

# 2. Next to the other event maps: a name for each number
_ODDBALL_EVENT_MAP: dict[int, str] = {
    246: "task_start",
    247: "standard_onset",
    248: "deviant_onset",
    249: "response",
    255: "task_end",
}

# 3. In _TASK_EVENT_MAPS: the label used in file names
    "oddball":        _ODDBALL_EVENT_MAP,

# 4. In _TASK_PRETTY_NAMES: the name written in the dataset
    "oddball":        "Oddball Task",

# 5. In test_bidsify.py, in _MAPS: the same key as in RANGES
    "oddball": bidsify._ODDBALL_EVENT_MAP,
```

Run the tests. They fail if a number is outside its range or used twice:

```bash
python -m pytest tools/bidsify
```

## 5. A pilot recording

Record the whole task once, on yourself or a colleague. Convert the file and
go through the four checks in
[Naming files and converting to BIDS](../your-data/naming-and-bids.md). The
count of each stimulus event must equal the number of trials of that kind.

## 6. A results file

The task writes one CSV file per session, one row per trial, with the
participant number in the file name. It holds at least the condition, whether
the answer was correct, and the reaction time. Keep it even when the markers
say the same: it is the only check of the markers.

## 7. The task table

Add a row to the [task table](index.md): what the participant does, the label,
the range of numbers. Write a page for the task when a second person needs to
run it.

To analyse it, add an entry for the label to the table at the top of each of
the two notebooks in [`notebooks/analysis/`](../../notebooks/analysis/). In
`preprocess`: the event names of each condition, the response markers, the
time window and the filter. In `analysis`: the components, with their time
windows and channels. Copy the entry of the closest task and change it.

## 8. Ethics

A task used on participants must be covered by the ethical approval of your
project: [Ethical approval](https://unfmontreal.github.io/en/ethic).

## To confirm

- Who gives out the ranges of trigger numbers, and where the full list is kept.
- Where task programs are kept, since it is not here.
- Whether the team wants to see the pilot recording before the first participant.
