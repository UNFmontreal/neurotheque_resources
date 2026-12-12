"""Convert Neurothèque DSI-24 recordings to BIDS.

One self-contained script. It holds the trigger codes of the tasks, the name
each code gets in the BIDS events file, and the conversion itself.

Usage
-----
    python bidsify.py --raw_dir path/to/recordings --bids_dir path/to/bids

Every ``.edf`` file in ``raw_dir`` is converted. Subject, session, task and
run are read from the file name, which must look like::

    sub-01_ses-001_task-gonogo_run-01_raw.edf

The task label picks the event names: ``pareidolia``, ``lexical``, ``gonogo``,
``stroop`` or ``tapping``. Triggers of any other task keep their number as
their name. A ``.csv`` file of the same name, written by the task, is optional.

Recordings made before 2026-04-20 carry older trigger numbers: add
``--legacy_codes``.

Needs: mne, mne-bids, pybv, numpy.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import traceback
from pathlib import Path

import numpy as np
import mne
import mne_bids

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Trigger codes
#
# Each task has its own range of the 8-bit (0-255) trigger space, so a code
# also says which task sent it. Ranges 76-245 are taken by tasks that are not
# in this repository; 246-255 are free.
# ---------------------------------------------------------------------------

RANGES: dict[str, tuple[int, int]] = {
    "pareidolia":       (1, 15),
    "go_nogo":          (16, 30),
    "finger_tapping":   (31, 40),
    "lexical_decision": (41, 60),
    "stroop":           (61, 75),
}

# ── Pareidolia (1-15) ──────────────────────────────────────────────────────

PAR_TASK_START         = 1
PAR_FIXATION_ONSET     = 2
PAR_IMAGE_ONSET_FD_135 = 3    # FD 1.35 – low fractal dimension
PAR_IMAGE_ONSET_FD_170 = 4    # FD 1.70 – high fractal dimension
PAR_PERCEPT_KEYPRESS   = 5    # participant pressed SPACE (first percept)
PAR_WORDS_ONSET        = 6    # word-entry screen
PAR_DAT_INSTR_ONSET    = 7    # DAT instructions
PAR_DAT_ENTRY_ONSET    = 8    # DAT text-box screen
PAR_TASK_END           = 15

# ── Go/No-Go (16-30) ──────────────────────────────────────────────────────

GNG_REST_START      = 16
GNG_REST_END        = 17
GNG_TEST_START      = 18
GNG_TEST_END        = 19
GNG_GO_ONSET        = 20
GNG_NOGO_ONSET      = 21
GNG_CORRECT         = 22
GNG_WRONG           = 23

# ── Finger Tapping (31-40) ────────────────────────────────────────────────

FT_REST_START   = 31
FT_REST_STOP    = 32
FT_BEEPS_START  = 33
FT_MARIO_START  = 34
FT_TAP_PRESS    = 35

# ── Lexical Decision (41-60) ─────────────────────────────────────────────

LEX_TASK_START      = 41
LEX_PRE_REST_START  = 42
LEX_PRE_REST_END    = 43
LEX_BLOCK_ONSET     = 44
LEX_FIXATION_ONSET  = 45
LEX_STIM_HF         = 46    # high-frequency word
LEX_STIM_LF         = 47    # low-frequency word
LEX_STIM_PSEUDO     = 48    # pseudoword
LEX_RESP_CORRECT    = 49    # correct response
LEX_RESP_INCORRECT  = 50    # incorrect response
LEX_RESP_MISS       = 51    # no response (timeout)
LEX_POST_REST_START = 52
LEX_POST_REST_END   = 53
LEX_TASK_END        = 60

# ── Stroop Priming (61-75) ───────────────────────────────────────────────

STR_TASK_START       = 61
STR_FIXATION         = 62
STR_PRIME            = 63
STR_TARGET_CONGR     = 64    # congruent target
STR_TARGET_INCONGR   = 65    # incongruent target
STR_TARGET_NEUTRAL   = 66    # neutral target
STR_RESP_CORRECT     = 67
STR_RESP_INCORRECT   = 68
STR_RESP_MISS        = 69
STR_TASK_END         = 75

# ── Older trigger numbers ────────────────────────────────────────────────
#
# On 2026-04-20 every code moved to the compact ranges above. A recording
# made before that date carries the older values on the left.

LEGACY_TO_CURRENT: dict[int, int] = {
    # Pareidolia
    1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8,
    25: 15,
    # Go/No-Go
    26: 16, 27: 17, 28: 18, 29: 19,
    30: 20, 31: 21, 32: 22, 33: 23,
    # Finger Tapping
    46: 31, 47: 32, 48: 33, 49: 34, 50: 35,
    # Lexical Decision
    61: 41, 62: 42, 63: 43, 64: 44, 65: 45,
    66: 46, 67: 47, 68: 48, 69: 49, 70: 50,
    71: 51, 72: 52, 73: 53,
    90: 60,
    # Stroop
    91: 61, 92: 62, 93: 63, 94: 64, 95: 65,
    96: 66, 97: 67, 98: 68, 99: 69,
    120: 75,
}


def translate_legacy(code: int) -> int:
    """Map a pre-2026-04-20 trigger code to its current value.

    Codes that were not previously assigned are returned unchanged.
    """
    return LEGACY_TO_CURRENT.get(code, code)


# ---------------------------------------------------------------------------
# Event names: what each code is called in the BIDS events file
# ---------------------------------------------------------------------------

_PAREIDOLIA_EVENT_MAP: dict[int, str] = {
    PAR_TASK_START:         "task_start",
    PAR_FIXATION_ONSET:     "fixation_onset",
    PAR_IMAGE_ONSET_FD_135: "image_onset_fd135",
    PAR_IMAGE_ONSET_FD_170: "image_onset_fd170",
    PAR_PERCEPT_KEYPRESS:   "percept_keypress",
    PAR_WORDS_ONSET:        "words_onset",
    PAR_DAT_INSTR_ONSET:    "dat_instr_onset",
    PAR_DAT_ENTRY_ONSET:    "dat_entry_onset",
    PAR_TASK_END:           "task_end",
}

_LEXICAL_EVENT_MAP: dict[int, str] = {
    LEX_TASK_START:      "task_start",
    LEX_PRE_REST_START:  "pre_rest_start",
    LEX_PRE_REST_END:    "pre_rest_end",
    LEX_BLOCK_ONSET:     "block_onset",
    LEX_FIXATION_ONSET:  "fixation_onset",
    LEX_STIM_HF:         "stim_hf",
    LEX_STIM_LF:         "stim_lf",
    LEX_STIM_PSEUDO:     "stim_pseudo",
    LEX_RESP_CORRECT:    "resp_correct",
    LEX_RESP_INCORRECT:  "resp_incorrect",
    LEX_RESP_MISS:       "resp_miss",
    LEX_POST_REST_START: "post_rest_start",
    LEX_POST_REST_END:   "post_rest_end",
    LEX_TASK_END:        "task_end",
}

_GO_NOGO_EVENT_MAP: dict[int, str] = {
    GNG_REST_START:  "rest_start",
    GNG_REST_END:    "rest_end",
    GNG_TEST_START:  "test_start",
    GNG_TEST_END:    "test_end",
    GNG_GO_ONSET:    "go_onset",
    GNG_NOGO_ONSET:  "nogo_onset",
    GNG_CORRECT:     "correct",
    GNG_WRONG:       "wrong",
}

_STROOP_EVENT_MAP: dict[int, str] = {
    STR_TASK_START:      "task_start",
    STR_FIXATION:        "fixation",
    STR_PRIME:           "prime",
    STR_TARGET_CONGR:    "target_congruent",
    STR_TARGET_INCONGR:  "target_incongruent",
    STR_TARGET_NEUTRAL:  "target_neutral",
    STR_RESP_CORRECT:    "resp_correct",
    STR_RESP_INCORRECT:  "resp_incorrect",
    STR_RESP_MISS:       "resp_miss",
    STR_TASK_END:        "task_end",
}

_FINGER_TAPPING_EVENT_MAP: dict[int, str] = {
    FT_REST_START:  "rest_start",
    FT_REST_STOP:   "rest_stop",
    FT_BEEPS_START: "beeps_start",
    FT_MARIO_START: "mario_start",
    FT_TAP_PRESS:   "tap_press",
}

_TASK_EVENT_MAPS: dict[str, dict[int, str]] = {
    "pareidolia":     _PAREIDOLIA_EVENT_MAP,
    "lexical":        _LEXICAL_EVENT_MAP,
    "go_nogo":        _GO_NOGO_EVENT_MAP,
    "gonogo":         _GO_NOGO_EVENT_MAP,
    "gng":            _GO_NOGO_EVENT_MAP,
    "stroop":         _STROOP_EVENT_MAP,
    "finger_tapping": _FINGER_TAPPING_EVENT_MAP,
    "fingertapping":  _FINGER_TAPPING_EVENT_MAP,
    "tapping":        _FINGER_TAPPING_EVENT_MAP,
}

_TASK_PRETTY_NAMES: dict[str, str] = {
    "pareidolia":      "Pareidolia Task",
    "lexical":         "Lexical Decision Task",
    "go_nogo":         "Go/No-Go Task",
    "gonogo":          "Go/No-Go Task",
    "gng":             "Go/No-Go Task",
    "stroop":          "Stroop Priming Task",
    "finger_tapping":         "Finger Tapping Task",
    "fingertapping":          "Finger Tapping Task",
    "tapping":                "Finger Tapping Task",
}

def parse_bids_entities(filename):
    """Extracts sub, ses, task, run from the filename."""
    stem = Path(filename).stem.replace('_raw', '')
    entities = {}
    for part in stem.split('_'):
        if '-' in part:
            key, val = part.split('-', 1)
            entities[key.lower()] = val
    return entities

def extract_metadata_from_csv(csv_path):
    """Extract the first line JSON if it exists from the CSV."""
    if not csv_path.exists():
        return {}

    with open(csv_path, 'r', encoding='utf-8') as f:
        first_line = f.readline().strip()
        if first_line.startswith('{') and first_line.endswith('}'):
            try:
                # Need to handle potential extra commas at the end
                first_line = first_line.rstrip(',')
                return json.loads(first_line)
            except json.JSONDecodeError:
                pass

        # If the first line isn't a dict, it might be in the first elements or not there.
        # PsychoPy output sometimes has standard headers or the inserted dict from exp_info.
    return {}

def normalize_dsi_channels(raw):
    """Clean channel names by removing EEG, -PZ, X1:, etc."""
    mapping = {}
    taken = set()
    for ch in raw.ch_names:
        new_name = ch.upper()
        # Find if there was an X index before we strip
        x_match = re.search(r'X(\d+):', new_name)
        x_idx = x_match.group(1) if x_match else None

        new_name = re.sub(r'^EEG\s+(?:X\d+:)?', '', new_name)
        new_name = re.sub(r'-PZ$', '', new_name)
        new_name = re.sub(r'^X\d+:', '', new_name)
        new_name = new_name.strip()

        if new_name == "" and x_idx is not None:
            new_name = f"X{x_idx}"

        # Legacy and specific functional mappings
        legacy = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
        if new_name in legacy:
            new_name = legacy[new_name]

        # Title case standard 10-20, except for 'A' (earlobes) and custom
        if new_name in ['A1', 'A2']:
            pass # Keep as A1, A2
        elif len(new_name) > 1 and new_name[-1] in 'Zz':
            new_name = new_name[:-1].capitalize() + 'z'
        else:
            new_name = new_name.capitalize()

        # Handle custom channels that just end up not matching any logic
        if not new_name:
            new_name = ch

        # Ensure unique
        candidate = new_name
        idx = 2
        while candidate in taken or candidate in mapping.values():
            candidate = f"{new_name}_{idx}"
            idx += 1

        mapping[ch] = candidate
        taken.add(candidate)

    raw.rename_channels(mapping)
    return raw

def set_channel_types(raw):
    """Set types for EEG vs trigger vs others."""
    types = {}
    for ch in raw.ch_names:
        ch_lower = ch.lower()
        if ch_lower in ['trigger', 'event']:
            types[ch] = 'stim'
        elif ch_lower in ['time_offset', 'adc_status', 'adc_sequence', 'comments', 'cm', 'a1', 'a2']:
            types[ch] = 'misc'
        elif re.match(r'^x\d+(:)?$', ch_lower):
            types[ch] = 'misc'
        else:
            types[ch] = 'eeg'

    try:
        raw.set_channel_types(types)
    except ValueError as e:
        _log.warning("Error setting channels: %s", e)
    return raw

def convert_to_bids(raw_edf_path, raw_csv_path, bids_root, overwrite=False, legacy_codes=False):
    """Converts a single raw dataset pair to BIDS format.

    ``legacy_codes=True`` is for recordings made before 2026-04-20: their
    trigger numbers are translated to the current ones before they are named.
    """
    raw_edf_path = Path(raw_edf_path)
    raw_csv_path = Path(raw_csv_path)

    entities = parse_bids_entities(raw_edf_path.name)
    metadata = extract_metadata_from_csv(raw_csv_path)

    _log.info("Processing %s", raw_edf_path.name)
    _log.info("Entities: %s", entities)
    _log.info("Extracted metadata: %s", metadata)

    # Load raw EDF
    raw = mne.io.read_raw_edf(raw_edf_path, preload=True)

    # Process channels
    raw = normalize_dsi_channels(raw)
    raw = set_channel_types(raw)

    # Intentionally skipping `make_standard_montage` here
    # to prevent mne_bids from generating space-CapTrak electrode coordinate files

    # Create events from 'Trigger' channel if it exists
    events = None
    event_id = None

    stim_channel = None
    for ch in raw.ch_names:
        if ch.lower() in ['trigger', 'event']:
            stim_channel = ch
            break

    if stim_channel is not None:
        try:
            events = mne.find_events(raw, stim_channel=stim_channel, min_duration=0.002, shortest_event=1)
            if legacy_codes:
                events[:, 2] = [translate_legacy(int(v)) for v in events[:, 2]]
            if len(events) > 0:
                unique_triggers = np.unique(events[:, 2])
                task_lower = entities.get('task', '').lower()

                # Look up the event map for this task from the registry
                map_dict: dict[int, str] | None = None
                for key, emap in _TASK_EVENT_MAPS.items():
                    if key in task_lower:
                        map_dict = emap
                        break

                event_id = {}
                if map_dict is not None:
                    for val in unique_triggers:
                        v_int = int(val)
                        if v_int > 0:
                            event_id[map_dict.get(v_int, f"unmapped_trigger_{v_int}")] = v_int
                else:
                    event_id = {str(val): int(val) for val in unique_triggers if val > 0}
            else:
                events = None
        except Exception as e:
            _log.warning("Could not extract events from %s: %s", stim_channel, e)
            events = None

    # Assemble BIDS Path
    bids_path = mne_bids.BIDSPath(
        subject=entities.get('sub', '01'),
        session=entities.get('ses', '001'),
        task=entities.get('task', 'task'),
        run=entities.get('run', '01'),
        datatype='eeg',
        root=bids_root
    )

    # Write to BIDS
    _log.info("Writing BIDS dataset to %s ...", bids_root)
    mne_bids.write_raw_bids(
        raw,
        bids_path=bids_path,
        events=events,
        event_id=event_id,
        overwrite=overwrite,
        allow_preload=True,
        format='BrainVision',
    )

    # Update sidecar JSON with metadata extracted from CSV (or defaults)
    powerline_freq = metadata.get('bids_powerline_freq', metadata.get('Mains Frequency', 60))
    if isinstance(powerline_freq, str) and powerline_freq.isdigit():
        powerline_freq = int(powerline_freq)
    elif type(powerline_freq) is float and not np.isnan(powerline_freq):
        powerline_freq = int(powerline_freq)
    else:
        powerline_freq = 60

    task_key = entities.get('task', '').lower()
    pretty_task_name = _TASK_PRETTY_NAMES.get(task_key, entities.get('task', 'Task').capitalize())

    mne_bids.update_sidecar_json(
        bids_path.copy().update(suffix='eeg', extension='.json'),
        {
            'TaskName': pretty_task_name,
            'InstitutionName': metadata.get('bids_institution_name', metadata.get('bids_institution', 'Neurotheque')),
            'InstitutionAddress': metadata.get('bids_institution_address', 'Unknown'),
            'Manufacturer': metadata.get('bids_manufacturer', 'Wearable Sensing'),
            'ManufacturersModelName': metadata.get('bids_mac_model', 'DSI-24'),
            'EEGReference': 'Pz',
            'PowerLineFrequency': powerline_freq,
        }
    )

    # Dataset description
    mne_bids.make_dataset_description(
        path=bids_root,
        name="Neurotheque LabEEG Dataset",
        dataset_type="raw",
        authors=["Neurotheque Lab"],
        overwrite=True
    )

    _log.info("Successfully converted %s", raw_edf_path.name)
    return bids_path


def main():
    parser = argparse.ArgumentParser(description="Convert Neurothèque DSI-24 recordings (EDF) to BIDS.")
    parser.add_argument('--raw_dir', type=str, required=True, help="Directory containing raw EDF and CSV files.")
    parser.add_argument('--bids_dir', type=str, required=True, help="Target root directory for the BIDS dataset.")
    parser.add_argument('--overwrite', action='store_true', help="Overwrite existing BIDS files.")
    parser.add_argument('--legacy_codes', action='store_true',
                        help="The recordings were made before 2026-04-20 and carry the older trigger numbers.")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    raw_dir = Path(args.raw_dir)
    bids_dir = Path(args.bids_dir)

    if not raw_dir.exists():
        print(f"Error: Raw directory does not exist: {raw_dir}")
        return 1

    # Find all EDFs (using set to avoid duplicates since *.edf captures *_raw.edf too)
    edf_files = sorted(set(list(raw_dir.glob("*_raw.edf")) + list(raw_dir.glob("*.edf"))))

    if not edf_files:
        print(f"No EDF files found in {raw_dir}")
        return 1

    bids_dir.mkdir(parents=True, exist_ok=True)

    failed = 0
    for edf_path in edf_files:
        # Find corresponding CSV
        csv_path = edf_path.with_suffix('.csv')
        # Handle cases where CSV might be missing _raw if edf doesn't have it, etc.
        if not csv_path.exists():
            csv_path_raw = edf_path.parent / (edf_path.stem.replace('_raw', '') + '_raw.csv')
            if csv_path_raw.exists():
                csv_path = csv_path_raw

        if not csv_path.exists():
            print(f"Warning: No matching CSV found for {edf_path.name}. Metadata will be missing.")

        try:
            convert_to_bids(edf_path, csv_path, bids_dir, overwrite=args.overwrite,
                            legacy_codes=args.legacy_codes)
        except Exception as e:
            failed += 1
            print(f"Failed to convert {edf_path.name}: {e}")
            traceback.print_exc()

    print(f"Converted {len(edf_files) - failed} of {len(edf_files)} file(s) into {bids_dir}")
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
