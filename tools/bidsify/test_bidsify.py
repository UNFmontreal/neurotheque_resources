"""Tests for bidsify.py that need no recording and no MNE.

Run with:  python -m pytest tools/bidsify
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

# The functions tested here do not call MNE: stand in for it if it is missing.
for _pkg in ("mne", "mne_bids"):
    try:
        importlib.import_module(_pkg)
    except ImportError:
        sys.modules[_pkg] = types.ModuleType(_pkg)

_spec = importlib.util.spec_from_file_location("bidsify", Path(__file__).with_name("bidsify.py"))
bidsify = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bidsify)

parse_bids_entities = bidsify.parse_bids_entities

_MAPS = {
    "pareidolia": bidsify._PAREIDOLIA_EVENT_MAP,
    "go_nogo": bidsify._GO_NOGO_EVENT_MAP,
    "finger_tapping": bidsify._FINGER_TAPPING_EVENT_MAP,
    "lexical_decision": bidsify._LEXICAL_EVENT_MAP,
    "stroop": bidsify._STROOP_EVENT_MAP,
}


class TestParseBidsEntities:
    def test_full_stem(self):
        ents = parse_bids_entities("sub-01_ses-001_task-pareidolia_run-01_eeg.edf")
        assert ents["sub"] == "01"
        assert ents["ses"] == "001"
        assert ents["task"] == "pareidolia"
        assert ents["run"] == "01"

    def test_raw_suffix_stripped(self):
        ents = parse_bids_entities("sub-02_ses-002_task-lexical_run-03_raw.edf")
        assert ents["sub"] == "02"
        assert ents["ses"] == "002"
        assert ents["task"] == "lexical"
        assert ents["run"] == "03"

    def test_missing_entities_absent(self):
        ents = parse_bids_entities("sub-01_task-stroop_eeg.edf")
        assert "sub" in ents
        assert "ses" not in ents
        assert "run" not in ents

    def test_empty_filename(self):
        assert isinstance(parse_bids_entities(""), dict)

    def test_extra_hyphens_in_value(self):
        """split('-', 1) keeps hyphens inside values intact."""
        ents = parse_bids_entities("sub-01_task-go-nogo_run-01_eeg.edf")
        assert ents["task"] == "go-nogo"

    def test_no_extension_still_parsed(self):
        ents = parse_bids_entities("sub-03_ses-001_task-stroop_run-02")
        assert ents["sub"] == "03"
        assert ents["task"] == "stroop"
        assert ents["run"] == "02"


class TestTriggerCodes:
    def test_every_task_has_event_names(self):
        for task, event_map in _MAPS.items():
            assert event_map, task

    def test_codes_stay_in_their_task_range(self):
        for task, event_map in _MAPS.items():
            lo, hi = bidsify.RANGES[task]
            for code in event_map:
                assert lo <= code <= hi, f"{task} code {code} outside [{lo}, {hi}]"

    def test_no_code_is_used_twice(self):
        codes = [code for event_map in _MAPS.values() for code in event_map]
        assert len(codes) == len(set(codes))

    def test_ranges_do_not_overlap(self):
        spans = sorted(bidsify.RANGES.values())
        for (_, hi), (lo, _) in zip(spans, spans[1:]):
            assert hi < lo

    def test_task_labels_have_names(self):
        for key in bidsify._TASK_EVENT_MAPS:
            assert key in bidsify._TASK_PRETTY_NAMES


class TestLegacyCodes:
    def test_old_codes_land_on_named_codes(self):
        named = {code for event_map in _MAPS.values() for code in event_map}
        for old, new in bidsify.LEGACY_TO_CURRENT.items():
            assert new in named, f"legacy {old} -> {new} has no event name"

    def test_go_nogo_example(self):
        assert bidsify.translate_legacy(30) == bidsify.GNG_GO_ONSET
        assert bidsify.translate_legacy(31) == bidsify.GNG_NOGO_ONSET

    def test_unknown_code_passes_through(self):
        assert bidsify.translate_legacy(250) == 250
