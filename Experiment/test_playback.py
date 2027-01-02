"""Validate the distributed offline player using the saved experiment results."""

import json

import numpy as np

from .environment import BASE, DATA, load_scans
from .playback import DIRECT, EXTRA, GROUPS, TRIALS, _check, _direct
from .scenario import DT, STEPS


def test_player_frames_match_estimates_and_reference():
    page = (DATA / "playback.html").read_text(encoding="utf-8")
    data, _ = json.JSONDecoder().raw_decode(page.split("const D = ", 1)[1])
    expected = [name for group in GROUPS for name in group]
    assert data["keys"] == expected and data["dt"] == DT
    with np.load(DATA / "truth.npz") as pack:
        states = pack["states"]
    for i, lap in zip(TRIALS, data["laps"], strict=True):
        assert lap["seed"] == BASE + i
        np.testing.assert_array_equal(lap["truth"], states[i - 1])
        scans = load_scans(i)
        for method, frames in zip(expected, lap["tracks"], strict=True):
            assert len(frames) == STEPS
            if method == DIRECT:
                assert frames == _direct(i)
            elif method not in EXTRA:
                _check(method, i, frames, scans)
            for record in frames:
                assert len(record["pose"]) == 5 and np.isfinite(record["pose"]).all()
                for point in record["va"] + record["sp"]:
                    assert len(point) == 4 and np.isfinite(point).all()
                    assert 0 < point[3] <= 1
