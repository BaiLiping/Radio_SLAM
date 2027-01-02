"""UCSD adapter parity, strict I/Q replay and optional installation."""

import json
import sys
from dataclasses import replace

import numpy as np
import pytest

from radio_slam import METHODS, DirectConfig, DirectSLAM, RadioSLAM, available_filters
from radio_slam.__main__ import main
from radio_slam.direct_slam import simulate_direct
from radio_slam.experiments.simulation import demo_config
from radio_slam.io import read_config

CONFIG = DirectConfig((0.3, 0), ((2, 1), (6, 3)))


def test_signal_method_never_dispatches_to_path_filter():
    assert "direct-slam" in METHODS
    assert "direct-slam" not in available_filters()
    assert demo_config().filter_name == "isam2"
    with pytest.raises(ValueError, match="DirectConfig"):
        demo_config(filter_name="direct-slam")
    with pytest.raises(ValueError, match="DirectSLAM"):
        RadioSLAM(CONFIG)
    with pytest.raises(ValueError, match="DirectConfig"):
        DirectSLAM(demo_config())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"initial_position_m": [0, np.inf]},
        {"anchors_m": [[2, 1]]},
        {"intensity_model": "D"},
        {"bandwidth_mhz": 200},
    ],
)
def test_bad_direct_config(kwargs):
    with pytest.raises(ValueError):
        replace(CONFIG, **kwargs)


def test_direct_slam_dependency_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "dslam", None)
    with pytest.raises(SystemExit) as result:
        main(["demo", "--filter", "direct-slam", "--output", str(tmp_path)])
    assert result.value.code == 2 and ".[direct-slam]" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "options,reason",
    [
        (["--trial", "0"], "1 to 100"),
        (["--frames", "680"], "1 to 679"),
        (["--particles", "100"], "fixed particle"),
        (["--seed", "4"], "--trial"),
    ],
)
def test_mixed_or_invalid_options(options, reason, tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["demo", "--filter", "direct-slam", *options, "--output", str(tmp_path)])
    assert reason in capsys.readouterr().err and not list(tmp_path.iterdir())


def test_no_conversion_from_path_replay(tmp_path, capsys):
    from pathlib import Path

    config = Path(__file__).parents[1] / "examples" / "lap.json"
    with pytest.raises(SystemExit):
        main(
            [
                "replay",
                "--config",
                str(config),
                "--filter",
                "direct-slam",
                "--scans",
                "unused",
                "--output",
                str(tmp_path),
            ]
        )
    assert "--signals" in capsys.readouterr().err


def test_replay_needs_only_iq_and_config(tmp_path, monkeypatch):
    pytest.importorskip("dslam")
    from dslam import simulation

    demo, replay = tmp_path / "demo", tmp_path / "replay"
    main(
        [
            "demo",
            "--filter",
            "direct-slam",
            "--frames",
            "6",
            "--bandwidth-mhz",
            "400",
            "--trial",
            "9",
            "--intensity-model",
            "C",
            "--output",
            str(demo),
            "--plot",
        ]
    )
    cfg, seed = read_config(demo / "config.json")
    assert (cfg.bandwidth_mhz, cfg.intensity_model, seed) == (400, "C", 2009)
    assert np.load(demo / "signals.npy").shape == (41, 6, 2, 2)
    assert not (demo / "scans.jsonl").exists()
    monkeypatch.setattr(simulation, "load_scene", None)
    monkeypatch.setattr(simulation, "signals", None)
    main(
        [
            "replay",
            "--config",
            str(demo / "config.json"),
            "--signals",
            str(demo / "signals.npy"),
            "--output",
            str(replay),
            "--plot",
        ]
    )
    for filename in ("estimates.jsonl", "trajectory.csv", "config.json"):
        assert (demo / filename).read_bytes() == (replay / filename).read_bytes()
    assert (replay / "overview.png").read_bytes().startswith(b"\x89PNG")
    assert not (replay / "metrics.csv").exists()
    rows = list(map(json.loads, (replay / "estimates.jsonl").read_text().splitlines()))
    assert rows[0]["noise_power"] is None
    assert len(rows) == 6 and np.min(rows[-1]["noise_power"]) > 0


def test_matches_upstream_worker():
    pytest.importorskip("dslam")
    import torch
    from dslam.experiment import Settings, simulate
    from dslam.simulation import grid, load_scene

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        device = torch.device("cpu")
        settings = Settings(7, "B", ("Direct-SLAM",), "cpu")
        expected = simulate(load_scene(device), grid(300, device), 300, 1, settings)
    finally:
        torch.set_num_threads(threads)
    cfg, seed, signals, _ = simulate_direct(frames=7)
    result = DirectSLAM(cfg, seed=seed).solve(signals)
    assert torch.get_num_threads() == threads
    np.testing.assert_array_equal(result.states, expected.tracks[0].T)
    np.testing.assert_array_equal(result.noise_power, expected.noise.T)
    np.testing.assert_array_equal(result.anchors, expected.anchors[:, 1:])


def test_iq_shape_and_first_step():
    pytest.importorskip("dslam")
    solver = DirectSLAM(CONFIG)
    for invalid in [
        np.ones((31, 1, 2, 2)),
        np.zeros((41, 2, 2, 2), np.float32),
        np.full((31, 2, 2, 2), np.nan, np.float32),
    ]:
        with pytest.raises(ValueError, match="float32 I/Q"):
            solver.solve(invalid)
    first = solver.solve(np.zeros((31, 1, 2, 2), np.float32))
    assert first.anchors.shape == (0, 5) and np.isnan(first.noise_power).all()
