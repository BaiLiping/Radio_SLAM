"""Portable replay, schema and output checks."""

import csv
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from radio_slam import BP_FILTERS, FILTERS, Scan
from radio_slam.__main__ import main
from radio_slam.io import read_config, read_scans, scan_record, write_json, write_jsonl
from radio_slam.simulation import demo_config


@pytest.mark.parametrize("name", FILTERS)
def test_demo_replays_from_config_and_scans_only(tmp_path, name, monkeypatch):
    demo, replay = tmp_path / "demo", tmp_path / "replay"
    main(["demo", "--frames", "4", "--particles", "6", "--filter", name, "--output", str(demo)])
    assert len(list(csv.DictReader((demo / "metrics.csv").read_text().splitlines()))) == 4
    (demo / "metrics.csv").unlink()
    records = [json.loads(row) for row in (demo / "scans.jsonl").read_text().splitlines()]
    assert all(
        set(r) == {"frame_id", "time_s", "measurements", "speed", "turn_rate", "climb_rate"}
        for r in records
    )
    for fn in ("simulate", "score", "demo_config"):
        monkeypatch.setattr("radio_slam.simulation." + fn, None)
    main(
        [
            "replay",
            "--config",
            str(demo / "config.json"),
            "--scans",
            str(demo / "scans.jsonl"),
            "--output",
            str(replay),
        ]
    )
    assert not (replay / "metrics.csv").exists()
    for file in ("estimates.jsonl", "trajectory.csv", "config.json"):
        assert (replay / file).read_bytes() == (demo / file).read_bytes()
    with (
        np.load(demo / "particles.npz") as simulated,
        np.load(replay / "particles.npz") as rerun,
    ):
        assert simulated["particles"].shape == (4, 6, 5)
        for key in simulated.files:
            np.testing.assert_array_equal(simulated[key], rerun[key])
        np.testing.assert_allclose(rerun["weights"].sum(axis=1), 1)
        np.testing.assert_array_equal(rerun["frame_id"], [1, 2, 3, 4])
        np.testing.assert_array_equal(rerun["time_s"], [0.5, 1, 1.5, 2])


@pytest.mark.parametrize("name", ["pmbm", *BP_FILTERS])
def test_replay_preserves_irregular_frames_and_full_covariance(tmp_path, name):
    cfg = demo_config(particles=4)
    settings, scans = tmp_path / "config.json", tmp_path / "scans.jsonl"
    write_json(settings, dict(config=asdict(cfg), filter_seed=543))
    covariance = np.stack((np.eye(5), 2 * np.eye(5)))
    rows = [
        Scan(np.int32(0), 0, [], covariance=np.empty((0, 5, 5))),
        Scan(200, 2.4, [[440, 0, 0, 1, 0.1], [420, 1, 0.1, 2, 0.1]], 3.0, 0.1, 0.5, covariance),
    ]
    write_jsonl(scans, map(scan_record, rows))
    assert read_config(settings) == (cfg, 543)
    empty, last = read_scans(scans)
    assert empty.measurements.shape == (0, 5)
    assert empty.covariance.shape == (0, 5, 5)
    np.testing.assert_array_equal(last.covariance, covariance)
    for array in (last.measurements, last.covariance):
        assert not array.flags.writeable
    out = tmp_path / "estimated"
    main(
        [
            "replay",
            "--filter",
            name,
            "--config",
            str(settings),
            "--scans",
            str(scans),
            "--output",
            str(out),
        ]
    )
    assert read_config(out / "config.json") == (replace(cfg, filter_name=name), 543)
    assert read_config(settings) == (cfg, 543)
    first, last = map(json.loads, (out / "estimates.jsonl").read_text().splitlines())
    if name in BP_FILTERS:
        assert first["bp"]["labels"] == [None] and first["bp"]["hit"] == [[]]
        assert len(last["bp"]["birth"]) == len(last["bp"]["unused"]) == 2
    else:
        assert "bp" not in first and "bp" not in last
    with np.load(out / "particles.npz") as result:
        np.testing.assert_array_equal(result["frame_id"], [0, 200])
        np.testing.assert_array_equal(result["time_s"], [0, 2.4])


@pytest.mark.parametrize("unknown", ["true_state", "landmark_id", "associations"])
def test_replay_refuses_truth_or_labels(tmp_path, unknown):
    path = tmp_path / "scans.jsonl"
    record = scan_record(Scan(0, 0, []))
    write_jsonl(path, [record, {**record, unknown: []}])
    with pytest.raises(ValueError, match=f"line 2.*{unknown}"):
        list(read_scans(path))


def test_empty_input_and_existing_output_are_reported(tmp_path, capsys):
    config, scans = tmp_path / "config.json", tmp_path / "empty.jsonl"
    scans.touch()
    write_json(config, dict(config=asdict(demo_config(particles=4)), filter_seed=1))
    with pytest.raises(SystemExit):
        main(
            [
                "replay",
                "--config",
                str(config),
                "--scans",
                str(scans),
                "--output",
                str(tmp_path / "new"),
            ]
        )
    assert "no scans" in capsys.readouterr().err
    assert not (tmp_path / "new").exists()
    with pytest.raises(SystemExit):
        main(["demo", "--output", str(tmp_path)])
    assert "empty output directory" in capsys.readouterr().err
    assert config.exists()


@pytest.mark.parametrize(
    "invalid",
    [
        {"measurements": np.ones((5, 1))},
        {"measurements": [[np.nan] * 5]},
        {"covariance": np.zeros((5, 5))},
        {"covariance": np.triu(np.ones((5, 5)))},
        {"covariance": np.eye(4)},
        {"covariance": np.stack((np.eye(5), np.eye(5)))},
        {"speed": np.inf},
        {"frame_id": True},
        {"frame_id": -1},
        {"time_s": []},
    ],
)
def test_bad_scan(invalid):
    with pytest.raises(ValueError):
        replace(Scan(1, 1.0, np.ones((1, 5))), **invalid)


@pytest.mark.parametrize(
    "invalid",
    [
        {"particles": 1},
        {"filter_name": "unknown"},
        {"initial_candidates": 0},
        {"initial_mean": [1.0, 2.0, 3.0]},
        {"initial_std": (-1.0,) * 5},
        {"measurement_std": (0,) * 5},
        {"scatterer_range": 0},
        {"initial_time": np.nan},
        {"detection_probability": 1.0},
        {"resample_ratio": 1.1},
        {"clutter_density": 0.0},
        {"initial_std": (0,) * 5, "process_std": (0,) * 5},
        {"max_hypotheses": 0},
        {"bp_max_iterations": 0},
        {"bp_landmark_particles": 1},
        {"bp_tolerance": 0},
        {"bp_tolerance": np.inf},
    ],
)
def test_bad_config(invalid):
    with pytest.raises(ValueError):
        replace(demo_config(), **invalid)


def test_headless_plot_both_modes(tmp_path):
    pytest.importorskip("matplotlib")
    demo, replay = tmp_path / "demo", tmp_path / "replay"
    main(["demo", "--frames", "2", "--particles", "4", "--output", str(demo), "--plot"])
    main(
        [
            "replay",
            "--config",
            str(demo / "config.json"),
            "--scans",
            str(demo / "scans.jsonl"),
            "--output",
            str(replay),
            "--plot",
        ]
    )
    for folder in (demo, replay):
        assert (folder / "overview.png").read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("transpose", [True, False])
def test_matlab_conversion_preserves_empty_cells_and_41st_scan(tmp_path, transpose):
    from unittest.mock import patch

    from scipy.io import loadmat, savemat

    source, output = tmp_path / "source.mat", tmp_path / "scans.jsonl"
    cells = np.empty((1, 41), dtype=object)
    for i in range(41):
        cells[0, i] = np.full((5, 1), i, dtype=float)
    cells[0, 2] = np.empty((0, 0))
    cells[0, 3] = np.arange(15.0).reshape(5, 3)
    savemat(
        source,
        {
            "measurements": cells.T if transpose else cells,
            "reference_trajectory": np.full((4, 42), np.nan),
            "true_associations": [1, 2, 3],
        },
    )
    with patch("scipy.io.loadmat", wraps=loadmat) as reader:
        main(
            [
                "convert-matlab",
                "--input",
                str(source),
                "--first-time",
                "0.5",
                "--period",
                "0.5",
                "--speed",
                "22.22",
                "--turn-rate",
                "0.314159",
                "--output",
                str(output),
            ]
        )
    reader.assert_called_once_with(source, variable_names=["measurements"])
    scans = list(read_scans(output))
    assert len(scans) == 41 and scans[0].time_s == 0.5
    assert scans[2].measurements.shape == (0, 5)
    np.testing.assert_array_equal(scans[3].measurements, cells[0, 3].T)
    last = scans[-1]
    assert (last.frame_id, last.time_s, last.speed, last.turn_rate) == (
        41,
        20.5,
        22.22,
        0.314159,
    )
    assert last.measurements.shape == (1, 5)
    assert not last.measurements.flags.writeable


def test_matlab_conversion_rejects_bad_column_layout(tmp_path):
    from scipy.io import savemat

    from radio_slam.io import matlab_scans

    source = tmp_path / "input.mat"
    cells = np.empty((1, 1), dtype=object)
    cells[0, 0] = np.ones((3, 5))
    savemat(source, {"paths": cells})
    with pytest.raises(ValueError, match="cell 1"):
        list(matlab_scans(source, variable="paths", first_time=0, period=1))
    with pytest.raises(ValueError, match="No measurement variable"):
        list(matlab_scans(source, first_time=0, period=1))


def test_bp_iteration_limit_and_particle_budget_are_saved_and_reported(tmp_path, capsys):
    out = tmp_path / "limited"
    main(
        [
            "demo",
            "--filter",
            "bp-pf",
            "--particles",
            "6",
            "--frames",
            "4",
            "--initial-candidates",
            "4",
            "--motion-candidates",
            "4",
            "--bp-landmark-particles",
            "13",
            "--bp-max-iterations",
            "1",
            "--bp-tolerance",
            "1e-12",
            "--output",
            str(out),
        ]
    )
    assert "bp-pf association reached its iteration limit" in capsys.readouterr().out
    cfg, _ = read_config(out / "config.json")
    assert cfg.bp_landmark_particles == 13 and cfg.bp_max_iterations == 1
    assert cfg.bp_tolerance == 1e-12
    rows = list(csv.DictReader((out / "trajectory.csv").read_text().splitlines()))
    assert any(row["converged"] == "False" and row["bp_iterations"] == "1" for row in rows)
    for row, e in zip(
        rows, map(json.loads, (out / "estimates.jsonl").read_text().splitlines()), strict=True
    ):
        assert int(row["bp_iterations"]) == e["bp"]["iterations"]
        assert bool(row["converged"] == "True") == e["converged"]
