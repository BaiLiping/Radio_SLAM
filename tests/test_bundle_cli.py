"""Standalone offline bundle adjustment for demo and measurement replay."""

import csv
import json
import subprocess
import sys

import pytest

from radio_slam.__main__ import main
from radio_slam.io import read_config


def _replay(source, output):
    return [
        "replay",
        "--config",
        str(source / "config.json"),
        "--scans",
        str(source / "scans.jsonl"),
        "--output",
        str(output),
    ]


def _records(path):
    return list(map(json.loads, path.read_text().splitlines()))


def test_help_describes_seven_indoor_methods(capsys):
    with pytest.raises(SystemExit) as result:
        main(["--help"])
    assert result.value.code == 0
    assert "seven methods" in capsys.readouterr().out


@pytest.mark.parametrize("selection", [["--filter", "ba"], ["--bundle-adjustment"]])
def test_explicit_ba_requires_gtsam(tmp_path, selection):
    out = tmp_path / "unavailable"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import sys
sys.modules["gtsam"] = None
from radio_slam.__main__ import main
main(sys.argv[1:])
""",
            "demo",
            *selection,
            "--frames",
            "1",
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "BA requires GTSAM" in result.stderr and ".[isam2]" in result.stderr
    assert "Traceback" not in result.stderr and not out.exists()


def test_standalone_demo_and_config_replay(tmp_path):
    pytest.importorskip("gtsam")
    demo, replay = tmp_path / "demo", tmp_path / "replay"
    run = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import sys
from radio_slam.__main__ import main
main(["demo", "--filter", "ba", "--frames", "5", "--output", sys.argv[1]])
main(sys.argv[2:])
assert "radio_slam.isam2" not in sys.modules
""",
            str(demo),
            *_replay(demo, replay),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert run.stdout.count("Offline bundle adjustment") == 2
    assert "iSAM2" not in run.stdout and "particles" not in run.stdout
    assert read_config(demo / "config.json")[0].filter_name == "ba"
    for folder in (demo, replay):
        assert not (folder / "particles.npz").exists()
        assert not (folder / "bundle_adjustment").exists()
    assert not (replay / "metrics.csv").exists()
    assert not (replay / "scans.jsonl").exists()
    for name in ("config.json", "estimates.jsonl", "trajectory.csv"):
        assert (replay / name).read_bytes() == (demo / name).read_bytes()
    estimates = _records(demo / "estimates.jsonl")
    metrics = list(csv.DictReader((demo / "metrics.csv").read_text().splitlines()))
    trajectory = list(csv.DictReader((demo / "trajectory.csv").read_text().splitlines()))
    assert [int(r["frame_id"]) for r in metrics] == list(range(1, 6))
    for est, scan, row in zip(
        estimates, _records(demo / "scans.jsonl"), trajectory, strict=True
    ):
        assert "isam2" not in est and est["effective_particles"] is None
        assert est["frame_id"] == scan["frame_id"] == int(row["frame_id"])
        assert len(est["ba"]["paths"]) == len(scan["measurements"])
        assert sum(int(row[k]) for k in ("direct", "matched", "new", "clutter")) == len(
            scan["measurements"]
        )


def test_alias_selects_ba_and_overrides_online_replay(tmp_path):
    pytest.importorskip("gtsam")
    online, demo, replay = (tmp_path / d for d in ("online", "demo", "replay"))
    main(["demo", "--frames", "4", "--output", str(online)])
    assert read_config(online / "config.json")[0].filter_name == "isam2"
    assert all(
        "isam2" in row and "ba" not in row for row in _records(online / "estimates.jsonl")
    )
    main(["demo", "--frames", "4", "--output", str(demo), "--bundle-adjustment"])
    main([*_replay(online, replay), "--bundle-adjustment"])
    assert read_config(replay / "config.json")[0].filter_name == "ba"
    assert (replay / "estimates.jsonl").read_bytes() == (demo / "estimates.jsonl").read_bytes()


def test_ba_plot_in_both_modes(tmp_path):
    pytest.importorskip("gtsam")
    pytest.importorskip("matplotlib")
    demo, replay = tmp_path / "demo", tmp_path / "replay"
    main(["demo", "--frames", "4", "--output", str(demo), "--bundle-adjustment", "--plot"])
    main([*_replay(demo, replay), "--plot"])
    for folder in (demo, replay):
        assert (folder / "overview.png").read_bytes().startswith(b"\x89PNG")


def test_reject_conflicting_methods(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["demo", "--filter", "isam2", "--bundle-adjustment", "--output", str(tmp_path)])
    assert "not allowed with argument" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())
