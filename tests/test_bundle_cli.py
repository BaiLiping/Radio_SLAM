"""The offline iSAM2 pass adds separate output to demo and replay."""

import csv
import json
from dataclasses import asdict

import pytest

from radio_slam import PARTICLE_FILTERS
from radio_slam.__main__ import main
from radio_slam.experiments.simulation import demo_config
from radio_slam.io import write_json


def _replay(source, output):
    return [
        "replay",
        "--config",
        str(source / "config.json"),
        "--scans",
        str(source / "scans.jsonl"),
        "--output",
        str(output),
        "--bundle-adjustment",
    ]


def test_offline_pass_preserves_online_files_and_replays(tmp_path, capsys):
    pytest.importorskip("gtsam")
    plain, demo, replay = (tmp_path / d for d in ("plain", "demo", "replay"))
    main(["demo", "--frames", "5", "--output", str(plain)])
    assert not (plain / "bundle_adjustment").exists()
    main(["demo", "--frames", "5", "--output", str(demo), "--bundle-adjustment"])
    assert "Offline bundle adjustment" in capsys.readouterr().out
    for path in plain.iterdir():
        assert path.read_bytes() == (demo / path.name).read_bytes()

    offline = demo / "bundle_adjustment"
    assert not (offline / "scans.jsonl").exists()
    metrics = list(csv.DictReader((offline / "metrics.csv").read_text().splitlines()))
    assert [int(r["frame_id"]) for r in metrics] == list(range(1, 6))
    online, adjusted = (
        list(map(json.loads, (p / "estimates.jsonl").read_text().splitlines()))
        for p in (demo, offline)
    )
    assert any(a["mean"] != b["mean"] for a, b in zip(online, adjusted, strict=True))
    for a, b in zip(online, adjusted, strict=True):
        for key in ("frame_id", "time_s", "isam2"):
            assert a[key] == b[key]

    main(_replay(demo, replay))
    for folder in ("", "bundle_adjustment"):
        assert not (replay / folder / "metrics.csv").exists()
        for name in ("config.json", "estimates.jsonl", "trajectory.csv"):
            assert (replay / folder / name).read_bytes() == (demo / folder / name).read_bytes()


def test_offline_plot_in_both_modes(tmp_path):
    pytest.importorskip("gtsam")
    pytest.importorskip("matplotlib")
    demo, replay = tmp_path / "demo", tmp_path / "replay"
    main(["demo", "--frames", "3", "--output", str(demo), "--bundle-adjustment", "--plot"])
    main([*_replay(demo, replay), "--plot"])
    for root in (demo, replay):
        for folder in (root, root / "bundle_adjustment"):
            assert (folder / "overview.png").read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("method", PARTICLE_FILTERS)
def test_reject_particle_method_from_flag_or_config(method, tmp_path, capsys):
    out = tmp_path / "results"
    cfg = demo_config(filter_name=method)
    write_json(tmp_path / "config.json", dict(config=asdict(cfg), filter_seed=7))
    for args in (
        ["demo", "--filter", method, "--output", str(out), "--bundle-adjustment"],
        _replay(tmp_path, out),
    ):
        with pytest.raises(SystemExit):
            main(args)
        assert "--bundle-adjustment requires --filter isam2" in capsys.readouterr().err
        assert not out.exists()


def test_missing_gtsam_with_offline_pass(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("radio_slam.model.find_spec", lambda name: None)
    out = tmp_path / "results"
    with pytest.raises(SystemExit):
        main(["demo", "--frames", "1", "--output", str(out), "--bundle-adjustment"])
    assert ".[isam2]" in capsys.readouterr().err
    assert not out.exists()
