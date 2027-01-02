"""Planar likelihoods, known controls and the indoor experiment on a tiny local release."""

import csv
import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
from bayesian_filter.distributions import Gaussian
from scipy.stats import multivariate_normal

from radio_slam import FILTERS, BundleAdjustment, RadioSLAM, Scan, available_filters
from radio_slam.__main__ import main
from radio_slam.experiments.indoor import indoor_config, load_indoor
from radio_slam.io import read_config, read_scans, scan_record, write_csv, write_json
from radio_slam.shared.geometry import measurement, move, residual
from radio_slam.shared.likelihoods import _fit_birth, gaussian_hits

INDOOR_METHODS = (*FILTERS, "ba")


@pytest.fixture
def indoor(tmp_path):
    """Shuffled CSV rows, a rear arrival, an extra component and an empty frame."""
    mapping, survey = [], []
    for frame, x, y, yaw in [(0, 0, 0, 0), (1, 0, -0.5, 0), (2, -0.3, -0.7, 45)]:
        path = tmp_path / f"frame_{frame:03}.npz"
        n = 0 if frame == 1 else 3
        np.savez(
            path,
            path_length_m=np.array([9.0, 50.0, 6.0])[:n],
            tx_azimuth_rad=np.deg2rad([40, 20, -120][:n]),
            rx_azimuth_rad=np.deg2rad([35, 40, -210][:n]),
            canonical_measurement_row=np.array([1, -1, 0])[:n],
        )
        mapping.append(
            dict(
                frame_index=frame,
                position=frame + 1,
                local_time=f"12:00:0{3 - frame}",
                raw_component_count=n,
                measurement_count=2 if n else 0,
                parameters_path=path.name,
                parameters_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        survey.append(
            dict(
                frame_index=frame,
                position=frame + 1,
                rx_x_m=x,
                rx_y_m=y,
                rx_yaw_deg=yaw,
                tx_x_m=3,
                tx_y_m=4,
                tx_yaw_deg=-90,
            )
        )
    write_csv(tmp_path / "mapping.csv", mapping[::-1])
    write_csv(tmp_path / "survey.csv", survey[1:] + survey[:1])
    write_json(
        tmp_path / "DATASET.json",
        dict(
            format="indoor_radio_paths_v1",
            frame_count=3,
            frame_mapping="mapping.csv",
            survey="survey.csv",
            elevation_measured=False,
        ),
    )
    return tmp_path


def test_canonical_rows_and_control_only_motion(indoor):
    data = load_indoor(indoor)
    assert data.positions == (1, 2, 3) and data.station == (3, 4)
    assert [s.time_s for s in data.scans] == [0, 1, 2]
    first, side, turn = data.scans
    assert first.speed == first.lateral_speed == first.turn_rate == 0
    np.testing.assert_allclose(
        first.measurements,
        [[6, np.deg2rad(150), np.deg2rad(150)], [9, np.deg2rad(-50), np.deg2rad(35)]],
    )
    assert side.measurements.shape == (0, 3) and side.speed == 0 and side.lateral_speed == -0.5
    assert turn.turn_rate == pytest.approx(np.pi / 4)
    state = np.array(indoor_config(data).initial_mean)
    for scan, pose in zip(data.scans, data.survey, strict=True):
        state = move(state, 1, scan.speed, scan.turn_rate, scan.climb_rate, scan.lateral_speed)
        np.testing.assert_allclose(state[:3], pose, atol=1e-14)
        recovered = Scan(**scan_record(scan))
        np.testing.assert_array_equal(recovered.measurements, scan.measurements)
        assert recovered.lateral_speed == scan.lateral_speed
    assert list(load_indoor(indoor, paths="all").scans[0].measurements[:, 0]) == [9, 50, 6]


def test_parameter_hash_and_survey_join(indoor):
    f = indoor / "frame_001.npz"
    f.write_bytes(f.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        load_indoor(indoor)
    survey = indoor / "survey.csv"
    rows = list(csv.DictReader(survey.read_text().splitlines()))
    rows[-1]["position"] = "99"
    write_csv(survey, rows)
    with pytest.raises(ValueError, match="correspondence"):
        load_indoor(indoor)


def test_planar_uses_three_channels_only(indoor):
    cfg = indoor_config(load_indoor(indoor), filter_name="pmb")
    with pytest.raises(ValueError, match="process_std"):
        replace(cfg, process_std=(0.1,) * 5)
    with pytest.raises(ValueError, match="planar geometry"):
        RadioSLAM(cfg).step(Scan(0, 0, []))
    wrapped = residual([1, np.pi - 0.1, -np.pi + 0.1], [1, -np.pi + 0.1, np.pi - 0.1])
    np.testing.assert_allclose(wrapped, [0, -0.2, 0.2])
    ue = np.array(cfg.initial_mean)
    z = measurement("BS", None, ue, cfg.base_station)
    noise = np.diag(np.square(cfg.measurement_std))
    scan = Scan(0, 0, [z, z], covariance=[noise, 2 * noise], planar=True)
    _, cols, density, *_ = gaussian_hits(
        "BS",
        np.zeros((1, 2)),
        np.zeros((1, 2, 2)),
        ue[None],
        scan,
        cfg.base_station,
        scan.covariance,
        cfg.gate,
    )
    assert list(cols) == [0, 1]
    expected = [multivariate_normal.pdf(np.zeros(3), cov=r) for r in scan.covariance]
    np.testing.assert_allclose(density, expected)
    sp = np.array([1.0, -3.0])
    prior = Gaussian(np.array(cfg.base_station), np.eye(2) * 100)
    z = measurement("SP", sp, ue, cfg.base_station)
    _, point, cov, _ = _fit_birth("SP", prior, ue[None], z[None], cfg.base_station, noise)
    assert np.linalg.norm(point[0, 0] - sp) < 0.05
    assert cov.shape == (1, 1, 2, 2) and np.linalg.eigvalsh(cov).min() > 0


@pytest.mark.parametrize("name", available_filters())
def test_repeated_planar_landmark_and_lateral_controls(indoor, name):
    cfg = indoor_config(
        load_indoor(indoor), particles=10, filter_name=name, scatterer_range=15.0
    )
    solver = RadioSLAM(cfg, seed=51)
    ue = np.array(cfg.initial_mean)
    estimates = []
    for i in range(4):
        ue = move(ue, 1, 0, 0, 0, -0.3 if i else 0.0)
        obs = [
            measurement(k, p, ue, cfg.base_station)
            for k, p in [("BS", None), ("SP", np.array([1.0, -3.0]))]
        ]
        estimates.append(
            solver.step(Scan(i, i, obs, lateral_speed=-0.3 if i else 0.0, planar=True))
        )
    assert np.linalg.norm(estimates[-1].mean[:2] - ue[:2]) < 0.25
    assert estimates[-1].landmarks
    for e in estimates:
        assert e.mean.shape == (4,) and e.mean[-1] == 0
        assert e.covariance.shape == (4, 4)
        if e.particles is not None:
            assert e.particles.shape == (10, 4)
        for t in e.landmarks:
            assert t.best.state.mean.shape == (2,)
            assert t.best.state.covariance.shape == (2, 2)


def test_indoor_cli_and_replay(indoor, tmp_path):
    pytest.importorskip("gtsam")
    out = tmp_path / "comparison"
    main(
        [
            "indoor",
            "--data",
            str(indoor),
            "--output",
            str(out),
            "--particles",
            "6",
            "--filter-seed",
            "91",
        ]
    )
    html = (out / "index.html").read_text()
    assert "__EXPERIMENT__" not in html
    assert "BA (offline)" in html and "iSAM2" in html
    payload = json.loads(html.split("const data=", 1)[1].split(";\n", 1)[0])
    assert [r["method"] for r in payload["runs"]["canonical"]["summary"]] == list(
        INDOOR_METHODS
    )
    table = list(csv.DictReader((out / "position-errors-m.csv").read_text().splitlines()))
    assert len(table) == 3 and all(set(INDOOR_METHODS) <= row.keys() for row in table)
    rows = list(csv.DictReader((out / "frame-results.csv").read_text().splitlines()))
    assert len(rows) == len(INDOOR_METHODS) * 3
    for frame in range(3):
        group = [r for r in rows if int(r["frame_id"]) == frame]
        assert [r["method"] for r in group] == list(INDOOR_METHODS)
        assert all(int(r["paths"]) == (0 if frame == 1 else 2) for r in group)
    scans = list(read_scans(out / "scans.jsonl"))
    assert [s.measurements.shape[1] for s in scans] == [3, 3, 3]
    assert all("rx_x_m" not in scan_record(s) for s in scans)
    for method in INDOOR_METHODS:
        config, seed = read_config(out / method / "config.json")
        assert seed == 91 and config.filter_name == method
        assert config.initial_std == (0.0,) * 4
        assert config.process_std == (0.05, 0.05, np.deg2rad(1), 0)
        header = (out / method / "trajectory.csv").read_text().splitlines()[0].split(",")
        assert "z_m" not in header and "height_std_m" not in header
        assert "heading_rad" in header and "clock_m" in header
        saved = [
            json.loads(line)
            for line in (out / method / "estimates.jsonl").read_text().splitlines()
        ]
        if method == "ba":
            estimates = BundleAdjustment(config).solve(scans)
            assert all("ba" in row and "isam2" not in row for row in saved)
        else:
            replay = RadioSLAM(config, seed=seed)
            estimates = [replay.step(s) for s in scans]
        np.testing.assert_allclose([e.mean for e in estimates], [r["mean"] for r in saved])


def test_indoor_bundle_runs_without_an_online_solver(indoor, tmp_path, monkeypatch):
    pytest.importorskip("gtsam")
    from radio_slam.experiments import indoor_comparison

    def unexpected_online_solver(*args, **kwargs):
        pytest.fail("BA must solve the scans independently of the online methods")

    monkeypatch.setattr(indoor_comparison, "RadioSLAM", unexpected_online_solver)
    data = load_indoor(indoor)
    config = indoor_config(data, filter_name="ba")
    rows = indoor_comparison._track((tmp_path / "ba", config, 91, data.scans))
    assert [r["frame_id"] for r in rows] == [0, 1, 2]
    assert all(r["method"] == "ba" and r["ess"] is None for r in rows)
    np.testing.assert_allclose([rows[0]["x_m"], rows[0]["y_m"]], config.initial_mean[:2])


def test_planar_assignment_and_motion_jacobian():
    pytest.importorskip("gtsam")
    from radio_slam.isam2.association import Match, associate
    from radio_slam.isam2.factors import motion_model

    edges = [
        Match(1, 1, "SP", 8),
        Match(1, 2, "SP", 7),
        Match(2, 1, "SP", 6),
        Match(3, 1, "SP", 2),
    ]
    assert associate(edges, dense=True) == associate(edges) == {1: edges[2], 2: edges[1]}
    state = np.array([5, -2, 0, 0.4, 0])
    controls = (1.5, 0.3, -0.4, 0, 0.8)
    _, jac = motion_model(state, controls)
    step = np.eye(5)[3] * 1e-6
    numerical = (move(state + step, *controls) - move(state - step, *controls)) / (2e-6)
    np.testing.assert_allclose(numerical, jac[:, 3], atol=1e-9)


def test_expanded_inputs_and_paired_comparison(indoor, tmp_path):
    with pytest.raises(ValueError, match="require indoor_radio_paths_v2"):
        load_indoor(indoor, paths="expanded")
    meta = json.loads((indoor / "DATASET.json").read_text())
    meta["format"] = "indoor_radio_paths_v2"
    write_json(indoor / "DATASET.json", meta)
    mapping = list(csv.DictReader((indoor / "mapping.csv").read_text().splitlines()))
    for r in mapping:
        path = indoor / f"extra_{r['frame_index']}.npz"
        np.savez(
            path,
            path_length_m=[11.0, 37.0],
            tx_azimuth_rad=[0.1, 0.2],
            rx_azimuth_rad=[0.3, 0.4],
            additional_path_row=[0, -1],
        )
        r.update(
            additional_file=path.name,
            additional_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            additional_rows=2,
            additional_paths=1,
        )
    write_csv(indoor / "mapping.csv", mapping)
    expanded = load_indoor(indoor, paths="expanded")
    canonical = load_indoor(indoor)
    assert [len(s.measurements) for s in expanded.scans] == [3, 1, 3]
    for e, c in zip(expanded.scans, canonical.scans, strict=True):
        np.testing.assert_array_equal(e.measurements[:-1], c.measurements)
        assert e.measurements[-1, 0] == 11
        assert (
            e.speed == c.speed
            and e.turn_rate == c.turn_rate
            and e.lateral_speed == c.lateral_speed
        )
    raw = load_indoor(indoor, paths="all")
    np.testing.assert_array_equal(raw.scans[0].measurements[:, 0], [9, 50, 6, 11, 37])
    pytest.importorskip("gtsam")
    out = tmp_path / "paired"
    main(
        [
            "indoor",
            "--paths",
            "paired",
            "--data",
            str(indoor),
            "--output",
            str(out),
            "--particles",
            "6",
        ]
    )
    assert (out / "index.html").is_file()
    impact = list(csv.DictReader((out / "peak-impact.csv").read_text().splitlines()))
    assert len(impact) == 3 * len(INDOOR_METHODS)
    assert [r["method"] for r in impact if r["frame_id"] == "0"] == list(INDOOR_METHODS)
    for row in impact:
        assert row["extra_peaks"] == "1"
        assert float(row["change_xy_m"]) == pytest.approx(
            float(row["expanded_xy_m"]) - float(row["original_xy_m"])
        )
    for name in INDOOR_METHODS:
        assert read_config(out / "expanded" / name / "config.json") == read_config(
            out / "canonical" / name / "config.json"
        )
    (indoor / "extra_1.npz").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        load_indoor(indoor, paths="expanded")


def test_legacy_planar_config_removes_only_fixed_height(indoor):
    cfg = indoor_config(load_indoor(indoor))
    settings = asdict(cfg)
    for k in ("base_station", "initial_mean", "initial_std", "process_std"):
        values = list(settings[k])
        values.insert(2, 1.65 if k in ("base_station", "initial_mean") else 0.0)
        settings[k] = values
    path = indoor / "legacy.json"
    write_json(path, dict(config=settings, filter_seed=7))
    assert read_config(path) == (cfg, 7)
    settings["initial_std"][2] = 0.1
    write_json(path, dict(config=settings, filter_seed=7))
    with pytest.raises(ValueError, match="fixed common height"):
        read_config(path)


@pytest.mark.parametrize(
    "name", ["ieee-p99", "ieee-p99.9", "ieee-p99.99", "iq-strongest", "iq-peaks"]
)
def test_path_table_angles_and_identity(indoor, name):
    path = indoor / "path_sets" / f"{name}.csv"
    path.parent.mkdir()
    rows = [
        dict(
            frame_index=i,
            position=i + 1,
            row=0,
            tx_azimuth_deg=20.0,
            rx_azimuth_deg=-215.0,
            path_length_m=6.0 + i,
            ieee_p999_index=42,
        )
        for i in [2, 0, 1]
    ]

    def save():
        write_csv(path, rows)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        (indoor / "SHA256SUMS").write_text(f"{digest}  path_sets/{name}.csv\n")

    save()
    data = load_indoor(indoor, paths=name)
    for i, scan in enumerate(data.scans):
        assert scan.planar
        np.testing.assert_allclose(
            scan.measurements, [[6.0 + i, np.deg2rad(-70), np.deg2rad(145)]]
        )
    with path.open("a") as f:
        f.write("changed")
    with pytest.raises(ValueError, match="SHA-256"):
        load_indoor(indoor, paths=name)
    rows.pop()
    save()
    with pytest.raises(ValueError, match="Missing path rows"):
        load_indoor(indoor, paths=name)
    rows.append(rows[0])
    save()
    with pytest.raises(ValueError, match="duplicate path"):
        load_indoor(indoor, paths=name)


@pytest.mark.parametrize("kind,point", [("BS", None), ("SP", [3.0, -4.0]), ("VA", [6.0, -7.0])])
def test_native_planar_radio_jacobians(kind, point):
    pytest.importorskip("gtsam")
    from radio_slam.isam2.factors import radio_model
    from radio_slam.shared.geometry import inverse

    bs = np.array([0.0, 0.0])
    ue = np.array([1.0, 1.0, 0.3, 1.2])
    if point is not None:
        point = np.array(point)
    z, receiver, landmark = radio_model(kind, point, ue, bs)
    assert z.shape == (3,) and receiver.shape == (3, 4) and landmark.shape == (3, 2)
    for k, delta in enumerate(np.eye(4) * 1e-5):
        d = residual(
            measurement(kind, point, ue + delta, bs), measurement(kind, point, ue - delta, bs)
        )
        np.testing.assert_allclose(receiver[:, k], d / 2e-5, atol=1e-8)
    if point is not None:
        xy, valid = inverse(kind, z, ue, bs)
        assert valid
        np.testing.assert_allclose(xy, point)
        for k, delta in enumerate(np.eye(2) * 1e-5):
            d = residual(
                measurement(kind, point + delta, ue, bs),
                measurement(kind, point - delta, ue, bs),
            )
            np.testing.assert_allclose(landmark[:, k], d / 2e-5, atol=1e-8)


def test_compare_path_tables_and_combined_run(indoor, tmp_path):
    pytest.importorskip("gtsam")
    from radio_slam.experiments.indoor import PATH_TABLES, TABLE_RUNS

    folder = indoor / "path_sets"
    folder.mkdir()
    manifest = []
    for n, name in enumerate(PATH_TABLES):
        path = folder / f"{name}.csv"
        write_csv(
            path,
            [
                dict(
                    frame_index=i,
                    position=i + 1,
                    row=0,
                    tx_azimuth_deg=20.0,
                    rx_azimuth_deg=45.0,
                    path_length_m=6.0 + i + n,
                )
                for i in range(3)
            ],
        )
        manifest.append(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  path_sets/{path.name}"
        )
    (indoor / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    out = tmp_path / "tables"
    main(
        [
            "indoor",
            "--paths",
            "tables",
            "--data",
            str(indoor),
            "--output",
            str(out),
            "--particles",
            "6",
        ]
    )
    rows = list(csv.DictReader((out / "summary.csv").read_text().splitlines()))
    assert {(r["paths"], r["method"]) for r in rows} == {
        (k, m) for k in TABLE_RUNS for m in INDOOR_METHODS
    }
    assert not (out / "peak-impact.csv").exists()
    assert (out / "index.html").is_file()
    for n, k in enumerate(PATH_TABLES):
        assert next(read_scans(out / k / "scans.jsonl")).measurements[0, 0] == 6.0 + n
    # The fixture has a 2 m gap. No path is replaced in this case.
    combined = out / "combined"
    together = next(read_scans(combined / "scans.jsonl"))
    np.testing.assert_array_equal(together.measurements[:, 0], [7, 9])
    assert (combined / "combination.csv").is_file()
    metadata = json.loads((combined / "inputs.json").read_text())
    assert metadata["measurements"] == 6
    assert {
        k for k in metadata["sha256"] if k.endswith(".csv") and k.startswith("path_sets/")
    } == {"path_sets/ieee-p99.csv", "path_sets/iq-strongest.csv"}


def test_indoor_plot_aligns_seven_methods_from_all_sources(tmp_path):
    import runpy
    from pathlib import Path

    pytest.importorskip("matplotlib")
    plotting = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "plot_indoor.py"))
    for source in ("canonical", "expanded", "tables/combined"):
        folder = tmp_path / source
        folder.mkdir(parents=True)
        write_json(folder / "config.json", {"filter_seed": 123})
        rows = [
            dict(method=name, frame_id=i, position=i + 1, paths=3, position_error_m=i / 10)
            for name in reversed(INDOOR_METHODS)
            for i in [3, 0, 1]
        ]
        write_csv(folder / "frame-results.csv", rows)
        frames, _, _, _, errors = plotting["read_run"](folder)
        assert frames == [0, 1, 3]
        assert set(errors) == set(INDOOR_METHODS)
        np.testing.assert_allclose(errors["ba"], [0, 0.1, 0.3])
    plotting["plot"](tmp_path)
    assert (tmp_path / "comparison.png").read_bytes().startswith(b"\x89PNG")


def test_combined_replaces_only_the_closest_wrapped_match(indoor):
    folder = indoor / "path_sets"
    folder.mkdir()
    manifest = []
    for name, measurements in [
        ("ieee-p99", [(5.1, 23, 179), (5.0, 20, -179), (5.3, 35, -180)]),
        ("iq-strongest", [(5.3, 20, 180)]),
    ]:
        path = folder / f"{name}.csv"
        write_csv(
            path,
            [
                dict(
                    frame_index=i,
                    position=i + 1,
                    row=j,
                    path_length_m=length,
                    tx_azimuth_deg=departure,
                    rx_azimuth_deg=arrival,
                )
                for i in [2, 0, 1]
                for j, (length, departure, arrival) in enumerate(measurements)
            ],
        )
        manifest.append(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  path_sets/{path.name}"
        )
    (indoor / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    combined = load_indoor(indoor, paths="combined")
    ieee = load_indoor(indoor, paths="ieee-p99")
    matlab = load_indoor(indoor, paths="iq-strongest")
    for i, scan in enumerate(combined.scans):
        assert combined.combination[i]["matched_ieee_row"] == 1
        assert combined.combination[i]["retained_ieee_paths"] == 2
        assert combined.combination[i]["rx_delta_deg"] == pytest.approx(-1)
        expected = ieee.scans[i].measurements.copy()
        expected[1] = matlab.scans[i].measurements[0]
        np.testing.assert_allclose(scan.measurements, expected)
        assert scan_record(scan) == scan_record(replace(ieee.scans[i], measurements=expected))


def test_indoor_plot_preserves_seed_alignment_and_scores_each_signal_run(tmp_path, monkeypatch):
    import runpy
    from pathlib import Path

    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    root = Path(__file__).parents[1]
    plotter = runpy.run_path(str(root / "scripts" / "plot_indoor.py"))
    for source in ("canonical", "expanded"):
        folder = tmp_path / source
        folder.mkdir()
        write_json(folder / "config.json", {"filter_seed": 123})
        write_csv(
            folder / "frame-results.csv",
            [
                dict(method=name, frame_id=i, position=i + 1, paths=4, position_error_m=0.1)
                for name in INDOOR_METHODS
                for i in [3, 0]
            ],
        )
    rows = [
        dict(mode=mode, seed=seed, frame_id=i, position=i + 1, position_error_m=e)
        for mode in ("radio", "survey", "radio-pa", "survey-pa")
        for seed in (124, 123)
        for i, e in [(3, 0.4 if seed == 123 else 0.0), (0, 0.0)]
    ]
    write_csv(tmp_path / "frames.csv", rows)
    figs = []
    monkeypatch.setattr(Figure, "savefig", lambda self, path: figs.append(self))
    plotter["plot"](tmp_path, direct=tmp_path)
    panel = figs[0].axes[7]
    assert "Direct-SLAM" in panel.get_title(loc="left")
    assert len(panel.lines) == 2
    for line in panel.lines:
        np.testing.assert_array_equal(line.get_xdata(), [0, 3])
        np.testing.assert_allclose(line.get_ydata(), [0.0, 0.4])
    labels = [t.get_text() for t in figs[0].axes[-1].texts]
    assert labels.count("0.283") == 4 and labels.count("0.141") == 4
    with pytest.raises(ValueError, match="seed"):
        plotter["read_direct"](tmp_path, [0, 3], [1, 4], 125)
    with pytest.raises(ValueError, match="positions"):
        plotter["read_direct"](tmp_path, [0, 3], [1, 2], 123)
    write_csv(tmp_path / "frames.csv", [*rows, rows[0]])
    with pytest.raises(ValueError, match="duplicate"):
        plotter["plot"](tmp_path, direct=tmp_path)
