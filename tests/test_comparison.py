"""Frame comparisons use paired trials, each with a common clock and observations."""

import numpy as np
import pytest

from radio_slam.experiments.comparison import (
    BA,
    CASES,
    ERRORS,
    FILTERS,
    comparison_table,
    run_lap,
    summarize,
)
from radio_slam.experiments.simulation import demo_config


@pytest.fixture(scope="module")
def laps():
    config = demo_config(
        particles=5, initial_candidates=3, motion_candidates=2, bp_landmark_particles=7
    )
    return [run_lap((s, s + 1000), frames=3, config=config) for s in (300, 301)]


def test_frame_metrics_pair_equal_times_and_average_squares_only_within_one_frame(laps):
    first, second = laps
    summary = summarize([*reversed(first), *second])
    methods = len(CASES)
    assert len(summary) == 3 * methods
    for i, row in enumerate(summary):
        assert (row["frame_id"], row["time_s"], row["case"], row["trials"]) == (
            1 + i // methods,
            (1 + i // methods) * 0.5,
            CASES[i % methods],
            2,
        )
        for field, dest in ERRORS.items():
            assert row[dest] == pytest.approx(
                np.hypot(first[i][field], second[i][field]) / np.sqrt(2)
            )
        assert row["both_counts_correct"] == sum(
            x["va"] == x["sp"] == 4 for x in (first[i], second[i])
        )
        assert row["height_rms_std_m"] > 0
        if row["case"] in ("isam2", BA):
            assert row["mean_ess"] is first[i]["ess"] is second[i]["ess"] is None
        else:
            assert row["mean_ess"] == pytest.approx((first[i]["ess"] + second[i]["ess"]) / 2)


def test_comparison_rejects_misaligned_or_missing_observations(laps):
    a, b = laps
    with pytest.raises(ValueError, match="Inconsistent time"):
        summarize([*a, dict(b[0], time_s=0), *b[1:]])
    with pytest.raises(ValueError, match="Missing trials"):
        summarize([*a, *b[:-1]])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([*a, *b, b[0]])
    with pytest.raises(ValueError, match="Unknown filter"):
        summarize([dict(a[0], case="motion")])
    with pytest.raises(ValueError, match="No frame"):
        summarize([])


def test_table_preserves_source_frame_and_rounded_ties(laps):
    rows = [
        dict(r, frame_id=27, time_s=13.5, position_error_m=x)
        for r, x in zip(
            laps[0][: len(CASES)],
            [1.1231, 1.1233, 1.124, 1.8, 2.0, 1.9, 0.1][: len(CASES)],
            strict=True,
        )
    ]
    assert comparison_table(rows, "position_error_m").splitlines()[-1] == (
        "| 27 | 13.5 | **1.123** | **1.123** | 1.124 | 1.800 | 2.000 |"
        + (" 1.900 | 0.100 |" if "isam2" in FILTERS else "")
    )


def test_batch_case_matches_an_independent_solve_without_online_filters(monkeypatch):
    from dataclasses import replace

    pytest.importorskip("gtsam")
    from radio_slam import BundleAdjustment
    from radio_slam.experiments import comparison
    from radio_slam.experiments.simulation import simulate

    assert BA == "ba" and BA not in FILTERS
    assert CASES == (*FILTERS, BA)

    def unexpected_online_solver(*args, **kwargs):
        pytest.fail("The offline method must run independently of every online filter")

    monkeypatch.setattr(comparison, "FILTERS", ())
    monkeypatch.setattr(comparison, "RadioSLAM", unexpected_online_solver)
    rows = run_lap((7, 123), frames=8)
    config = demo_config()
    scans, _ = simulate(config, seed=7, frames=8)
    standalone = BundleAdjustment(replace(config, filter_name=BA)).solve(scans)
    assert len(rows) == len(standalone) == 8
    for row, estimate in zip(rows, standalone, strict=True):
        assert row["case"] == BA
        assert row["frame_id"] == estimate.frame_id
        assert row["time_s"] == estimate.time_s
        assert row["ess"] is None
        np.testing.assert_allclose(
            [row[k] for k in ("x_m", "y_m", "z_m", "heading_rad", "clock_bias_m")],
            estimate.mean,
        )
        assert row["height_std_m"] == pytest.approx(np.sqrt(estimate.covariance[2, 2]))
        if row["frame_id"] < 3:
            assert row["va"] == row["sp"] == 0


def test_comparison_omits_both_graph_methods_without_gtsam(tmp_path, monkeypatch):
    import sys

    from radio_slam.experiments import comparison
    from radio_slam.model import PARTICLE_FILTERS

    monkeypatch.setitem(sys.modules, "gtsam", None)
    monkeypatch.setattr(comparison, "FILTERS", PARTICLE_FILTERS)
    monkeypatch.setattr(comparison, "CASES", PARTICLE_FILTERS)
    config = demo_config(
        particles=5, initial_candidates=3, motion_candidates=2, bp_landmark_particles=7
    )
    demo = run_lap((7, 123), frames=2, config=config)
    summary = summarize(run_lap((300, 1300), frames=2, config=config))
    assert {r["case"] for r in summary} == set(PARTICLE_FILTERS)
    comparison.write_report(tmp_path, summary, demo, 300, 1)
    report = (tmp_path / "frame-results.md").read_text()
    assert "5 online filters" in report
    assert "iSAM2" not in report and "BA (offline)" not in report
    assert "bundle adjustment" not in report.lower()


def test_particle_only_figure_omits_both_graph_methods(tmp_path, monkeypatch, laps):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from radio_slam.experiments import comparison
    from radio_slam.model import PARTICLE_FILTERS

    monkeypatch.setattr(comparison, "FILTERS", PARTICLE_FILTERS)
    monkeypatch.setattr(comparison, "CASES", PARTICLE_FILTERS)
    rows = [r for r in laps[0] if r["case"] in PARTICLE_FILTERS]
    labels = []

    def collect_labels(fig, path):
        labels.extend(t.get_text() for t in fig.texts)
        labels.extend(t.get_text() for t in fig.legends[0].get_texts())

    monkeypatch.setattr(Figure, "savefig", collect_labels)
    comparison.plot_comparison(tmp_path / "frame-results.png", summarize(rows))
    assert "5 online filters" in " ".join(labels)
    assert "iSAM2" not in labels and "BA (offline)" not in labels
    assert "bundle adjustment" not in " ".join(labels).lower()


def test_compare_command_writes_separate_demo_and_paired_results(tmp_path, monkeypatch):
    import csv
    from concurrent.futures import ThreadPoolExecutor

    from radio_slam.__main__ import main
    from radio_slam.experiments import comparison

    pytest.importorskip("matplotlib")
    # Keep the CLI test short while evaluating every installed backend.
    cfg = demo_config(
        particles=5, initial_candidates=3, motion_candidates=2, bp_landmark_particles=7
    )
    monkeypatch.setattr(comparison, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(
        comparison, "run_lap", lambda seeds: run_lap(seeds, config=cfg, frames=3)
    )
    args = [
        "compare",
        "--trials",
        "2",
        "--jobs",
        "2",
        "--first-seed",
        "500",
        "--output",
        str(tmp_path),
    ]
    main(args)

    def read_rows(file):
        with (tmp_path / file).open() as stream:
            return list(csv.DictReader(stream))

    demo = read_rows("demo-frames.csv")
    raw = read_rows("trial-frames.csv")
    summary = read_rows("frame-results.csv")
    assert len(demo) == len(summary) == 3 * len(CASES) and len(raw) == 6 * len(CASES)
    assert {r["case"] for r in raw} == set(CASES)
    assert all(float(r["height_std_m"]) > 0 for r in raw)
    assert {r["seed"] for r in demo} == {"7"}
    assert {r["seed"] for r in raw} == {"500", "501"}
    assert all(r["trials"] == "2" for r in summary)
    assert (tmp_path / "frame-results.png").read_bytes().startswith(b"\x89PNG")
    report = (tmp_path / "frame-results.md").read_text()
    assert "500–501" in report and report.count("| Frame | Time (s) |") == 8
    assert "Height RMSE" in report
    assert ("BA (offline)" in report) == ("isam2" in FILTERS)
    assert ("| iSAM2 | BA (offline) |" in report) == ("isam2" in FILTERS)
    with pytest.raises(SystemExit):
        main(args)
    assert read_rows("frame-results.csv") == summary
