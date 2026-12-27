"""Frame comparisons use paired trials, each with a common clock and observations."""

import numpy as np
import pytest

from radio_slam.experiments.comparison import (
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
    methods = len(FILTERS)
    assert len(summary) == 3 * methods
    for i, row in enumerate(summary):
        assert (row["frame_id"], row["time_s"], row["case"], row["trials"]) == (
            1 + i // methods,
            (1 + i // methods) * 0.5,
            FILTERS[i % methods],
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
        if row["case"] == "isam2":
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
            laps[0][: len(FILTERS)],
            (1.1231, 1.1233, 1.124, 1.8, 2.0, 1.9)[: len(FILTERS)],
            strict=True,
        )
    ]
    assert comparison_table(rows, "position_error_m").splitlines()[-1] == (
        "| 27 | 13.5 | **1.123** | **1.123** | 1.124 | 1.800 | 2.000 |"
        + (" 1.900 |" if "isam2" in FILTERS else "")
    )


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
    assert len(demo) == len(summary) == 3 * len(FILTERS) and len(raw) == 6 * len(FILTERS)
    assert {r["case"] for r in raw} == set(FILTERS)
    assert all(float(r["height_std_m"]) > 0 for r in raw)
    assert {r["seed"] for r in demo} == {"7"}
    assert {r["seed"] for r in raw} == {"500", "501"}
    assert all(r["trials"] == "2" for r in summary)
    assert (tmp_path / "frame-results.png").read_bytes().startswith(b"\x89PNG")
    report = (tmp_path / "frame-results.md").read_text()
    assert "500–501" in report and report.count("| Frame | Time (s) |") == 8
    assert "Height RMSE" in report
    with pytest.raises(SystemExit):
        main(args)
    assert read_rows("frame-results.csv") == summary
