"""Validate the saved runs and regenerate the measurements cited in the README."""

import csv
from itertools import combinations

import numpy as np
from scipy.stats import t as student

from .graph_trials import BA_STATS, GRAPH_COLUMNS
from .graph_trials import METHODS as GRAPH
from .run import CAP10, COLUMNS, EK, GNN, OUTPUT, PARTICLE, RBP, ROOT
from .scenario import STEPS

METHODS = (*EK, RBP, GNN, CAP10)
LABELS = dict(
    zip(
        METHODS,
        (
            "EK-PMB γ=10",
            "EK-PMB γ=1",
            "EK-PMBM γ=10",
            "RBP-PMBM (20)",
            "GNN-PMB (1)",
            "RBP-PMBM (10)",
        ),
        strict=True,
    )
)
LABELS.update({"isam2": "iSAM2 online", "ba": "Standalone BA (offline)"})
WORKLOADS = {
    "joint": (*PARTICLE, "ek"),
    "isolated": (*PARTICLE, "ek"),
    "fixed": ("rbp", "ek"),
    "source": ("rbp",),
    "literal": ("replay",),
    "matlab": ("replay",),
}
TABLE_II = {EK[0]: 14.4, EK[1]: 12.3, EK[2]: 41.9, RBP: 71865.9}


def save_csv(file, header, rows):
    with file.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            assert len(row) == len(header)
            writer.writerow(
                round(float(x), 9) if isinstance(x, (float, np.floating)) else x for x in row
            )


def reference():
    folder = ROOT / "reference"
    with (folder / "paper_rmse.csv").open() as f:
        bars = {row[0]: np.array(row[1:], float) for row in list(csv.reader(f))[1:]}
    with (folder / "paper_curves.csv").open() as f:
        points = list(csv.reader(f))[1:]
    curves = {}
    for m in TABLE_II:
        rows = [r for r in points if r[0] == m]
        assert [int(r[1]) for r in rows] == list(range(1, STEPS + 1))
        curves[m] = np.array([r[2:] for r in rows], float)
    return bars, curves


def read_results(workloads=WORKLOADS, directory=OUTPUT):
    results = {}
    identities = {}
    for setup, families in workloads.items():
        results[setup] = {}
        for family in families:
            graph = family in GRAPH
            count = 1000 if family == "ek" or graph else 10
            filename = f"{family}.npz" if graph else f"{setup}_{family}.npz"
            with np.load(directory / filename) as f:
                assert tuple(f["columns"]) == (GRAPH_COLUMNS if graph else COLUMNS)
                assert np.array_equal(f["seeds"], np.arange(count) + 529032)
                if not graph and family != "replay":
                    assert f["scenario"].item() == setup
                assert len(set(f["inputs"])) == count
                for i, key in enumerate(f["inputs"]):
                    k = ("isolated" if setup == "literal" else setup, i)
                    assert identities.setdefault(k, key) == key
                if graph:
                    assert setup == "waveform" and not f["particle_prior"].item()
                    assert f["method"].item() == family
                    assert f["association"].item() == "GNN"
                    assert f["backend"].item() == (
                        "GTSAM iSAM2"
                        if family == "isam2"
                        else "GTSAM LevenbergMarquardtOptimizer"
                    )
                    x = f["estimates"]
                    assert x.shape == (count, STEPS, len(GRAPH_COLUMNS))
                    assert (
                        np.isfinite(x).all()
                        and (x[:, :, 5:] >= 0).all()
                        and (x[:, :, 2] == 0).all()
                    )
                    if family == "ba":
                        costs = f["stats"]
                        assert tuple(f["stats_columns"]) == BA_STATS
                        assert (
                            costs.shape == (count, len(BA_STATS)) and np.isfinite(costs).all()
                        )
                        assert (costs[:, 1] <= costs[:, 0] + 1e-8).all()
                    results[setup][family] = x
                    continue
                names = EK if family == "ek" else (PARTICLE.get(family, RBP),)
                for m in names:
                    x = f["values" if family == "replay" else m]
                    assert x.shape == (count, STEPS, len(COLUMNS)) and np.isfinite(x).all()
                    assert np.all(x[:, :, 5:] >= 0) and np.all(x[:, :, 2] == 0)
                    assert np.all(x[:, :, 12] >= 1) and np.all(x[:, :, 15] > 0)
                    if m in (GNN, EK[1]):
                        assert np.all(x[:, :, 12] == 1)
                    if m in PARTICLE.values():
                        assert np.all((x[:, :, 13] >= 1 - 1e-8) & (x[:, :, 13] <= 2000 + 1e-8))
                    else:
                        assert (x[:, :, 12] <= 10).all() and (x[:, :, 13] == 0).all()
                    results[setup][m] = x
    return results


def per_trial(x):
    return np.sqrt(np.mean(np.square(x[:, :, 5:8]), axis=1))


def paired(x, y):
    delta = per_trial(x)[:, 0] - per_trial(y)[:, 0]
    half = student.ppf(0.975, len(delta) - 1) * np.std(delta, ddof=1) / np.sqrt(len(delta))
    return [
        delta.mean(),
        delta.mean() - half,
        delta.mean() + half,
        np.median(abs(delta)),
        np.count_nonzero(abs(delta) > 0.01),
    ]


def collect(workloads=WORKLOADS, directory=OUTPUT):
    results = read_results(workloads, directory)
    bars, curves = reference()
    summary, steps, trials, comparisons = [], [], [], []
    for name, runs in results.items():
        for m, x in runs.items():
            pos = per_trial(x)
            means = x.mean(0)
            se = pos.std(0, ddof=1) / np.sqrt(len(x))
            group = [name, m, len(x)]
            pub = (
                [*bars[m], *curves[m][-1, :2]]
                if m in TABLE_II and name in ("joint", "waveform")
                else [""] * 5
            )
            summary.append(
                [
                    *group,
                    *pos.mean(0),
                    *se,
                    np.median(pos[:, 0]),
                    np.count_nonzero(pos[:, 0] > 1),
                    *means[-1, 8:12],
                    np.sum((x[:, -1, 10:12] == 4).all(1)),
                    means[:, 12].mean() if m not in GRAPH else "",
                    np.median(x[:, :, 13]) if m in PARTICLE.values() else "",
                    means[:, 15].mean() if m not in GRAPH else "",
                    *pub,
                ]
            )
            for i, v in enumerate(pos):
                trials.append(
                    [
                        name,
                        m,
                        529032 + i,
                        *v,
                        *x[i, -1, 8:12],
                        x[i, :, 12].mean() if m not in GRAPH else "",
                        np.median(x[i, :, 13]) if m in PARTICLE.values() else "",
                        x[i, :, 15].mean() if m not in GRAPH else "",
                    ]
                )
            for k, row in enumerate(means, 1):
                extra = ("", "") if m in GRAPH else (row[12], row[15])
                steps.append([*group, k, *row[5:12], *extra])
            print(
                name,
                m,
                "position/heading/bias",
                np.round(pos.mean(0), 5),
                "VA/SP at 40",
                np.round(means[-1, 8:10], 4),
            )
        for group in (EK, (GNN, CAP10, RBP), GRAPH):
            for a, b in combinations(group, 2):
                if a in runs and b in runs:
                    comparisons.append([name, a, b, len(runs[a]), *paired(runs[a], runs[b])])
    err = ["position_rmse_m", "heading_rmse_deg", "clock_rmse_m"]
    mapping = ["va_gospa_m", "sp_gospa_m", "va_count", "sp_count"]
    keys = ["scenario", "method", "trials"]
    save_csv(
        directory / "summary.csv",
        [
            *keys,
            *err,
            *["sem_" + k for k in err],
            "median_position_rmse_m",
            "trials_above_1m",
            *["step40_" + k for k in mapping],
            "trials_final_counts_both_four",
            "mean_hypotheses",
            "median_ess",
            "mean_batch_step_ms",
            *["paper_" + k for k in err + ["step40_va_gospa_m", "step40_sp_gospa_m"]],
        ],
        summary,
    )
    save_csv(
        directory / "trials.csv",
        [
            "scenario",
            "method",
            "seed",
            *err,
            *["step40_" + k for k in mapping],
            "mean_hypotheses",
            "median_ess",
            "mean_batch_step_ms",
        ],
        trials,
    )
    save_csv(
        directory / "curves.csv",
        [
            *keys,
            "step",
            "position_mae_m",
            "heading_mae_deg",
            "clock_mae_m",
            *mapping,
            "mean_hypotheses",
            "mean_batch_step_ms",
        ],
        steps,
    )
    save_csv(
        directory / "paired.csv",
        [
            "scenario",
            "first",
            "second",
            "pairs",
            "mean_delta_m",
            "ci95_low_m",
            "ci95_high_m",
            "median_absolute_delta_m",
            "pairs_over_1cm",
        ],
        comparisons,
    )
    return results


def serial(directory=OUTPUT):
    rows = []
    with (directory / "serial_steps.csv").open() as f:
        items = list(csv.DictReader(f))
    for m in METHODS:
        selected = [a for a in items if a["method"] == m]
        n = 3 if m in EK else 1
        assert [(int(a["repeat"]), int(a["step"])) for a in selected] == [
            (i + 1, j + 1) for i in range(n) for j in range(STEPS)
        ]
        x = np.array(
            [[a[k] for k in ["engine_ms", "merge_ms", "step_ms"]] for a in selected], float
        )
        np.testing.assert_allclose(x[:, 0] + x[:, 1], x[:, 2])
        rows.append(
            [
                m,
                n,
                *x.mean(0),
                np.median(x[:, 2]),
                np.percentile(x[:, 2], 95),
                (x[:, 2] > 0.5e3).sum(),
                TABLE_II.get(m, ""),
            ]
        )
    save_csv(
        directory / "timing.csv",
        [
            "method",
            "repeats",
            "engine_ms",
            "merge_ms",
            "total_ms",
            "median_ms",
            "p95_ms",
            "steps_over_500_ms",
            "paper_ms",
        ],
        rows,
    )
    return {r[0]: r[4] for r in rows}


if __name__ == "__main__":
    collect()
    if (OUTPUT / "serial_steps.csv").is_file():
        print("Serial step time (ms)", serial())
