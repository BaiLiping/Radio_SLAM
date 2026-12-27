"""Audit particle support on the 10 fixed OFDM replays, separately from the benchmark.

The simulated association is used only after the step to examine the support
of the measurement likelihood on that step's predictive particles.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from time import perf_counter

import numpy as np
from bayesian_filter.association import mahalanobis_squared
from scipy.special import softmax

from radio_slam.experiments.simulation import score
from radio_slam.shared.geometry import measurement, residual

from .environment import BASE, DATA, load_trial
from .readout import merge_report
from .run import RBP, particle_model, settings
from .summarize import save_csv

FIELDS = [
    "trial",
    "step",
    "ess",
    "largest_weight",
    "distinct_parents",
    "position_error_m",
    "posterior_xy_std_m",
    "va_gospa_m",
    "sp_gospa_m",
    "mean_histories",
    "direct_detected",
    "direct_range_std_m",
    "predicted_range_std_m",
    "direct_gate_count",
    "direct_only_ess",
    "direct_only_ess_4R",
    "direct_only_ess_16R",
    "true_direct_nis",
]


def direct_indices(i, scans, truth):
    """Recover the LOS row solely for diagnostic scoring. No labels go into step()."""
    _, sensor, _, order, _, _ = (
        np.random.default_rng(s) for s in np.random.SeedSequence(BASE + i).spawn(6)
    )
    for scan in scans:
        pose = truth.states[scan.frame_id]
        visible = 5 + int(
            (np.linalg.norm(truth.landmarks["SP"] - pose[:3], axis=1) <= 50).sum()
        )
        detected = sensor.random(visible) < 0.9
        sensor.normal(size=(detected.sum(), 5))
        perm = order.permutation(len(scan.measurements))
        yield int(np.argmin(perm)) if detected[0] else None


def diagnose(job):
    i, mode = job
    cfg = settings("joint")
    scans, truth = load_trial(i)
    if mode == "guided":
        cfg = replace(cfg, initial_candidates=8, motion_candidates=8)
    elif mode == "4R":
        # Identical observations, changing only the reported uncertainty.
        scans = [replace(s, covariance=4 * s.covariance) for s in scans]
    elif mode != "baseline":
        raise ValueError(mode)
    model = particle_model(cfg, "rbp", "joint", 7100 + i)
    rows = []
    estimates = []
    for scan in scans:
        e = model.step(scan)
        estimates.append(e)
    errors = score([merge_report(e) for e in estimates], truth)
    if mode == "baseline":
        with np.load(DATA / "waveform_rbp.npz") as f:
            saved = f[RBP][i - 1]
        np.testing.assert_allclose([e.mean for e in estimates], saved[:, :5], atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            [e.effective_particles for e in estimates], saved[:, 13], atol=1e-7
        )
    for scan, e, row, j in zip(
        scans, estimates, errors, direct_indices(i, scans, truth), strict=True
    ):
        info = [""] * 7
        if mode == "baseline" and j is not None:
            R = scan.covariance[j]
            z = scan.measurements[j]
            predictions = measurement("BS", None, e.particles, cfg.base_station)
            delta = residual(z, predictions)
            d2 = mahalanobis_squared(delta, R)
            # Equal-weight, known-association, LOS-only hypothetical likelihoods.
            # No map terms, gate, clutter or prior weights in the ESS calculation.
            ess = []
            for scale in (1, 4, 16):
                w = softmax(-0.5 * d2 / scale)
                ess.append(1 / (w @ w))
            h = measurement("BS", None, truth.states[scan.frame_id], cfg.base_station)
            info = [
                np.sqrt(R[0, 0]),
                np.std(predictions[:, 0]),
                np.count_nonzero(d2 <= cfg.gate),
                *ess,
                float(mahalanobis_squared(residual(z, h), R)),
            ]
        ancestors = len(np.unique(e.ancestors)) if e.ancestors is not None else cfg.particles
        rows.append(
            [
                i,
                scan.frame_id,
                e.effective_particles,
                e.weights.max(),
                ancestors,
                row["position_m"],
                np.sqrt(np.trace(e.covariance[:2, :2])),
                row["va_gospa_m"],
                row["sp_gospa_m"],
                np.mean(e.hypothesis_counts),
                int(j is not None),
                *info,
            ]
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["baseline", "4R", "guided"],
        choices=["baseline", "4R", "guided"],
    )
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        for mode in args.modes:
            t = perf_counter()
            results = []
            for records in pool.map(diagnose, [(i, mode) for i in range(1, 11)]):
                results.extend(records)
                print(mode, len(results), round(perf_counter() - t, 1), flush=True)
            save_csv(DATA / f"particle_{mode}.csv", FIELDS, results)
