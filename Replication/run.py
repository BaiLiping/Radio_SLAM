"""Reproduce the 40-step comparison using the installed Radio_SLAM and RFS_Filters."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from radio_slam import RadioSLAM
from radio_slam.experiments.simulation import score

from .readout import merge_report
from .scenario import SCENARIOS, STEPS, config, simulate

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
RBP = "RBP-PMBM"
GNN = "GNN-PMB"
CAP10 = "RBP-PMBM-10"
PARTICLE = {"rbp": RBP, "gnn": GNN, "cap10": CAP10}
EK = ("EK-PMB-10", "EK-PMB-1", "EK-PMBM-10")
COLUMNS = (
    "x_m",
    "y_m",
    "z_m",
    "heading_rad",
    "bias_m",
    "position_error_m",
    "heading_error_deg",
    "bias_error_m",
    "va_gospa_m",
    "sp_gospa_m",
    "va_count",
    "sp_count",
    "hypotheses",
    "effective_particles",
    "paths",
    "step_ms",
)


def settings(scenario):
    # The joint run applies the printed PPP weights. The public engine's
    # prior shape is a normalized Gaussian, which differs from Ge's uniform U.
    cfg = config("pmbm", scenario=scenario)
    if scenario == "joint":
        cfg = replace(cfg, initial_mass=(1.5e-5, 1.5e-5), extraction_threshold=1e-4)
    return replace(
        cfg,
        survival_probability=1.0,
        birth_mass=(0.0, 0.0),
        max_hypotheses=20,
    )


def fingerprint(scans):
    """Persist an identity for the actual unlabelled inputs paired across methods."""
    digest = hashlib.sha256()
    for scan in scans:
        for value in (
            (scan.frame_id, scan.time_s, scan.speed, scan.turn_rate, len(scan.measurements)),
            scan.measurements,
            scan.covariance,
        ):
            digest.update(np.asarray(value, dtype="<f8").tobytes())
    return digest.hexdigest()


def evaluate(estimator, scans, truth, *, merge=False):
    # Only Scan reaches the public step method. Ground truth stays in the scorer.
    rows = np.zeros((len(scans), len(COLUMNS)))
    for k, scan in enumerate(scans):
        start = perf_counter()
        est = estimator.step(scan)
        if merge:
            est = merge_report(est)
        elapsed = (perf_counter() - start) * 1000
        if not est.converged or abs(est.mean[2]) > 1e-10:
            raise ValueError(f"Unconverged or non-planar UE at step {scan.frame_id}")
        if est.weights is not None:
            if not np.isclose(est.weights.sum(), 1.0) or not np.isfinite(est.weights).all():
                raise ValueError("Invalid particle posterior")
        # Score one scan at a time to release the large cloud and ancestry.
        ref = replace(
            truth,
            states={scan.frame_id: truth.states[scan.frame_id]},
            times={scan.frame_id: truth.times[scan.frame_id]},
        )
        item = score([est], ref)[0]
        counts = [sum(t.best.kind == kind for t in est.landmarks) for kind in ("VA", "SP")]
        rows[k] = (
            *est.mean,
            item["position_m"],
            item["heading_deg"],
            item["clock_m"],
            item["va_gospa_m"],
            item["sp_gospa_m"],
            *counts,
            np.mean(est.hypothesis_counts),
            est.effective_particles or 0.0,
            len(scan.measurements),
            elapsed,
        )
    if not np.isfinite(rows).all():
        raise ValueError("Non-finite score")
    return rows


def particle_model(cfg, family, scenario, seed):
    # GNN-PMB uses the same public PMBM class. The registry sets its cap to one.
    if family == "gnn":
        cfg = replace(cfg, filter_name="gnn-pmb")
    elif family == "cap10":
        cfg = replace(cfg, max_hypotheses=10)
    model = RadioSLAM(cfg, seed=seed)
    if scenario == "joint":
        # 1e-4 prunes Bernoullis. Applying it also to the much smaller
        # Poisson weights would delete the unseen map after one scan.
        model.engine.params = replace(model.engine.params, poisson_threshold=0.0)
    assert model.engine.max_hypotheses == {"gnn": 1, "cap10": 10, "rbp": 20}[family]
    return model


def trial(job):
    scenario, family, i = job
    seed = 529031 + i
    if scenario == "waveform":
        # Repeat only the environment. Preserve the baseline filter settings.
        from .environment import load_trial

        scans, truth = load_trial(i)
        scenario = "joint"
    else:
        scans, truth = simulate(seed, scenario)
    cfg = settings(scenario)
    if family in PARTICLE:
        model = particle_model(cfg, family, scenario, 7100 + i)
        result = {PARTICLE[family]: evaluate(model, scans, truth, merge=scenario == "joint")}
    else:
        from .adapter import JointEK

        result = {}
        # Counterbalance method order for timing.
        for method in EK[i % 3 :] + EK[: i % 3]:
            result[method] = evaluate(
                JointEK(cfg, method), scans, truth, merge=scenario == "joint"
            )
    return i, fingerprint(scans), result


def run(scenario, family, trials, jobs, dest):
    methods = (PARTICLE[family],) if family in PARTICLE else EK
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / f"{scenario}_{family}.npz"
    arrays = {m: np.empty((trials, STEPS, len(COLUMNS))) for m in methods}
    digests = np.empty(trials, dtype="U64")
    start = perf_counter()
    tasks = [(scenario, family, i + 1) for i in range(trials)]
    with ProcessPoolExecutor(jobs) as pool:
        for i, digest, results in pool.map(trial, tasks):
            digests[i - 1] = digest
            for key, values in results.items():
                arrays[key][i - 1] = values
            if i % 20 == 0 or family in PARTICLE or i == trials:
                print(
                    scenario,
                    family,
                    i,
                    "of",
                    trials,
                    round(perf_counter() - start, 1),
                    "s",
                    flush=True,
                )
    # A failed run cannot replace a finished archive with partial results.
    temp = file.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp,
        **arrays,
        columns=COLUMNS,
        seeds=np.arange(trials) + 529032,
        inputs=digests,
        workers=jobs,
        scenario=scenario,
    )
    temp.replace(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario", choices=(*SCENARIOS, "waveform"), nargs="+", default=("joint",)
    )
    parser.add_argument(
        "--family", choices=(*PARTICLE, "ek"), nargs="+", default=(*PARTICLE, "ek")
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for name in args.scenario:
        for family in args.family:
            dest = args.output or (OUTPUT / "waveform" if name == "waveform" else OUTPUT)
            run(name, family, 10 if family in PARTICLE else 1000, args.jobs, dest)


if __name__ == "__main__":
    main()
