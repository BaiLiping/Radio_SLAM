"""One serial timing check on the primary input. Set BLAS to one thread."""

import argparse
import csv
from dataclasses import replace
from time import perf_counter

import numpy as np

from radio_slam.experiments.simulation import score

from .adapter import JointEK
from .readout import merge_report
from .run import EK, OUTPUT, PARTICLE, fingerprint, particle_model, settings
from .scenario import simulate


def replay(model, scans, truth, expected):
    records, estimates = [], []
    for scan in scans:
        start = perf_counter()
        est = model.step(scan)
        step = perf_counter()
        merged = merge_report(est)
        elapsed = perf_counter()
        records.append(
            ((step - start) * 1000, (elapsed - step) * 1000, (elapsed - start) * 1000)
        )
        estimates.append(replace(merged, particles=None, weights=None))
    np.testing.assert_allclose([e.mean for e in estimates], expected[:, :5], atol=1e-8, rtol=0)
    scores = score(estimates, truth)
    np.testing.assert_allclose(
        [[r["va_gospa_m"], r["sp_gospa_m"]] for r in scores],
        expected[:, 8:10],
        atol=1e-8,
        rtol=0,
    )
    return records


def main():
    cfg = settings("joint")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("joint", "waveform"), default="joint")
    name_prefix = parser.parse_args().scenario
    if name_prefix == "waveform":
        from .environment import DATA, load_trial

        scans, truth = load_trial(1)
        directory = DATA
    else:
        directory = OUTPUT
        scans, truth = simulate(529032, "joint")
    checks = {}
    for family in (*PARTICLE, "ek"):
        with np.load(directory / f"{name_prefix}_{family}.npz") as f:
            assert f["inputs"][0] == fingerprint(scans)
            for name in (PARTICLE[family],) if family in PARTICLE else EK:
                checks[name] = f[name][0]
    for model in [
        particle_model(replace(cfg, particles=8), "rbp", "joint", 71),
        *(JointEK(cfg, m) for m in EK),
    ]:
        for scan in scans[:5]:
            merge_report(model.step(scan))
    rows = []

    def measure(name, model, repeat):
        ms = replay(model, scans, truth, checks[name])
        for k, record in enumerate(ms):
            rows.append([name, repeat, k + 1, *record])
        print(name, repeat, f"{np.mean(ms, axis=0)[-1]:.3f} ms per step", flush=True)

    for i, family in enumerate(("gnn", "cap10", "rbp")):
        for method in EK[i:] + EK[:i]:
            measure(method, JointEK(cfg, method), i + 1)
        measure(PARTICLE[family], particle_model(cfg, family, "joint", 7101), 1)
    with (directory / "serial_steps.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["method", "repeat", "step", "engine_ms", "merge_ms", "step_ms"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
