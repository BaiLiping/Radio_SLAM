"""Feed the public particle method the same ten scan sequences as the MATLAB study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from radio_slam import RadioSLAM, Scan
from radio_slam.experiments.simulation import Reference

from .run import COLUMNS, OUTPUT, ROOT, evaluate, fingerprint, settings
from .scenario import DT, SPEED, STEPS, TURN_RATE, simulate

ARCHIVE = ROOT / "reference" / "matlab_inputs.npz"


def pack(folder):
    """Optional rebuild from PMBM_SLAM commit 2470210, replication/results."""
    arrays = {}
    for i in range(1, 11):
        src = loadmat(folder / f"source_N2000_{i:02d}.mat")
        assert src["seed"].item() == 529031 + i and src["N"].item() == 2000
        # Keep the original precision, order and five channel coordinates.
        obs = [z.T for z in src["Z"][0, :STEPS]]
        arrays[f"lengths_{i}"] = np.array([len(z) for z in obs])
        arrays[f"observations_{i}"] = np.concatenate(obs)
        arrays[f"truth_{i}"] = np.insert(src["truth"][:, 1 : STEPS + 1].T, 2, 0.0, axis=1)
        for key in ("VA", "SP", "R", "Q", "Q0"):
            if key in arrays:
                np.testing.assert_array_equal(src[key], arrays[key])
            arrays[key] = src[key]
    np.savez_compressed(ARCHIVE, **arrays)


def archived(i):
    """Read inputs and scoring truth separately. No prior MATLAB estimates enter the filter."""
    with np.load(ARCHIVE) as x:
        values = np.split(x[f"observations_{i}"], np.cumsum(x[f"lengths_{i}"])[:-1])
        scans = [
            Scan(k, k * DT, v, SPEED, TURN_RATE, covariance=x["R"])
            for k, v in enumerate(values, 1)
        ]
        ref = Reference(
            dict(enumerate(x[f"truth_{i}"], 1)),
            {s.frame_id: s.time_s for s in scans},
            {k: x[k].T for k in ("VA", "SP")},
        )
    return scans, ref


def control(job):
    mode, i = job
    if mode == "matlab":
        scans, truth = archived(i)
        cfg = settings("source")
    else:
        # Diagnostic only: a scalar PPP intensity and a normalized expected
        # count have different units. Test a literal substitution separately.
        scans, truth = simulate(529031 + i, "isolated")
        cfg = replace(settings("isolated"), initial_mass=(1.5e-5, 1.5e-5))
    results = evaluate(RadioSLAM(cfg, seed=7100 + i), scans, truth)
    return fingerprint(scans), results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--pack", type=Path, help="Rebuild the archived inputs and exit")
    args = parser.parse_args()
    if args.pack:
        pack(args.pack)
        return
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        for mode in ("literal", "matlab"):
            rows = []
            for i, record in enumerate(pool.map(control, [(mode, k) for k in range(1, 11)]), 1):
                rows.append(record)
                print(mode, i, flush=True)
            hashes, values = zip(*rows, strict=True)
            np.savez_compressed(
                OUTPUT / f"{mode}_replay.npz",
                values=np.stack(values),
                seeds=np.arange(10) + 529032,
                inputs=hashes,
                columns=COLUMNS,
            )


if __name__ == "__main__":
    main()
