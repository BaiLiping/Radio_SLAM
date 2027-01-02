"""Audit all generated inputs, old/new pairing and run identities before reporting."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .environment import BASE, DATA, TRIALS, load_trial
from .graph_trials import METHODS as GRAPH
from .run import OUTPUT, PARTICLE, fingerprint
from .scenario import simulate
from .summarize import read_results
from .waveform import generate

WORKLOAD = {"waveform": (*PARTICLE, "ek", *GRAPH)}


def _verify_one(i):
    seed = BASE + i
    original, old_truth = simulate(seed, "joint")
    scans, truth = load_trial(i)
    audit = []
    signals = hashlib.sha256()
    regenerated, ref = generate(seed, audit=audit, signal_digest=signals)
    digest = fingerprint(scans)
    assert digest == fingerprint(regenerated)
    states = np.stack(list(truth.states.values()))
    np.testing.assert_array_equal(states, np.stack(list(ref.states.values())))
    max_diff = np.max(np.abs(states - np.stack(list(old_truth.states.values()))))
    assert max_diff < 1e-10
    for a, b, info in zip(original, scans, audit, strict=True):
        assert (a.frame_id, a.speed, a.turn_rate, a.time_s) == (
            b.frame_id,
            b.speed,
            b.turn_rate,
            b.time_s,
        )
        assert len(a.measurements) == len(b.measurements) == info[1] + info[2]
        # Clutter realizations must match in their original shuffled positions.
        assert np.all(a.measurements == b.measurements, axis=1).sum() == info[2]
    return fingerprint(original), digest, signals.hexdigest(), max_diff, audit


def verify(jobs, inputs_only=False):
    with np.load(OUTPUT / "joint_ek.npz") as f:
        baseline = f["inputs"]
    with np.load(DATA / "diagnostics.npz") as f:
        expected = f["audit"]
    maximum = 0.0
    with ProcessPoolExecutor(jobs) as pool:
        cases = pool.map(_verify_one, range(1, TRIALS + 1), chunksize=4)
        inputs, signals = [], []
        for i, (old, digest, signal_hash, diff, audit) in enumerate(cases):
            maximum = max(maximum, diff)
            assert old == baseline[i]
            np.testing.assert_allclose(audit, expected[i], rtol=1e-10, atol=1e-11)
            inputs.append(digest)
            signals.append(signal_hash)
    print(
        f"Verified {TRIALS} archived and regenerated trajectories. Max pose difference {maximum:.3g}"
    )
    print("Clutter rows matched", int(expected[:, :, 2].sum()))
    if inputs_only:
        return
    results = read_results(WORKLOAD, DATA)["waveform"]
    with np.load(DATA / "waveform_ek.npz") as f:
        np.testing.assert_array_equal(inputs, f["inputs"])
    with np.load(DATA / "truth.npz") as f:
        truth = f["states"]
    direct = DATA / "direct" / "estimates.npz"
    if direct.exists():
        with np.load(direct) as f:
            np.testing.assert_array_equal(f["seeds"], BASE + np.arange(1, TRIALS + 1))
            np.testing.assert_array_equal(f["signal_sha256"], signals)
            delta = f["states"] - truth
            assert np.isfinite(delta).all() and (delta[..., 2] == 0).all()
            error = np.sqrt(np.mean(np.sum(delta[..., :3] ** 2, axis=2), axis=1))
        trials = np.genfromtxt(direct.with_name("trials.csv"), delimiter=",", names=True)
        np.testing.assert_array_equal(trials["seed"], BASE + np.arange(1, TRIALS + 1))
        np.testing.assert_allclose(error, trials["position_rmse_m"], atol=1e-9, rtol=0)
        print(f"Direct-SLAM | {len(signals)} pilot sequences and pose errors checked")
    for method, rows in results.items():
        delta = rows[:, :, :5] - truth[: len(rows)]
        errors = np.stack(
            (
                np.linalg.norm(delta[:, :, :3], axis=-1),
                abs(np.rad2deg(np.angle(np.exp(1j * delta[:, :, 3])))),
                abs(delta[:, :, 4]),
            ),
            axis=-1,
        )
        np.testing.assert_allclose(rows[:, :, 5:8], errors, rtol=0, atol=1e-9)
        if method not in GRAPH:
            np.testing.assert_array_equal(
                rows[:, :, 14], expected[: len(rows), :, 1:3].sum(axis=-1)
            )
        assert np.all(rows[:, :, 8:10] ** 2 + 1e-8 >= 200 * abs(rows[:, :, 10:12] - 4))
        print(method, len(rows), "trials checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    verify(args.jobs, args.inputs_only)
