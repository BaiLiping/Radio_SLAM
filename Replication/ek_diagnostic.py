"""Paired EK-PMBM diagnostic on the archived waveform scans.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m Replication.ek_diagnostic. No generated observations are changed.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import adapter
from .environment import BASE, DATA, TRIALS, load_trial
from .run import COLUMNS, evaluate, fingerprint, settings
from .summarize import paired, per_trial, save_csv

METHOD = "EK-PMBM-10"
ORIGINAL = adapter._joint
DETAIL = (
    "weight",
    "mixed_hits",
    "condition_S",
    "dx_m",
    "dy_m",
    "one_block_dx_m",
    "one_block_dy_m",
)


def one_block(prior, parent, detected, noise):
    """Condition once per hit, using the type with largest posterior mass.

    Only the selected type's state gets corrected. Keep every type probability
    and the other type's incoming state. Birth, RFS assignment, hypothesis
    weights, pruning, receiver marginalization and readout stay unchanged.
    """
    selected = {
        t: replace(t, modes=(t.best,))
        for t in parent.tracks
        if t in detected and len(t.modes) > 1
    }
    if not selected:
        return ORIGINAL(prior, parent, detected, noise)
    hits = {selected.get(t, t): detected[t] for t in parent.tracks if t in detected}
    narrow = replace(parent, tracks=tuple(selected.get(t, t) for t in parent.tracks))
    ue, updated = ORIGINAL(prior, narrow, hits, noise)
    tracks = []
    for before, after in zip(parent.tracks, updated.tracks, strict=True):
        if before in selected:
            winner = before.best
            modes = tuple(after.modes[0] if m is winner else m for m in before.modes)
            after = replace(before, modes=modes)
        tracks.append(after)
    return ue, replace(parent, tracks=tuple(tracks))


class Trace:
    """Capture each retained assignment and its local counterfactual correction."""

    def __init__(self, model, steps):
        self.model = model
        self.data = np.zeros((steps, model.cfg.max_hypotheses, len(DETAIL)))
        self.prior = np.empty((steps, 2))
        self.count = np.zeros(steps, dtype=int)
        # Record the condition number already computed by adapter._joint.
        # The module-local proxy leaves NumPy and the public engines intact.
        self.proxy = SimpleNamespace(**vars(np))
        self.proxy.linalg = SimpleNamespace(**vars(np.linalg))
        self.proxy.linalg.cond = self.condition

    def condition(self, innovation_covariance):
        self.cond = np.linalg.cond(innovation_covariance)
        return self.cond

    def joint(self, prior, parent, detected, noise):
        k = len(self.model.history)
        self.prior[k] = prior.mean[:2]
        self.cond = 0.0  # no assigned hits, hence no innovation matrix
        posterior, updated = ORIGINAL(prior, parent, detected, noise)
        cond = self.cond
        mixed = sum(t in detected and len(t.modes) > 1 for t in parent.tracks)
        # Same scan, same incoming posterior and same assignment. Discard this
        # local alternative immediately. The full paired replay below is separate.
        alt = one_block(prior, parent, detected, noise)[0] if mixed else posterior
        self.data[k, self.count[k]] = (
            parent.weight,
            mixed,
            cond,
            *(posterior.mean[:2] - self.prior[k]),
            *(alt.mean[:2] - self.prior[k]),
        )
        self.count[k] += 1
        return posterior, updated


def trial(i):
    scans, truth = load_trial(i)
    cfg = settings("joint")
    model = adapter.JointEK(cfg, METHOD)
    trace = Trace(model, len(scans))
    with patch.object(adapter, "_joint", trace.joint), patch.object(adapter, "np", trace.proxy):
        original = evaluate(model, scans, truth, merge=True)
    with patch.object(adapter, "_joint", one_block):
        changed = evaluate(adapter.JointEK(cfg, METHOD), scans, truth, merge=True)
    np.testing.assert_array_equal(trace.count, original[:, COLUMNS.index("hypotheses")])
    return fingerprint(scans), original[:, :-1], changed[:, :-1], trace.data, trace.prior


def write_results(digests, original, changed, details, prior):
    seeds = BASE + np.arange(1, TRIALS + 1)
    with np.load(DATA / "waveform_ek.npz") as archived:
        np.testing.assert_array_equal(seeds, archived["seeds"])
        np.testing.assert_array_equal(digests, archived["inputs"])
        np.testing.assert_array_equal(COLUMNS, archived["columns"])
        np.testing.assert_allclose(original, archived[METHOD][:, :, :-1], rtol=0, atol=1e-9)
    with np.load(DATA / "truth.npz") as f:
        truth = f["states"][:, :, :2]
    weights, mixed, cond = (details[..., j] for j in range(3))
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0, rtol=0, atol=1e-12)
    shifts = (weights[..., None] * details[..., 3:]).sum(axis=2)
    np.testing.assert_allclose(prior + shifts[..., :2], original[..., :2], atol=1e-10, rtol=0)
    local_error = np.linalg.norm(prior + shifts[..., 2:] - truth, axis=-1)
    prior_error = np.linalg.norm(prior - truth, axis=-1)
    # Zero-weight slots are padding. Baseline positions and scores are already
    # available in waveform_ek.npz. Keep every ablated scan except wall time.
    np.savez_compressed(
        DATA / "ek_diagnostic.npz",
        seeds=seeds,
        inputs=digests,
        columns=COLUMNS[:-1],
        one_block=changed,
        detail_columns=DETAIL,
        hypotheses=details,
        prior_xy=prior,
        local_one_block_error_m=local_error,
    )
    rows = []
    for name, x in (("original", original), ("one_block", changed)):
        rmse = per_trial(x)
        position = rmse[:, 0]
        rows.append(
            [
                name,
                len(x),
                position.mean(),
                np.median(position),
                (position > 1).sum(),
                position.max(),
                *rmse[:, 1:].mean(axis=0),
                *x[:, -1, 8:10].mean(axis=0),
            ]
        )
        print(*rows[-1])
    save_csv(
        DATA / "ek_diagnostic.csv",
        [
            "variant",
            "trials",
            "mean_rmse_m",
            "median_rmse_m",
            "rmse_over_1m",
            "max_rmse_m",
            "mean_heading_rmse_deg",
            "mean_bias_rmse_m",
            "final_va_gospa_m",
            "final_sp_gospa_m",
        ],
        rows,
    )
    print(
        "Paired change in trial RMSE, mean and 95% t interval:", paired(changed, original)[:3]
    )
    # One row per trial at the largest increase in error from prediction to update.
    # The dominant history is the one with largest weighted correction magnitude.
    norm = np.linalg.norm(details[..., 3:5], axis=-1)
    k = (original[..., 5] - prior_error).argmax(axis=1)
    h = (weights * norm).argmax(axis=-1)
    rows = []
    for i, t in enumerate(k):
        j = h[i, t]
        rows.append(
            [
                seeds[i],
                t + 1,
                prior_error[i, t],
                original[i, t, 5],
                local_error[i, t],
                np.linalg.norm(shifts[i, t, :2]),
                norm[i, t].max(),
                cond[i, t].max(),
                weights[i, t, j],
                mixed[i, t, j],
                cond[i, t, j],
                norm[i, t, j],
                np.linalg.norm(details[i, t, j, 5:]),
                changed[i, t, 5],
            ]
        )
    save_csv(
        DATA / "ek_diagnostic_spikes.csv",
        [
            "seed",
            "step",
            "prior_error_m",
            "posterior_error_m",
            "local_one_block_error_m",
            "overall_shift_m",
            "max_hyp_shift_m",
            "max_condition",
            "dominant_weight",
            "dominant_mixed_hits",
            "dominant_condition",
            "dominant_shift_m",
            "dominant_local_one_block_shift_m",
            "paired_error_m",
        ],
        rows,
    )


def main():
    start = perf_counter()
    trials = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for result in pool.map(trial, range(1, TRIALS + 1)):
            trials.append(result)
            if len(trials) % 100 == 0:
                print(
                    len(trials), "of", TRIALS, round(perf_counter() - start, 1), "s", flush=True
                )
    write_results(*(np.stack(values) for values in zip(*trials, strict=True)))


if __name__ == "__main__":
    main()
