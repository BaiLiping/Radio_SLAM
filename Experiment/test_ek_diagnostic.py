"""Reproduce the largest archived EK-PMBM position-RMSE outlier at its onset."""

from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from . import adapter
from .ek_diagnostic import METHOD, ORIGINAL, Trace, one_block
from .environment import load_trial
from .run import settings


def test_seed_529469_third_update():
    scans, truth = load_trial(438)
    model = adapter.JointEK(settings("joint"), METHOD)
    for scan in scans[:2]:
        model.step(scan)
    # Capture the exact inputs of the retained assignments, without recomputing
    # association weights or changing the estimate at any of the three steps.
    calls = []

    def record(*args):
        calls.append(args)
        return ORIGINAL(*args)

    with patch.object(adapter, "_joint", record):
        estimate = model.step(scans[2])
    assert_allclose(
        np.linalg.norm(estimate.mean[:3] - truth.states[3][:3]), 96.087567, atol=1e-5
    )
    args = max(calls, key=lambda a: a[1].weight)
    prior, parent, detected, _ = args
    assert parent.weight > 0.999
    matrices = []
    probe = Trace(model, len(scans))

    def capture(S):
        matrices.append(S)
        return np.linalg.cond(S)

    probe.proxy.linalg.cond = capture
    with patch.object(adapter, "np", probe.proxy):
        full, _ = ORIGINAL(*args)
    single, changed = one_block(*args)
    assert np.linalg.norm(full.mean[:2] - prior.mean[:2]) > 95
    assert np.linalg.norm(single.mean[:2] - prior.mean[:2]) < 1
    blocks, errors = [], []
    for before, after in zip(parent.tracks, changed.tracks, strict=True):
        assert_array_equal(
            [m.probability for m in before.modes], [m.probability for m in after.modes]
        )
        if before not in detected:
            continue
        j, models = detected[before]
        for mode, updated in zip(before.modes, after.modes, strict=True):
            if mode is not before.best:
                assert mode is updated
            hs, _, residual = models[mode.kind]
            blocks.append(hs)
            errors.extend(residual[j])

    # Project the residual along S's eigenvectors. The dominant direction is
    # approximately a difference of the two models for the same observation.
    (S,) = matrices
    assert 1e11 < np.linalg.cond(S) < 1e12
    values, vectors = np.linalg.eigh(S)
    projections = vectors.T @ errors
    dominant = np.argmax(abs(projections) / np.sqrt(values))
    assert abs(projections[dominant]) / np.sqrt(values[dominant]) > 470
    contributions = (prior.covariance @ np.vstack(blocks).T @ vectors) * (projections / values)
    assert_allclose(contributions[:2].sum(axis=1), full.mean[:2] - prior.mean[:2], atol=1e-3)
    assert_allclose(contributions[:2, dominant], [63.27, 63.51], atol=0.01)
