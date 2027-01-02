"""Signal identity and checks on the one-station OFDM adaptation."""

import hashlib

import numpy as np
import pytest

from . import waveform
from .channel import N0
from .direct_slam import OFDMDirectSLAM, _atoms, _project
from .environment import BASE, DATA
from .scenario import DT, SPEED, TURN_RATE, config


def test_raw_grids_match_path_generator_before_estimation(monkeypatch):
    digest = hashlib.sha256()
    waveform.generate(BASE + 1, signal_digest=digest)

    def forbidden(*args, **kwargs):
        pytest.fail("The signal demo must skip channel estimation")

    monkeypatch.setattr(waveform, "observe", forbidden)
    monkeypatch.setattr(waveform, "_information", forbidden)
    signals = hashlib.sha256()
    for k, y in enumerate(waveform.received_grids(BASE + 1)):
        signals.update(y.astype("<c16", copy=False).tobytes())
        if k == 0:
            with np.load(DATA / "pilot_example.npz") as pack:
                np.testing.assert_allclose(y, pack["received"], rtol=0, atol=1e-22)
    assert k == 39 and signals.digest() == digest.digest()


def test_projection_and_directional_derivatives_match_dense_grid():
    # The geometry here is intentionally different from the simulated walls.
    x = np.array([35.0, -50.0, 2.8, 305.0, 5.0, -172.0, 172.0, -3.0])
    bs = np.array([0.0, 0.0, 40.0])
    y = next(waveform.received_grids(BASE + 1)) / np.sqrt(2 * N0)
    z, h, dh = _project(x, bs, y)

    def dense(state):
        (d, t, r), _ = _atoms(state, bs)
        return np.einsum("ft,fs,fr->tsrf", d[::6], t[::6], r[::6]).reshape(y.size, -1)

    delta = np.arange(1, len(x) + 1) / 10
    eps = 1e-5
    jac = (dense(x + eps * delta) - dense(x - eps * delta)) / (2 * eps)
    raw = np.column_stack([dense(x), jac])
    compressed = np.column_stack([h, dh @ delta])
    np.testing.assert_allclose(
        compressed.conj().T @ compressed, raw.conj().T @ raw, rtol=2e-6, atol=2e-5
    )
    np.testing.assert_allclose(
        compressed.conj().T @ z, raw.conj().T @ y.ravel(), rtol=2e-6, atol=2e-5
    )


def test_ofdm_tracker_uses_actual_signal_and_reports_a_map():
    pytest.importorskip("dslam")
    import torch

    y = next(waveform.received_grids(BASE + 1))
    tracker = OFDMDirectSLAM(config(), seed=7101)
    with pytest.raises(ValueError, match="complex"):
        tracker.step(y.real, DT, SPEED, TURN_RATE)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        frame = tracker.step(y, DT, SPEED, TURN_RATE)
        blank = OFDMDirectSLAM(config(), seed=7101).step(y * 0, DT, SPEED, TURN_RATE)
    finally:
        torch.set_num_threads(threads)
    assert frame.pose[2] == 0 and frame.virtual_anchors.shape[1] == 3
    assert len(frame.virtual_anchors) > 0 and (frame.existence > 0.5).all()
    assert not len(blank.virtual_anchors)
    assert np.linalg.norm(frame.pose - blank.pose) > 0.01
