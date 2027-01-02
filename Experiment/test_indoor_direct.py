"""Signal-level tests for the one-station Tampere adaptation."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from .indoor_direct import BETA, WIDTHS, Anchor, BeamLikelihood, _distinct, projections
from .indoor_iq import START, C, Sounder
from .indoor_trials import evaluate


def test_recover_fractional_delay_and_cfo_from_cyclic_symbol(tmp_path):
    aux = tmp_path / "Auxiliary_files"
    aux.mkdir()
    rng = np.random.default_rng(16)
    n, fs = 4096, 491520000
    bins = np.arange(-1584, 1584, 2)
    tx = np.zeros((63, n), complex)
    tx[:, bins] = 1j ** rng.integers(0, 4, (63, len(bins)))
    ref = np.pad(np.fft.ifft(tx).T, ((START, 0), (0, 0)))
    savemat(aux / "PRS_waveform_bank_PRS_IDs_0_62.mat", dict(refWaveform=ref))
    savemat(
        tmp_path / "measParam.mat",
        dict(TX_angles=np.arange(126), RX_angles=np.arange(252), BlockSize=6305),
    )
    savemat(
        aux / "Transmitted_PRS_config.mat",
        dict(TX_PRS_config=dict(Nfft=n, SampleRate=fs, NSizeGrid=264, prs=dict(CombSize=2))),
    )
    savemat(aux / "ToA_calibration_16_17_03_2023.mat", dict(d_est=596.54, d_cal=1.687))
    sounder = Sounder(tmp_path)
    distance = 9.37
    offset = (distance - sounder.ranges[8]) * fs / C
    freq = 183543.0
    tx[:, bins] *= np.exp(-2j * np.pi * bins * offset / n)
    y = np.fft.ifft(tx) * np.exp(2j * np.pi * freq * np.arange(n) / fs)
    waves = np.zeros((63, 6305), complex)
    waves[:, sounder.start : sounder.start + n] = y
    profiles, cfo = sounder.project(waves)
    np.testing.assert_allclose(cfo, freq, atol=1e-6)
    d = np.arange(8, 11, 0.01)
    peaks = d[abs(projections(profiles, sounder.ranges, d)).argmax(axis=1)]
    np.testing.assert_allclose(peaks, distance, atol=0.01)


def test_likelihood_grid_matches_ucsd_single_feature_message():
    torch = pytest.importorskip("torch")
    pytest.importorskip("dslam")
    from dslam.messages import messages

    tx = np.deg2rad(np.linspace(90, -91.5, 126))
    rx = np.deg2rad(np.linspace(136.5, -228, 252))
    taps = np.arange(-8, 56) * 0.79
    iq = np.zeros((252, 126, 64), np.complex64)
    iq[0, 0, 16] = 2 + 3j
    field = BeamLikelihood(iq, taps, tx, rx, 0.0)
    h = torch.zeros((64, 1, 1), dtype=torch.complex64)
    h[16] = np.sqrt(BETA / (1 - BETA))
    message = messages(
        h,
        torch.from_numpy(iq[0, 0]),
        torch.ones(1, 1),
        torch.ones(1),
        torch.ones(1),
        torch.tensor(1.0),
        step=10,
    )
    r, t = WIDTHS / np.sqrt(8 * np.log(2))
    wr = np.exp(-0.5 * ((rx - rx[0] + np.pi) % (2 * np.pi) - np.pi) ** 2 / r**2)
    wt = np.exp(-0.5 * ((tx - tx[0]) / t) ** 2)
    cost = np.log1p(-BETA * np.outer(wr, wt)).sum()
    footprint = max(np.exp(-0.5 * ((tx - tx[:, None]) / t) ** 2).sum(axis=1)) * wr.sum()
    expected = (message.ratio.item() + cost - np.log1p(-BETA)) / footprint
    np.testing.assert_allclose(field(np.array([taps[16], tx[0], rx[0]])), expected, atol=1e-5)
    np.testing.assert_allclose(
        field(np.array([taps[16], tx[0], rx[0] - 2 * np.pi])), expected, atol=1e-5
    )


def test_duplicate_anchors_cannot_double_count_a_resolution_cell():
    tracks = [
        Anchor(i, p, np.tile(pt, (20, 1)))
        for i, p, pt in [(1, 0.95, (6.0, 2.0)), (2, 0.99, (6.1, 2.1)), (3, 0.8, (-6.0, 2.0))]
    ]
    kept = _distinct(tracks, np.array([0.0, -2.0, 0.0, 0.0]), np.array([0.0, 2.0]), 0.79)
    assert [a.label for a in kept] == [2, 3]


def test_reported_scores_equal_saved_poses():
    import csv

    root = Path(__file__).parent / "outputs" / "indoor-direct"
    records = [json.loads(line) for line in (root / "estimates.jsonl").read_text().splitlines()]
    with (root / "frames.csv").open() as f:
        frames = list(csv.DictReader(f))
    with (root / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    truth = np.array(
        [[float(r["reference_x_m"]), float(r["reference_y_m"]), 0.0] for r in frames[:45]]
    )
    ref, stats = evaluate(records, truth, range(123, 128))
    assert len(ref) == len(frames) == 900 and len(stats) == len(summary) == 20
    for a, b in zip(stats, summary, strict=True):
        assert a["mode"] == b["mode"] and a["seed"] == int(b["seed"])
        assert a["position_rmse_m"] == pytest.approx(float(b["position_rmse_m"]))
    for a, b in zip(ref, frames, strict=True):
        assert a["position_error_m"] == pytest.approx(float(b["position_error_m"]))
        assert a["va_count"] == int(b["va_count"])
