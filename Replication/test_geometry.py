"""Numerical checks of the radio adapter, including angle wrap and fixed height."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from radio_slam.shared.geometry import measurement, residual
from Replication.geometry import birth, path

BS = np.array([0.0, 0.0, 40.0])
UE = np.array([70.7285, 0.0, 0.0, np.pi / 2, 300.0])
P = np.diag([0.3, 0.3, 0.0, np.deg2rad(0.3), 0.3]) ** 2
R = np.diag([0.1, 0.01, 0.01, 0.01, 0.01]) ** 2
R[0, 1] = R[1, 0] = 1e-4
LANDMARKS = [("VA", [0.0, -200.0, 40.0]), ("SP", [99.0, 0.0, 10.0])]


@pytest.mark.parametrize(("kind", "point"), [("BS", BS), *LANDMARKS])
def test_jacobians(kind, point):
    z, hs, hl, valid = path(UE, point, kind, BS)
    assert valid and hs.shape == (5, 5) and hl.shape == (5, 3)
    np.testing.assert_allclose(z, measurement(kind, point, UE, BS))
    q = np.r_[UE, point]
    for column, step in zip(np.c_[hs, hl].T, np.eye(8) * 1e-5, strict=True):
        a = measurement(kind, (q + step)[5:], (q + step)[:5], BS)
        b = measurement(kind, (q - step)[5:], (q - step)[:5], BS)
        np.testing.assert_allclose(column, residual(a, b) / 2e-5, atol=1e-7)


@pytest.mark.parametrize(("kind", "point"), LANDMARKS)
def test_birth(kind, point):
    exact = measurement(kind, point, UE, BS)
    for delta in (np.zeros(5), [0.01, 0.002, 0.001, -0.003, 0.002]):
        z = exact + delta + [0, 2 * np.pi, 0, -4 * np.pi, 0]
        u, C, density = birth(UE, P, z, R, kind, BS)
        np.testing.assert_allclose(u, point, atol=2 if np.any(delta) else 1e-9, rtol=0)
        predicted, hs, hl, valid = path(UE, u, kind, BS)
        assert valid and density > 0
        S = R + hs @ P @ hs.T
        np.testing.assert_allclose(hl.T @ np.linalg.solve(S, hl) @ C, np.eye(3), atol=1e-9)
        expected = multivariate_normal.pdf(residual(z, predicted), cov=S + hl @ C @ hl.T)
        assert density == pytest.approx(expected, rel=1e-9)


def test_impossible_paths():
    assert not path(UE, UE[:3], "SP", BS)[-1]
    assert not path(UE, BS, "VA", BS)[-1]
    direct = measurement("BS", None, UE, BS)
    for kind in ("VA", "SP"):
        assert birth(UE, P, direct, R, kind, BS)[-1] == 0
        assert birth(UE, P, direct + [100, 0, 0, 0, 0], R * 0, kind, BS)[-1] == 0
