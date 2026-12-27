"""Independent geometry and timing checks for translated and tilted paths."""

import numpy as np
import pytest

from radio_slam.shared.geometry import inverse, linearize, measurement, move, residual, wrap

BS = np.array([4.0, -6.0, 25.0])
UE = np.array([39.0, 22.0, 4.0, 0.6, -7.0])
VA = np.array([156.0, 8.0, 35.0])
SP = np.array([-60.0, 82.0, 18.0])


def angles(v):
    x, y, z = v
    return np.arctan2(y, x), np.arcsin(z / np.linalg.norm(v))


@pytest.mark.parametrize(("kind", "point"), [("BS", None), ("VA", VA), ("SP", SP)])
def test_forward_model_from_physical_rays(kind, point):
    if kind == "BS":
        a, b = UE[:3] - BS, BS - UE[:3]
        length = np.linalg.norm(a)
    else:
        bounce = point
        if kind == "VA":
            # Intersect receiver-to-image ray with the perpendicular bisector.
            normal = VA - BS
            t = ((VA + BS) / 2 - UE[:3]) @ normal / ((VA - UE[:3]) @ normal)
            assert 0 < t < 1
            bounce = UE[:3] + t * (VA - UE[:3])
        a, b = bounce - BS, bounce - UE[:3]
        length = np.linalg.norm(a) + np.linalg.norm(b)
    expected = [length + UE[4], *angles(a), wrap(angles(b)[0] - UE[3]), angles(b)[1]]
    np.testing.assert_allclose(measurement(kind, point, UE, BS), expected, atol=1e-12)


@pytest.mark.parametrize(("kind", "point"), [("VA", VA), ("SP", SP)])
def test_inverse_and_analytic_jacobian(kind, point):
    z, h, physical = linearize(kind, point, UE, BS)
    assert physical
    initial, valid = inverse(kind, z, UE, BS)
    assert valid
    np.testing.assert_allclose(initial, point, atol=1e-10)
    step = 1e-4
    for i, d in enumerate(np.eye(3) * step):
        plus = measurement(kind, point + d, UE, BS)
        minus = measurement(kind, point - d, UE, BS)
        np.testing.assert_allclose(h[:, i], residual(plus, minus) / (2 * step), atol=1e-8)


def test_batch_validity_and_singular_rays():
    poses = np.stack((UE, UE, UE, UE))
    points = np.stack((VA, UE[:3], BS, BS + (UE[:3] - BS) * 0.25))
    with np.errstate(all="raise"):
        _, h, valid = linearize("VA", points, poses, BS)
    np.testing.assert_array_equal(valid, [True, False, False, False])
    assert np.isfinite(h).all()
    assert not h[~valid].any()
    with pytest.raises(ValueError, match="singular"):
        measurement("BS", None, [*BS[:2], 0, 0, 0], BS)
    for kind in ("SP", "VA"):
        _, valid = inverse(kind, measurement("BS", None, UE, BS), UE, BS)
        assert not valid


def test_only_azimuths_wrap():
    a = np.array([20, np.pi - 0.1, 1.5, -np.pi + 0.3, -1.5])
    b = np.array([-1, -np.pi + 0.1, -1.5, np.pi - 0.2, 1.5])
    np.testing.assert_allclose(residual(a, b), [21, -0.2, 3, 0.5, -3])


def test_motion_climb_and_complete_lap():
    start = np.array([0, 0, 3, np.pi / 2, 0.5])
    straight = move(start, 2, 3, 0, 1.25)
    np.testing.assert_allclose(straight, [0, 6, 5.5, np.pi / 2, 0.5], atol=1e-12)
    np.testing.assert_allclose(move(start, 2, 3, 1e-13, 1.25), straight, atol=1e-12)
    state = start.copy()
    for _ in range(40):
        state = move(state, 0.5, 22.22, np.pi / 10)
    np.testing.assert_allclose(state, start, atol=1e-11)


@pytest.mark.parametrize(("kind", "point"), [("BS", None), ("VA", VA), ("SP", SP)])
def test_particle_projection_matches_ekf_geometry_with_singular_paths(kind, point):
    poses = np.stack((UE, UE, [*BS, 0.0, 0.0]))
    points = None if point is None else np.stack((point, BS, UE[:3]))
    expected, _, valid = linearize(kind, points, poses[:, None], BS)
    actual, h, physical = linearize(kind, points, poses[:, None], BS, derivatives=False)
    assert h is None
    np.testing.assert_array_equal(physical, valid)
    np.testing.assert_array_equal(actual, expected)
