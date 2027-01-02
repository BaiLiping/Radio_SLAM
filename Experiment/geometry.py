"""Ge et al. (2022), Appendix A, using the public Radio_SLAM path model."""

import numpy as np
from bayesian_filter.association import gaussian_logpdf

from radio_slam.shared.geometry import inverse, linearize, residual
from radio_slam.shared.gtsam_factors import radio_model


def path(s, l, kind, bs):  # noqa: E741
    """Return prediction, UE and landmark Jacobians, and geometric validity.

    The UE state is [x, y, z, yaw, bias_m]. Both azimuths use [-pi, pi).
    A fixed BS has zero landmark derivatives. Ignore all invalid path outputs.
    """
    model = radio_model(kind, np.asarray(l), np.asarray(s), np.asarray(bs))
    if model is None:
        return np.zeros(5), np.zeros((5, 5)), np.zeros((5, 3)), False
    return *model, True


def _fit(s, z, R, kind, bs):
    """Refine the inverse with up to three noise-weighted Gauss-Newton steps."""
    candidate, valid = inverse(kind, z, s, bs)
    if not valid:
        return None
    root = np.linalg.cholesky(R)
    point, best = None, np.inf
    for iteration in range(4):
        prediction, H, physical = linearize(kind, candidate, s, bs)
        if not physical:
            break
        error = np.linalg.solve(root, residual(z, prediction))
        cost = error @ error
        if not cost < best:
            break
        point = candidate
        if iteration == 3 or cost < 1e-12 or best - cost < 1e-7 * (1 + cost):
            break
        best = cost
        step, _, rank, _ = np.linalg.lstsq(np.linalg.solve(root, H), error, rcond=1e-6)
        if rank < 3:
            return None
        candidate = point + step
    return point


def birth(s, P, z, R, kind, bs):
    """Return VA/SP mean, covariance and Gaussian likelihood without pD or PPP mass.

    The caller handles visibility. A zero likelihood rejects the candidate.
    """
    s, z, bs = np.asarray(s), np.asarray(z), np.asarray(bs)
    try:
        u = _fit(s, z, R, kind, bs) if np.isfinite(z).all() else None
        if u is not None:
            predicted, Hs, Hl = radio_model(kind, u, s, bs)
            # Eq. 71 marginalizes the uncertain UE under a diffuse landmark prior.
            S = Hs @ P @ Hs.T + R
            M = np.linalg.solve(np.linalg.cholesky(S), Hl)
            information = M.T @ M
            if np.linalg.cond(information) < 1e12:
                C = np.linalg.inv(information)
                C = (C + C.T) / 2
                # Eqs. 68-70 include the resulting landmark uncertainty as well.
                logpdf = gaussian_logpdf(residual(z, predicted), S + Hl @ C @ Hl.T)
                return u, C, float(np.exp(logpdf))
    except np.linalg.LinAlgError:
        pass
    return np.zeros(3), np.eye(3), 0.0
