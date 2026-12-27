"""Offline joint trajectory and landmark refinement on the accepted iSAM2 graph."""

from dataclasses import dataclass

import numpy as np
from bayesian_filter.distributions import Gaussian
from gtsam import LevenbergMarquardtOptimizer, LevenbergMarquardtParams, Marginals

from ..model import Estimate, Landmark, Mode, PathMatch
from .factors import Receiver, projected_covariance


@dataclass(frozen=True)
class Frame:
    """Snapshot of the variable mapping and discrete decisions at one online scan."""

    frame_id: int
    time_s: float
    pose: Receiver
    reported_keys: tuple[int, ...]
    matches: tuple[PathMatch, ...]


@dataclass(frozen=True)
class BundleStats:
    """GTSAM weighted least-squares costs before and after the batch solve."""

    initial_error: float
    final_error: float
    iterations: int


def optimize(engine, frames, tracks):
    if not frames:
        return [], BundleStats(0.0, 0.0, 0)
    # Borrow the graph read-only. Replaying a first hit here would count it twice.
    graph = engine.getFactorsUnsafe()
    values = engine.calculateEstimate()
    before = graph.error(values)
    iterations = 0
    marginals = None
    if graph.size():
        params = LevenbergMarquardtParams()
        params.setMaxIterations(50)
        params.setRelativeErrorTol(1e-8)
        params.setAbsoluteErrorTol(1e-9)
        optimizer = LevenbergMarquardtOptimizer(graph, values, params)
        values = optimizer.optimize()
        iterations = optimizer.iterations()
        marginals = Marginals(graph, values)
    after = graph.error(values)
    if not np.isfinite([before, after]).all() or after > before + 1e-9 * max(1.0, before):
        raise RuntimeError("Bundle adjustment failed to produce a finite non-increasing cost")

    # Later scans can refine positions but cannot introduce a future track
    # into the map readout of an earlier scan.
    landmarks = {}
    estimates = []
    for frame in frames:
        mean, jac = frame.pose.evaluate(values.atVector)
        covariance = projected_covariance(marginals, jac, pose_size=len(mean))
        for key in frame.reported_keys:
            if key not in landmarks:
                track = tracks[key]
                cov = marginals.marginalCovariance(key)
                state = Gaussian(values.atVector(key).copy(), (cov + cov.T) / 2)
                landmarks[key] = Landmark(track.label, 1.0, (Mode(track.kind, 1.0, state),))
        estimates.append(
            Estimate(
                frame.frame_id,
                frame.time_s,
                mean,
                covariance,
                tuple(landmarks[k] for k in frame.reported_keys),
                isam2_association=frame.matches,
            )
        )
    return estimates, BundleStats(before, after, iterations)
