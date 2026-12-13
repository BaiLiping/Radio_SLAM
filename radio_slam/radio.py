"""Radio likelihoods shared by conditional and marginal landmark maps.

All calculations condition on candidate UE poses. Birth fitting is batched
over particles and unlabelled observations. Repeated hits are batched over
distinct local map components, including ones shared by several histories.
"""

from collections import defaultdict
from dataclasses import replace

import numpy as np
from rfs_filters import BirthModel, Model, PMBParameters
from rfs_filters.util.bernoulli import Alternatives, undetected
from rfs_filters.util.gaussian import Gaussian, linearized_update
from rfs_filters.util.mixture import Component, births
from scipy.special import chndtr, ndtr

from .geometry import inverse, linearize, residual
from .model import Config, Landmark, Mode, Scan

KINDS = ("VA", "SP")


def spatial_models(config: Config) -> dict[str, Model]:
    """Build xyz Poisson birth priors. Radio paths have their own measurement noise."""
    return {
        kind: Model(
            dimensions=3,
            detection_probability=config.detection_probability,
            survival_probability=config.survival_probability,
            gate=config.gate,
            birth=BirthModel(
                centers=(config.base_station,),
                position_std=config.prior_std[i],
                initial_rate=config.initial_mass[i],
                rate=config.birth_mass[i],
            ),
        )
        for i, kind in enumerate(KINDS)
    }


def predict_poisson(models, previous, initial):
    """Combine identical Gaussian births and survivors for each static map type."""
    predicted = {}
    for kind, model in models.items():
        survivor = previous.get(kind)
        mass = 0.0 if survivor is None else survivor.weight * model.survival_probability
        sources = births(model, [], initial)
        if sources:
            (source,) = sources
            # RFS_Filters produces [xyz, velocity]. A landmark is stationary.
            state = Gaussian(source.state.mean[:3], source.state.covariance[:3, :3])
            predicted[kind] = Component(mass + source.weight, state)
        elif mass > 0:
            predicted[kind] = Component(mass, survivor.state)
    return predicted


def thin_poisson(models, predicted, params: PMBParameters):
    """Apply the RFS missed-detection update to one particle's unseen landmarks."""
    return {
        kind: missed
        for kind, component in predicted.items()
        for missed in undetected([component], models[kind], params)
    }


def scatterer_visibility(config, poses):
    """Fraction of the unseen 3D scatterer prior visible to each receiver pose."""
    if config.scatterer_range is None:
        return np.ones(len(poses))
    variance = config.prior_std[1] ** 2
    displacement = poses[:, :3] - config.base_station
    nc = np.sum(displacement**2, axis=1) / variance
    return np.clip(chndtr(config.scatterer_range**2 / variance, 3, nc), 0, 1)


def poisson_step(config, models, previous, initial, poses, params):
    """Return predicted and thinned Poisson maps, and expected detection counts.

    For a finite SP range, integrate the visible fraction of the isotropic
    Gaussian exactly using a noncentral chi-square CDF. Approximate the
    thinned intensity by keeping its mass and the original spatial shape.
    """
    if config.scatterer_range is None:
        prior = predict_poisson(models, previous[0], initial)
        posterior = thin_poisson(models, prior, params)
        count = config.detection_probability * sum(c.weight for c in prior.values())
        return (prior,) * len(poses), (posterior,) * len(poses), np.full(len(poses), count)

    visible = scatterer_visibility(config, poses)
    predicted, missed, detected_mass = [], [], np.empty(len(poses))
    for i, old in enumerate(previous):
        prior = predict_poisson(models, old, initial)
        sp = replace(
            models["SP"], detection_probability=config.detection_probability * visible[i]
        )
        local = {"VA": models["VA"], "SP": sp}
        predicted.append(prior)
        missed.append(thin_poisson(local, prior, params))
        detected_mass[i] = sum(
            local[kind].detection_probability * c.weight for kind, c in prior.items()
        )
    return tuple(predicted), tuple(missed), detected_mass


def _transpose(matrix):
    return matrix.swapaxes(-1, -2)


def _fit_birth(kind, prior, poses, observations, bs, noise):
    """Gauss-Newton mode and Laplace integral of N(x; m,P) N(z; h(x), R).

    The inverse ray only seeds the solve. The prior, all five observations,
    and the determinant of the local posterior covariance contribute to the
    evidence. The prior's Poisson mass and detection factor are applied later.
    """
    ue = poses[:, None, :]
    points, valid = inverse(kind, observations, ue, bs)
    # Whiten the observation and prior. A reduced QR avoids squaring the
    # condition number for nearly direct paths or sharply resolved angles.
    wr = np.linalg.inv(np.linalg.cholesky(noise))
    wp = np.linalg.inv(np.linalg.cholesky(prior.covariance))
    prior_rows = np.broadcast_to(wp, (*points.shape[:-1], 3, 3))
    for iteration in range(5):
        expected, h, physical = linearize(kind, points, ue, bs)
        rhs = np.concatenate(
            (
                wr @ residual(observations, expected)[..., None],
                wp @ (prior.mean - points)[..., None],
            ),
            axis=-2,
        )
        q, r = np.linalg.qr(np.concatenate((wr @ h, prior_rows), axis=-2))
        if iteration == 4:
            break
        step = np.linalg.solve(r, _transpose(q) @ rhs)[..., 0]
        points = np.where(valid[..., None], points + step, points)

    inverse_r = np.linalg.inv(r)
    covariance = inverse_r @ _transpose(inverse_r)
    # Factor out the prior density at the mode. The same local likelihood
    # volume also scores clutter generated by a uniformly placed scatterer.
    squared = rhs[..., 0] ** 2
    log_det = np.linalg.slogdet(noise)[1] + 2 * np.log(
        np.abs(np.diagonal(r, axis1=-2, axis2=-1))
    ).sum(axis=-1)
    log_volume = -0.5 * (2 * np.log(2 * np.pi) + log_det + squared[..., :5].sum(axis=-1))
    log_prior = -0.5 * (
        3 * np.log(2 * np.pi)
        + np.linalg.slogdet(prior.covariance)[1]
        + squared[..., 5:].sum(axis=-1)
    )
    log_volume = np.where(valid & physical, log_volume, -np.inf)
    return np.exp(log_volume + log_prior), points, covariance, log_volume


def _box_clutter(config, means, covariances, log_volume):
    """Approximate the integral over a 3D box using the fitted Gaussian marginals."""
    lower, upper = np.asarray(config.clutter_box)
    std = np.sqrt(np.diagonal(covariances, axis1=-2, axis2=-1))
    inside = ndtr((upper - means) / std) - ndtr((lower - means) / std)
    rate = config.box_clutter_rate / np.prod(upper - lower)
    return rate * np.prod(inside, axis=-1) * np.exp(log_volume)


def birth_fits(config, priors, poses, scan, noise):
    """Fit each mark once. Return clutter and unnormalized per-pose birth densities."""
    clutter = np.full((len(poses), len(scan.measurements)), config.clutter_density, dtype=float)
    fits = {}
    for kind in KINDS:
        prior = priors.get(kind)
        spatial_clutter = (
            kind == "SP" and config.clutter_box is not None and config.box_clutter_rate > 0
        )
        if not len(scan.measurements) or (
            not spatial_clutter and (prior is None or not config.detection_probability)
        ):
            continue
        if prior is None:
            state = Gaussian(
                np.asarray(config.base_station), np.eye(3) * config.prior_std[1] ** 2
            )
            masses = np.zeros(len(poses))
        else:
            state, masses = prior
        density, means, covariances, log_volume = _fit_birth(
            kind, state, poses, scan.measurements, config.base_station, noise
        )
        if spatial_clutter:
            clutter += _box_clutter(config, means, covariances, log_volume)
        intensity = masses[:, None] * config.detection_probability * density
        if kind == "SP" and config.scatterer_range is not None:
            distance = np.linalg.norm(means - poses[:, None, :3], axis=-1)
            intensity[distance > config.scatterer_range] = 0.0
        fits[kind] = intensity, means, covariances
    return clutter, fits


def first_detections(config, poisson, poses, scan, noise):
    """Return one new-or-clutter factor per path and one candidate per unused hit."""
    priors = {}
    for kind in KINDS:
        component = next((p[kind] for p in poisson if kind in p), None)
        if component is not None:
            masses = np.array([p[kind].weight if kind in p else 0.0 for p in poisson])
            priors[kind] = component.state, masses
    clutter, fits = birth_fits(config, priors, poses, scan, noise)
    evidence = np.zeros_like(clutter)
    newborn = [{} for _ in poses]
    for intensity, _, _ in fits.values():
        evidence += intensity
    total = evidence + clutter
    existence = evidence / total
    for i, j in zip(*np.nonzero(existence > config.existence_threshold), strict=True):
        modes = tuple(
            Mode(kind, float(mass[i, j] / evidence[i, j]), Gaussian(means[i, j], covs[i, j]))
            for kind, (mass, means, covs) in fits.items()
            if mass[i, j] > 0
        )
        label = (scan.frame_id, int(j))
        newborn[i][int(j)] = Landmark(label, float(existence[i, j]), modes)
    return total, newborn


def _hits(kind, points, covariances, poses, scan, bs, noise, gate):
    """Gate and condition local xyz Gaussians with a five-dimensional EKF update."""
    predicted, h, valid = linearize(kind, points, poses, bs)
    delta = residual(scan.measurements, predicted[:, None, :])
    density, gain, posterior = linearized_update(
        covariances[:, None], h[:, None], noise, delta, gate
    )
    rows, columns = np.nonzero(valid[:, None] & (density > 0))
    # A shared R needs only one gain per state, even in a crowded scan.
    indices = columns if noise.ndim == 3 else np.zeros_like(columns)
    means = points[rows] + (gain[rows, indices] @ delta[rows, columns, :, None])[..., 0]
    return rows, columns, density[rows, columns], means, posterior[rows, indices]


def _predict_track(track, config, pose):
    """Condition a missed Bernoulli and its mark distribution on visibility."""
    if track.label is None:
        return 1 - config.los_probability, track, (True,), config.los_probability
    r = track.existence * config.survival_probability
    pd = config.detection_probability
    modes = track.modes
    visible = tuple(
        m.kind != "SP"
        or config.scatterer_range is None
        or np.linalg.norm(m.state.mean - pose[:3]) <= config.scatterer_range
        for m in modes
    )
    if all(visible):
        missed_mass = 1 - pd
    elif not any(visible):
        missed_mass = 1.0
    else:
        masses = [
            m.probability * (1 - pd * seen) for m, seen in zip(modes, visible, strict=True)
        ]
        missed_mass = sum(masses)
        modes = tuple(
            Mode(m.kind, w / missed_mass, m.state) for m, w in zip(modes, masses, strict=True)
        )
    miss = 1 - r + r * missed_mass
    missed = Landmark(track.label, r * missed_mass / miss, modes)
    return miss, missed, visible, r * pd


def alternatives(config: Config, poses, tracks, scan: Scan, noise):
    """Build RFS_Filters miss/hit alternatives, preserving the VA/SP uncertainty."""
    # A local hypothesis may occur in multiple global histories. Evaluate
    # it once per particle and reuse the same immutable successor in each.
    choices = [{} for _ in poses]
    components = defaultdict(list)
    candidates = defaultdict(list)
    for i, local in enumerate(tracks):
        for track in local:
            miss, missed, visible, hit_rate = _predict_track(track, config, poses[i])
            choices[i][track] = Alternatives(miss, missed, np.zeros(len(scan.measurements)), {})
            if hit_rate > 0 and len(scan.measurements):
                for mode, seen in zip(track.modes, visible, strict=True):
                    if seen:
                        components[mode.kind].append((i, track, mode, hit_rate))

    for kind, group in components.items():
        points = np.stack([mode.state.mean for _, _, mode, _ in group])
        covariances = np.stack([mode.state.covariance for _, _, mode, _ in group])
        indices = [i for i, *_ in group]
        hits = _hits(
            kind,
            points,
            covariances,
            poses[indices],
            scan,
            config.base_station,
            noise,
            config.gate,
        )
        for row, j, density, mean, covariance in zip(*hits, strict=True):
            i, track, mode, prob = group[row]
            weight = float(prob * mode.probability * density)
            if weight <= 0:
                continue
            choice = choices[i][track]
            choice.hit_weights[j] += weight
            if kind == "BS":
                choice.detected[int(j)] = track
            else:
                candidates[i, track, int(j)].append((kind, weight, Gaussian(mean, covariance)))
    for (i, track, j), hits in candidates.items():
        choice = choices[i][track]
        total = choice.hit_weights[j]
        modes = tuple(Mode(kind, float(w / total), state) for kind, w, state in hits)
        choice.detected[j] = Landmark(track.label, 1.0, modes)
    return choices


def map_guide(config, poses, tracks_by_pose, scan, noise):
    """Approximate scan probabilities for proposal selection only.

    Use the most likely history, existence decision and mark per track. Keep
    the landmark covariance linearization fixed at the predicted position
    within a group of process draws. The full association is performed
    by the selected backend after the importance-corrected selection.
    """
    groups = defaultdict(list)
    for i, tracks in enumerate(tracks_by_pose):
        for track in tracks:
            if track.label is not None and track.existence > 0.5:
                groups[track.best.kind].append((i, track))
    poses = poses.reshape(len(tracks_by_pose), -1, 5)
    guide = np.zeros(poses.shape[:2])
    for kind, group in groups.items():
        rows = [i for i, _ in group]
        xyz = np.stack([t.best.state.mean for _, t in group])
        cov = np.stack([t.best.state.covariance for _, t in group])
        rates = np.array([t.existence * t.best.probability for _, t in group])[:, None]
        rates *= config.survival_probability * config.detection_probability
        pose = poses[rows]
        values, h, valid = linearize(kind, xyz[:, None, :], pose, config.base_station)
        if kind == "SP" and config.scatterer_range is not None:
            valid &= (
                np.linalg.norm(xyz[:, None, :] - pose[:, :, :3], axis=-1)
                <= config.scatterer_range
            )
        delta = residual(scan.measurements, values[:, :, None])
        density, _, _ = linearized_update(
            cov[:, None, None], h.mean(axis=1)[:, None, None], noise, delta, config.gate
        )
        odds = density.sum(axis=-1) / config.clutter_density
        log_mass = np.log(1 - rates + rates * odds)
        np.add.at(guide, rows, np.where(valid, log_mass, 0.0))
    return guide
