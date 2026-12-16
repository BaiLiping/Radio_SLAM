"""Predict unseen landmarks and turn first detections into candidate tracks."""

from dataclasses import replace

import numpy as np
from bayesian_filter.distributions import Gaussian
from rfs_filters import BirthModel, Model, PMBParameters
from rfs_filters.util.bernoulli import undetected
from rfs_filters.util.mixture import Component, births

from ..model import Config, Landmark, Mode
from ..shared.likelihoods import KINDS, birth_fits, scatterer_visibility


def spatial_models(config: Config) -> dict[str, Model]:
    """Build spatial Poisson birth priors. Radio paths have their own measurement noise."""
    return {
        kind: Model(
            dimensions=config.dimensions,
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
            # RFS_Filters produces [position, velocity]. A landmark is stationary.
            d = model.dimensions
            state = Gaussian(source.state.mean[:d], source.state.covariance[:d, :d])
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
