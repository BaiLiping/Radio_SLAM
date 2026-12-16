"""Predict existing tracks, build possible matches and extract the landmark map."""

from collections import defaultdict

import numpy as np
from bayesian_filter.distributions import Gaussian, moment_match
from rfs_filters.util.bernoulli import Alternatives

from ..model import Config, Landmark, Mode, Scan
from ..shared.likelihoods import gaussian_hits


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
        or np.linalg.norm(m.state.mean - pose[: config.dimensions]) <= config.scatterer_range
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
        hits = gaussian_hits(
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


def combine_modes(by_label, threshold):
    """Recover existence, conditional type probabilities and per-type spatial moments."""
    landmarks = []
    for label, components in by_label.items():
        total = sum(weight for _, weight, _ in components)
        if total <= threshold:
            continue
        by_kind = defaultdict(list)
        for kind, weight, state in components:
            if weight > 0:
                by_kind[kind].append((state, weight))
        modes = []
        for kind, entries in by_kind.items():
            states, weights = zip(*entries, strict=True)
            modes.append(Mode(kind, float(sum(weights) / total), moment_match(states, weights)))
        landmarks.append(Landmark(label, min(1.0, float(total)), tuple(modes)))
    return tuple(landmarks)


def extract(maps, weights, threshold):
    """Marginalize each birth label over global histories and UE particles."""
    by_label = defaultdict(list)
    for particle_weight, hypotheses in zip(weights, maps, strict=True):
        if not particle_weight:
            continue
        for hypothesis in hypotheses:
            for track in hypothesis.tracks:
                if track.label is None:
                    continue
                mass = particle_weight * hypothesis.weight * track.existence
                for mode in track.modes:
                    by_label[track.label].append(
                        (mode.kind, mass * mode.probability, mode.state)
                    )
    return tuple(sorted(combine_modes(by_label, threshold), key=lambda t: t.label))
