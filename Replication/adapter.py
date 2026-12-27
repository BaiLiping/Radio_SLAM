"""Radio-specific glue for Ge et al. (2022), Sections IV–VI.

Use the same RFS_Filters PMBM and PMB engines as the public particle code.
Their native step() models Cartesian and range-bearing detections. Here the
measurement is a five-channel bistatic path shared with an uncertain receiver.
The extra operation is a joint Gaussian correction for each selected history.
"""

from collections import defaultdict
from dataclasses import replace

import numpy as np
from bayesian_filter.association import gaussian_logpdf
from bayesian_filter.distributions import Gaussian, moment_match
from bayesian_filter.filters import condition_gaussian, joseph_covariance, symmetric
from rfs_filters.filters.pmbm import Hypothesis
from rfs_filters.util.bernoulli import Alternatives, undetected
from rfs_filters.util.mixture import Component
from scipy.linalg import block_diag

from radio_slam import Estimate, Landmark, Mode
from radio_slam.pmbm_slam import ConditionalMapFilter
from radio_slam.pmbm_slam.association import _marked_tomb, pmbm_update
from radio_slam.pmbm_slam.tracks import _predict_track, extract
from radio_slam.shared.geometry import residual, wrap
from radio_slam.shared.gtsam_factors import motion_model
from radio_slam.shared.likelihoods import KINDS, station

from .geometry import birth, path
from .scenario import STEPS


def reduce_map(engine, hypotheses, threshold):
    """Supply joint posterior masses to Radio_SLAM's marked RFS PMB.tomb call.

    A landmark's conditional moments can differ even for the same hit under
    different full assignments. Use one column per retained joint assignment.
    Missing mass goes to a zero-existence dummy. This also handles new labels.
    """
    groups = defaultdict(dict)
    for h, parent in enumerate(hypotheses):
        for track in parent.tracks:
            groups[track.label][h] = track
    alternatives = []
    rows = []
    for label, tracks in groups.items():
        modes = {m.kind: m for t in tracks.values() for m in t.modes}
        dummy = Landmark(label, 0.0, tuple(modes.values()))
        row = np.zeros(1 + len(hypotheses))
        for h, track in tracks.items():
            row[h + 1] = hypotheses[h].weight * track.existence
        row[0] = max(0.0, 1.0 - row[1:].sum())
        alternatives.append(Alternatives(1.0, dummy, row[1:], tracks))
        rows.append(row)
    reduced = _marked_tomb(engine, alternatives, np.array(rows), {}, np.empty(0), threshold)
    return (Hypothesis(1.0, reduced),)


def _joint(prior, parent, detected, noise):
    """Stack selected radio observations and call Bayesian Filter (Eqs. 35–40, 55–58)."""
    blocks = []
    for track in parent.tracks:
        if track in detected:
            j, models = detected[track]
            for mode in track.modes:
                hs, hl, error = models[mode.kind]
                blocks.append((track, mode, j, hs, hl, error[j]))
    if not blocks:
        return prior, parent
    covariance = block_diag(
        prior.covariance, *(mode.state.covariance for _, mode, *_ in blocks)
    )
    H = np.zeros((5 * len(blocks), len(covariance)))
    V = np.zeros((len(H), len(H)))
    innovation = np.empty(len(H))
    for i, (_, _, j, hs, hl, error) in enumerate(blocks):
        rows = slice(5 * i, 5 * i + 5)
        H[rows, :5] = hs
        H[rows, 5 + 3 * i : 8 + 3 * i] = hl
        innovation[rows] = error
        # Identical observations for competing modes have identical noise.
        for k, other in enumerate(blocks):
            if other[2] == j:
                V[rows, 5 * k : 5 * k + 5] = noise[j]
    S = symmetric(H @ covariance @ H.T + V)
    if np.linalg.cond(S) > 1e12:
        gain = covariance @ H.T @ np.linalg.pinv(S, hermitian=True)
        posterior = joseph_covariance(covariance, gain, H, V)
    else:
        gain, posterior = condition_gaussian(covariance, H, V, S)
    shift = gain @ innovation
    posterior = symmetric(posterior)
    ue = Gaussian(prior.mean + shift[:5], posterior[:5, :5])
    updated = defaultdict(list)
    for i, (track, mode, *_) in enumerate(blocks):
        sel = slice(5 + 3 * i, 8 + 3 * i)
        state = Gaussian(mode.state.mean + shift[sel], posterior[sel, sel])
        updated[track].append(replace(mode, state=state))
    tracks = tuple(
        replace(t, modes=tuple(updated[t])) if t in updated else t for t in parent.tracks
    )
    return ue, Hypothesis(parent.weight, tracks)


class JointEK:
    """One Gaussian UE prior with radio observations for the two public RFS engines."""

    def __init__(self, cfg, method):
        if method not in ("EK-PMB-1", "EK-PMB-10", "EK-PMBM-10"):
            raise ValueError(method)
        self.cfg = replace(cfg, filter_name="pmbm", max_hypotheses=int(method.split("-")[-1]))
        self.bs = np.array(cfg.base_station)
        self.ue = Gaussian(np.array(cfg.initial_mean), np.diag(np.square(cfg.initial_std)))
        self.maps = (Hypothesis(1.0, (station(self.bs),)),)
        backend = ConditionalMapFilter(self.cfg)
        self.engine = backend.engine
        self.reducer = None
        if method.startswith("EK-PMB-"):
            self.reducer = ConditionalMapFilter(replace(cfg, filter_name="pmb")).engine
        self.time = cfg.initial_time
        self.history = []
        # Scalar PPP per type (Section VI). Tabulate the RFS missed-detection
        # update once per visible exposure. An SP outside the FoV isn't thinned.
        self.eta = [1.5e-5]
        model = backend.models["VA"]
        params = replace(self.engine.params, poisson_threshold=0)
        term = Component(self.eta[0], Gaussian(self.bs, np.eye(3)))
        for _ in range(STEPS):
            (term,) = undetected([term], model, params)
            self.eta.append(term.weight)

    def _new(self, prior, scan, noise):
        """Ge Appendix A. A new measurement cannot also update the receiver."""
        weights = np.full(len(scan.measurements), self.cfg.clutter_density)
        tracks = {}
        for j, z in enumerate(scan.measurements):
            modes = []
            for kind in KINDS:
                u, C, like = birth(prior.mean, prior.covariance, z, noise[j], kind, self.bs)
                if like <= 0:
                    continue
                exposures = len(self.history)
                if kind == "SP":
                    if np.linalg.norm(u - prior.mean[:3]) > self.cfg.scatterer_range:
                        continue
                    exposures = sum(
                        np.linalg.norm(u - x) <= self.cfg.scatterer_range for x in self.history
                    )
                rate = self.eta[exposures] * self.cfg.detection_probability * like
                if rate > 0:
                    modes.append(Mode(kind, rate, Gaussian(u, C)))
            evidence = sum(m.probability for m in modes)
            weights[j] += evidence
            if evidence > weights[j] * self.cfg.existence_threshold:
                modes = tuple(replace(m, probability=m.probability / evidence) for m in modes)
                tracks[j] = Landmark((scan.frame_id, j), evidence / weights[j], modes)
        return weights, tracks

    def _choices(self, prior, scan, noise):
        """Radio likelihood for each RFS Alternatives row, marginalized over type."""
        choices, detected = {}, {}
        for track in dict.fromkeys(t for parent in self.maps for t in parent.tracks):
            miss, missed, visible, rate = _predict_track(track, self.cfg, prior.mean)
            densities = np.zeros((len(track.modes), len(scan.measurements)))
            models = {}
            for i, mode in enumerate(track.modes):
                if not visible[i] or len(scan.measurements) == 0:
                    continue
                h, hs, hl, valid = path(prior.mean, mode.state.mean, mode.kind, self.bs)
                if not valid:
                    continue
                S = hs @ prior.covariance @ hs.T + hl @ mode.state.covariance @ hl.T + noise
                error = residual(scan.measurements, h)
                models[mode.kind] = hs, hl, error
                densities[i] = rate * mode.probability * np.exp(gaussian_logpdf(error, S))
            hits = densities.sum(0)
            choices[track] = Alternatives(miss, missed, hits, {})
            for j in np.flatnonzero(hits > 0):
                p = densities[:, j] / hits[j]
                p[p < self.cfg.existence_threshold] = 0
                p /= p.sum()
                modes = tuple(
                    replace(m, probability=w) for m, w in zip(track.modes, p, strict=True) if w
                )
                hit = Landmark(track.label, 1.0, modes)
                choices[track].detected[int(j)] = hit
                detected[hit] = j, models
        return choices, detected

    def step(self, scan):
        dt = scan.time_s - self.time
        if dt <= 0:
            raise ValueError("This experiment requires post-motion scans")
        m, F = motion_model(self.ue.mean, (dt, scan.speed, scan.turn_rate))
        P = F @ self.ue.covariance @ F.T + np.diag(np.square(self.cfg.process_std)) * dt
        prior = Gaussian(m, symmetric(P))
        noise = scan.covariance
        if noise is None:
            noise = np.diag(np.square(self.cfg.measurement_std))
        noise = np.broadcast_to(noise, (len(scan.measurements), 5, 5))
        new_weights, newborn = self._new(prior, scan, noise)
        choices, detected = self._choices(prior, scan, noise)
        # This is the repository's normal dispatcher to PMBM.children and
        # PMBM.prune, including Murty ranking and cross-parent normalization.
        hypotheses, _ = pmbm_update(self.engine, self.maps, choices, new_weights, newborn)
        updates = [_joint(prior, h, detected, noise) for h in hypotheses]
        states, maps = zip(*updates, strict=True)
        self.ue = moment_match(states, [h.weight for h in maps])
        self.ue.mean[3] = wrap(self.ue.mean[3])
        self.maps = (
            maps
            if self.reducer is None
            else reduce_map(self.reducer, maps, self.cfg.existence_threshold)
        )
        self.history.append(prior.mean[:3])
        self.time = scan.time_s
        landmarks = extract([self.maps], [1.0], self.cfg.extraction_threshold)
        return Estimate(
            scan.frame_id,
            scan.time_s,
            self.ue.mean,
            self.ue.covariance,
            landmarks,
            hypothesis_counts=np.array([len(hypotheses)]),
        )
