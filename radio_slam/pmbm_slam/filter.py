"""PMBM, GNN-PMB and PMB SLAM updates for particle-conditioned landmark maps."""

import numpy as np
from rfs_filters import PMBParameters, make_filter
from rfs_filters.filters.pmbm import Hypothesis

from ..model import Config, Scan
from ..shared.likelihoods import station
from .association import pmb_update, pmbm_update
from .poisson import first_detections, poisson_step, spatial_models
from .tracks import alternatives


def _backend(config: Config, model):
    """The numerical backend is shared. Each particle owns an immutable map history."""
    params = PMBParameters(
        # For PMB prune after adding the VA and SP masses of a track.
        existence_threshold=0 if config.filter_name == "pmb" else config.existence_threshold,
        extraction_threshold=config.extraction_threshold,
    )
    if config.filter_name == "pmb":
        return make_filter("pmb", model=model, params=params)
    return make_filter(
        config.filter_name,
        model=model,
        params=params,
        max_hypotheses=config.max_hypotheses,
        hypothesis_threshold=config.hypothesis_threshold,
    )


class ConditionalMapFilter:
    """Use one RFS_Filters engine to score the separate map of each receiver particle."""

    def __init__(self, config: Config):
        self.config = config
        self.models = spatial_models(config)
        self.engine = _backend(config, self.models["VA"])

    def initial_maps(self):
        """Start each history with the known station and no unseen landmarks."""
        maps = tuple(
            (Hypothesis(1.0, (station(self.config.base_station),)),)
            for _ in range(self.config.particles)
        )
        return maps, tuple({} for _ in maps)

    def update(self, maps, poisson, poses, scan: Scan, noise, initial):
        """Return posterior histories, unseen maps, pose scores and convergence."""
        config = self.config
        predicted, missed, detected_mass = poisson_step(
            config, self.models, poisson, initial, poses, self.engine.params
        )
        new_weights, newborn = first_detections(config, predicted, poses, scan, noise)
        unique = [dict.fromkeys(t for h in parents for t in h.tracks) for parents in maps]
        choices = alternatives(config, poses, unique, scan, noise)
        # The clutter Poisson exponential is common to all poses. The
        # detected Poisson mass can depend on each particle's field of view.
        posterior = []
        scores = np.empty(len(poses))
        converged = True
        for i, parents in enumerate(maps):
            if config.filter_name == "pmb":
                hypotheses, score = pmb_update(
                    self.engine,
                    parents[0],
                    choices[i],
                    new_weights[i],
                    newborn[i],
                    config.existence_threshold,
                )
                converged &= self.engine.converged
            else:
                # GNN-PMB uses the same ranked update with a single hypothesis.
                hypotheses, score = pmbm_update(
                    self.engine, parents, choices[i], new_weights[i], newborn[i]
                )
            posterior.append(hypotheses)
            scores[i] = score - detected_mass[i]
        return posterior, missed, scores, converged
