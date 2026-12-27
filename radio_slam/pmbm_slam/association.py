"""Rank joint assignments for PMBM and GNN-PMB or compute PMB marginals."""

from collections import defaultdict
from heapq import merge
from itertools import islice

import numpy as np
from rfs_filters.filters.pmbm import Hypothesis
from rfs_filters.util.bernoulli import Alternatives, Bernoulli
from scipy.special import logsumexp, xlogy

from .tracks import combine_modes


def pmbm_update(engine, parents, choices, new_weights, newborn):
    """Use RFS_Filters for assignment, track selection, merging and pruning.

    PMBM.children divides out the product of new-or-clutter factors. These
    cancel within one particle but depend on the pose. Restore them before
    comparing particles, and sum over the retained top K before pruning.
    """
    streams = (engine.children(parent, choices, new_weights, newborn) for parent in parents)
    ranked = list(
        islice(merge(*streams, key=lambda child: child[0], reverse=True), engine.max_hypotheses)
    )
    log_evidence = np.log(new_weights).sum() + logsumexp([weight for weight, _ in ranked])
    return tuple(engine.prune(ranked)), float(log_evidence)


def bethe_log_evidence(misses, hits, new_weights, existing, unused):
    """Approximate the association normalizer from PMB's BP marginals.

    Each binary hit belongs to both a row and a column. Subtract its edge
    entropy once from their joint Bethe entropy. xlogy defines 0 log 0 = 0.
    """
    miss = existing[:, 0]
    hit = existing[:, 1:]
    return float(
        (xlogy(miss, misses) - xlogy(miss, miss)).sum()
        + (xlogy(unused, new_weights) - xlogy(unused, unused)).sum()
        + (xlogy(hit, hits) - xlogy(hit, hit) + xlogy(1 - hit, 1 - hit)).sum()
    )


def _marked_tomb(engine, choices, existing, newborn, unused, threshold):
    """Use PMB.tomb to match position moments separately for each physical type.

    Split the *posterior* mass of an association by kind after BP. A path
    therefore competes once, even if it admits two interpretations. TOMB
    multiplies the miss by its existence and treats a hit as certain.
    """
    labels = []
    alternatives = []
    marginals = []
    for choice, row in zip(choices, existing, strict=True):
        for mode in choice.missed.modes:
            index = len(labels)
            labels.append((choice.missed.label, mode.kind))
            missed = Bernoulli(index, choice.missed.existence * mode.probability, mode.state)
            detected = {}
            joint = np.zeros_like(row)
            joint[0] = row[0]
            for j, track in choice.detected.items():
                for hit in track.modes:
                    if hit.kind == mode.kind:
                        detected[j] = Bernoulli(index, 1.0, hit.state)
                        joint[j + 1] = row[j + 1] * hit.probability
            marginals.append(joint)
            alternatives.append(
                Alternatives(choice.miss_weight, missed, choice.hit_weights, detected)
            )

    new_modes = {}
    unassigned = []
    for j, track in newborn.items():
        for mode in track.modes:
            index = len(labels)
            labels.append((track.label, mode.kind))
            new_modes[len(unassigned)] = Bernoulli(
                index, track.existence * mode.probability, mode.state
            )
            unassigned.append(unused[j])

    reduced = engine.tomb(
        alternatives, np.asarray(marginals), new_modes, np.asarray(unassigned)
    )
    by_label = defaultdict(list)
    for part in reduced:
        label, kind = labels[part.track_id]
        by_label[label].append((kind, part.existence, part.state))
    return combine_modes(by_label, threshold)


def pmb_update(engine, parent, choices, new_weights, newborn, threshold):
    """Call the track-oriented PMB filter's association and marginal reduction."""
    local = [choices[t] for t in parent.tracks]
    misses = np.array([choice.miss_weight for choice in local])
    hits = np.array([choice.hit_weights for choice in local]).reshape(
        len(local), len(new_weights)
    )
    existing, unused = engine.belief_propagation(misses, hits, new_weights)
    log_evidence = bethe_log_evidence(misses, hits, new_weights, existing, unused)
    tracks = _marked_tomb(engine, local, existing, newborn, unused, threshold)
    return (Hypothesis(1.0, tracks),), log_evidence
