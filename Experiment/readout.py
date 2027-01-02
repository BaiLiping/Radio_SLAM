"""Spatial reduction of the marginal Bernoulli map for the paper comparison."""

from dataclasses import replace

from rfs_filters.util.mixture import Component, prune_and_merge

from radio_slam import Landmark, Mode
from radio_slam.shared.likelihoods import KINDS


def merge_report(estimate):
    """Use the public weighted Gaussian reducer, independently per landmark type.

    Ge specifies gates of 1e-4 and 50 but no distance convention. Here 50 is
    squared Mahalanobis distance in the candidate covariance, as in RFS_Filters.
    Aggregate the per-type first moments of the posterior Bernoullis, then apply
    the public 0.5 reporting threshold. Labels in this scored readout are local
    to one scan and cannot replace the persistent labels of the association engine.
    """
    merged = []
    for kind in KINDS:
        components = [
            Component(track.existence * mode.probability, mode.state)
            for track in estimate.landmarks
            for mode in track.modes
            if mode.kind == kind
        ]
        if not components:
            continue
        for term in prune_and_merge(components, 1e-4, 50.0, len(components)):
            if term.weight > 0.5:
                merged.append(
                    Landmark(
                        (estimate.frame_id, len(merged)),
                        min(1.0, term.weight),
                        (Mode(kind, 1.0, term.state),),
                    )
                )
    return replace(estimate, landmarks=tuple(merged))
