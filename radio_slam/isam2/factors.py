"""Incremental updates using the same GTSAM factors as standalone BA."""

from gtsam import NonlinearFactorGraph, Values

from ..shared.gtsam_factors import (
    Receiver,
    add_initial_prior,
    add_motion,
    motion_model,
    projected_covariance,
    radio_factor,
    radio_model,
)

__all__ = [
    "Receiver",
    "initial_receiver",
    "motion_model",
    "predict",
    "projected_covariance",
    "radio_factor",
    "radio_model",
]


def initial_receiver(engine, config):
    graph, values = NonlinearFactorGraph(), Values()
    pose = add_initial_prior(graph, values, config)
    if graph.size():
        engine.update(graph, values)
    return pose


def predict(engine, previous, index, controls, process_std):
    graph, values = NonlinearFactorGraph(), Values()
    current = add_motion(
        graph, values, previous, index, controls, process_std, engine.calculateEstimateVector
    )
    if graph.size():
        engine.update(graph, values)
    return current
