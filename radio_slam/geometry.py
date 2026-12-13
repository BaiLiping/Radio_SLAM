"""Radio geometry in metres and radians, with a world-aligned base station."""

import numpy as np
from rfs_filters.util.range_bearing import spherical, wrap


def residual(observed, expected):
    """Only departure and arrival azimuths cross the angle cut."""
    delta = np.subtract(observed, expected, dtype=float)
    delta[..., [1, 3]] = wrap(delta[..., [1, 3]])
    return delta


def move(states, dt, speed, turn_rate, climb_rate=0.0):
    """Constant turn, horizontal speed and vertical speed, including zero turn."""
    moved = np.array(states, dtype=float, copy=True)
    turn = turn_rate * dt
    angle = moved[..., 3] + turn / 2
    distance = speed * dt * np.sinc(turn / (2 * np.pi))
    moved[..., 0] += distance * np.cos(angle)
    moved[..., 1] += distance * np.sin(angle)
    moved[..., 2] += climb_rate * dt
    moved[..., 3] = wrap(moved[..., 3] + turn)
    return moved


def _dot(a, b):
    return np.sum(a * b, axis=-1, keepdims=True)


def _norm(a):
    return np.linalg.norm(a, axis=-1, keepdims=True)


def linearize(kind, point, ue, bs):
    """Predict paths and their Jacobians w.r.t. a static xyz landmark.

    Leading dimensions broadcast. A VA is the mirror image of the BS.
    Reflecting the incoming direction gives the departure direction without
    dividing by a grazing ray-plane intersection. The validity mask removes
    nonphysical reflections, coincident endpoints and undefined azimuths.
    """
    ue, bs = np.asarray(ue), np.asarray(bs)
    receiver = ue[..., :3]
    if kind == "BS":
        departure = receiver - bs
        arrival = -departure
        length = _norm(arrival)
        valid = length[..., 0] > 1e-8
    elif kind in ("VA", "SP"):
        point = np.asarray(point)
        arrival = point - receiver
        offset = point - bs
        length = _norm(arrival)
        distance = _norm(offset)
        valid = (length[..., 0] > 1e-8) & (distance[..., 0] > 1e-8)
        dr = arrival / np.maximum(length, 1e-8)
        if kind == "SP":
            departure = np.broadcast_to(offset, arrival.shape)
            length = length + distance
            dr = dr + offset / np.maximum(distance, 1e-8)
        else:
            denominator = np.maximum(_dot(offset, offset), 1e-16)
            factor = 2 * _dot(arrival, offset) / denominator
            # The reflection point is point - arrival / factor. It must
            # be strictly between the image and the receiver.
            valid &= factor[..., 0] > 1.0
            departure = factor * offset - arrival
            gradient = 2 * (arrival + offset - factor * offset) / denominator
            derivative = (factor - 1)[..., None] * np.eye(3) + offset[..., :, None] * gradient[
                ..., None, :
            ]
    else:
        raise ValueError("Expected BS, VA or SP")

    depart, jac_depart, valid_depart = spherical(departure)
    arrive, jac_arrive, valid_arrive = spherical(arrival)
    valid = valid & valid_depart & valid_arrive
    predicted = np.stack(
        (
            length[..., 0] + ue[..., 4],
            wrap(depart[..., 1]),
            depart[..., 2],
            wrap(arrive[..., 1] - ue[..., 3]),
            arrive[..., 2],
        ),
        axis=-1,
    )
    if kind == "BS":
        jacobian = np.zeros((*predicted.shape, 3))
    else:
        d_depart, d_arrive = jac_depart[..., 1:, :], jac_arrive[..., 1:, :]
        if kind == "VA":
            d_depart = d_depart @ derivative
        jacobian = np.concatenate((dr[..., None, :], d_depart, d_arrive), axis=-2)
    return predicted, np.where(valid[..., None, None], jacobian, 0.0), valid


def measurement(kind, point, ue, bs):
    """Return [range+bias, AoD az/el, AoA az/el] for a feasible radio path."""
    value, _, valid = linearize(kind, point, ue, bs)
    if not np.all(valid):
        raise ValueError(f"Invalid or singular {kind} path geometry")
    return value


def inverse(kind, observations, ue, bs):
    """Initialize a first hit from an arrival ray and a debiased path length.

    An SP lies on an ellipsoid with BS and UE as foci. A VA lies at the
    full path length from the UE. The later fit uses both angle pairs.
    """
    ue, bs = np.asarray(ue), np.asarray(bs)
    length = observations[..., 0] - ue[..., 4]
    az = observations[..., 3] + ue[..., 3]
    el = np.broadcast_to(observations[..., 4], az.shape)
    ray = np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), axis=-1)
    baseline = ue[..., :3] - bs
    direct = np.linalg.norm(baseline, axis=-1)
    valid = length > direct + 1e-8
    if kind == "SP":
        denominator = length + _dot(ray, baseline)[..., 0]
        distance = (length**2 - direct**2) / (2 * np.maximum(denominator, 1e-8))
    elif kind == "VA":
        distance = length
    else:
        raise ValueError("Expected VA or SP")
    return ue[..., :3] + np.where(valid, distance, 0)[..., None] * ray, valid
