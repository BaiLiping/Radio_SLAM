"""GTSAM factors for the receiver motion and radio geometry."""

from dataclasses import dataclass

import numpy as np
from bayesian_filter.measurement import spherical
from gtsam import CustomFactor, NonlinearFactorGraph, PriorFactorVector, Values, symbol
from gtsam.noiseModel import Diagonal as DiagonalNoise
from gtsam.noiseModel import Gaussian as GaussianNoise

from ..shared.geometry import PLANAR_ROWS, linearize, move, residual, wrap


def motion_model(state, controls):
    """Constant turn and climb with the derivative of translation w.r.t. yaw."""
    predicted = move(state, *controls)
    jacobian = np.eye(5)
    jacobian[0, 3] = state[1] - predicted[1]
    jacobian[1, 3] = predicted[0] - state[0]
    return predicted, jacobian


def radio_model(kind, point, ue, bs, *, planar=False):
    """Return predicted path, receiver and landmark Jacobians, or reject the ray."""
    if planar and point is not None:
        point = np.r_[point, bs[2]]
    predicted, landmark, valid = linearize(kind, point, ue, bs)
    if not valid:
        return None
    arrival = (bs if kind == "BS" else point) - ue[:3]
    receiver = np.zeros((5, 5))
    receiver[0, :3] = -arrival / np.linalg.norm(arrival)
    receiver[0, 4] = 1.0
    receiver[3:, :3] = -spherical(arrival)[1][1:]
    receiver[3, 3] = -1.0
    if kind == "BS":
        receiver[1:3, :3] = spherical(-arrival)[1][1:]
    elif kind == "VA":
        normal = point - bs
        normal = normal / np.linalg.norm(normal)
        mirror = np.eye(3) - 2 * np.outer(normal, normal)
        receiver[1:3, :3] = spherical(-mirror @ arrival)[1][1:] @ mirror
    if planar:
        return predicted[PLANAR_ROWS], receiver[PLANAR_ROWS], landmark[PLANAR_ROWS, :2]
    return predicted, receiver, landmark


@dataclass(frozen=True)
class Receiver:
    """Map graph variables to [x, y, z, yaw, clock].

    Normally each pose is a single five-vector. A user-specified zero spread
    makes a coordinate deterministic given its predecessor. Substitute that
    coordinate directly so neither an artificial noise floor nor a singular
    information matrix enters the covariance calculation.
    """

    offset: np.ndarray
    blocks: dict[int, np.ndarray]
    # Exact horizontal motion with uncertain yaw adds A @ [cos(yaw), sin(yaw)].
    turns: dict[int, tuple[int, np.ndarray]]

    @classmethod
    def initial(cls, key, mean, free):
        fixed = mean.copy()
        fixed[free] = 0.0
        return cls(fixed, {key: np.eye(5)[:, free]} if free.any() else {}, {})

    def advance(self, key, free, controls):
        if free.all():
            return Receiver(np.zeros(5), {key: np.eye(5)}, {})
        fixed = move(self.offset, *controls)
        blocks = {k: block * ~free[:, None] for k, block in self.blocks.items()}
        turns = self.turns.copy()
        if not free[:2].all():
            for k, block in self.blocks.items():
                if block[3].any():
                    column = int(block[3].argmax())
                    dx, dy = fixed[:2] - self.offset[:2]
                    arc = np.array([[dx, -dy], [dy, dx]]) * ~free[:2, None]
                    if k in turns:
                        arc += turns[k][1]
                    if arc.any():
                        turns[k] = (column, arc)
                    fixed[:2] = self.offset[:2]
                    break
        fixed[free] = 0.0
        blocks = {k: block for k, block in blocks.items() if block.any() or k in turns}
        if free.any():
            blocks[key] = np.eye(5)[:, free]
        return Receiver(fixed, blocks, turns)

    def evaluate(self, vector):
        """Read either iSAM2 estimates or the values at a factor linearization."""
        state = self.offset.copy()
        jac = self.blocks.copy()
        for key, block in self.blocks.items():
            value = vector(key)
            state += block @ value
            if key in self.turns:
                column, arc = self.turns[key]
                c, s = np.cos(value[column]), np.sin(value[column])
                state[:2] += arc @ [c, s]
                jac[key] = block.copy()
                jac[key][:2, column] += arc @ [-s, c]
        state[3] = wrap(state[3])
        return state, jac


def projected_covariance(engine, *jacobians):
    """Project joint graph marginals, retaining shared keys and cross terms."""
    widths = {k: block.shape[1] for jac in jacobians for k, block in jac.items()}
    keys = list(widths)
    if not keys:
        return np.zeros((5 * len(jacobians),) * 2)
    if len(keys) == 1:
        cov = engine.marginalCovariance(keys[0])
    else:
        cov = engine.jointMarginalCovariance(keys).fullMatrix()
    rows = []
    for jac in jacobians:
        height = next(iter(jac.values())).shape[0] if jac else 5
        rows.append(np.hstack([jac.get(k, np.zeros((height, widths[k]))) for k in keys]))
    transform = np.vstack(rows)
    result = transform @ cov @ transform.T
    return (result + result.T) / 2


def initial_receiver(engine, config):
    key = symbol("x", 0)
    mean, std = np.array(config.initial_mean), np.asarray(config.initial_std)
    free = std > 0
    if free.any():
        values = Values()
        values.insert(key, mean[free])
        graph = NonlinearFactorGraph()
        graph.add(PriorFactorVector(key, mean[free], DiagonalNoise.Sigmas(std[free])))
        engine.update(graph, values)
    return Receiver.initial(key, mean, free)


def predict(engine, previous, index, controls, process_std):
    """Add only the transition. The propagated estimate is an initial guess."""
    std = np.asarray(process_std) * np.sqrt(controls[0])
    free = std > 0
    key = symbol("x", index)
    current = previous.advance(key, free, controls)
    if not free.any():
        return current

    def error(_factor, values, jac):
        state, blocks = previous.evaluate(values.atVector)
        predicted, transition = motion_model(state, controls)
        delta = values.atVector(key) - predicted[free]
        if free[3]:
            yaw = np.count_nonzero(free[:3])
            delta[yaw] = wrap(delta[yaw])
        if jac is not None:
            for i, block in enumerate(blocks.values()):
                jac[i] = -transition[free] @ block
            jac[len(blocks)] = np.eye(len(delta))
        return delta

    guess, _ = previous.evaluate(engine.calculateEstimateVector)
    values = Values()
    values.insert(key, move(guess, *controls)[free])
    graph = NonlinearFactorGraph()
    noise = DiagonalNoise.Sigmas(std[free])
    graph.add(CustomFactor(noise, [*previous.blocks, key], error))
    engine.update(graph, values)
    return current


def radio_factor(pose, kind, landmark_key, observation, covariance, station):
    """Each factor contains one raw measurement and its own full covariance."""
    keys = list(pose.blocks)
    if landmark_key is not None:
        keys.append(landmark_key)

    def error(_factor, values, jac):
        ue, blocks = pose.evaluate(values.atVector)
        point = values.atVector(landmark_key) if landmark_key is not None else None
        model = radio_model(kind, point, ue, station, planar=len(observation) == 3)
        if model is None:
            # A previously feasible path can become singular during relinearization.
            # Ignore it at this linearization, as in the association gate.
            if jac is not None:
                for i, key in enumerate(keys):
                    jac[i] = np.zeros((len(observation), len(values.atVector(key))))
            return np.zeros(len(observation))
        expected, receiver, landmark = model
        if jac is not None:
            for i, block in enumerate(blocks.values()):
                jac[i] = receiver @ block
            if landmark_key is not None:
                jac[len(blocks)] = landmark
        return residual(expected, observation)

    return CustomFactor(GaussianNoise.Covariance(covariance), keys, error)
