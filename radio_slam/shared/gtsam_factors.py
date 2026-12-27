"""GTSAM factors for the receiver motion and radio geometry."""

from dataclasses import dataclass

import numpy as np
from bayesian_filter.measurement import spherical
from gtsam import CustomFactor, PriorFactorVector, symbol
from gtsam.noiseModel import Diagonal as DiagonalNoise
from gtsam.noiseModel import Gaussian as GaussianNoise

from .geometry import linearize, move, residual, wrap


def motion_model(state, controls):
    """Constant turn and climb with the derivative of translation w.r.t. yaw."""
    predicted = move(state, *controls)
    jacobian = np.eye(len(state))
    jacobian[0, -2] = state[1] - predicted[1]
    jacobian[1, -2] = predicted[0] - state[0]
    return predicted, jacobian


def radio_model(kind, point, ue, bs):
    """Return predicted path, receiver and landmark Jacobians, or reject the ray."""
    dim = len(bs)
    predicted, landmark, valid = linearize(kind, point, ue, bs)
    if not valid:
        return None
    arrival = (bs if kind == "BS" else point) - ue[:dim]
    receiver = np.zeros((len(predicted), len(ue)))
    receiver[0, :dim] = -arrival / np.linalg.norm(arrival)
    receiver[0, -1] = 1.0
    receiver[dim:, :dim] = -spherical(arrival)[1][1:]
    receiver[dim, -2] = -1.0
    if kind == "BS":
        receiver[1:dim, :dim] = spherical(-arrival)[1][1:]
    elif kind == "VA":
        normal = point - bs
        normal = normal / np.linalg.norm(normal)
        mirror = np.eye(dim) - 2 * np.outer(normal, normal)
        receiver[1:dim, :dim] = spherical(-mirror @ arrival)[1][1:] @ mirror
    return predicted, receiver, landmark


@dataclass(frozen=True)
class Receiver:
    """Map graph variables to position, yaw and clock.

    Each pose starts as one vector. A user-specified zero spread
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
        return cls(fixed, {key: np.eye(len(free))[:, free]} if free.any() else {}, {})

    def advance(self, key, free, controls):
        if free.all():
            return Receiver(np.zeros(len(free)), {key: np.eye(len(free))}, {})
        fixed = move(self.offset, *controls)
        blocks = {k: block * ~free[:, None] for k, block in self.blocks.items()}
        turns = self.turns.copy()
        if not free[:2].all():
            for k, block in self.blocks.items():
                if block[-2].any():
                    column = int(block[-2].argmax())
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
            blocks[key] = np.eye(len(free))[:, free]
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
        state[-2] = wrap(state[-2])
        return state, jac


def projected_covariance(engine, *jacobians, pose_size):
    """Project joint graph marginals, retaining shared keys and cross terms."""
    widths = {k: block.shape[1] for jac in jacobians for k, block in jac.items()}
    keys = list(widths)
    if not keys:
        return np.zeros((pose_size * len(jacobians),) * 2)
    if len(keys) == 1:
        cov = engine.marginalCovariance(keys[0])
    else:
        cov = engine.jointMarginalCovariance(keys).fullMatrix()
    rows = []
    for jac in jacobians:
        height = next(iter(jac.values())).shape[0] if jac else pose_size
        rows.append(np.hstack([jac.get(k, np.zeros((height, widths[k]))) for k in keys]))
    transform = np.vstack(rows)
    result = transform @ cov @ transform.T
    return (result + result.T) / 2


def add_initial_prior(graph, values, config):
    key = symbol("x", 0)
    mean, std = np.array(config.initial_mean), np.asarray(config.initial_std)
    free = std > 0
    if free.any():
        values.insert(key, mean[free])
        graph.add(PriorFactorVector(key, mean[free], DiagonalNoise.Sigmas(std[free])))
    return Receiver.initial(key, mean, free)


def add_motion(graph, values, previous, index, controls, process_std, vector):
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
        if free[-2]:
            yaw = np.count_nonzero(free[:-2])
            delta[yaw] = wrap(delta[yaw])
        if jac is not None:
            for i, block in enumerate(blocks.values()):
                jac[i] = -transition[free] @ block
            jac[len(blocks)] = np.eye(len(delta))
        return delta

    guess, _ = previous.evaluate(vector)
    values.insert(key, move(guess, *controls)[free])
    noise = DiagonalNoise.Sigmas(std[free])
    graph.add(CustomFactor(noise, [*previous.blocks, key], error))
    return current


def radio_factor(
    pose, kind, landmark_key, observation, covariance, station, *, reject_invalid=False
):
    """Each factor contains one raw measurement and its own full covariance."""
    keys = list(pose.blocks)
    if landmark_key is not None:
        keys.append(landmark_key)

    def error(_factor, values, jac):
        ue, blocks = pose.evaluate(values.atVector)
        point = values.atVector(landmark_key) if landmark_key is not None else None
        # GTSAM evaluates trial costs more often than it needs Jacobians.
        # An invalid trial must not lower the batch cost by losing an observation.
        if reject_invalid and jac is None:
            expected, _, valid = linearize(kind, point, ue, station, derivatives=False)
            if not valid:
                return np.full_like(observation, 1e12)
            return residual(expected, observation)
        model = radio_model(kind, point, ue, station)
        if model is None:
            if reject_invalid:
                raise ValueError("Invalid radio geometry at batch linearization")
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
