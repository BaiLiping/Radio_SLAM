"""A reproducible, unlabelled one-lap experiment and a separate truth scorer."""

from dataclasses import dataclass

import numpy as np
from bayesian_filter.metrics import calculate_gospa

from ..model import Config, Estimate, Scan
from ..shared.geometry import measurement, move, wrap


@dataclass(frozen=True)
class Reference:
    """Simulation-only quantities. The filter and replay reader never import this type."""

    states: dict[int, np.ndarray]
    times: dict[int, float]
    landmarks: dict[str, np.ndarray]


def demo_config(**options) -> Config:
    """A deliberately offset prior, defined independently of the generated trajectory."""
    options.setdefault("initial_candidates", 64)
    options.setdefault("motion_candidates", 32)
    options.setdefault("scatterer_range", 50.0)
    return Config(
        base_station=(0.0, 0.0, 40.0),
        initial_mean=(69.0, -1.0, 0.0, 1.55, 299.0),
        initial_std=(2.0, 2.0, 2.0, 0.04, 2.0),
        **options,
    )


def simulate(config: Config, *, seed=7, frames=40):
    """Generate scans 1..K following a time-zero prior, plus separate evaluation data."""
    if type(frames) is not int or frames < 1:
        raise ValueError("frames must be a positive integer")
    motion, sensor, clutter, order = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    )
    bs = config.base_station
    landmarks = {
        "VA": np.array([[200, 0, 40], [-200, 0, 40], [0, 200, 40], [0, -200, 40]], float),
        "SP": np.array([[99, 0, 10], [-99, 0, 10], [0, 99, 10], [0, -99, 10]], float),
    }
    dt, speed, turn = 0.5, 22.22, np.pi / 10
    state = np.array([speed / turn, 0.0, 0.0, np.pi / 2, 300.0])
    scans, states, times = [], {}, {}
    for frame in range(1, frames + 1):
        state = move(state, dt, speed, turn)
        state += motion.normal(size=5) * config.process_std * np.sqrt(dt)
        state[3] = wrap(state[3])
        states[frame] = state
        times[frame] = config.initial_time + frame * dt
        paths = []
        if sensor.random() < config.los_probability:
            paths.append(measurement("BS", None, state, bs))
        for kind, points in landmarks.items():
            for point in points:
                visible = (
                    kind != "SP"
                    or config.scatterer_range is None
                    or np.linalg.norm(point - state[:3]) <= config.scatterer_range
                )
                if visible and sensor.random() < config.detection_probability:
                    paths.append(measurement(kind, point, state, bs))
        z = np.asarray(paths).reshape(-1, 5)
        z += sensor.normal(size=z.shape) * config.measurement_std
        z[:, [1, 3]] = wrap(z[:, [1, 3]])
        # Uniform clutter in the five measurement coordinates, one expected
        # false hit at the demo density. Clock bias stays in the measured range.
        count = clutter.poisson(config.clutter_density * 400 * 4 * np.pi**4)
        noise = clutter.uniform(
            [250, -np.pi, -np.pi / 2, -np.pi, -np.pi / 2],
            [650, np.pi, np.pi / 2, np.pi, np.pi / 2],
            (count, 5),
        )
        if config.clutter_box is not None:
            count = clutter.poisson(config.box_clutter_rate)
            if count:
                points = clutter.uniform(*config.clutter_box, (count, 3))
                false_paths = measurement("SP", points, state, bs)
                false_paths += clutter.normal(size=false_paths.shape) * config.measurement_std
                false_paths[:, [1, 3]] = wrap(false_paths[:, [1, 3]])
                noise = np.vstack((noise, false_paths))
        observations = np.vstack((z, noise))
        order.shuffle(observations)
        scans.append(Scan(frame, times[frame], observations, speed, turn))
    return scans, Reference(states, times, landmarks)


def score(estimates: list[Estimate], reference: Reference):
    """Join by source ID and verify timestamps before computing any errors."""
    ids = [e.frame_id for e in estimates]
    if ids != list(reference.states):
        raise ValueError("Estimates must cover exactly the reference frames in order")
    rows = []
    for e in estimates:
        if e.time_s != reference.times[e.frame_id]:
            raise ValueError("Estimate timestamp differs from reference")
        delta = e.mean - reference.states[e.frame_id]
        row = dict(
            frame_id=e.frame_id,
            time_s=e.time_s,
            position_m=float(np.linalg.norm(delta[:3])),
            height_m=float(abs(delta[2])),
            heading_deg=float(abs(np.rad2deg(wrap(delta[3])))),
            clock_m=float(abs(delta[4])),
        )
        for kind, truth in reference.landmarks.items():
            xyz = [t.best.state.mean for t in e.landmarks if t.best.kind == kind]
            row[kind.lower() + "_gospa_m"] = calculate_gospa(
                truth, xyz, c=20, dimensions=3
            ).distance
        rows.append(row)
    return rows
