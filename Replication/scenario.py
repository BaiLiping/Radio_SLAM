"""One-lap synthetic radio inputs for Ge et al., JSAC 2022, Sec. VII-A.

The primary scenario uses the printed variances and full multipath OFDM information.
The isolated scenario uses the earlier independent-path approximation
from PMBM_SLAM/replication/ek/paper_scans.m. The fixed scenario changes only the
measurement noise. The source scenario also adopts MATLAB main.m's Q and P0.
All scenarios use probabilistic detection and uniform clutter in measurement space.
"""

import numpy as np

from radio_slam.experiments.simulation import Reference
from radio_slam.model import Config, Scan
from radio_slam.shared.geometry import linearize, measurement, move, wrap

from .channel import channel_covariance

DT = 0.5
SPEED = 22.22
TURN_RATE = np.pi / 10
STEPS = 40
SCENARIOS = ("joint", "isolated", "fixed", "source")


def config(method="pmbm", *, scenario="joint", particles=2000) -> Config:
    """Return a public prior. Config needs process standard deviations per √s."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Expected a scenario in {SCENARIOS}")
    if scenario == "source":
        initial_std = np.array([0.3, 0.3, 0, np.deg2rad(0.3), 0.3])
        step_std = np.array([0.2, 0.2, 0, np.deg2rad(0.2), 0.2])
    else:
        initial_std = np.sqrt([0.3, 0.3, 0, 0.0052, 0.3])
        step_std = np.sqrt([0.2, 0.2, 0, 0.001, 0.2])
    return Config(
        filter_name=method,
        particles=particles,
        initial_candidates=1,
        motion_candidates=1,
        base_station=(0, 0, 40),
        initial_mean=(70.7285, 0, 0, np.pi / 2, 300),
        initial_std=tuple(initial_std),
        process_std=tuple(step_std / np.sqrt(DT)),
        measurement_std=(0.1, 0.01, 0.01, 0.01, 0.01),
        los_probability=0.9,
        detection_probability=0.9,
        scatterer_range=50.0,
        clutter_density=1 / (4 * 200 * np.pi**4),
    )


def _path_variance(z, kind, receiver_distance, station_distance):
    """Approximate diagonal of R for an isolated path, in metres² and radians².

    Assume horizontal half-wavelength square arrays, mean isotropic transmit
    covariance, fully digital reception, independent paths and no combining loss.
    The gain model follows Abu-Shaban et al. (2018), Eq. 45.
    """
    c = 299_792_458
    power = 10 ** ((5 - 30) / 10)
    noise_density = 10 ** ((-174 - 30) / 10)
    gain = (c / (28e9 * 4 * np.pi * receiver_distance)) ** 2
    if kind == "VA":
        gain *= 0.7
    elif kind == "SP":
        gain *= 50 / (4 * np.pi * station_distance**2)
    information = 16 * power * 5.12e-6 * gain / noise_density
    rms_frequency = (200e6 / 64) * np.sqrt((64**2 - 1) / 12)
    tx = np.sqrt(12 / (8**2 - 1)) / np.pi / np.array([np.cos(z[2]), np.sin(z[2])])
    rx = np.sqrt(12 / (4**2 - 1)) / np.pi / np.array([np.cos(z[4]), np.sin(z[4])])
    return np.array([c / (2 * np.pi * rms_frequency), *tx, *rx]) ** 2 / information


def _visible_paths(state, bs, landmarks, radius, variable_noise):
    paths = [("BS", bs)]
    paths.extend(("VA", p) for p in landmarks["VA"])
    paths.extend(("SP", p) for p in landmarks["SP"] if np.linalg.norm(p - state[:3]) <= radius)
    expected, variances = [], []
    for kind, point in paths:
        try:
            z = measurement(kind, point, state, bs)
        except ValueError:
            # A noisy UE can cross a wall. The paper keeps VAs visible there.
            # Continue the same mirror geometry beyond the public visibility mask.
            if kind != "VA":
                raise
            z, _, _ = linearize(kind, point, state, bs, derivatives=False)
        expected.append(z)
        if variable_noise:
            d = np.linalg.norm(point - state[:3])
            variances.append(_path_variance(z, kind, d, np.linalg.norm(point - bs)))
    return np.asarray(expected), np.asarray(variances)


def simulate(seed, scenario="joint") -> tuple[list[Scan], Reference]:
    """Generate unordered measurements and keep all truth in a separate reference."""
    cfg = config(scenario=scenario)
    variable_noise = scenario == "isolated"
    fixed_var = np.square(cfg.measurement_std)
    motion, sensor, clutter, order, phases = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)
    )
    bs = np.array(cfg.base_station)
    landmarks = {
        "VA": np.array([[200, 0, 40], [-200, 0, 40], [0, 200, 40], [0, -200, 40]], float),
        "SP": np.array([[99, 0, 10], [-99, 0, 10], [0, 99, 10], [0, -99, 10]], float),
    }
    # The true starting point is fixed. The filter receives a nonzero prior covariance.
    state = np.array(cfg.initial_mean)
    bias = state[-1]
    scans, states, times = [], {}, {}
    for frame in range(1, STEPS + 1):
        state = move(state, DT, SPEED, TURN_RATE)
        state += motion.normal(size=5) * cfg.process_std * np.sqrt(DT)
        state[3] = wrap(state[3])
        states[frame] = state
        times[frame] = frame * DT

        paths, variances = _visible_paths(
            state, bs, landmarks, cfg.scatterer_range, variable_noise
        )
        pd = np.full(len(paths), cfg.detection_probability)
        pd[0] = cfg.los_probability
        detected = sensor.random(len(paths)) < pd
        z = paths[detected]
        white = sensor.normal(size=z.shape)
        if scenario == "joint":
            blocks = channel_covariance(state, bs, landmarks, phases)
            z += (np.linalg.cholesky(blocks[detected]) @ white[..., None])[..., 0]
        else:
            signal_var = variances[detected] if variable_noise else fixed_var
            z += white * np.sqrt(signal_var)
        z[:, [1, 3]] = wrap(z[:, [1, 3]])

        # Section VII specifies the width, so anchor the window at nominal clock bias.
        count = clutter.poisson(1.0)
        false = clutter.uniform(
            [bias, -np.pi, -np.pi / 2, -np.pi, -np.pi / 2],
            [bias + 200, np.pi, np.pi / 2, np.pi, np.pi / 2],
            (count, 5),
        )
        # Sample clutter covariances from visible paths. Draw indices in both
        # modes so the fixed experiment has identical false hits and row order.
        indices = clutter.integers(len(paths), size=count)
        observations = np.vstack((z, false))
        permutation = order.permutation(len(observations))
        if scenario == "joint":
            covariance = np.concatenate((blocks[detected], blocks[indices]))[permutation]
        elif variable_noise:
            per_path = np.vstack((signal_var, variances[indices]))
            covariance = np.eye(5) * per_path[permutation, :, None]
        else:
            covariance = np.diag(fixed_var)
        scans.append(
            Scan(
                frame,
                times[frame],
                observations[permutation],
                SPEED,
                TURN_RATE,
                covariance=covariance,
            )
        )
    return scans, Reference(states, times, landmarks)
