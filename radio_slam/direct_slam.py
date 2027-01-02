"""Two-anchor I/Q adapter for UCSD's Direct-SLAM PyTorch implementation.

Source: https://github.com/meyer-ucsd/CodeReleases/tree/main/Direct-SLAM
Liang, Leitinger and Meyer, Direct Multipath-Based SLAM, IEEE TSP (2025).
"""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DirectConfig:
    """The initial 2D fix and one (x, y) row per physical anchor, in metres."""

    initial_position_m: tuple[float, float]
    anchors_m: tuple[tuple[float, float], tuple[float, float]]
    bandwidth_mhz: int = 300
    intensity_model: str = "B"
    filter_name: str = "direct-slam"

    def __post_init__(self):
        if self.filter_name != "direct-slam":
            raise ValueError("DirectConfig requires filter_name='direct-slam'")
        if type(self.bandwidth_mhz) is not int or self.bandwidth_mhz not in (300, 400, 600):
            raise ValueError("Direct-SLAM bandwidth must be 300, 400 or 600 MHz")
        if self.intensity_model not in ("A", "B", "C"):
            raise ValueError("Direct-SLAM intensity model must be A, B or C")
        for key, shape in (("initial_position_m", (2,)), ("anchors_m", (2, 2))):
            values = np.asarray(getattr(self, key), dtype=float)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{key} must have shape {shape} and finite coordinates")
            rows = values.tolist()
            object.__setattr__(
                self, key, tuple(rows) if values.ndim == 1 else tuple(map(tuple, rows))
            )


@dataclass(frozen=True)
class DirectResult:
    """Per-frame states and noise powers, plus all declared virtual anchors."""

    states: np.ndarray  # (frames, 4), x, y, vx, vy in m and m/step
    noise_power: np.ndarray  # (frames, 2), first frame is initialization only
    anchors: np.ndarray  # (declarations, 5), one-based frame and PA, x, y, P(exists)


@contextmanager
def _backend():
    """Match the upstream single-threaded CPU worker and restore the caller's setting."""
    try:
        import torch
        from dslam import direct, simulation
    except ImportError as error:
        raise ValueError(
            'Direct-SLAM requires the UCSD package and PyTorch. Install with pip install -e ".[direct-slam]"'
        ) from error

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield torch, direct, simulation
    finally:
        torch.set_num_threads(threads)


def simulate_direct(*, frames=40, bandwidth_mhz=300, trial=1, intensity_model="B"):
    """Generate an upstream Fig. 7 prefix. Only the scorer receives the true route."""
    if type(frames) is not int or not 1 <= frames <= 679:
        raise ValueError("Direct-SLAM supports 1 to 679 frames")
    if type(trial) is not int or not 1 <= trial <= 100:
        raise ValueError("Direct-SLAM requires a trial from 1 to 100")
    with _backend() as (torch, _, sim):
        device = torch.device("cpu")
        scene = sim.load_scene(device)
        config = DirectConfig(
            scene.trajectory[:, 0].tolist(),
            scene.positions[:, :2].T.tolist(),
            bandwidth_mhz,
            intensity_model,
        )
        grid = sim.grid(bandwidth_mhz, device)
        seed = sim.trial_seeds(trial, grid.seed_offset).direct
        draws = sim.signal_draws(scene, grid, trial)
        signals = sim.signals(scene, grid, draws)[:, :frames].contiguous().numpy()
        return config, seed, signals, scene.trajectory[:, :frames].T.numpy()


class DirectSLAM:
    """Run the sequential Direct-SLAM tracker on a complete baseband tensor."""

    def __init__(self, config: DirectConfig, *, seed: int = 2001):
        if not isinstance(config, DirectConfig):
            raise ValueError("Direct-SLAM requires DirectConfig and two-anchor I/Q signals")
        # direct.track takes the realization number and derives its seed as 2000 + trial.
        if type(seed) is not int or not 2001 <= seed <= 2100:
            raise ValueError("Direct-SLAM filter_seed must be 2001 to 2100")
        self.config = config
        self.trial = seed - 2000

    def solve(self, signals: np.ndarray) -> DirectResult:
        """Consume float32 I/Q samples in (sample, frame, physical anchor, I/Q) order."""
        with _backend() as (torch, direct, sim):
            cfg = self.config
            grid = sim.grid(cfg.bandwidth_mhz, torch.device("cpu"))
            if (
                not isinstance(signals, np.ndarray)
                or signals.dtype != np.float32
                or signals.ndim != 4
                or signals.shape[0] != grid.count
                or not 1 <= signals.shape[1] <= 679
                or signals.shape[2:] != (2, 2)
                or not np.isfinite(signals).all()
            ):
                raise ValueError(
                    f"Expected finite float32 I/Q signals shaped ({grid.count}, frames, 2, 2) "
                    "with 1 to 679 frames"
                )
            declarations = []
            states, power = direct.track(
                torch.from_numpy(np.ascontiguousarray(signals)),
                grid,
                torch.tensor(cfg.initial_position_m, dtype=torch.float32),
                torch.tensor(cfg.anchors_m, dtype=torch.float32).T,
                self.trial,
                model=cfg.intensity_model,
                declarations=declarations,
            )
            anchors = (
                torch.cat(declarations).numpy()
                if declarations
                else np.empty((0, 5), np.float32)
            )
            return DirectResult(states.T.numpy(), power.T.numpy(), anchors)
