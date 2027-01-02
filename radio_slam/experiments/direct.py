"""UCSD two-anchor signal demo, portable replay and readout."""

from dataclasses import asdict

import numpy as np

from ..direct_slam import DirectSLAM, simulate_direct
from ..io import write_csv, write_json, write_jsonl


def demo_direct(output, frames, bandwidth_mhz, trial, intensity_model, plot):
    config, seed, signals, truth = simulate_direct(
        frames=frames,
        bandwidth_mhz=bandwidth_mhz or 300,
        trial=1 if trial is None else trial,
        intensity_model=intensity_model or "B",
    )
    _save_run(output, config, seed, signals, plot, truth)


def run_direct(output, config, seed, path, *, plot=False):
    if path.suffix != ".npy":
        raise ValueError("Expected a .npy file of Direct-SLAM I/Q signals")
    try:
        signals = np.load(path, allow_pickle=False)
    except (ValueError, EOFError) as error:
        raise ValueError(f"Invalid I/Q array in {path}") from error
    _save_run(output, config, seed, signals, plot)


def _save_run(output, config, seed, signals, plot, truth=None):
    result = DirectSLAM(config, seed=seed).solve(signals)
    frames = range(1, len(result.states) + 1)
    landmarks = [[] for _ in frames]
    for k, pa, x, y, mass in result.anchors.tolist():
        landmarks[int(k) - 1].append(
            dict(kind="VA", physical_anchor=int(pa), mean=[x, y], existence=mass)
        )
    estimates, trajectory = [], []
    for k, state, power, va in zip(
        frames, result.states.tolist(), result.noise_power.tolist(), landmarks, strict=True
    ):
        estimates.append(
            dict(frame_id=k, mean=state, noise_power=power if k > 1 else None, landmarks=va)
        )
        trajectory.append(
            dict(
                frame_id=k,
                x_m=state[0],
                y_m=state[1],
                vx_m_per_step=state[2],
                vy_m_per_step=state[3],
                va=len(va),
            )
        )
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", dict(config=asdict(config), filter_seed=seed))
    write_jsonl(output / "estimates.jsonl", estimates)
    write_csv(output / "trajectory.csv", trajectory)
    print(
        f"UCSD Direct-SLAM | {config.bandwidth_mhz} MHz | model {config.intensity_model} "
        f"| {len(frames)} frames | {len(landmarks[-1])} final virtual anchors"
    )
    if truth is not None:
        np.save(output / "signals.npy", signals, allow_pickle=False)
        error = np.linalg.norm(result.states[:, :2] - truth, axis=1)
        write_csv(
            output / "metrics.csv", [dict(frame_id=k, position_m=error[k - 1]) for k in frames]
        )
        print(f"Position RMSE {np.sqrt(np.mean(error**2)):.4f} m")
    if plot:
        from .plot import plot_direct

        plot_direct(output / "overview.png", config, result, truth)
    print(f"Results saved in {output}")
