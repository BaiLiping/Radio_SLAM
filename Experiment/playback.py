"""Build the offline OFDM player with synchronized pose, map and error data."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from radio_slam import RadioSLAM
from radio_slam.io import write_json

from .adapter import JointEK
from .environment import BASE, DATA, load_scans
from .graph_trials import estimate
from .readout import merge_report
from .run import CAP10, EK, GNN, PARTICLE, RBP, fingerprint, particle_model, settings
from .scenario import DT, STEPS, config
from .summarize import LABELS
from .waveform import BS, WALLS

DIRECT = "direct-slam"
EXTRA = ("bp-ekf", "bp-pf", "pmb")
GROUPS = (
    (DIRECT, "isam2", "ba"),
    EK,
    (GNN, CAP10, RBP),
    EXTRA,
)
NAMES = {**LABELS, DIRECT: "Direct-SLAM", "bp-ekf": "BP-EKF", "bp-pf": "BP-PF", "pmb": "PMB"}
TRIALS = (1, 2, 3)


def _track(method, trial):
    """Recover missing landmark positions with the original seeds and readout."""
    scans = load_scans(trial)
    seed = 7100 + trial
    if method in ("isam2", "ba"):
        estimates, _ = estimate(scans, method)
    else:
        if method in EK:
            estimator = JointEK(settings("joint"), method)
        elif method in EXTRA:
            cfg = replace(
                config(method, particles=64), initial_candidates=64, motion_candidates=32
            )
            estimator = RadioSLAM(cfg, seed=seed)
        else:
            family = next(k for k, v in PARTICLE.items() if v == method)
            estimator = particle_model(settings("joint"), family, "joint", seed)
        estimates = (estimator.step(scan) for scan in scans)
    frames = []
    for item in estimates:
        if method not in EXTRA:
            item = merge_report(item)
        frame = {"pose": item.mean.tolist(), "va": [], "sp": []}
        for track in item.landmarks:
            mode = track.best
            frame[mode.kind.lower()].append([*mode.state.mean.tolist(), float(track.existence)])
        frames.append(frame)
    if method not in EXTRA:
        _check(method, trial, frames, scans)
    return frames


def _check(method, trial, frames, scans):
    if method in ("isam2", "ba"):
        path, key = method, "estimates"
    else:
        family = "ek" if method in EK else next(k for k, v in PARTICLE.items() if v == method)
        path, key = f"waveform_{family}", method
    with np.load(DATA / f"{path}.npz") as pack:
        assert pack["seeds"][trial - 1] == BASE + trial
        assert pack["inputs"][trial - 1] == fingerprint(scans)
        stored = pack[key][trial - 1]
    np.testing.assert_allclose([r["pose"] for r in frames], stored[:, :5], rtol=0, atol=1e-8)
    np.testing.assert_array_equal(
        [[len(r["va"]), len(r["sp"])] for r in frames], stored[:, 10:12]
    )


def _direct(trial):
    with np.load(DATA / "direct" / "estimates.npz") as pack:
        assert pack["seeds"][trial - 1] == BASE + trial
        poses = pack["states"][trial - 1]
        rows = pack["anchors"]
    frames = [dict(pose=p.tolist(), va=[], sp=[]) for p in poses]
    for row in rows[rows[:, 0] == trial]:
        frames[int(row[1]) - 1]["va"].append(row[2:].tolist())
    return frames


def _collect(job):
    name, trial, folder = job
    frames = _direct(trial) if name == DIRECT else _track(name, trial)
    if len(frames) != STEPS:
        raise ValueError(f"Incomplete trial {trial} for {name}")
    write_json(folder / f"{name}-{trial}.json", frames)
    print(f"Verified {name} | lap {trial}", flush=True)


def collect(folder, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    tasks = [(name, trial, folder) for group in GROUPS for name in group for trial in TRIALS]
    with ProcessPoolExecutor(jobs) as pool:
        list(pool.map(_collect, tasks))


def build(folder, output):
    names = [name for group in GROUPS for name in group]
    laps = []
    with np.load(DATA / "truth.npz") as pack:
        for i in TRIALS:
            assert pack["seeds"][i - 1] == BASE + i
            tracks = [json.loads((folder / f"{name}-{i}.json").read_text()) for name in names]
            laps.append(
                dict(seed=BASE + i, truth=pack["states"][i - 1].tolist(), tracks=tracks)
            )
    data = dict(
        names=[NAMES[n] for n in names],
        keys=names,
        dt=DT,
        bs=BS.tolist(),
        walls=WALLS.tolist(),
        laps=laps,
    )
    template = Path(__file__).with_name("playback.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(template.replace("/*DATA*/null", payload), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cache", type=Path, default=Path("results/playback"))
    parser.add_argument("--output", type=Path, default=DATA / "playback.html")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if not args.render_only:
        collect(args.cache, args.jobs)
    build(args.cache, args.output)
