# Radio SLAM

Estimate a moving receiver's 3D position, heading and clock bias while building a
3D map of virtual anchors and scattering points. Each scan is an **unordered set
of radio paths**. The inputs are a known base station, an uncertain initial pose,
motion controls and radio observations.

[Radio_SLAM](radio_slam/) models the radio paths and tracks the receiver (UE)
with particles. Choose a map backend from
[RFS_Filters](https://github.com/BaiLiping/RFS_Filters/tree/d3385123b78e9f7b09f10db572a28b0ef04fa35b)
or [BP_Filter](https://github.com/BaiLiping/BP_Filters).
Fresh installs use the latest BP_Filter code on `main`.

| Filter | Package | How the map informs the receiver |
| --- | --- | --- |
| `pmbm` (default) | RFS_Filters | Score each receiver particle using up to 12 joint assignment histories by default. |
| `gnn-pmb` | RFS_Filters | Keep one highest-weight joint history per receiver particle. |
| `pmb` | RFS_Filters | Solve a separate association graph and keep a multi-Bernoulli map for each receiver particle. |
| `bp-ekf` | BP_Filter | Use one graph per scan and a shared map of Gaussian landmark beliefs. |
| `bp-pf` | BP_Filter | Use one graph per scan and a shared map with a separate particle cloud for each landmark type at each track. |

In both BP modes, the station and previously detected landmarks send evidence
to the UE particles. A new landmark can help localize the UE on later scans.
Resampling the receiver leaves the shared map intact.

## Results by frame

[Compare all 40 frames side by side](docs/frame-results.md#position-rmse-m)
or download the [frame statistics](docs/frame-results.csv) and
[default demo estimates](docs/demo-frames.csv). The [Python simulator](radio_slam/simulation.py)
generates 30 laps. All five filters receive the same observations for each
lap. Errors are root mean squares across laps at each frame.

![Position, heading, clock bias, 3D map errors and correct landmark counts for all five radio filters over 40 frames](docs/frame-results.png)

At frame 20, BP-EKF had the lowest position RMSE (0.655 m). At frame 30,
PMB had the lowest (0.356 m). The drop in scatterer error near frame 28
coincides with the fourth scatterer first entering the 50 m visibility radius.
All five methods ended with the correct counts in 28 of 30 laps.

After [installation](#run-a-lap), regenerate the tables, plot and CSV files
with `radio-slam compare --jobs 4 --output results/comparison`. The
[trial records](docs/trial-frames.csv) include all 6,000 individual estimates.

## Run a lap

Use Python 3.10 or newer and Git. From the repository root, install the package in
a virtual environment. The example runs headlessly.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,plot]"
radio-slam demo --output results/lap --plot
```

Open `results/lap/overview.png`. The demo starts from an offset prior at 0 s.
It uses 64 receiver particles, a fixed receiver height, a 50 m scatterer visibility
radius, random missed detections and clutter. Scans **1 through 40** run from
0.5 s to 20 s. The simulator and particle filter have independent seeds, 7 and
123. The default example recovers four virtual anchors and four scatterers at
the last scan. See [the paired trials](docs/validation.md) for variability.

![One 40-scan synthetic lap with a trajectory, final map, receiver errors and 3D map errors](docs/lap.png)

```bash
radio-slam demo --filter pmb --particles 128 --output results/pmb
radio-slam demo --filter gnn-pmb --output results/single
radio-slam replay --config results/lap/config.json --scans results/lap/scans.jsonl \
  --output results/replayed --plot
cmp results/lap/estimates.jsonl results/replayed/estimates.jsonl
```

To compare both BP methods with PMBM on the **same observations**, override
`--filter` on replay. The saved input files stay unchanged.

```bash
radio-slam replay --config results/lap/config.json --scans results/lap/scans.jsonl \
  --filter bp-ekf --output results/bp-ekf --plot
radio-slam replay --config results/lap/config.json --scans results/lap/scans.jsonl \
  --filter bp-pf --bp-landmark-particles 128 --output results/bp-pf --plot
```

The same filter names work with `demo` and the Python `Config.filter_name`
setting. For example, `radio-slam demo --filter bp-pf --particles 64 --output results/pf`
uses 64 UE particles and the default 128 samples per landmark type. Both
BP modes accept `--bp-max-iterations` and `--bp-tolerance`.

Use a new or empty output directory for each run. Replaying a demo in the same
environment uses only the saved configuration and scans. Reference states and
landmark IDs never enter the filter.

To refresh BP_Filter in an existing environment, even if its version number
has stayed the same, run

```bash
python -m pip install --force-reinstall --no-deps "bp-filters @ git+https://github.com/BaiLiping/BP_Filters.git@main"
```

## Supply your own scans

The configuration JSON has two keys, `config` with [Config](radio_slam/model.py)
settings and `filter_seed` with a nonnegative integer. Start from the demo's
`config.json` or [the example configuration](examples/lap.json). Each line of
`scans.jsonl` is one scan. This example includes an explicit empty scan.

```jsonl
{"frame_id":8,"time_s":0.5,"speed":22.22,"turn_rate":0.314159,"measurements":[[381.5,0.154,-0.515,1.58,0.515]]}
{"frame_id":11,"time_s":1.0,"speed":22.22,"turn_rate":0.314159,"measurements":[]}
```

Each path has **five** entries. Units are metres and radians.

| Column | Meaning |
| --- | --- |
| 1 | Total path length plus receiver clock bias, both in metres. Convert a measured delay in seconds by multiplying by the propagation speed. |
| 2, 3 | Departure azimuth and elevation, pointing from the world-aligned station toward the next point on the path. |
| 4, 5 | Arrival azimuth and elevation, looking from the receiver toward the previous point, relative to receiver yaw. |

Azimuth increases from +x toward +y. Elevation is measured above the horizontal.
The estimator wraps both azimuth residuals. Use `covariance` for a 5 × 5
measurement covariance or one such matrix per row. Otherwise the diagonal
variances come from `measurement_std`.

Frame IDs are nonnegative integers. IDs and timestamps increase strictly, with
gaps allowed. An initial scan at `initial_time` updates once without motion.
Horizontal `speed` (m/s), `turn_rate` (rad/s) and `climb_rate` (m/s) apply over
the interval ending at this timestamp and default to zero. Set vertical prior
and process uncertainty to estimate height. The demo fixes height by setting
both spreads and climb rate to zero.

```python
from radio_slam import RadioSLAM
from radio_slam.io import read_config, read_scans

config, seed = read_config("results/lap/config.json")
slam = RadioSLAM(config, seed=seed)
for scan in read_scans("results/lap/scans.jsonl"):
    estimate = slam.step(scan)
    print(estimate.frame_id, estimate.mean, len(estimate.landmarks))
```

For a single sensor observing range and bearing, the standalone RFS library
also has [2D and 3D nonlinear models](https://github.com/BaiLiping/RFS_Filters/blob/d3385123b78e9f7b09f10db572a28b0ef04fa35b/README.md#track-from-range-and-bearing).
The five-channel adapter here accounts for reflections and receiver clock bias.

## Read the results

| File | Contents |
| --- | --- |
| `trajectory.csv` | Frame, timestamp, pose, clock bias, map counts, effective particle count, resampling flag and association convergence. BP runs include the iteration count. |
| `estimates.jsonl` | Posterior mean and covariance in `[x, y, z, heading, clock_m]` order, landmark labels, existence probabilities and conditional 3D means and covariances for each type. BP runs include association messages and probabilities. |
| `particles.npz` | Pre-resampling particles, weights, log scores, proposal corrections, RFS hypothesis counts (zero for BP) and ancestor indices. An identity row indicates unchanged ancestry. |
| `config.json` | Filter settings and random seed. |
| `scans.jsonl`, `metrics.csv` | Demo inputs and separate truth-based scoring. Replays consume the input file directly. |
| `overview.png` | Optional map with simulation errors or replay diagnostics. |

A landmark label is the frame and zero-based observation index of its first
detection. It has no correspondence to a simulator object ID. Each reported
track includes the probability of each surviving physical interpretation.

For BP, `estimate.bp_association` and the JSONL `bp` object describe the
graph **before** creating or pruning tracks. Rows follow `bp_labels` (JSON
`bp.labels`), with `None` / `null` for the station. Columns retain input path
order. `hit` and `miss` are association probabilities. `unused` includes
new landmarks and clutter, and `birth` gives the new-landmark share of each
path's total probability. The [receiver update](docs/method.md#shared-map-bp)
uses the incoming `to_track` messages.

## Development

```bash
python -m pytest -q
ruff check .
ruff format --check .
python -m build
```

The [model assumptions](docs/method.md) include a single known station, static
landmarks, yaw-only orientation and single-bounce paths. The validation data
are synthetic.
