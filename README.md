# Radio SLAM

[Watch all 12 methods](Experiment/outputs/waveform/Radio-SLAM.mp4) · [Download the offline player](https://github.com/BaiLiping/Radio_SLAM/raw/refs/heads/main/Experiment/outputs/waveform/playback.html) · [Download all 12 videos and the player](https://github.com/BaiLiping/Radio_SLAM/raw/refs/heads/main/Experiment/outputs/waveform/Radio-SLAM-demos.zip) · [Compare results](Experiment/outputs/waveform/direct/summary.csv)

Track a receiver and map virtual anchors from complex radio signals or
unordered path measurements. The path methods also map scattering points.
The [60 GHz indoor experiment](#compare-the-60-ghz-indoor-survey)
uses **2D positions, yaw and a synchronized clock**. The synthetic lap uses
3D geometry with elevation observations and an uncertain starting pose.

The default method is [GTSAM iSAM2](docs/method.md#gtsam-isam2).
**Both iSAM2 and standalone bundle adjustment (BA) use global nearest neighbour
(GNN) data association.** For each scan, the [shared GNN code](radio_slam/shared/gnn.py)
gates matches by Mahalanobis distance and selects the highest-scoring
one-to-one assignment. A path can match at most one source, and each
source can claim at most one path. Misses, new landmarks and clutter are
allowed. The two methods predict poses and landmarks independently, so
their assignments can differ.

The path methods use [Bayesian Filter](https://github.com/BaiLiping/Bayesian_Filter/tree/v0.1.0)
for Gaussian states, sensor geometry and scoring. The particle methods use [RFS_Filters](https://github.com/BaiLiping/RFS_Filters)
and [BP_Filters](https://github.com/BaiLiping/BP_Filters) implementations.
We integrated these public filters independently of the original paper authors.

**[Find the code for each SLAM method](radio_slam/README.md)** or follow a filter link below.

| Filter | Package | How the map informs the receiver |
| --- | --- | --- |
| [`isam2`](radio_slam/isam2/smoother.py) (default) | GTSAM 4.3 | Use GNN and update the trajectory and map incrementally. |
| [`ba`](radio_slam/bundle.py) (offline) | GTSAM 4.3 | Use GNN and jointly fit all poses and landmarks with batch Levenberg–Marquardt. |
| [`direct-slam`](#run-direct-slam) (optional) | [UCSD Direct-SLAM](https://github.com/meyer-ucsd/CodeReleases/tree/main/Direct-SLAM) | Update the receiver and virtual anchors directly from complex baseband signals. |
| [`pmbm`](radio_slam/pmbm_slam/filter.py) | RFS_Filters | Score each receiver particle using up to `max_hypotheses` joint assignment hypotheses (12 in the demo). |
| [`gnn-pmb`](radio_slam/pmbm_slam/association.py) | RFS_Filters | Keep one highest-weight joint hypothesis per receiver particle. |
| [`pmb`](radio_slam/pmbm_slam/association.py) | RFS_Filters | Solve a separate association graph and keep a multi-Bernoulli map for each receiver particle. |
| [`bp-ekf`](radio_slam/bp_slam/filter.py) | BP_Filters | Use one graph per scan and a shared map of Gaussian landmark beliefs. |
| [`bp-pf`](radio_slam/bp_slam/filter.py) | BP_Filters | Use one graph per scan and a shared map with a separate particle cloud for each landmark type at each track. |

## OFDM experiment
[Direct-SLAM experiment](Experiment/DIRECT.md) · [All nine methods by frame](Experiment/outputs/waveform/direct/frames.csv) · [Eight path methods](Experiment/outputs/waveform/frame-results.md) · [OFDM environment](Experiment/WAVEFORM.md) · [Path experiment report](Experiment/outputs/waveform/report.pdf) · [Failure analysis](Experiment/outputs/waveform/diagnosis.pdf)

The [video](Experiment/outputs/waveform/Radio-SLAM.mp4) follows the first
40-frame lap with one chapter per method. Save the [interactive player](Experiment/outputs/waveform/playback.html)
and open it locally to switch methods at the same frame on any of three laps.
It also includes BP-EKF, BP-PF and PMB as additional demonstrations.

**How our simulation differs.** Our reading of [Equations 3–4](https://research.chalmers.se/publication/529031/file/529031_Fulltext.pdf#page=4)
and [Section VII-A](https://research.chalmers.se/publication/529031/file/529031_Fulltext.pdf#page=11)
is that Ge et al. likely simulated detections directly. Each visible path
had a 90% chance of detection. For detected paths, they appear to have
added Gaussian noise to the delay and angles using a covariance derived
from the channel Fisher information matrix, with clutter generated separately.
The paper does not say whether they synthesized noisy OFDM pilot samples.

[Our simulator](Experiment/waveform.py) explicitly generates a noisy 28 GHz
OFDM pilot grid. It uses the same noise realization across paths to compute
delay and angle errors around the simulated rays. Detection and clutter are
sampled separately. The eight path methods receive those unlabelled path
estimates and uncertainties. Our [Direct-SLAM adaptation](Experiment/direct_slam.py)
receives the noisy 64 × 16 × 16 complex grid before channel estimation.
All methods use the same receiver prior and motion controls. Only the path
methods see the simulated missed detections and false alarms. Direct-SLAM
uses the vertical-wall model and estimates virtual anchors only.

| Method | Trials | Mean position RMSE (m) | Mean time per online step (ms) |
| --- | ---: | ---: | ---: |
| EK-PMB, γ = 10 | 1,000 | 0.953 | 8.03 |
| EK-PMB, γ = 1 | 1,000 | 1.021 | 7.80 |
| EK-PMBM, γ = 10 | 1,000 | 0.993 | 9.57 |
| GNN-PMB, 1 hypothesis | 10 | 0.856 | 576.41 |
| RBP-PMBM, up to 10 hypotheses | 10 | 0.816 | 742.71 |
| RBP-PMBM, up to 20 hypotheses | 10 | 0.816 | 758.08 |
| iSAM2 online | 1,000 | 0.145 | 30.80 |
| [Direct-SLAM on OFDM pilots](Experiment/outputs/waveform/direct/trials.csv) | 1,000 | 0.123 | [13.85](Experiment/outputs/waveform/direct/timing.csv) |
| Standalone bundle adjustment (offline) | 1,000 | 0.069 | — |

We computed position RMSE over 40 steps per trial and averaged across
trials. GNN-PMB and RBP-PMBM used 2,000 particles with the same ten seeds.
Hypothesis limits apply per particle. We measured runtime separately on one
CPU core using the first 40-scan trajectory, including map readout.
The [matched comparison](Experiment/outputs/waveform/direct/summary.csv)
also reports every method on just those ten seeds.

**Online iSAM2 and standalone bundle adjustment (BA)** used the same
40,000 scans. Each method ran GNN independently. BA used the
whole lap and took **479.3 ms per 40-scan solve**, including map readout.
At frame 1, position RMSE across trials was 0.429 m for iSAM2 and 0.082 m
for BA. By frame 40, it was 0.068 m for iSAM2 and 0.075 m for BA.
Both final landmark counts were correct on 32 laps for iSAM2 and 30 for BA.
Three BA runs reached the 50-iteration limit and remain in the averages.

[Results and configuration](Experiment/WAVEFORM.md#isam2-and-offline-bundle-adjustment)
· [Per-trial results](Experiment/outputs/waveform/graph_trials.csv)
· [iSAM2 timing](Experiment/outputs/waveform/isam2_timing.csv)
· [BA timing](Experiment/outputs/waveform/ba_timing.csv)

We retained all trials. For EK-PMBM, the ten highest RMSEs accounted for
about 40% of the sum across 1,000 trials.

The exact pilot weights, receiver combining and merge convention were
unavailable. The public particle method retains Gaussian spatial priors and
linearized landmark updates. The EK variants use a radio adapter and the
public RFS engines. See the [implementation audit](Experiment/README.md#public-code-used).

![The physical scene and an example 64-tone received signal](Experiment/outputs/waveform/environment.png)

## Run Direct-SLAM

Install the optional [UCSD PyTorch package](https://github.com/meyer-ucsd/CodeReleases/tree/18435caf88446e7a9033a97dc42e98376d23ddd5/Direct-SLAM).
From the repository root, run our single-station OFDM experiment on the
first ten saved seeds with

```bash
python -m pip install -e ".[direct-slam]"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m Experiment.direct_trials --trials 10 --jobs 4 --output results/direct-ofdm
```

For UCSD's original two-anchor example, use the same installation and run

```bash
radio-slam demo --filter direct-slam --frames 40 --trial 1 --bandwidth-mhz 300 \
  --intensity-model B --output results/direct --plot
radio-slam replay --config results/direct/config.json --signals results/direct/signals.npy \
  --output results/direct-replay --plot
```

The example takes 1–679 steps, trial 1–100, bandwidth 300, 400 or 600 MHz
and intensity model A, B or C. The first step initializes the receiver.
Replay consumes only the saved configuration and a finite float32 I/Q array
in sample, frame, physical anchor, I/Q order. The sample counts are 31, 41
and 61 respectively. Each frame has two anchors and two I/Q components.
See [signal inputs, output fields and assumptions](Experiment/DIRECT.md).
The lap and indoor path comparisons require path scans, so they keep their
existing method lists.

## Run iSAM2

Use Python 3.12 and Git for the tested setup. From the repository root run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,plot]"
radio-slam demo --output results/lap --plot
```

A standard install includes [GTSAM 4.3.0](https://pypi.org/project/gtsam/4.3.0/#files)
on supported Linux and macOS systems with CPython 3.11–3.14. On Python 3.10
or systems without GTSAM, select a particle method such as `--filter pmbm`.
Both iSAM2 and standalone BA require GTSAM.

The iSAM2 backend checks whether each path is direct, comes from an
existing or new landmark, or is clutter. A second matching observation adds a
landmark to the graph along with both raw measurements. By default the map
reports it after three matches. Use `--isam2-min-hits 2` for earlier readout.
The reporting threshold leaves the pose update unchanged.

### Standalone bundle adjustment

Run [bundle adjustment](radio_slam/bundle.py) directly on unlabelled scans
and motion controls. BA runs GNN on each scan, then passes the selected
observations, motion constraints and priors to GTSAM’s
[`LevenbergMarquardtOptimizer`](https://github.com/borglab/gtsam/blob/4.3.0/gtsam/nonlinear/LevenbergMarquardtOptimizer.h).
It estimates all poses and landmarks offline without running iSAM2 or
reading its output. GTSAM computes the marginal covariances.

```bash
radio-slam demo --filter ba --output results/lap-ba --plot
radio-slam replay --config results/lap-ba/config.json --scans results/lap-ba/scans.jsonl \
  --filter ba --output results/replayed-ba --plot
```

`--bundle-adjustment` is an alias for `--filter ba`. Both commands write the
offline results directly to the chosen directory. In Python, use
`BundleAdjustment(config).solve(scans)` to get one estimate per frame.
[How the solver works](docs/method.md#offline-bundle-adjustment).

## Compare the 60 GHz indoor survey

[Direct-SLAM from original I/Q](Experiment/INDOOR_DIRECT.md) · [Download the 60 GHz player](https://github.com/BaiLiping/Radio_SLAM/raw/refs/heads/main/Experiment/outputs/indoor-direct/index.html) · [Scores by seed](Experiment/outputs/indoor-direct/summary.csv)

The single-station Direct-SLAM adaptation processed all 45 raw sweeps.
With only the starting receiver pose and a velocity prior, position RMSE
averaged 0.340 m over five filter seeds. Disabling reflection mapping gave
0.309 m. The **Direct-SLAM panel** compares this motion model with exact
survey increments. The curves use seed 123. The table shows both that seed
and the average of five runs on the same recordings.

The seven path panels compare three inputs from [60 GHz Indoor Data](https://github.com/BaiLiping/60GHz_Indoor_Data)
across the same 45 frames. Each curve shows the horizontal position error of
the SLAM method named in its panel. The **combined** run uses the MATLAB
strongest beam in place of its matching IEEE 99% path at each position.
That gives 45 MATLAB measurements and 222 other IEEE paths, with each match
counted once. [See the matches by frame](docs/indoor/tables/combined/combination.csv).

The [2D path table viewer](docs/indoor/tables/index.html) opens on the combined
run. The selector also includes the five individual sources for comparison.
See the [summary by input and method](docs/indoor/tables/summary.csv).

[Download the offline comparison](https://github.com/BaiLiping/Radio_SLAM/raw/refs/heads/main/docs/indoor/index.html)
and open it in a browser to switch between the original and expanded paths at any frame.
The [experiment notes](docs/indoor.md) explain the assumptions and include a separate
test of all 10,609 components.

**Position RMSE over 45 survey frames** is shown below for the two GTSAM
methods. Both use global nearest neighbour (GNN) to assign paths in 2D.
iSAM2 reports each pose online. BA fits the entire survey in one batch.

| Input | Paths | iSAM2 (m) | Standalone BA (m) | All seven methods |
| --- | ---: | ---: | ---: | --- |
| Original representative paths | 565 | 0.246 | 0.259 | [Frame estimates](docs/indoor/canonical/frame-results.csv) |
| Original paths plus 1,171 extra peaks | 1,736 | 0.220 | 0.198 | [Frame estimates](docs/indoor/expanded/frame-results.csv) |
| MATLAB strongest beam + IEEE 99% | 267 | 0.213 | 0.243 | [Frame estimates](docs/indoor/tables/combined/frame-results.csv) |

![Horizontal errors across the 45 survey frames for seven path methods and Direct-SLAM on raw I/Q, with separate RMSE tables](docs/indoor/comparison.png)

[Original vs. expanded per-frame changes](docs/indoor/peak-impact.csv) · [Paired survey summary](docs/indoor/summary.csv)

With the environment above, clone the data alongside this repository if needed.

```bash
git clone https://github.com/BaiLiping/60GHz_Indoor_Data.git ../60GHz_Indoor_Data
radio-slam indoor --data ../60GHz_Indoor_Data --paths tables --jobs 6 \
  --output results/indoor-tables
radio-slam indoor --data ../60GHz_Indoor_Data --paths paired --jobs 6 \
  --output results/indoor
python scripts/plot_indoor.py results/indoor --tables results/indoor-tables --direct Experiment/outputs/indoor-direct
```

Open `results/indoor/index.html` to step through the new run.
Each of the seven methods receives the same scans and exact survey increments
within each run. These increments already reproduce the surveyed route, so the
errors measure deviations under the assumed process noise and radio updates.

## Results by frame

[Compare all 40 frames side by side](docs/frame-results.md#position-rmse-m)
or download the [frame statistics](docs/frame-results.csv) and
[default demo estimates](docs/demo-frames.csv). The [Python simulator](radio_slam/experiments/simulation.py)
generates 30 laps. The six online filters and standalone BA use the same
scans. All estimate height with 2 m initial uncertainty and 0.25 m/√s motion
noise on each position axis. **iSAM2** reports each estimate as that scan
arrives. The dashed **BA (offline)** curve uses the entire lap, including
later observations.

![Position, height, heading, clock bias, 3D map errors, height uncertainty and correct landmark counts over 40 frames](docs/frame-results.png)

Across the [30 synthetic laps](docs/validation.md), 3D position RMSE was
**0.551 m for iSAM2** and **0.313 m for standalone BA**. Height RMSE was
0.341 m and 0.245 m, respectively. At frame 40, position RMSE was 0.290 m
for iSAM2 and 0.289 m for BA. Both reported four virtual anchors and four
scatterers on all 30 laps by frame 38.

Regenerate the tables, plot and CSV files with
`radio-slam compare --jobs 4 --output results/comparison`. The
[trial records](docs/trial-frames.csv) include 7,200 online and 1,200 offline estimates.
Without GTSAM the comparison runs the five particle methods.

## Replay a lap

Open `results/lap/overview.png` from the [iSAM2 demo](#run-isam2). The demo
starts from an offset prior at 0 s and uses a noisy 3D trajectory, a 50 m
scatterer visibility radius, random missed detections and clutter. Scans
**1 through 40** run from 0.5 s to 20 s. With simulation seed 7, iSAM2
recovers four virtual anchors and four scatterers at the last scan.
See [the paired trials](docs/validation.md) for variability.

![Default iSAM2 lap with a trajectory, final map, receiver errors and 3D map errors](docs/lap.png)

Replay uses the saved `config.filter_name` when present and defaults to
`isam2` when the field is absent. The following commands reproduce the demo
estimates and check that they match byte for byte.

```bash
radio-slam replay --config results/lap/config.json --scans results/lap/scans.jsonl \
  --output results/replayed --plot
cmp results/lap/estimates.jsonl results/replayed/estimates.jsonl
```

To compare PMBM and both BP methods with iSAM2 on the **same observations**,
override `--filter` on replay. The saved input files stay unchanged.
These particle methods use 64 receiver particles and seed 123 in the demo.

```bash
radio-slam replay --config results/lap/config.json --scans results/lap/scans.jsonl \
  --filter pmbm --output results/pmbm-replay --plot
radio-slam replay --config results/lap/config.json --scans results/lap/scans.jsonl \
  --filter bp-ekf --output results/bp-ekf --plot
radio-slam replay --config results/lap/config.json --scans results/lap/scans.jsonl \
  --filter bp-pf --bp-landmark-particles 128 --output results/bp-pf --plot
```

The same filter names work with `demo` and the Python `Config.filter_name`
setting. BP-PF uses 128 samples per landmark type by default. Both BP modes
accept `--bp-max-iterations` and `--bp-tolerance`.

```bash
radio-slam demo --filter pmb --particles 128 --output results/pmb
radio-slam demo --filter gnn-pmb --output results/single
```

Use a new or empty output directory for each run. Replaying a demo in the same
environment uses only the saved configuration and scans. Reference states and
landmark IDs never enter the filter.

[Installation](pyproject.toml) pins the three libraries to compatible Git
commits. To update an existing environment after pulling this checkout, run
`python -m pip install --upgrade -e ".[dev,plot]"`.

## Supply your own path scans

The configuration JSON has two keys, `config` with [Config](radio_slam/model.py)
settings and `filter_seed` with a nonnegative integer. Start from the demo's
`config.json` or [the example configuration](examples/lap.json). Each line of
`scans.jsonl` is one scan. This example includes an explicit empty scan.

```jsonl
{"frame_id":8,"time_s":0.5,"speed":22.22,"turn_rate":0.314159,"measurements":[[381.5,0.154,-0.515,1.58,0.515]]}
{"frame_id":11,"time_s":1.0,"speed":22.22,"turn_rate":0.314159,"measurements":[]}
```

Each 3D path has **five** entries. Units are metres and radians.

| Column | Meaning |
| --- | --- |
| 1 | Total path length plus receiver clock bias, both in metres. Convert a measured delay in seconds by multiplying by the propagation speed. |
| 2, 3 | Departure azimuth and elevation, pointing from the world-aligned station toward the next point on the path. |
| 4, 5 | Arrival azimuth and elevation, looking from the receiver toward the previous point, relative to receiver yaw. |

Azimuth increases from +x toward +y. Elevation is measured above the horizontal.
The estimator wraps both azimuth residuals. Use `covariance` for a 5 × 5
measurement covariance or one such matrix per row. Otherwise the diagonal
variances come from `measurement_std`.

For a planar replay, set `planar` to true on every scan and supply only columns
1, 2 and 4. Use three measurement standard deviations or 3 × 3 covariances.
Set `base_station` to `[x, y]` and use `[x, y, heading, clock_m]` for the
receiver mean, prior and process standard deviations. Omit climb and elevation.
See the [2D configuration](docs/indoor/expanded/config.json).
Positive `lateral_speed` means motion
to the receiver's left, independent of forward `speed`.

Frame IDs are nonnegative integers. IDs and timestamps increase strictly, with
gaps allowed. An initial scan at `initial_time` updates once without motion.
Horizontal `speed` (m/s), `turn_rate` (rad/s) and `climb_rate` (m/s) apply over
the interval ending at this timestamp and default to zero. Even with zero
commanded climb, height varies in the demo because `process_std[2]` is positive.
Replays honor the supplied `initial_std` and `process_std`, including older
configurations with explicitly fixed height.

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
The radio models here account for reflections and receiver clock bias.

## Read the path results

| File | Contents |
| --- | --- |
| `trajectory.csv` | Frame, timestamp, pose, clock bias and map counts. Only 3D runs include height and its standard deviation. Particle runs include ESS and resampling, BP includes iteration count, and both iSAM2 and BA include path counts by decision. |
| `estimates.jsonl` | Estimate and covariance in position, heading, clock order. Position and landmark means have two coordinates in 2D and three in 3D. BP includes probabilities. iSAM2 and BA include hard associations. |
| `particles.npz` | Particle methods only. Pre-resampling particles, weights, log scores, proposal corrections, RFS hypothesis counts (zero for BP) and ancestor indices. An identity row indicates unchanged ancestry. |
| `config.json` | Filter settings and random seed. |
| `scans.jsonl`, `metrics.csv` | Demo inputs and separate truth-based scoring. Replays consume the input file directly. |
| `overview.png` | Optional map with simulation errors or replay diagnostics. |

A landmark label is the frame and zero-based observation index of its first
detection. It has no correspondence to a simulator object ID.

For iSAM2, `estimate.isam2_association` and JSON `isam2.paths` follow the
input row order. Each entry gives the decision (`BS`, `VA`, `SP`, `new`
or `clutter`), its birth label when applicable, and the number of hits.
The continuous graph conditions on the selected type and association.
Reported tracks carry unit weights for those decisions. Particle fields
are null in JSON and blank in CSV.

For standalone BA, `estimate.bundle_association` and JSON `ba.paths`
give each row’s assignment (`BS`, `VA`, `SP` or `clutter`). Each landmark
label refers to its first matched row. BA reports the landmark from its
third matched scan onward by default.

For BP, `estimate.bp_association` and the JSONL `bp` object describe the
graph **before** creating or pruning tracks. Rows follow `bp_labels` (JSON
`bp.labels`), with `None` / `null` for the station. Columns retain input path
order. `hit` and `miss` are association probabilities. `unused` includes
new landmarks and clutter, and `birth` gives the new-landmark share of each
path's total probability. The [receiver update](docs/method.md#shared-map-bp)
uses the incoming `to_track` messages.

## Development

```bash
python -m pytest -q tests Experiment
ruff check .
ruff format --check .
python -m build
```

The [path model assumptions](docs/method.md) include a single known station, static
landmarks, yaw-only orientation and single-bounce paths. The validation data
are synthetic.
