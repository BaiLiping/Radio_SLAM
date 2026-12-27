# Validation and replay

[Quick start](../README.md) · [Filter model](method.md) · [Benchmark driver](../scripts/benchmark.py)

## Frame numbering and independence

The example uses a time-zero prior, 0.5 s sampling, a speed of 22.22 m/s
and a yaw rate of π/10 rad/s. One nominal turn therefore takes 20 s or
40 updates. These settings follow the single-vehicle motion in
[Kim et al., Section VI-A](https://research.chalmers.se/publication/517997/file/517997_Fulltext.pdf).
The [simulator](../radio_slam/experiments/simulation.py) adds process noise on all five
receiver coordinates and creates unlabelled paths with independent missed
detections and clutter. Zero commanded climb still produces a varying
height. All seven methods use 2 m prior standard deviation on each position
coordinate and 0.25 m/√s process noise on each axis. The measurement
standard deviations are 0.2 m and 0.015 rad for each of the four angles.

The first estimate is for frame 1 at 0.5 s. A scan at the prior time would
instead be an update without motion. The prior has an offset and uncertainty.
Reference poses, landmark coordinates and association labels never enter
the filter. The scorer checks source IDs and timestamps for exact alignment.
Tests cover empty scans, irregular IDs, 41-scan replays, changing receiver
height, poisoned reference arrays, conditional likelihoods and pose correction
from a reobserved scatterer without a direct path.

## Paired 40-scan experiments

Each row aggregates 30 synthetic laps, seeds 300–329, with particle seeds
1300–1329. The ten cases share the same scans for each seed.
The particle methods use 64 receiver particles. BP-PF also uses 128 landmark particles per
type per track. The motion baseline integrates the controls from
the prior mean. Direct-path localization considers every measurement as a
possible direct path, with no landmarks or spatial clutter model. The PMBM
prior-sampling case draws one proposal from the prior or motion transition.
The other particle filters use guided sampling. Both BP modes use one association
graph per scan and initialize their shared map from the full set of prior
candidates. iSAM2 updates its trajectory and map incrementally. Online scores
use each estimate as it stood at the end of its scan.

Both iSAM2 and **BA (offline)** use GTSAM and the same
[global nearest neighbour (GNN) assignment](../radio_slam/shared/gnn.py).
They make their own decisions on the same unlabelled scans. iSAM2 uses the
joint uncertainty of the current pose and landmarks. The independent
[bundle adjustment solver](../radio_slam/bundle.py) uses the controls and
direct paths to initialize the poses, and treats pose and landmark errors
as independent during association. It then holds the assignments fixed and
jointly optimizes the trajectory and landmarks over all 40 scans.
Each landmark enters the reported map on its third assigned observation.
BA can use later observations to refine earlier coordinates and uncertainties.

Position, height, heading and clock entries are root mean squared errors over
1,200 estimates. Position includes all three axes. Height isolates the
vertical component. VA and SP are root mean squared **final-scan 3D GOSPA**
in metres, with cutoff 20 m, order 2 and α = 2. The count column gives
the number of trials ending with exactly four virtual anchors and four
scatterers. Correct counts alone do not guarantee accurate locations.

### Python generator

[Per-trial results](python-trials.csv)

| Method | Position (m) | Height (m) | Heading (°) | Clock (m) | VA (m) | SP (m) | Both counts correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 3.330 | 0.930 | 1.619 | 1.326 | — | — | — |
| Direct path | 1.309 | 0.681 | 0.702 | 0.889 | — | — | — |
| PMBM, prior sampling | 1.809 | 1.129 | 0.535 | 1.218 | 4.639 | 4.083 | 28/30 |
| PMBM | 1.102 | 0.763 | 0.357 | 0.669 | 3.529 | 3.256 | 28/30 |
| GNN-PMB | 1.096 | 0.758 | 0.349 | 0.675 | 3.515 | 3.246 | 28/30 |
| PMB | 1.097 | 0.742 | 0.354 | 0.676 | 3.519 | 3.231 | 28/30 |
| BP-EKF | 1.036 | 0.780 | 0.361 | 0.554 | 3.277 | 1.885 | 29/30 |
| BP-PF | 1.177 | 0.869 | 0.385 | 0.638 | 3.581 | 2.101 | 29/30 |
| iSAM2 | 0.551 | 0.341 | 0.280 | 0.336 | 0.965 | 0.741 | 30/30 |
| BA (offline) | 0.313 | 0.245 | 0.200 | 0.125 | 0.965 | 0.747 | 30/30 |

BA converged on all 30 laps and the separate demo. Its full-trajectory
position RMSE was lower than online iSAM2 on all 30 laps. At frame 40,
when both methods had processed the complete lap, position RMSE was
0.289 m for BA and 0.290 m for iSAM2. Both reported the correct final
landmark counts on every lap.

The five particle methods reported one fewer virtual anchor on seed 302.
PMBM, GNN-PMB and PMB also reported one fewer scatterer on seed 323.
All PMB, BP-EKF and BP-PF association graphs converged within their
iteration limits. These results cover one synthetic layout. Particle sampling, visibility,
clutter and measurement uncertainty all affect the errors. Recorded data
and other layouts would be needed to assess field performance.

### Comparing the same source frame

[The frame tables](frame-results.md) show the six online methods alongside
the independent offline BA estimates on each scan.
For each metric, square each lap's error at frame i, average those 30
squares and then take the square root. A row at frame i covers that single
frame. The [full trial CSV](trial-frames.csv) contains 8,400 individual
estimates keyed by simulation seed, filter seed, source frame, timestamp
and method. The independent [default demo](demo-frames.csv) has 280
estimates from seeds 7 and 123 and is excluded from those averages.

All 8,400 estimates have positive height variance. The frame statistic
`height_rms_std_m` is the square root of the mean reported variance,
while `height_rmse_m` measures actual error. Across all frames and laps,
iSAM2 reported 0.399 m RMS height uncertainty against 0.341 m measured
height RMSE. BA reported 0.239 m against 0.245 m.
The five particle methods reported 0.299–0.315 m against
0.742–0.869 m measured error. These gaps suggest that the particle
estimates understate vertical uncertainty on this experiment.

The map scores use the complete reference map, including scatterers that
have yet to come into range. In the 30 synthetic laps the fourth scatterer
first entered the 50 m visibility radius at frame 27 in 19 laps and frame
28 in the other 11. Each particle method had both counts correct in 17 laps
at frame 27 and 28 laps at frame 28. With a three-hit reporting rule,
iSAM2 and BA each reported both counts correctly in 11 laps at frame 29,
23 laps at frame 30 and all 30 laps at frame 38. Visibility was checked
from the reference trajectory after estimation.

### What the iSAM2 and BA checks cover

The [GTSAM checks](../tests/test_isam2.py) compare max-product assignments
with exhaustive enumeration, verify analytic Jacobians with finite
differences and check a known Gaussian posterior with correlated radio
noise. They also test a revisited scatterer without a direct path and
independently permute measurement rows along with their covariances.

The [batch tests](../tests/test_bundle.py) check that both solvers call the
same GNN once per nonempty scan, no row is reused and BA runs GTSAM
Levenberg–Marquardt independently. They verify the batch graph's
Jacobians and marginals in 2D and 3D.

The [benchmark tests](../tests/test_benchmark.py) check that BA runs
independently of the online estimators and verify its trajectory score.
The [CLI tests](../tests/test_bundle_cli.py) cover BA replay and the
installation message when GTSAM is unavailable.

For iSAM2, reshuffling all scans in seeds 300–329 preserved the inferred matches for
all 7,306 input paths after accounting for the new birth row indices.
Maximum differences in pose components, pose covariance entries and
reported landmark coordinates were below 10⁻¹².

An additional iSAM2 run on seeds 400–429 yielded 0.539 m 3D position RMSE,
0.344 m height RMSE and both final counts correct in 29 laps. On seed 421
a scatterer first tracked at frame 38 had only two hits. Setting
`--isam2-min-hits 2` exposed it without changing the pose. These additional
laps use the same layout and are excluded from the paired table.

### What the BP checks cover

The [small-graph tests](../tests/test_bp.py) enumerate a direct path and a
scatterer competing for the same observation. They independently check the
incoming messages, the receiver weights and the existence update. A second
check sums every receiver and landmark particle pair with different cloud
sizes, a visibility cutoff and correlated measurement noise. The
[replay checks](../tests/test_replay.py) exercise the same file format and
source frame IDs across all six online methods.

## Reproduce the results

The recorded trials used Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1 and
[GTSAM 4.3.0](https://github.com/borglab/gtsam/tree/4.3.0). The original
particle baselines used [RFS_Filters d338512](https://github.com/BaiLiping/RFS_Filters/tree/d3385123b78e9f7b09f10db572a28b0ef04fa35b)
and [BP_Filters a134dd3](https://github.com/BaiLiping/BP_Filters/tree/a134dd3318c785f1798f7402b5db8cacc5c8c2da).
New installations use the [pinned shared and tracker libraries](../pyproject.toml).
Floating-point libraries and random-number generators can affect assignment
ties, particle ancestry and later estimates. Run from the repository root
after [installation with GTSAM](../README.md#run-isam2).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/benchmark.py --jobs 4 --output results/python-trials.csv
radio-slam compare --jobs 4 --output results/comparison
```

The second command regenerates the frame tables, plot and three CSV files.
It requires the plotting extra. The two commands can run independently.
Without GTSAM, both commands omit iSAM2 and BA.

## Replay saved scans

Each [JSONL record](../README.md#supply-your-own-scans) carries its own frame
ID, timestamp and controls. The filter processes every record once, including
empty scans. The initial prior does not create an extra output frame.

```bash
radio-slam demo --frames 41 --output results/lap41
radio-slam replay --config results/lap41/config.json --scans results/lap41/scans.jsonl \
  --output results/replayed41
cmp results/lap41/estimates.jsonl results/replayed41/estimates.jsonl
```

With the demo's 0.5 s sampling interval, frame 40 is at 20 s and frame 41
is at 20.5 s. The [replay checks](../tests/test_replay.py) verify that
appending frame 41 preserves the preceding 40 estimates for all six online methods.
