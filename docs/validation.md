# Validation and MATLAB replay

[Quick start](../README.md) · [Filter model](method.md) · [Benchmark driver](../scripts/benchmark.py)

## Frame numbering and independence

The example uses a time-zero prior, 0.5 s sampling, a speed of 22.22 m/s
and a yaw rate of π/10 rad/s. One nominal turn therefore takes 20 s or
40 updates. These settings follow the single-vehicle motion in
[Kim et al., Section VI-A](https://research.chalmers.se/publication/517997/file/517997_Fulltext.pdf).
The [simulator](../radio_slam/simulation.py) adds process noise and creates
unlabelled paths with independent missed detections and clutter.

The first estimate is for frame 1 at 0.5 s. A scan at the prior time would
instead be an update without motion. The prior has an offset and uncertainty.
Reference poses, landmark coordinates and association labels never enter
the filter. The scorer checks source IDs and timestamps for exact alignment.
Tests cover empty scans, irregular IDs, 41 input cells, changing receiver
height, poisoned reference arrays, conditional likelihoods and pose correction
from a reobserved scatterer without a direct path.

## Paired 40-scan experiments

Each row aggregates 30 synthetic laps, seeds 300–329, with filter seeds
1300–1329. The eight cases use the same scans for each seed.
There are 64 receiver particles. BP-PF also uses 128 landmark particles per
type per track. The motion baseline integrates the controls from
the prior mean. Direct-path localization considers every measurement as a
possible direct path, with no landmarks or spatial clutter model. The PMBM
prior-sampling case draws one proposal from the prior or motion transition.
The other filters use guided sampling. Both BP modes use one association
graph per scan and initialize their shared map from the full set of prior
candidates.

Position, heading and clock entries are root mean squared errors over
1,200 estimates. VA and SP are root mean squared **final-scan 3D GOSPA**
in metres, with cutoff 20 m, order 2 and α = 2. The count column gives
the number of trials ending with exactly four virtual anchors and four
scatterers. Correct counts alone do not guarantee accurate locations.

### Python generator

[Per-trial results](python-trials.csv)

| Method | Position (m) | Heading (°) | Clock (m) | VA (m) | SP (m) | Both counts correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 3.198 | 1.619 | 1.326 | — | — | — |
| Direct path | 0.900 | 0.639 | 0.541 | — | — | — |
| PMBM, prior sampling | 1.212 | 0.585 | 0.646 | 4.529 | 4.309 | 27/30 |
| PMBM | 0.689 | 0.353 | 0.396 | 3.499 | 2.904 | 28/30 |
| GNN-PMB | 0.685 | 0.348 | 0.396 | 3.488 | 2.895 | 28/30 |
| PMB | 0.683 | 0.346 | 0.393 | 3.475 | 2.890 | 28/30 |
| BP-EKF | 0.665 | 0.360 | 0.372 | 3.284 | 2.910 | 28/30 |
| BP-PF | 0.758 | 0.363 | 0.438 | 3.525 | 3.006 | 28/30 |

Both BP modes and PMBM reported one fewer scatterer on seed 301 and one
fewer virtual anchor on seed 302. All PMB, BP-EKF and BP-PF association
graphs converged within their iteration limits. These results cover one
synthetic layout with fixed receiver height. Particle sampling, visibility,
clutter and measurement uncertainty all affect the errors. Recorded data
and other layouts would be needed to assess field performance.

### Comparing the same source frame

[The frame tables](frame-results.md) show all five filters on each scan.
For each metric, square each lap's error at frame i, average those 30
squares and then take the square root. A row at frame i covers that single
frame. The [full trial CSV](trial-frames.csv) contains 6,000 individual
estimates keyed by simulation seed, filter seed, source frame, timestamp
and filter. The independent [default demo](demo-frames.csv) has 200
estimates from seeds 7 and 123 and is excluded from those averages.

The map scores use the complete reference map, including scatterers that
have yet to come into range. In the 30 synthetic laps the fourth scatterer
first entered the 50 m visibility radius at frame 27 in 19 laps and frame
28 in the other 11. All five filters had the correct counts in 15 laps at
frame 27, 26 laps at frame 28 and 28 laps at frame 29. Visibility was
checked from the reference trajectory after filtering.

### What the BP checks cover

The [small-graph tests](../tests/test_bp.py) enumerate a direct path and a
scatterer competing for the same observation. They independently check the
incoming messages, the receiver weights and the existence update. A second
check sums every receiver and landmark particle pair with different cloud
sizes, a visibility cutoff and correlated measurement noise. The
[replay checks](../tests/test_replay.py) exercise the same file format and
source frame IDs across all five backends.

## Reproduce the results

The recorded trials used Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1 and the
[filter revisions recorded with the original benchmark](https://github.com/BaiLiping/Radio_SLAM/blob/cfc56acb1a7c028e1b043d4d8714eeac6098996e/pyproject.toml#L14-L15).
New installations follow BP_Filter's `main` branch.
Floating-point libraries and random-number generators can affect assignment
ties, particle ancestry and later estimates. Run from the repository root
after [installation](../README.md#run-a-lap).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/benchmark.py --jobs 4 --output results/python-trials.csv
radio-slam compare --jobs 4 --output results/comparison
```

The second command regenerates the frame tables, plot and three CSV files.
It requires the plotting extra. The two commands can run independently.

## Import a MATLAB cell vector

For a fixed sampling interval, store the unordered path matrices in a
row or column cell vector, one **5 × M** matrix per scan. Use a MAT file
readable by SciPy, such as a file saved with `-v7`. Supply the name of the
measurement variable, the actual first frame and time, and the controls.
This example assumes the same timing and receiver model as the demo.

```bash
radio-slam convert-matlab --input data/paths.mat --variable paths \
  --first-frame 1 --first-time 0.5 --period 0.5 --speed 22.22 \
  --turn-rate 0.3141592653589793 --output data/paths.jsonl
radio-slam replay --config examples/lap.json --scans data/paths.jsonl \
  --output results/from-matlab --plot
```

Use `--filter bp-pf` or `--filter bp-ekf` on the replay command to process
the same JSONL observations with the shared-map filter.

The converter reads only the named variable. It transposes each 5 × M
matrix into M paths, preserves empty cells and keeps all source frames.
If a separate truth array includes a prior in its first column and the
first measurement follows a motion step, scan i corresponds to column i+1
in MATLAB indexing. A 41st observation in this example is at 20.5 s.
For irregular timestamps or variable controls, write the
[JSONL schema](../README.md#supply-your-own-scans) directly.
