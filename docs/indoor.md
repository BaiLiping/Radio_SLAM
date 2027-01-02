# 2D indoor radio SLAM at 60 GHz

See the [raw I/Q Direct-SLAM experiment](../Experiment/INDOOR_DIRECT.md)
for the single-station signal tracker with and without survey increments.
The [offline player](https://github.com/BaiLiping/Radio_SLAM/raw/refs/heads/main/Experiment/outputs/indoor-direct/index.html)
compares it with a station-only control on the same recordings.

[Download the offline frame viewer](https://github.com/BaiLiping/Radio_SLAM/raw/refs/heads/main/docs/indoor/index.html) · [Per-frame errors and changes](indoor/peak-impact.csv) · [Summary](indoor/summary.csv)

The seven path estimators run on the same recorded observations at
45 stationary receiver positions in Kampusareena. The [data revision](https://github.com/BaiLiping/60GHz_Indoor_Data/tree/3678d1a81b6e1bfe9cebdfd8a33098f647cd3bfc)
contains 565 original representative paths and 1,171 additional candidate peaks.
The paired experiment uses the original paths once on their own and once with
the extra peaks added. The six online methods produce 540 estimates across the paired inputs.
Standalone GTSAM bundle adjustment (BA) adds 90 offline estimates. It uses
all 45 scans for each run, so a later observation can refine an earlier pose.
Every method starts independently from the same first survey pose.

In the seven path panels, the green curve shows the [combined MATLAB strongest beam and IEEE 99% run](indoor/tables/combined/frame-results.csv).
The bottom-left table gives their position RMSE on each input.
The Direct-SLAM panel shows the same 45 frames using the raw signals.
Purple uses the same survey displacements as the path methods. Dashed
orange uses only the starting pose and a velocity prior. The bottom-right
table separates seed 123 from the mean of the five per-seed RMSEs and
includes the station-only control with mapping disabled.

![Position errors and RMSE for seven path methods and the raw I/Q Direct-SLAM tracker](indoor/comparison.png)

The [original run](indoor/canonical/) and [expanded run](indoor/expanded/)
each include the input hashes, replay scans, survey reference, configuration
and per-frame results. The [all-component stress test](indoor/components/)
has its own configuration and results.

## IEEE and I/Q measurements

The [2D table viewer](indoor/tables/index.html) opens on the combined run.
Use the source selector to compare the same frame with any of the five
[path tables](https://github.com/BaiLiping/60GHz_Indoor_Data/tree/3678d1a81b6e1bfe9cebdfd8a33098f647cd3bfc/path_sets).
The [summary](indoor/tables/summary.csv) contains one row per input and method.

The two GTSAM solvers use the same path sets. Values below give horizontal
position RMSE across 45 frames in metres.

| Input | Online iSAM2 | Standalone BA (offline) |
| --- | ---: | ---: |
| [MATLAB strongest beam + IEEE 99%](indoor/tables/combined/frame-results.csv) | 0.213 | 0.243 |
| [IEEE 99%](indoor/tables/ieee-p99/frame-results.csv) | 0.226 | 0.210 |
| [IEEE 99.9%](indoor/tables/ieee-p99.9/frame-results.csv) | 0.346 | 0.267 |
| [IEEE 99.99%](indoor/tables/ieee-p99.99/frame-results.csv) | 0.357 | 0.266 |
| [I/Q strongest beam](indoor/tables/iq-strongest/frame-results.csv) | 0.498 | 0.500 |
| [I/Q multipath replay](indoor/tables/iq-peaks/frame-results.csv) | 0.201 | 0.200 |

### Combined input

Use `--paths combined` to run only this comparison. Each frame starts with
the [IEEE 99% paths](indoor/tables/ieee-p99/frame-results.csv). The [MATLAB strongest beam](indoor/tables/iq-strongest/frame-results.csv)
replaces one row if the differences are at most 1 m in path length, 4.3°
in departure azimuth and 6.4° in arrival azimuth. Both angles wrap at 360°.
If several rows qualify, the smallest sum of squared differences scaled by
these thresholds wins. If none qualify, the beam is appended. Matching uses
the measurements alone, before rotating to map coordinates.

Every frame had one match. The [267 replay measurements](indoor/tables/combined/scans.jsonl)
contain 45 MATLAB beams and 222 remaining IEEE paths. The [match log](indoor/tables/combined/combination.csv)
uses zero-based indices and reports MATLAB minus IEEE differences. The
strongest beam may be a reflection. No path is forced to be direct.

### Run all table comparisons

```bash
radio-slam indoor --data ../60GHz_Indoor_Data --paths tables --jobs 6 \
  --output results/indoor-tables
```

For a single source, replace `tables` with `ieee-p99`, `ieee-p99.9`,
`ieee-p99.99`, `iq-strongest` or `iq-peaks`. The loader checks the table
checksum, joins by frame and position, and converts the local azimuths from
degrees to radians. Powers and correspondence IDs stay outside the filter.
The strongest beam supplies just one coarse measurement per position and
can be a reflection. The independent I/Q multipath replay is distinct from
the published IEEE tables.

## Reproduce the comparison

Follow the [installation instructions](../README.md#run-isam2) and put the
data checkout alongside Radio_SLAM. Run the table command above first to include
the combined curve. Omit `--tables results/indoor-tables` for the
original and expanded path inputs alone. Omit `--direct` for a path-only
plot, or point it to your own [raw I/Q results](../Experiment/INDOOR_DIRECT.md#run-locally).

```bash
radio-slam indoor --data ../60GHz_Indoor_Data --paths paired --jobs 6 \
  --output results/indoor
python scripts/plot_indoor.py results/indoor --tables results/indoor-tables --direct Experiment/outputs/indoor-direct
```

Open `results/indoor/index.html` in a browser. Use the selector, slider,
arrow keys or chart to change frames. Switch path sets at the same frame.
Select a method in the legend to highlight its track and errors.
The table switches between the selected frame and whole-survey RMSE.
A negative Δ XY means the extra peaks reduced the error.

| `--paths` | Input to each estimator |
| --- | --- |
| `canonical` (default) | Rows with nonnegative `canonical_measurement_row` from each `parameters.npz` |
| `expanded` | Original paths followed by the nonnegative `additional_path_row` peaks from `additional.npz` |
| `paired` | Both of the above in independent runs with the same controls, noise parameters and seed |
| `all` | Every original and additional component in file order, including weak and delay-wrapped values |

The [reader](../radio_slam/experiments/indoor.py) reads frame indices,
position numbers, file names, row counts and SHA-256 digests from the mapping.
It accepts both published formats. The first release supports `canonical`
and `all`. There is no fixed path count or per-scan cap. If the data checkout
changes, rerun with a fresh output directory. Each pass records hashes of
the files it consumed in `inputs.json`.

## What the filters know

- The survey supplies a fixed transmitter pose and the first receiver pose.
  Later absolute receiver coordinates are used to derive controls and score
  estimates. The tracker receives only relative motion and unlabelled radio
  measurements after initialization. The survey has no independent odometer.
- Each scan is one position in survey order. The recordings span two days,
  so one nominal second separates successive positions. The receiver antenna
  points at 0° even when moving sideways or backwards. We integrate exact
  forward and leftward body velocities and yaw rate over each interval.
  The first scan is an update at time zero. We add no noise to the controls
  or recorded observations.
- Only the motion model contributes prediction uncertainty. The assumed
  standard deviations per step are 0.05 m on each horizontal axis and 1° in
  yaw, configurable with `--position-std` and `--yaw-std-deg`. Particle filters
  sample this transition. iSAM2 uses its covariance in the motion factor.
- Each likelihood uses calibrated path length in metres, departure azimuth
  rotated by the surveyed transmitter yaw (−90°), and local arrival azimuth.
  Both angles are wrapped in radians. All methods use a three-channel likelihood
  with assumed standard deviations of 0.30 m, 5° and 5°. No elevation values
  are supplied. The receiver state is `[x, y, yaw, clock_m]` with the clock
  fixed to zero. The known transmitter and every landmark have two coordinates.
- Landmark births, map priors, associations and updates operate in XY.
  Landmark covariance matrices are 2 × 2. Receiver covariances are 4 × 4
  with zero clock variance.
- **iSAM2 and standalone BA use global nearest neighbour (GNN) data association.**
  The [shared code](../radio_slam/shared/gnn.py) uses a rectangular assignment
  with unmatched options in 2D. It maximizes the total gated log gain across
  all sources and rows of the scan, including the direct path. Each observation
  and each source can be used at most once per scan. The two methods make
  independent predictions, so they can select different matches.
- iSAM2 updates incrementally with QR factorization. BA uses GTSAM
  Levenberg–Marquardt on all poses and confirmed landmarks together. Its
  forward association pass starts from the same controls and unlabelled
  observations and uses no iSAM2 output. The batch fit keeps the GNN matches fixed.
  See [the models and assumptions](method.md#matching-an-unordered-scan).

## Interpreting the results

The exact initial pose and survey increments reproduce the surveyed route on
their own. The position and yaw errors measure how radio updates and assumed
process uncertainty affect that trajectory. The comparison cannot establish
a gain over independent odometry. An extra peak can come from the same
reflection as another row. The `all` setting is a stress test because it also
includes sidelobes, weak returns and delay aliases.

The [separate component viewer](indoor/components.html) covers every one of
the 10,609 rows. This run checks that all seven methods can process every
frame, including the busiest scan with 405 components. It uses a smaller
particle budget, so changes relative to the paired experiment cannot be
attributed to path selection alone.

On this stress test, 17 provisional virtual anchors implied walls on the
wrong side of at least one earlier receiver estimate. The batch solver
[adjusted their initial positions](method.md#association-and-initialization)
before optimizing. The objective decreased only from 67,264.82 to 67,264.69.
The solver met its stopping criterion, but the result stayed close to the
initial trajectory. Interpret the [component scores](indoor/components/summary.csv)
as a stress test of the pipeline.

Reproduce it with

```bash
radio-slam indoor --data ../60GHz_Indoor_Data --paths all --jobs 6 \
  --particles 4 --bp-landmark-particles 16 --output results/indoor-v2-components
```

### Paired results

The paired results use one survey, seed 123, 64 receiver particles for the
five particle methods and 128 samples per landmark type for BP-PF. The table
reports RMSE over all frames, with yaw differences wrapped before scoring.
Older indoor replay files with a common, fixed height can still be read.
Removing the height coordinate changes the sequence of particle draws at
a given seed. The BP-PF smoothing kernel also uses two spatial dimensions.

| Method | Original XY (m) | Expanded XY (m) | Original yaw (°) | Expanded yaw (°) |
| --- | ---: | ---: | ---: | ---: |
| iSAM2 | 0.246 | 0.220 | 2.48 | 2.30 |
| GTSAM BA (offline) | 0.259 | 0.198 | 1.43 | 1.43 |
| PMBM | 0.293 | 0.272 | 0.96 | 2.03 |
| GNN-PMB | 0.219 | 0.270 | 0.95 | 1.63 |
| PMB | 0.279 | 0.242 | 0.98 | 2.06 |
| BP-EKF | 0.191 | 0.285 | 1.00 | 2.17 |
| BP-PF | 0.171 | 0.298 | 0.96 | 2.40 |

`peak-impact.csv` pairs methods by source frame and reports expanded minus
original error. Each of `canonical/` and `expanded/` contains the following files.

| File | Contents |
| --- | --- |
| `scans.jsonl` | Replayable paths and controls, without reference poses or path IDs |
| `reference.csv` | Survey poses, input counts and error from integrating controls alone |
| `position-errors-m.csv` | One row per frame, one position error column per method |
| `frame-results.csv` | Per-method pose (online or offline), position and absolute yaw errors, horizontal uncertainty, VA/SP counts, effective particles where applicable and convergence |
| `summary.csv` | Survey-level errors, final landmark counts and unconverged frames |
| `<method>/` | Ordinary configuration, trajectory, estimate and particle outputs |

The survey supplies no reference map of individual virtual anchors (VA) or
scatterers (SP). Counts describe the estimators' outputs. No landmark
accuracy or clock error is inferred from them.

The two saved peak sets can be replayed directly from this repository without
the dataset checkout. For example, run

```bash
radio-slam replay --config docs/indoor/expanded/config.json \
  --scans docs/indoor/expanded/scans.jsonl --output results/indoor-replay
```

For the standalone batch result on the same input, run

```bash
radio-slam replay --config docs/indoor/expanded/config.json \
  --scans docs/indoor/expanded/scans.jsonl --filter ba --output results/indoor-ba
```

Replace `expanded` with `canonical` in both input paths to replay the original
paths. Use a fresh output directory for each run.

## Source

The [60 GHz indoor radio paths](https://github.com/BaiLiping/60GHz_Indoor_Data)
derive from Rastorgueva-Foi, Kaltiokallio, Ge, Turunen, Talvitie, Tan, Keskin,
Wymeersch and Valkama, [Millimeter-Wave Radio SLAM, 60 GHz Indoor Sensing Dataset](https://doi.org/10.21227/xskh-dk87),
IEEE DataPort, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
This experiment selects path rows, transforms bearings, derives motion
increments and reports estimated poses and maps.
