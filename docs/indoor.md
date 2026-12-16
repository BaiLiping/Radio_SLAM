# Indoor radio SLAM at 60 GHz

[Download the offline frame viewer](https://github.com/BaiLiping/Radio_SLAM/raw/refs/heads/main/docs/indoor/index.html) · [Per-frame errors and changes](indoor/peak-impact.csv) · [Summary](indoor/summary.csv)

This experiment runs all six estimators on the same recorded observations at
45 stationary receiver positions in Kampusareena. The [data revision](https://github.com/BaiLiping/60GHz_Indoor_Data/tree/72e96850b1af6e47e73dfd5adc7ba3452483f1d0)
contains 565 original representative paths and 1,171 additional candidate peaks.
The paired experiment uses the original paths once on their own and once with
the extra peaks added. All 540 estimates are online outputs from the corresponding
frame, including the initial frame. Each pass starts with a new tracker.

![Original and expanded position errors by survey frame](indoor/comparison.png)

The [original run](indoor/canonical/) and [expanded run](indoor/expanded/)
each include the input hashes, replay scans, survey reference, configuration
and per-frame results. The [all-component stress test](indoor/components/)
has its own configuration and results.

## Reproduce the comparison

Follow the [installation instructions](../README.md#run-isam2) and put the
data checkout alongside Radio_SLAM. Choose an empty output directory.

```bash
radio-slam indoor --data ../60GHz_Indoor_Data --paths paired --jobs 6 \
  --output results/indoor
python scripts/plot_indoor.py results/indoor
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
  are supplied. Height is fixed to a common plane and the shared-clock model
  assumes zero residual clock bias.
- Landmark births are fitted in two dimensions. The common output format
  embeds them in xyz with zero height variance. For planar data, iSAM2 uses
  QR factorization and a rectangular assignment with unmatched options to
  maximize the gated one-to-one log gain. This keeps assignment tractable
  when many candidates pass the gate. The default 3D demo keeps its discrete
  factor graph.

## Interpreting the results

The exact initial pose and survey increments reproduce the surveyed route on
their own. The position and yaw errors measure how radio updates and assumed
process uncertainty affect that trajectory. The comparison cannot establish
a gain over independent odometry. An extra peak can come from the same
reflection as another row. The `all` setting is a stress test because it also
includes sidelobes, weak returns and delay aliases.

The [separate component viewer](indoor/components.html) covers every one of
the 10,609 rows. This run checks that all six methods can process every
frame, including the busiest scan with 405 components. It uses a smaller
particle budget, so changes relative to the paired experiment cannot be
attributed to path selection alone. Reproduce it with

```bash
radio-slam indoor --data ../60GHz_Indoor_Data --paths all --jobs 6 \
  --particles 4 --bp-landmark-particles 16 --output results/indoor-v2-components
```

### Paired results

The paired results use one survey, seed 123, 64 receiver particles for the
five particle methods and 128 samples per landmark type for BP-PF. The table
reports RMSE over all frames, with yaw differences wrapped before scoring.

| Method | Original XY (m) | Expanded XY (m) | Original yaw (°) | Expanded yaw (°) |
| --- | ---: | ---: | ---: | ---: |
| iSAM2 | 0.246 | 0.220 | 2.48 | 2.30 |
| PMBM | 0.212 | 0.226 | 1.06 | 1.72 |
| GNN-PMB | 0.195 | 0.271 | 1.01 | 1.55 |
| PMB | 0.247 | 0.304 | 0.88 | 2.06 |
| BP-EKF | 0.174 | 0.230 | 1.01 | 1.88 |
| BP-PF | 0.183 | 0.242 | 0.96 | 1.94 |

`peak-impact.csv` pairs methods by source frame and reports expanded minus
original error. Each of `canonical/` and `expanded/` contains the following files.

| File | Contents |
| --- | --- |
| `scans.jsonl` | Replayable paths and controls, without reference poses or path IDs |
| `reference.csv` | Survey poses, input counts and error from integrating controls alone |
| `position-errors-m.csv` | One row per frame, one position error column per method |
| `frame-results.csv` | Per-method online pose, position and absolute yaw errors, horizontal uncertainty, VA/SP counts, effective particles where applicable and convergence |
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

Replace `expanded` with `canonical` in both input paths to replay the original
paths. Use `--filter` to select a different method and a fresh output directory
for each run.

## Source

The [60 GHz indoor radio paths](https://github.com/BaiLiping/60GHz_Indoor_Data)
derive from Rastorgueva-Foi, Kaltiokallio, Ge, Turunen, Talvitie, Tan, Keskin,
Wymeersch and Valkama, [Millimeter-Wave Radio SLAM, 60 GHz Indoor Sensing Dataset](https://doi.org/10.21227/xskh-dk87),
IEEE DataPort, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
This experiment selects path rows, transforms bearings, derives motion
increments and reports estimated poses and maps.
