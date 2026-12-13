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
1300–1329. The six cases use the same scans for each seed.
There are 64 particles. The motion baseline integrates the controls from
the prior mean. Direct-path localization considers every measurement as a
possible direct path, with no landmarks or spatial clutter model. The PMBM
prior-sampling case draws one proposal from the prior or motion transition.
The other filters use guided sampling.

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

PMBM reported one fewer scatterer on seed 301 and one fewer virtual anchor
on seed 302. No PMB scan reached the belief propagation iteration limit.
The small differences among the three guided filters on this layout do
not establish an overall ranking. Tests on recorded radio data and more
complex propagation would be needed for field performance estimates.

## Reproduce the results

The recorded trials used Python 3.12.3, NumPy 2.5.5 and SciPy 1.18.1.
Floating-point libraries and random-number generators can affect assignment
ties, particle ancestry and later estimates. Run from the repository root
after [installation](../README.md#run-a-lap).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/benchmark.py --jobs 4 --output results/python-trials.csv
```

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

The converter reads only the named variable. It transposes each 5 × M
matrix into M paths, preserves empty cells and keeps all source frames.
If a separate truth array includes a prior in its first column and the
first measurement follows a motion step, scan i corresponds to column i+1
in MATLAB indexing. A 41st observation in this example is at 20.5 s.
For irregular timestamps or variable controls, write the
[JSONL schema](../README.md#supply-your-own-scans) directly.
