# Direct-SLAM on the 28 GHz OFDM experiment

[Video](outputs/waveform/Radio-SLAM.mp4) · [Offline player](outputs/waveform/playback.html) · [Comparison](outputs/waveform/direct/summary.csv) · [Frame errors](outputs/waveform/direct/frames.csv) · [Trial scores](outputs/waveform/direct/trials.csv) · [Estimates](outputs/waveform/direct/estimates.npz)

We used the [UCSD Direct-SLAM release](https://github.com/meyer-ucsd/CodeReleases/tree/18435caf88446e7a9033a97dc42e98376d23ddd5/Direct-SLAM)
by Mingchao Liang, Erik Leitinger and Florian Meyer. See
[Direct Multipath-Based SLAM](https://doi.org/10.1109/TSP.2025.3552747),
IEEE Transactions on Signal Processing, 2025, and the
[upstream license](https://github.com/meyer-ucsd/CodeReleases/blob/18435caf88446e7a9033a97dc42e98376d23ddd5/Direct-SLAM/LICENSE).
The release supplies the original two-station tracker and the signal messages
used by our one-station adaptation below.

## What the filters received

For seed 529031 + i, [received_grids](waveform.py) recreates the original
40 noisy pilot grids, each with 64 tones, 16 transmit symbols and 16 receive
channels. The [tracker](direct_slam.py) sees a single complex grid, the
station, pilot and array model, initial prior, controls and elapsed time.
Signal generation ends before the channel information matrix, delay and
angle perturbation, detection, clutter and row shuffling stages.
The tracker has no access to the noiseless signal, true rays, wall positions,
path estimates, path labels, future poses or other filters' results.

The other eight methods use the existing path estimates from those same
simulated transmissions. Their path generator linearizes at the true rays
and simulates missed detections and false alarms separately. All visible
paths contribute to the raw grid. This comparison therefore measures
different processing pipelines on matched scenes and thermal noise.
The raw signal has a range ambiguity of about 95.93 m at this tone spacing.

## How we adapted the tracker

The [upstream tracker](https://github.com/meyer-ucsd/CodeReleases/blob/18435caf88446e7a9033a97dc42e98376d23ddd5/Direct-SLAM/python/dslam/direct.py)
expects two physical anchors, a short delay window and planar position
and velocity. Our experiment has one station, a rotating antenna array,
fixed receiver height and a changing clock bias. We retain the upstream
[signal likelihood and Bernoulli feature updates](https://github.com/meyer-ucsd/CodeReleases/blob/18435caf88446e7a9033a97dc42e98376d23ddd5/Direct-SLAM/python/dslam/messages.py)
and change the following parts of the model.

1. Propagate a joint Gaussian over x, y, yaw, clock bias and the horizontal
   coordinates of each virtual anchor (VA). The same constant-turn motion
   and prior as the other methods apply. Vertical walls put every VA at
   station height. The map starts empty. Scatterers remain in the signal
   and have no state in this tracker.
2. Predict each complex contribution from propagation length, clock, the
   8 × 8 transmit array, pilots and 4 × 4 receive array. Use the experiment's
   path loss and known thermal noise. Integrate out complex gain coefficients
   with a unit-variance circular Gaussian prior. This replaces the upstream
   intensity and noise random walks.
3. Search clock offsets within 4 m of the prediction. Propose VAs on a
   128-direction polar grid with excess distance from 1 to 300 m.
   A fourfold zero-padded inverse FFT evaluates the residual across all
   range cells. Multiple aliases compete using both array responses.
   A noise-energy screen at four standard deviations and a log likelihood
   ratio above 40 limit proposals. Refit after each birth, up to eight VAs.
4. Use a local Gauss–Newton fit for a joint proposal. Project the complex
   observations onto the span of the predicted signals and derivatives.
   The discarded orthogonal residual has constant energy across particles
   in this linearization. This keeps the full covariance in the projected
   space. It is an approximation to the nonlinear grid likelihood.
5. Score 512 joint particles with UCSD's `messages` and correct the agent
   weights for the proposal density. The pose update conditions on the
   proposed active features, with reflected signals enabled immediately.
   Use `feature_posterior` with survival 0.999 and birth probability 0.0001.
   Keep VAs above 0.5 and propagate weighted joint moments. Filter seed is
   7100 + i. Early ambiguous reflections can generate extra VAs.

## What happened over 1,000 laps

| Method | Mean position RMSE (m) | Mean yaw RMSE (°) | Mean clock RMSE (m) |
| --- | ---: | ---: | ---: |
| Direct-SLAM on OFDM | 0.1225 | 0.191 | 0.0890 |
| Online iSAM2 | 0.1448 | 0.221 | 0.1063 |
| Offline BA | 0.0688 | 0.202 | 0.0444 |

We averaged the 40-frame RMSE of each trajectory. Direct-SLAM had lower
position RMSE than iSAM2 on 802 laps. At frame 1 the Direct-SLAM position
RMSE across laps was 0.487 m. By frame 40 it was 0.041 m. The final VA count
was four in 995 runs, five in four runs and six in one run. Mean final
VA GOSPA was 0.203 m with the same 20 m cutoff. Offline BA uses future scans.

The [paired table](outputs/waveform/direct/summary.csv) also gives the first
ten trials common to all nine methods. On that subset, iSAM2 averaged
0.1422 m and Direct-SLAM 0.1593 m. We inspected the first 100 trials while
developing the VA search. Over the other 900, the respective means were
0.1453 m and 0.1223 m. All trials remain in the main averages.

Three [single-core passes](outputs/waveform/direct/timing.csv) on the first
lap averaged 13.85 ms per frame after warm-up. Input synthesis and scoring
were excluded. Path filter timings also exclude channel estimation.

## Run and verify

Use the repository's Python 3.12 environment. Install a suitable PyTorch
build first if you need a CPU-only wheel. The optional extra installs the
pinned UCSD package. Use a new directory for the results.

```bash
python -m pip install -e ".[direct-slam,dev,plot]"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m Experiment.direct_trials --trials 1000 --jobs 7 --output results/direct-ofdm
python -m Experiment.verify_waveform --jobs 5
```

The [verifier](verify_waveform.py) checks the committed experiment archives.
It regenerates the scans, matches the reference trajectories and compares
the SHA-256 digest of every sequence of 40 complex grids with the corresponding
Direct-SLAM input digest. It checks all pose errors against the saved truth.
The [driver](direct_trials.py) reads truth and the archived path estimates
only for scoring after estimation. The NPZ contains `states` in trial, frame,
[x, y, z, yaw, bias] order, effective particle counts and VA rows indexed
by one-based trial and frame.

## Watch a lap

The [1080p overview](outputs/waveform/Radio-SLAM.mp4) has 12 chapters.
Each follows the first lap at 2.5× speed with a one-second hold at the end.
The [offline HTML player](outputs/waveform/playback.html) covers the first
three seeds, 529032–529034. Download it and open it directly in a browser.
Select a method or a comparison row to switch the map at the current frame.
Check **Compare with Direct-SLAM and iSAM2** to keep both curves on screen
while choosing a third method from another group.
Space plays or pauses, arrows step, Home and End jump, and Page Up and Page
Down change laps. The URL preserves the method, lap and frame.

- The mint ring shows the true receiver. The coral diamond shows the
  selected estimate. The inset magnifies signed horizontal errors.
  The chart and table use Euclidean position error in metres. The running
  mean is the arithmetic mean since frame 1 of that lap.
- Gray segments show the true walls for evaluation. Each dashed line is
  the ground intersection of a station–VA bisector plane. Dotted lines
  show geometric paths from the current map. They illustrate possible
  reflections and nearby scatterers without asserting path associations.
  Direct-SLAM has no scatterer count.
- For the eight archived path methods we replayed the same scans to recover
  map coordinates and checked receiver estimates and counts against each
  archive. Direct-SLAM uses the saved VA coordinates. The extra BP-EKF,
  BP-PF and PMB demonstrations use 64 receiver particles, 64 initial
  proposals and 32 motion proposals. BP-PF uses 128 samples per landmark
  type. These three demos are separate from the nine-method benchmark.

To rebuild the player, keep the same thread settings. The optional movie
export requires Playwright for Python, Chrome or Playwright Chromium, and
FFmpeg with libx264. Each individual video shows all three laps at the
original 0.5 seconds per frame, with one second at the end of each lap.

```bash
python -m Experiment.playback --jobs 8
python -m Experiment.render_playback --individual results/playback-videos
```

## Run the original UCSD signal example

The package's [demo and replay commands](../README.md#run-direct-slam)
use the upstream tracker on CPU. The I/Q input is an array shaped
`(samples, frames, 2, 2)`. Its last two axes identify the station and
the real and imaginary components. `anchors_m` gives one [x, y] row
per station. `filter_seed` is 2000 plus the upstream trial number.

```python
import numpy as np
from radio_slam import DirectSLAM
from radio_slam.io import read_config

config, seed = read_config("results/direct/config.json")
signals = np.load("results/direct/signals.npy", allow_pickle=False)
result = DirectSLAM(config, seed=seed).solve(signals)
```

The receiver state is [x, y, vx, vy] in metres and metres per step.
`estimates.jsonl` reports the two noise powers, with null for initialization,
and the virtual anchors declared at that step with their one-based physical
anchor indices and existence probabilities. The adapter matched all 679
states, both noise histories and 5,059 VA declarations from the upstream
300 MHz trial 1, intensity B, in the tested CPU environment.
