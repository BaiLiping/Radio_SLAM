# Direct-SLAM on the 60 GHz indoor recordings

[Comparison plot](../docs/indoor/comparison.png) · [Download the offline viewer](https://github.com/BaiLiping/Radio_SLAM/raw/refs/heads/main/Experiment/outputs/indoor-direct/index.html) · [Errors by position](outputs/indoor-direct/frames.csv) · [Scores by seed](outputs/indoor-direct/summary.csv) · [Estimated poses and maps](outputs/indoor-direct/estimates.jsonl) · [Input identities](outputs/indoor-direct/inputs.json)

This experiment uses the original complex I/Q recordings at all 45 positions
in Kampusareena. The [Tampere measurement campaign](https://researchportal.tuni.fi/en/datasets/millimeter-wave-radio-slam-60-ghz-indoor-sensing-dataset/)
used one fixed transmitter, swept beams and a shared timing reference. The
[UCSD reference tracker](https://github.com/meyer-ucsd/CodeReleases/tree/18435caf88446e7a9033a97dc42e98376d23ddd5/Direct-SLAM)
takes simultaneous measurements from two physical anchors. Our adaptation
uses the Direct-SLAM signal likelihood for individual beams and UCSD's
Bernoulli feature update with a different steering model and motion prior.

## What happened

Each number is the mean of five horizontal position RMSEs, one per
particle seed (123–127), on the **same 45 sweeps**. Each run includes
the exact initial position. The CSV also gives RMSE excluding that point.
The viewer opens on seed 123 and displays the scores for the selected seed.

| Receiver motion input | Direct-SLAM | Station only |
| --- | ---: | ---: |
| Initial pose, then I/Q and a velocity prior | 0.340 m | 0.309 m |
| Initial pose, exact survey increments and I/Q | 0.305 m | 0.219 m |

Station only uses the same measured waveforms with virtual-anchor mapping
disabled. Reflections are still present in the recordings. Direct-SLAM
had higher full-route position RMSE for each of the five seeds in both
motion settings. The map helped at the start. Across positions 2–3 and all
five seeds, the first setting gave 0.241 m RMS error with the map and
0.645 m without it. Across positions 4–45 these became 0.349 m and 0.287 m.

The first row evaluates tracking without measured motion after the starting
fix. The second row follows the [existing indoor comparison](../docs/indoor.md).
Its exact displacements alone reproduce the surveyed positions, so its
errors describe the deviations introduced by the motion prior and radio
updates. This is a stationary survey in position order, with no independent
odometer or continuous motion timestamps.

All results are exploratory. We inspected this same survey during development.
The map contains possible virtual anchors, including responses that could
come from scattering, sidelobes or multiple reflections. The dashed lines in
the viewer are inferred reflecting planes in 2D. No reference wall identities
were assigned. Only the viewer reads the floor plan.

## Processing the signals

1. [Read the recordings](indoor_iq.py) in blocks and check both SHA-256
   digests against the [input manifest](reference/tampere-iq.sha256).
   The 90 big-endian float64 files contain 144,141,379,200 bytes. One sweep
   contains 252 RX directions × 126 TX directions × 6,305 complex samples.
   Native TX index modulo 63 selects the reference code. The loader
   negates the native angles and preserves their alignment with the samples.
2. Use a cyclic window of 4,096 samples at 491.52 MHz. A coarse carrier
   search on the strongest waveform in each 63-beam burst resolves frequency
   ambiguity. Phase across two repeated symbol halves refines the offset
   for each beam pair. Remove the known pilot phases on 1,584 even tones.
   The inverse transform retains 64 complex delay taps including the
   calibrated fractional electronics offset. Estimate the noise power for
   each beam from the median energy of taps 160–799 outside the window.
   No estimated path list is generated.
3. [Predict the response](indoor_direct.py) from a receiver and a physical
   or virtual anchor. The steering pulse is the finite Dirichlet kernel of
   the occupied tones. Each unknown beam gain is integrated out separately
   because switched beams lack a reliable common phase. For unit pulse
   **a**, normalized observation **y** and gain variance v in noise units,
   the one-feature log likelihood ratio is
   `β |aᴴ y|² + log(1 − β)`, with `β = v / (1 + v)`. The
   [numerical test](test_indoor_direct.py) checks this calculation against
   UCSD's PyTorch message kernel.
4. The [original study](https://researchportal.tuni.fi/files/126878536/Millimeter-Wave_Radio_SLAM.pdf)
   describes a proprietary codebook. We approximate β with a Gaussian
   angular response of peak 0.9 and widths 8.6° TX and 12.8° RX. To temper
   strong beams, divide normalized matched power by
   `max(1, sqrt(max(E,1) × max(Emax,1)) / 48)`, where E is beam energy
   and Emax the sweep maximum. Aggregate the beam likelihoods per effective
   angular footprint. The lookup grid covers 0–32 m with quarter-tap
   spacing. It handles the overlapping RX azimuths on a circle.
5. The receiver uses 2,048 particles. Without survey increments, horizontal
   velocity starts at zero with a 0.40 m/step innovation on the first move.
   Later steps retain 90% of velocity with 0.20 m/step innovations. Both
   settings add 0.05 m per axis and 1° yaw noise per step. Clock bias is
   fixed at zero. The known transmitter yaw is −90°.
6. Each VA uses 512 particles with 2 cm diffusion. Predict the pose from
   the previous map and the new sweep. Exclude each VA's own message when
   updating that VA. Propose births on a polar position grid around the
   updated receiver, using the same complex signal likelihood. Each sweep
   allows up to eight proposals above a log ratio of 5. Use survival 0.98,
   birth probability 0.001 and visibility 0.65 for VAs and 0.8 for the
   physical station. Use UCSD's `feature_posterior`, prune below 0.04 and
   report existence above 0.5. Keep one track per unresolved cell. This
   approximation scores separated features independently. Overlapping
   responses can still bias the receiver.

## Run locally

The [dataset checkout](https://github.com/BaiLiping/60GHz_Indoor_Data)
provides the survey and the viewer's reference floor plan. The separate
IEEE download provides the 90 binaries, `measParam.mat` and the supplied
`Auxiliary_files` directory. Keep the recordings outside this repository.
Use a new output directory. The signal cache occupies about 704 MiB.

```bash
python -m pip install -e ".[direct-slam]"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m Experiment.indoor_iq --raw ../Radio_SLAM_data --output results/60ghz-iq
python -m Experiment.indoor_trials --signals results/60ghz-iq \
  --data ../60GHz_Indoor_Data --output results/60ghz-direct
python -m Experiment.indoor_playback --results results/60ghz-direct --data ../60GHz_Indoor_Data
```

Open `results/60ghz-direct/index.html` in a browser. Use the motion and
seed selectors, play or step through the survey, and choose **Full map**
to see virtual anchors outside the route. Positions 1–45 correspond to
frames 0–44. The [driver](indoor_trials.py) uses the survey to initialize
the station and receiver, construct the optional motion controls and score
the outputs after estimation. The radio-only branch never receives those
controls. Neither branch reads the published channel-parameter tables.

## Sources

Elizaveta Rastorgueva-Foi and colleagues, [Millimeter-Wave Radio SLAM
60 GHz Indoor Sensing Dataset](https://doi.org/10.21227/xskh-dk87),
IEEE DataPort, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes include PRS processing, estimated poses and maps, evaluation and
interactive playback with the supplied floor geometry.

Mingchao Liang, Erik Leitinger and Florian Meyer,
[Direct Multipath-Based SLAM](https://doi.org/10.1109/TSP.2025.3552747),
IEEE Transactions on Signal Processing, 2025.
