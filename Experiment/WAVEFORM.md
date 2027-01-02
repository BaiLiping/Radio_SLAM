# OFDM environment rerun

The [Direct-SLAM experiment](DIRECT.md) uses each noisy complex grid directly.
The path methods below use the channel estimates from the same grids.
See the [nine-method comparison](outputs/waveform/direct/summary.csv)
and [interactive player](outputs/waveform/playback.html).

[Comparison report](outputs/waveform/report.pdf) · [Accuracy](outputs/waveform/summary.csv) · [Paired changes](outputs/waveform/environment_change.csv) · [Step means](outputs/waveform/curves.csv) · [Individual trials](outputs/waveform/trials.csv) · [Runtime](outputs/waveform/timing.csv)

The question is whether changing the radio environment closes the gap to [Ge et al. (2022)](https://doi.org/10.1109/JSAC.2022.3155504). We changed observation generation and kept the estimators, priors, number of particles, hypotheses, thresholds, resampling, map readout and scoring fixed. The previous generator and results are preserved under [the joint experiment](README.md). The particle and EK methods use the public RFS engines. We also evaluate iSAM2 and standalone bundle adjustment on the same saved scans.

## How the rerun differs from the paper

[Equations 3 and 4](https://research.chalmers.se/publication/529031/file/529031_Fulltext.pdf#page=4) describe the received OFDM signal and a Gaussian model for the resulting path measurements. [Section VII-A](https://research.chalmers.se/publication/529031/file/529031_Fulltext.pdf#page=11) describes computing measurement covariances from the channel Fisher information matrix. Our interpretation is that the authors likely sampled detections directly with probability 0.9 per visible path, perturbed the detected delays and angles with Gaussian noise drawn using those covariances, and added Poisson clutter separately. The paper does not specify whether the authors synthesized noisy pilot grids in their Monte Carlo trials.

Our rerun explicitly synthesizes the complex received grid and projects its thermal noise onto the estimated delays and angles. This preserves correlations between simulated path errors. The simulator uses the true rays for the local linearization and samples missed detections and clutter separately. It does not discover paths from the noisy grid. The paper does not establish whether the authors used the same sampling procedure, so we cannot attribute the accuracy gap to this modeling choice alone.

![Room geometry and a received OFDM frame](outputs/waveform/environment.png)

## From a moving receiver to a scan

1. **Scene and motion.** [waveform.py](waveform.py) starts from four wall planes at x or y = ±100 m. Reflecting the BS at (0, 0, 40) m across each plane gives the four virtual anchors of [Figure 4](https://research.chalmers.se/publication/529031/file/529031_Fulltext.pdf#page=11). Four scattering points lie at the axial coordinates ±99 m and height 10 m. The initial state is [70.7285, 0, 0, π/2, 300]. Equation 63 advances it every 0.5 s with speed 22.22 m/s and turn rate π/10 rad/s. Per-step variances in x, y, height, yaw and clock bias are [0.2, 0.2, 0, 0.001, 0.2]. The initial prior variances are [0.3, 0.3, 0, 0.0052, 0.3]. Height remains zero.
2. **Propagation.** We compute line-of-sight, specular and single-scatter ray lengths and directions using physical geometry. All VAs are visible. SPs are visible within 50 m. The channel gain power follows [Abu-Shaban et al., Eq. 45](https://research.chalmers.se/publication/504679/file/504679_Fulltext.pdf#page=9) with reflection coefficient 0.7 and cross-section 50 m². That reference also motivates the propagation phase 2π times physical length divided by wavelength. The clock adds to path delay only. The previous environment drew independent gain phases on every scan.
3. **Pilot grid.** We synthesize [Equation 3](https://research.chalmers.se/publication/529031/file/529031_Fulltext.pdf#page=4) across 64 tones, 16 symbols and 16 receive channels. Carrier frequency is 28 GHz, bandwidth 200 MHz, duration 5.12 μs and total power 5 dBm. The 8×8 transmit and 4×4 receive grids are centered horizontal arrays with half-wavelength spacing. We retained the same fixed random-phase transmit beams and full digital reception as the previous generator. We assume no beam squint or Doppler within a frame. The original pilot weights and receiver combiner were unavailable.
4. **Noisy channel estimates.** Complex thermal noise is added to the sum of all visible paths. For the energy-normalized signal we use −174 dBm/Hz and the real-quadrature convention of [reference 52, Eq. 10](https://research.chalmers.se/publication/504679/file/504679_Fulltext.pdf#page=4). The joint local least-squares perturbation is computed as

   $$
   F=\operatorname{Re}(J^H J)/N_0,\qquad
   \delta=F^{-1}\operatorname{Re}\{J^H(y-\mu)\}/N_0.
   $$

   Here μ is the noise-free signal, y is the received signal, and J includes five geometric and two gain coordinates per path. The simulation linearizes at the true rays to produce local Gaussian channel errors as in Equation 4. It assumes the correct delay neighborhood, which matters because the unambiguous single-tone-spacing interval is only about 95.93 m. It does not implement blind path detection or coarse delay acquisition. The nuisance gain coordinates are discarded after solving. All paths share the same noisy grid, so their errors are correlated. The old generator sampled each path independently from a diagonal block of the inverse joint information matrix.
5. **Scan construction.** The simulator retains each visible path with probability 0.9 and adds Poisson clutter of mean 1. Clutter spans [300, 500] m and both full azimuth and elevation domains. Since the origin of the 200 m window and covariance of a clutter detection are unspecified, we retain the earlier conventions. Each false alarm uses a sampled visible-path covariance. Rows are shuffled with their uncertainty blocks. The public interface uses range plus clock bias in metres, departure azimuth/elevation and arrival azimuth/elevation in radians. Each path gets its own 5×5 marginal. The filters do not receive the cross-path covariance, true coordinates, ray identities or noiseless signal.

## Pairing and validation

The old and new environments share motion, detection, clutter and row-order streams. The new simulator draws thermal noise from a separate sixth stream. Input generation is a separate step, independent of the chosen estimator. All methods read the same saved scans. The 2,000-particle cases use the first ten sequences. Each EK method uses all 1,000. The per-trial position RMSE is the root mean square of 40 Euclidean position errors. The comparison averages those trial values, keeps outliers, and uses paired t intervals for changes. Shared motion and clutter reduce variability in the comparison. The channel noise realizations differ.

Of 224,232 visible paths, 201,742 were detected, giving 0.8997. There were 40,206 clutter points in 40,000 scans. Mean noise power divided by its target was 1.00001. Mean squared whitened error per channel coordinate was 1.00074. [The signal tests](test_waveform.py) compare the actual projection and full covariance against an explicit finite-difference Jacobian of the received grid and check the zero-noise limit. [The verifier](verify_waveform.py) regenerates both environments, compares trajectories, checks clutter positions and validates input fingerprints and pose errors.

The particle code still uses Gaussian spatial priors, Laplace birth evidence and linearized updates. The EK variants still use the radio adapter, and spatial merging still only affects map readout. Those differences from the authors’ implementations are documented in the [filter audit](README.md#choices-that-prevent-an-exact-numerical-match). This rerun tests the environment alone. Any observed change combines effects of phase, shared noise and the particular noise realizations.

## iSAM2 and offline bundle adjustment

[All methods by frame](outputs/waveform/frame-results.md) · [iSAM2 and BA plot](outputs/waveform/graph_comparison.png) · [Per-trial scores and costs](outputs/waveform/graph_trials.csv) · [Frame statistics](outputs/waveform/frame-results.csv)

These two additional methods use the same 1,000 archived trajectories,
40,000 scans and per-path covariances as the three EK cases. Ge et al.
did not benchmark either method. The [driver](graph_trials.py) runs each
solver independently. The [verifier](verify_waveform.py) compares input
fingerprints and recomputes pose errors against the reference trajectories.

| Method | Position RMSE (m) | Heading RMSE (°) | Clock RMSE (m) | Final VA GOSPA (m) | Final SP GOSPA (m) | Both counts correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Online iSAM2](outputs/waveform/isam2.npz) | 0.144795 | 0.2207 | 0.1063 | 19.283 | 18.109 | 32/1,000 |
| [Standalone BA, offline](outputs/waveform/ba.npz) | 0.068838 | 0.2021 | 0.0444 | 19.444 | 18.603 | 30/1,000 |

**iSAM2** reports each pose when that scan arrives. Its initial and recurring
birth masses are (4, 4) and (0.05, 0.05). The particle methods use zero
recurring mass, which would prevent iSAM2 from starting new tracks after
the first scan. With the particle settings, a [ten-trial control](outputs/waveform/isam2_prior_control.npz)
averaged 0.166 m online, compared with 0.142 m on those same ten inputs
with the iSAM2 defaults.

**Both iSAM2 and [standalone BA](../docs/method.md#offline-bundle-adjustment)**
use [global nearest neighbour (GNN) data association](../radio_slam/shared/gnn.py)
once per nonempty scan. The station, tentative tracks and confirmed landmarks
compete for observations in a single one-to-one assignment. Both methods
allow missed detections, new paths and clutter. iSAM2 uses joint graph
marginals for gating. BA makes its own predictions from motion controls,
matched direct paths and local landmark estimates, treating receiver and
landmark errors as independent during association.

BA uses GTSAM 4.3 to jointly optimize the poses and landmarks with the GNN
assignments held fixed. It uses no iSAM2 estimates or associations. A second
hit confirms a landmark and inserts both raw observations. Both methods
keep height fixed, report a point from its third match, and use the same
map reduction as the other waveform runs. BA reached the 50-iteration limit
on seeds 529116, 529247 and 529893. We retained all three results and
flagged them in [the trial records](outputs/waveform/graph_trials.csv).

BA had lower trajectory RMSE on 992 of 1,000 paired laps. The mean
difference (online iSAM2 minus BA) was 0.0760 m with a [95% paired t interval](outputs/waveform/paired.csv)
of 0.0736 to 0.0783 m. At frame 1 the position RMSE across trials was
0.429 m for iSAM2 and 0.082 m for BA. At frame 40 iSAM2 had the lower
RMSE, 0.068 m versus 0.075 m. BA can use later observations to refine
earlier poses. Its map counts were still often wrong. At frame 40, BA
reported a mean of 6.111 virtual anchors and 2.234 scatterers, against
four of each in the scene.

On the first trajectory, [three single-core replays](time_graphs.py) after
warm-up averaged [30.80 ms per online iSAM2 scan](outputs/waveform/isam2_timing.csv)
and [479.3 ms per complete BA lap](outputs/waveform/ba_timing.csv).
Both include association, estimation and map readout. BA needs the entire
lap before it returns any estimates. Dividing its runtime by 40 gives
amortized cost only. The archives store parallel batch timings separately.

To replay and time BA alone on the saved scans, activate the environment
and set the thread limits below, then run

```bash
python -m Experiment.graph_trials --method ba --jobs 8
taskset --cpu-list 10 python -m Experiment.time_graphs --method ba
```

## Replay or regenerate

From the repository root in the tested Python 3.12 environment, use the following commands. The first command after the thread settings regenerates the data. Skip that command to replay the stored data.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m Experiment.environment --jobs 10
python -m Experiment.run --scenario waveform --family rbp gnn cap10 --jobs 10
python -m Experiment.run --scenario waveform --family ek --jobs 12
taskset --cpu-list 10 python -m Experiment.timing --scenario waveform
python -m Experiment.graph_trials --method isam2 --jobs 11
python -m Experiment.graph_trials --method ba --jobs 8
taskset --cpu-list 10 python -m Experiment.time_graphs
python -m Experiment.verify_waveform --jobs 6
python -m Experiment.wave_report
python -m pytest -q Experiment tests
```

Choose an available CPU on other systems. Batch workers process distinct trials. Timing uses one core after the batch jobs finish. The particle cases replay once each and the three EK cases replay three times each. The recorded step includes readout and any resampling. Input generation, scoring, warm-up and I/O are excluded. Results are hardware-dependent. The paper timed MATLAB on another CPU.

- [environment.py](environment.py) exposes `load_scans(i)` for a 1-based trial number without reading truth. `load_trial(i)` also loads the scoring reference. Each scan archive covers 100 trials. Each stored row has five measurement coordinates followed by the lower triangle of its covariance. The independent [truth archive](outputs/waveform/truth.npz) holds the states, reference landmarks and seeds.
- [pilot_example.npz](outputs/waveform/pilot_example.npz) contains one complete noiseless and noisy complex grid, pilot matrix, physical paths, gains, errors and covariance for inspection. It is never a filter input. [diagnostics.npz](outputs/waveform/diagnostics.npz) records the channel checks for all trials. Every frame can be resynthesized from its trial seed.
- [Raw outputs](outputs/waveform) retain the estimated poses, per-step errors, counts, effective particle numbers, hypothesis counts, runtimes and input fingerprints for each method. The serial timing archive is separate from the parallel batch times.

## Why the errors persisted

[Diagnostic report](outputs/waveform/diagnosis.pdf) · [Particle replays](outputs/waveform/particle_summary.csv) · [EK replay](outputs/waveform/ek_diagnostic.csv)

These checks use the same stored scans. They leave the estimator and original benchmark results intact.

### Particle support

The horizontal motion and clock standard deviations are each √0.2 ≈ 0.447 m per step. On 359 of 400 scans the direct path was present. The standard deviation of predicted ranges had a median of 0.598 m across those scans, while the median standard deviation of the corresponding measurement was 0.0108 m. Across the range and four directions, a median of seven proposed particles passed the squared Mahalanobis gate of 25. On 56 scans none passed. The true pose passed for all 359 direct observations. We reconstructed the direct-path identity after each trial solely to measure this effect.

A direct-path-only calculation on the same proposed particles, starting with equal weights and ignoring clutter, gave a median effective sample size (ESS) of 1.63. In the actual multi-path filter the median ESS was 1.08. The largest particle received a median 96.2% of posterior weight, and resampling retained a median of three distinct parents. This explains why adding association alternatives alone cannot recover poses missing from the cloud. The map contributes too. Even on the 41 scans without a direct path, the median ESS was only 1.34.

The [particle diagnostic](particle_diagnostic.py) also replays two separate changes. One supplies four times the covariance to the filter while retaining the same noisy observations. This broadens both the likelihoods and the gates. The other activates the public importance-corrected proposal with eight candidates per particle, keeping the final cloud size at 2,000. These are sensitivity tests, separate from the published settings. Doubling the reported standard deviations increased the median ESS to 1.37 but gave 0.838 m mean position RMSE versus 0.816 m originally. Using eight candidates gave 0.605 m mean RMSE and median ESS 1.27. The candidate stream changes when the number of draws changes. The ten trials provide limited evidence for how this would generalize.

### EK corrections

The three largest EK-PMBM errors occurred in trials 438, 423 and 10. In trial 438, the third scan included a path compatible with two landmark types. Equations 55–58 replicate an observation in a joint update with perfectly correlated measurement noise. Taking the difference of those rows cancels the shared noise. In this example the two linearized geometric predictions then impose an extremely tight consistency constraint. The dominant hypothesis carried 99.9% of the weight. Its innovation matrix had condition number about 1.27 × 10¹¹. The [regression test](test_ek_diagnostic.py) verifies the large correction by projecting the residual onto the matrix eigenvectors.

Before that update the predicted position error was 1.28 m. It rose to 96.09 m. With the same prior, observations and assignment weights, using the most probable type once in the correction gave 0.54 m. The [paired replay](ek_diagnostic.py) tests that change from the first update of all 1,000 trajectories. It preserves the other type's incoming state and both type probabilities. Later assignments may change as the filter evolves. Across 1,000 matched trajectories, mean position RMSE fell from 0.993 m to 0.294 m (paired change −0.699 m, 95% t interval −1.003 to −0.395 m). The median fell from 0.309 to 0.245 m. The number of trials above 1 m fell from 88 to 10. All 31 original trials exceeding 5 m RMSE had an error above 5 m at step 3. The same-step counterfactual, holding priors and assignments fixed, brought all 31 below 5 m. See the [third-scan data](outputs/waveform/third_scan.csv) and [largest error increases](outputs/waveform/ek_diagnostic_spikes.csv). This diagnosis applies to our reconstruction and does not establish how the original, unavailable implementation behaved.

### Mapping

A count error of one alone contributes 200 m² to squared GOSPA. The [final map audit](outputs/waveform/map_count_penalty.csv) uses the absolute count difference as a lower bound. Count errors account for at least 69% of total squared VA GOSPA and 70% of total squared SP GOSPA in the ten 2,000-particle trials. This is a fraction of summed squared scores, not of mean distance.

To reproduce the diagnostic replays from the repository root with the same environment variables as above, run

```bash
python -m Experiment.particle_diagnostic --jobs 10 --modes baseline 4R
python -m Experiment.particle_diagnostic --jobs 5 --modes guided
python -m Experiment.ek_diagnostic
python -m Experiment.explain
```
