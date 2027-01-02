# Radio SLAM experiment with the Ge et al. (2022) scenario

[Watch the methods](outputs/waveform/Radio-SLAM.mp4) · [Offline player](outputs/waveform/playback.html) · [Direct-SLAM on the noisy grids](DIRECT.md)

**New experiment.** The [OFDM environment rerun](WAVEFORM.md) preserves the results below for comparison and uses a shared physical noise realization for all paths. This page documents the earlier generator. The [40-frame comparison](outputs/waveform/frame-results.md) includes [online iSAM2 and standalone offline bundle adjustment](WAVEFORM.md#isam2-and-offline-bundle-adjustment).

[Four-page report](outputs/comparison.pdf) · [Summary](outputs/summary.csv) · [Trial scores](outputs/trials.csv) · [Per-step means](outputs/curves.csv) · [Paired differences](outputs/paired.csv) · [Serial timing](outputs/timing.csv)

**Experiment results.** The direct public particle method averaged **0.905 m** position RMSE compared with approximately **0.148 m** in Figure 7. Only 2 of 10 runs reported four virtual anchors (VAs) and four scattering points (SPs) at update 40. The median effective particle count was 1.07 of 2,000 before resampling. The EK-PMBM reconstruction averaged **0.903 m** with a median of **0.311 m**. Large errors matter here. Eighty EK-PMBM trials exceeded 1 m and all contribute to the mean.

The [article](https://doi.org/10.1109/JSAC.2022.3155504) assigns **10 Monte Carlo trials to RBP-PMBM** and **1,000 per EK method** in [Section VII-B](https://research.chalmers.se/publication/529031/file/529031_Fulltext.pdf#page=12). The main comparison covers the four PMB and PMBM methods. EK-PHD was outside this experiment.

![One versus multiple hypotheses](outputs/hypotheses.png)

## Public code used

The baseline is [Radio_SLAM baseline](https://github.com/BaiLiping/Radio_SLAM/tree/5db092f5362a2ffbc1e8be1f6596f52767b0bef9/radio_slam). The existing package and default iSAM2 configuration are unchanged.

| Operation | Code actually called |
| --- | --- |
| Particle motion, weights, resampling, extraction | [RadioSLAM.step](../radio_slam/slam.py) with `filter_name="pmbm"` or `"gnn-pmb"` |
| PMBM association and pruning | [ConditionalMapFilter](../radio_slam/pmbm_slam/filter.py) creates the pinned [RFS_Filters](https://github.com/BaiLiping/RFS_Filters/tree/9303abec83c9804ef4b4485e211b8fe7a0bc33fe) engine. [pmbm_update](../radio_slam/pmbm_slam/association.py) calls `PMBM.children` and `PMBM.prune` for particle and EK methods. |
| PMB reduction for γ = 1 or 10 | [Marked TOMB](../radio_slam/pmbm_slam/association.py) calls `PMB.tomb` with the selected global posterior masses and type-conditioned Gaussians. |
| Prediction, path models, uncertainty | [Radio geometry](../radio_slam/shared/geometry.py), [motion and radio Jacobians](../radio_slam/shared/gtsam_factors.py) and [Bayesian_Filter](https://github.com/BaiLiping/Bayesian_Filter/tree/b188b556e0c2e86577bb0eda488ed13c9ad6b325) likelihood, Gaussian conditioning and moment matching |
| Map scoring and position errors | [Radio_SLAM score](../radio_slam/experiments/simulation.py) using Bayesian Filter's 3D GOSPA with p = 2, c = 20 m and α = 2 |
| Spatial reduction | [RFS_Filters prune_and_merge](https://github.com/BaiLiping/RFS_Filters/blob/9303abec83c9804ef4b4485e211b8fe7a0bc33fe/rfs_filters/util/mixture.py) via [readout.py](readout.py) |

GNN-PMB is the public single-hypothesis PMBM setting. For the particle comparison, all three cases use 2,000 particles. The caps are 1, 10 and 20 per particle, with the last chosen from the supplied MATLAB driver. The article does not specify the RBP hypothesis cap. The public `pmb` method uses belief propagation conditional on particles. Ge's **EK-PMB** uses a Gaussian UE and ranked hypotheses. To preserve this distinction, [adapter.py](adapter.py) passes radio likelihoods and marked tracks to the existing engines. It supplies the missing joint UE and map correction from Sections IV–VI. It uses the public TOMB operation with one column per retained global hypothesis, preserving the dependence of a landmark update on all simultaneous assignments. EK-PMBM keeps the mixture. EK-PMB reduces it after each step.

## Primary experiment (`joint`)

[Section VII-A](https://research.chalmers.se/publication/529031/file/529031_Fulltext.pdf#page=11) specifies the following inputs. The filter gets the known controls, prior and unordered five-channel observations. Simulation truth is kept in a separate reference and used for scoring. No path labels or true poses are passed to the estimator.

| Setting | Value used |
|---|---|
| BS, VAs, SPs | BS (0,0,40) m. Four axial VAs at ±200 m with height 40 m. Four axial SPs at ±99 m with height 10 m. |
| UE | [70.7285 m, 0 m, 0 m, π/2 rad, 300 m]. Fixed zero height. 22.22 m/s, π/10 rad/s, Δ = 0.5 s, updates 1–40, first observation after motion. |
| Diagonal process covariance per update | [0.2, 0.2, 0, 0.001, 0.2]. Applied to both trajectory and estimator. Each public process standard deviation is √(variance / Δ). |
| Diagonal initial covariance | [0.3, 0.3, 0, 0.0052, 0.3]. Both covariance rows use m² for position and clock and rad² for heading. |
| Detection, clutter | 0.9 per visible path. SP visible within 50 m, BS and VAs visible throughout. Poisson mean 1 with density 1/(4 × 200 × π⁴). |
| Prior and thresholds | Static map. Initial Poisson weight 1.5 × 10⁻⁵ per VA/SP type. Bernoulli pruning threshold 10⁻⁴ and merge gate 50. |
| OFDM | 28 GHz, 200 MHz, 16 symbols, 64 subcarriers and 5.12 μs total pilot duration. 8×8 BS array and 4×4 UE array. 5 dBm and −174 dBm/Hz. |
| Path power | [Abu-Shaban et al., Eq. 45](https://research.chalmers.se/publication/504679/file/504679_Fulltext.pdf), reflector coefficient 0.7 and SP cross-section 50 m². |

### Choices that prevent an exact numerical match

- [channel.py](channel.py) evaluates Eq. 3 for all visible paths jointly, treats the real and imaginary gain coordinates as nuisance parameters and inverts the full information matrix. The five measurements are range plus bias in metres, departure azimuth/elevation, arrival azimuth/elevation. The simulated and estimated path errors use matching 5×5 marginal covariance blocks. The public Scan format has no cross-path covariance, so each path uses an independent draw. The pilot weights, receiver combining and array orientation are unspecified. We assumed fixed unit-norm random-phase pilots (seed 529031), horizontal half-wavelength grids, full digital reception, independent random gain phases each frame, equal energy over tones, and the 1/N₀ convention of reference 52, Eq. 10.
- The 200 m clutter interval starts at the nominal clock offset. Azimuths span 2π and elevations span π. Clutter rows are assigned covariance blocks sampled from the visible paths. The paper gives the clutter intensity and leaves those details open.
- In the particle engine the PPP weights multiply normalized Gaussian spatial priors centered at the BS, with the public spreads of 150 and 80 m. The paper describes a uniform spatial model. The PPP deletion threshold is set to zero so the small weights survive thinning. The EK adapter uses the printed scalar intensity in Eq. 68. Only estimated past fields of view thin a candidate SP's intensity. The particle code uses the public field-of-view integral. Neither variant adds new PPP mass after initialization.
- The particle filter uses the public Laplace first-detection scores, linearized landmark updates, squared gate 25, systematic resampling at ESS below half the cloud, and one motion proposal per particle. Ge describes inverse cubature and cubature updates. The EK adapter uses [inverse radio geometry](geometry.py) with up to three refinements, Eq. 71 birth covariance, no hard likelihood gate and the joint update with correlated replicas. It uses the default NumPy pseudoinverse for condition numbers above 10¹². Very ill-conditioned mixed-type updates can lead to outliers.
- For EK-PMBM the public engine keeps the top ten hypotheses globally after ranking each parent. EK-PMB has a single parent. Global pruning uses 10⁻⁴. The merge distance and exact map extraction rule are unavailable. We apply the public squared Mahalanobis gate of 50 to same-type Gaussian components of the posterior Bernoulli map and report merged weight above 0.5. This affects the scored map only. The internal hypotheses retain their labels and are not spatially merged for future predictions.
- Published target CSVs were digitized from the Chalmers manuscript using [this extraction script](https://github.com/BaiLiping/PMBM_SLAM/blob/24702105bb642e1a76cb44b12b0d5bef61faedd9/replication/extract_reference.py). The authors' trial seeds, raw estimates, exact EK implementation and signal configuration were unavailable.

## Other recorded experiments

| File prefix | Difference from the primary comparison |
|---|---|
| `isolated` | Independent-path diagonal information bounds with average isotropic transmit covariance. Public particle prior masses of 4 per type, default PPP pruning, and original 0.5 label extraction. No extra spatial readout. |
| `fixed` | Same as isolated, except fixed standard deviations of 0.1 m and 0.01 rad for each angle. Compare these two to isolate noise-model changes. |
| `source` | Fixed measurement noise with MATLAB's process and initial standard deviations. Retains the probabilistic generator. Particle run only. |
| `literal` | Isolated paths and public default PPP pruning with the small printed weights. The default 10⁻⁴ Poisson threshold removes this prior after the first scan. |
| `matlab` | Direct public particle replay on the [ten saved MATLAB sequences](https://github.com/BaiLiping/PMBM_SLAM/tree/24702105bb642e1a76cb44b12b0d5bef61faedd9/replication/results). The included input archive has the first 40 ordered scans, controls implied by the scenario, and evaluation truth. It contains no previous filter estimates. These inputs include forced detections and projected false scatterers. |

On the identical archived inputs the public particle code averaged 0.225 m position RMSE. The earlier MATLAB particle experiment averaged 0.272 m. The final SP GOSPA with the public code was 25.384 m compared with 0.662 m for MATLAB. Lower vehicle error did not imply a better map.

The primary and isolated particle runs differ in several settings. That gap cannot be attributed solely to the channel model. The results are conditional on this reconstruction.

## Reproduce

From the repository root with the documented Python 3.12 environment and optional plot dependencies installed, run the following. We used NumPy 2.5.5, SciPy 1.18.1, GTSAM 4.3.0 and Matplotlib 3.11.2. The primary particle jobs used 10 workers and the EK jobs used 12. Workers process independent trials. No parallelism is introduced within a filter step.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m Experiment.run --scenario joint --family rbp gnn cap10 --jobs 10
python -m Experiment.run --scenario joint --family ek --jobs 12
python -m Experiment.run --scenario isolated --jobs 6
python -m Experiment.run --scenario fixed --family rbp ek --jobs 8
python -m Experiment.run --scenario source --family rbp --jobs 8
python -m Experiment.replay --jobs 4
taskset --cpu-list 10 python -m Experiment.timing
python -m Experiment.verify --jobs 8
python -m Experiment.report
python -m pytest -q Experiment tests
```

Choose an available CPU on other hosts. [timing.py](timing.py) measures one warmed serial pass for each particle filter and three for each EK variant on the same first trial. It verifies the timed trajectories and map scores against the batch records. Each step includes map readout. It excludes simulation, scoring, file access and startup. Table II used MATLAB on a different processor and specified prediction and update. On the matched 40-step input, RBP-PMBM took 698.91 ms per step and EK-PMBM took 13.10 ms. The local ratio was 53.35× versus the 1,715× ratio implied by the published PMBM totals. The separate comparison against EK-PMB at γ = 10 gives 87.71× locally versus about 4,991× in Table II. These results depend on the machine, algorithms and timer boundaries. Times from concurrent jobs are retained separately in summary.csv.

Trial i uses simulation seed 529031 + i and, for the particle methods, filter seed 7100 + i. Each NPZ file provides column names, seeds, input fingerprints and per-step arrays. `python -m Experiment.verify` regenerates inputs and checks pose errors, counts and score bounds. The scorer averages per-trial RMSEs. Mean GOSPA uses the full set of four true objects per type at every update. The paired intervals use Student's t over trial differences. Runtime varies by machine.
