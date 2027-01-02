# Where to find each SLAM method

Start with [`RadioSLAM.step`](slam.py) for online estimates or
[`BundleAdjustment.solve`](bundle.py) for a complete sequence. In `demo`
and `replay`, `--filter` selects the method. Path scans use [`Config`](model.py).
UCSD's two-anchor signals use [`DirectConfig`](direct_slam.py).

| Method | Filter name | Start reading here | Map representation |
| --- | --- | --- | --- |
| [BP SLAM](bp_slam/) | `bp-ekf`, `bp-pf` | [`BPMap.update`](bp_slam/filter.py) | One shared map and one belief propagation graph per scan. |
| [PMBM SLAM and variants](pmbm_slam/) | `pmbm`, `gnn-pmb`, `pmb` | [`ConditionalMapFilter.update`](pmbm_slam/filter.py) | A separate map for each receiver particle. |
| [GTSAM iSAM2](isam2/) | `isam2` (default) | [`ISAM2SLAM.step`](isam2/smoother.py) | A joint graph of the receiver trajectory and 2D or 3D landmarks. |
| [GTSAM bundle adjustment](../docs/method.md#offline-bundle-adjustment) | `ba` (offline) | [`BundleAdjustment.solve`](bundle.py) | A standalone batch graph for the complete trajectory and static map. |
| [Direct-SLAM](../Experiment/DIRECT.md) | `direct-slam` | [`DirectSLAM.solve`](direct_slam.py) | A set of virtual anchors for each physical anchor, inferred from complex I/Q signals. |

## Follow the update

- **Direct-SLAM** calls UCSD's PyTorch tracker for two-anchor signals.
  The single-station [OFDM experiment](../Experiment/direct_slam.py)
  uses the same library's messages with our own MIMO signal model.
  [`METHODS`](model.py) lists the CLI choices. `available_filters()`
  lists only the online methods that accept individual path scans.

- **BP SLAM** uses [`evidence.py`](bp_slam/evidence.py) to evaluate each
  landmark. BP-EKF uses a Gaussian belief and BP-PF uses a particle cloud.
  Both send the resulting evidence to the same association routine.
- **PMBM SLAM** predicts unseen landmarks in [`poisson.py`](pmbm_slam/poisson.py)
  and builds possible matches for existing landmarks in [`tracks.py`](pmbm_slam/tracks.py).
  In [`association.py`](pmbm_slam/association.py), `pmbm_update` ranks joint
  hypotheses. GNN-PMB keeps only the best hypothesis. The separate `pmb_update`
  runs belief propagation **within each particle's map**, which distinguishes
  PMB from the shared map in BP SLAM.
- **iSAM2** uses the [incremental smoother](isam2/smoother.py) to predict
  the receiver and its joint uncertainty with each landmark. It updates
  its graph after each scan and returns an online estimate.
- **Bundle adjustment (BA)** starts from the receiver prior and unlabelled
  scans. In [`bundle.py`](bundle.py), `_Lap.associate` predicts the receiver
  from controls and uses matched direct paths to correct the starting poses.
  `_BatchGraph.optimize` runs GTSAM Levenberg–Marquardt over the complete
  trajectory and map. BA runs independently of iSAM2. Call
  `BundleAdjustment(config).solve(scans)` with `filter_name="ba"` or use
  `--filter ba` on the command line.

## Shared association and graph factors

Both graph methods require GTSAM 4.3. Each makes its own gated
global nearest neighbour (GNN) assignment per scan using
[`shared/gnn.py`](shared/gnn.py). A path can match at most one source and
each source can claim at most one path. A provisional landmark keeps its
first frame ID and zero-based input row as its label. A repeat within the
next three scans fixes its type. Both methods report it from the third
observation by default.

[`shared/gtsam_factors.py`](shared/gtsam_factors.py) provides the prior,
motion and radio factors and projects joint covariances into receiver
coordinates. The two solvers can choose different associations because
their predictions differ. The [method guide](../docs/method.md#matching-an-unordered-scan)
describes the assignment scores, [offline API](../docs/method.md#offline-bundle-adjustment)
and limitations of fixed matches.

## Shared code and experiments

[Bayesian Filter](https://github.com/BaiLiping/Bayesian_Filter/tree/v0.1.0/bayesian_filter)
provides the common Gaussian states, range and angle geometry, likelihoods,
resampling and metrics. The radio-specific models stay in this package.

- [`shared/geometry.py`](shared/geometry.py) computes motion and path geometry.
  [`shared/likelihoods.py`](shared/likelihoods.py) fits new landmarks and
  scores radio observations. [`shared/particles.py`](shared/particles.py)
  provides proposal sampling and resampling for the five particle methods.
- [`__main__.py`](__main__.py) runs the commands. [`io.py`](io.py) reads
  scans and saves estimates. [`experiments/`](experiments/) contains the
  simulator, filter comparisons and plotting code.
- [Indoor data](experiments/indoor.py) reads the 60 GHz paths and computes
  survey increments. [Indoor comparison](experiments/indoor_comparison.py)
  scores all seven methods by frame. Six return online estimates and BA
  uses the complete survey.

[Run a demo](../README.md#run-isam2) · [Read the equations](../docs/method.md)
