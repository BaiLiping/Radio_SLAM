# Where to find each SLAM method

Start with [`RadioSLAM.step`](slam.py) for online estimates or
[`BundleAdjustment.solve`](bundle.py) for a complete sequence. In `demo`
and `replay`, `--filter` selects the method through [`Config.filter_name`](model.py).

| Method | Filter name | Start reading here | Map representation |
| --- | --- | --- | --- |
| [BP SLAM](bp_slam/) | `bp-ekf`, `bp-pf` | [`BPMap.update`](bp_slam/filter.py) | One shared map and one belief propagation graph per scan. |
| [PMBM SLAM and variants](pmbm_slam/) | `pmbm`, `gnn-pmb`, `pmb` | [`ConditionalMapFilter.update`](pmbm_slam/filter.py) | A separate map for each receiver particle. |
| [GTSAM iSAM2](isam2/) | `isam2` (default) | [`ISAM2SLAM.step`](isam2/smoother.py) | A joint graph of the receiver trajectory and 2D or 3D landmarks. |
| [Offline bundle adjustment](../docs/method.md#offline-bundle-adjustment) | `ba` | [`BundleAdjustment.solve`](bundle.py) | A full trajectory and a static map fitted jointly from unlabelled scans. |

## Follow the update

- **BP SLAM** uses [`evidence.py`](bp_slam/evidence.py) to evaluate each
  landmark. BP-EKF uses a Gaussian belief and BP-PF uses a particle cloud.
  Both send the resulting evidence to the same association routine.
- **PMBM SLAM** predicts unseen landmarks in [`poisson.py`](pmbm_slam/poisson.py)
  and builds possible matches for existing landmarks in [`tracks.py`](pmbm_slam/tracks.py).
  In [`association.py`](pmbm_slam/association.py), `pmbm_update` ranks joint
  hypotheses. GNN-PMB keeps only the best hypothesis. The separate `pmb_update`
  runs belief propagation **within each particle's map**, which distinguishes
  PMB from the shared map in BP SLAM.
- **iSAM2** selects a single one-to-one assignment for the scan using gated
  global nearest neighbour matching in [`association.py`](isam2/association.py).
  [`factors.py`](isam2/factors.py) defines the motion and radio constraints
  that the smoother uses to update the trajectory and landmarks.
- **Bundle adjustment** runs independently of iSAM2 and GTSAM. In
  [`bundle.py`](bundle.py), `_Lap.direct` selects direct paths and
  `_Lap.discover` groups repeated returns. `_Problem.solve` uses damped
  Gauss–Newton to fit poses and landmarks with those associations fixed.
  Call `BundleAdjustment(config).solve(scans)` with `filter_name="ba"`
  or use `--filter ba` on the command line. The default map shows a
  landmark from its third assigned observation onward. Each estimate can
  use later scans. See the [API example and limitations](../docs/method.md#offline-bundle-adjustment).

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
  runs the six estimators and scores the saved online estimates by frame.

[Run a demo](../README.md#run-isam2) · [Read the equations](../docs/method.md)
