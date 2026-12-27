# How the radio filter works

[Run a lap](../README.md) · [Source guide](../radio_slam/README.md) · [Validation](validation.md)

The online filters process one unlabelled scan at a time through
[`RadioSLAM.step`](../radio_slam/slam.py). The offline solver processes
a complete sequence through [`BundleAdjustment.solve`](../radio_slam/bundle.py).
Reobserved landmarks can correct the receiver pose even when the direct
path is missing.

This page describes the 3D model. The [indoor experiment](indoor.md)
restricts the geometry to a plane and uses forward and lateral controls.

* **[PMBM, GNN-PMB and PMB](../radio_slam/pmbm_slam/filter.py)** use a
  Rao–Blackwellized particle filter. Each receiver particle has a conditional map and receives the likelihood of its own
  association hypotheses.
* **[Shared-map BP](#shared-map-bp)** represents the receiver and landmarks
  with separate beliefs. One association graph sends messages to the
  receiver cloud and to each shared landmark. This differs from `pmb`,
  which runs belief propagation inside every particle's conditional map.
* **[GTSAM iSAM2](#gtsam-isam2)** maintains one joint graph over the receiver
  states and static landmark positions. A discrete assignment selects the
  measurements used by the continuous solver at each scan.
* **[Offline bundle adjustment](#offline-bundle-adjustment)** makes its own
  path assignments across the sequence and jointly fits the receiver
  trajectory and static map. It runs independently of iSAM2 and GTSAM.

## Which package does what

[Bayesian Filter](https://github.com/BaiLiping/Bayesian_Filter/tree/v0.1.0/bayesian_filter)
provides the Gaussian state, geometry, gating, Kalman updates, particle
resampling and GOSPA. GTSAM supplies the iSAM2 solver and factor noise models.
Only the PMBM family uses [RFS_Filters](https://github.com/BaiLiping/RFS_Filters)
for its conditional map histories. The radio adapters handle reflection types,
two angle pairs and the receiver clock bias.

| Step | Library operations | Radio-specific work |
| --- | --- | --- |
| [Prediction](../radio_slam/pmbm_slam/poisson.py) | `Model(dimensions=3)`, `births`, `undetected` | Static xyz states, pose-dependent visibility, survival and a separate intensity for each type. |
| [Geometry](../radio_slam/shared/geometry.py) and [likelihoods](../radio_slam/shared/likelihoods.py) | `spherical`, `wrap`, `linearized_update` | Physical path lengths, two angle pairs, analytic landmark derivatives, first-return fitting. |
| [PMBM and GNN-PMB](../radio_slam/pmbm_slam/association.py) | `make_filter`, `PMBM.children`, `PMBM.prune` | Supply local alternatives and recover the scan normalizer across particles. |
| [PMB](../radio_slam/pmbm_slam/association.py) | `PMB.belief_propagation`, `PMB.tomb` | Score the Bethe approximation and preserve type probabilities through moment matching. |
| [Bundle adjustment](../radio_slam/bundle.py) | NumPy and SciPy Cholesky solves | Select direct paths, group repeated returns and fit all poses and landmarks together. |
| [Readout](../radio_slam/pmbm_slam/tracks.py) and [scoring](../radio_slam/experiments/simulation.py) | `moment_match`, `calculate_gospa(dimensions=3)` | Aggregate by birth label and type, score the two landmark types separately. |

The [BP adapter](../radio_slam/bp_slam/filter.py) calls the point-target association
solver in [BP_Filters](https://github.com/BaiLiping/BP_Filters).
Both BP and PMB use the shared [sum-product solver](https://github.com/BaiLiping/Bayesian_Filter/blob/v0.1.0/bayesian_filter/association/sum_product.py).
BP scales each observation column by its clutter intensity and PMB uses
absolute weights. [Installation](../pyproject.toml) pins all three libraries.

The reference for the RFS formulation is Kim et al.,
[PMBM-Based SLAM Filters in 5G mmWave Vehicular Networks](https://research.chalmers.se/publication/531946/file/531946_Fulltext.pdf),
Sections IV-B and IV-C. This implementation uses its own observation fitting,
proposal sampling, visibility approximation and simulation settings.

## Receiver and path geometry

The state is `[x, y, z, heading_rad, clock_m]`. The prior standard deviations
are in those units. The constant-turn motion integrates the controls over
the true elapsed time, using a continuous straight-line limit at zero turn
rate. The standard deviation of each independent process increment equals
`process_std * sqrt(dt)`. In the demo each position axis has a 2 m prior
standard deviation and a process standard deviation of 0.25 m/√s. Thus
each 0.5 s step adds 0.03125 m² of height variance even with zero commanded
climb. The reported yaw and yaw residuals use circular
statistics. The base station position is known and can be anywhere in the
world frame. Pitch and roll are zero.

The first channel is geometric path length plus clock bias. The next two
angles describe the departure direction in the world frame. The final two
describe the reverse arrival direction in the receiver frame. For station
position **b**, receiver position **u** and landmark **x**, the model uses
these paths.

| Type | Geometric length | Departure vector | Reverse arrival vector |
| --- | --- | --- | --- |
| Direct (BS) | ‖u − b‖ | u − b | b − u |
| Scattering point (SP) | ‖x − b‖ + ‖x − u‖ | x − b | x − u |
| Virtual anchor (VA) | ‖x − u‖ | f(x − b) − (x − u) | x − u |

For the VA, `f = 2 (x − u) · (x − b) / ‖x − b‖²`. It is the image of
the station across the plane bisecting the station–VA segment. A physical
reflection requires `f > 1`. Its bounce point is `x − (x − u) / f`. The
implementation rejects coincident endpoints and undefined azimuths. An
independent [test](../tests/test_geometry.py) intersects the ray with the
plane, then checks the forward model and finite-difference Jacobians.

## Births, misses and competing returns

The undetected Poisson intensity starts with one diffuse, isotropic 3D
Gaussian per type, centered on the station. The rate parameters specify
expected counts. New births and survivors have the same spatial prior.
Survival and birth rates are per **scan**, including empty scans. Gaps in
source IDs do not generate implicit missed detections.

An unseen return supplies an inverse-ray initialization for each feasible
type. Four Gauss–Newton steps fit all five channels and the spatial prior.
A QR factorization of the whitened residual system supplies the local
covariance and a Laplace approximation to the evidence. Gaussian reobservations
use a gated EKF update with Joseph-form covariance. BP-PF evaluates the
likelihood directly at each sampled landmark. The gate is a squared
Mahalanobis distance in five measurement coordinates.

For hit j at one receiver pose, let eⱼ denote the sum of detection intensities across types and
κⱼ the clutter intensity. Its new-or-clutter factor is **aⱼ = eⱼ + κⱼ**.
In a conditional RFS map, an unused hit gives a new Bernoulli with existence **eⱼ / aⱼ**.
The relative VA and SP intensities give the conditional type probabilities.
A single path can have both interpretations. It participates once in the
assignment. The known station competes for at most one path and is excluded
from the reported landmark map.

With `scatterer_range` set, SP visibility uses 3D distance at the fitted or
predicted mean, or at each BP-PF landmark sample. The probability of
a miss then depends on type. This also
updates the conditional type probabilities. For an unseen SP the visible
mass is obtained from the noncentral chi-square CDF of the Gaussian inside
the receiver-centered sphere. RFS maps keep that thinned mass for each
particle. Both map families approximate its shape by the original Gaussian.
With `scatterer_range=None`, all particles share the undetected intensity.

`clutter_density` is a positive intensity per metre and four radians of
measurement volume. An optional `clutter_box` supplies lower and upper world
xyz bounds of independent transient scatterers. The filter adds their
intensity at the fitted SP, using the local likelihood volume and a product
of marginal box probabilities. This approximation neglects correlations
in the truncation integral. The measurement-space floor covers outliers.

## Conditional RFS map evidence

For PMBM, the ranked children already include the parent probability, all
miss weights and the selected hit-to-miss odds. The backend cancels a
factor common to histories **within** a particle. Restoring it matters for
comparing receiver poses. Given returned child log weights b and predicted
detected Poisson mass Λ, the scan log likelihood is

```text
log L = −Λ + sum_j log a_j + logsumexp(top-K child log weights b)
```

The sum precedes pruning and merging. GNN-PMB sets K to one. PMB approximates
the association normalizer with the Bethe free energy from the same
marginals used by TOMB. PMB first resolves competition at the path level,
then splits each posterior association by type before reducing the spatial
Gaussians. The constant clutter Poisson exponential cancels across poses.

## Shared-map BP

The [BP adapter](../radio_slam/bp_slam/filter.py) follows the message schedule in
[Leitinger et al., equations 30–37](https://arxiv.org/pdf/1801.04463).
The [BP_SLAM implementation](https://github.com/BaiLiping/BP_SLAM/blob/ea0b2dcffff715f8cba0c0cc3f8e203216b2ea5a/python_version/bp_slam.py#L390-L461)
illustrates this separation of receiver and landmark beliefs for planar
range observations. Here, all five channels and the 3D geometry above
determine each edge. Every scan uses a predicted receiver distribution.
There is no known-trajectory input.

### From the receiver prior to one graph

Let k index predicted UE particles with normalized weights w, i index
existing tracks (including the station), and j index the observed paths.
For each track, average over the predicted landmark distribution, including
its VA/SP probabilities. Write r for its predicted existence and p for the
detection probability, which can depend on position. For UE pose k, form

```text
miss[i,k]  = 1 − r + r E[1 − p]
hit[i,k,j] = r E[p L(path j | pose k, landmark)] / κ[k,j]
```

The station has existence one, a known location and its own
`los_probability`. The two marks of a landmark compete as one track.
The graph receives the w-weighted mean of each miss and hit, and birth
odds `sum_k w[k] e[k,j] / κ[k,j]` for each path. The shared unseen intensity
is thinned using the weighted mean visibility of the predicted UE cloud.

Radio_SLAM constructs the selected tracker with
[`bp_filters.make_filter`](https://github.com/BaiLiping/BP_Filters/blob/main/bp_filters/filters/__init__.py)
and calls its [`associate` method](https://github.com/BaiLiping/BP_Filters/blob/main/bp_filters/filters/point.py)
once per scan. This entry point accepts the computed graph factors directly.
The standalone trackers' `step` methods expect planar detections. The adapter
handles radio geometry and the continuous 3D beliefs, and
[BP_Filters](https://github.com/BaiLiping/BP_Filters/blob/main/bp_filters/util/association.py)
solves the one-to-one assignment problem. The learned planar features in
`ne_bp` and the multiple-return object model in `ett` are outside this model.

### From graph messages to the UE and map

The incoming message `to_track[i,j]` excludes track i's own contribution
to path j. Using the marginal `hit` probability in its place would count
that contribution again. The receiver combines **all** existing tracks
before a single resampling decision.

```text
factor[i,k] = miss[i,k] + sum_j hit[i,k,j] to_track[i,j]
log score[k] = sum_i log factor[i,k]
posterior weight[k] ∝ w[k] exp(log score[k])
```

For a landmark update, integrate the same incoming messages over the
predicted UE weights. The conditional evidence A includes missed detections
and all competing paths, averaged over that landmark's prior types and
locations. Its posterior existence is `r A / (1 − r + r A)`. Each type's
weight is proportional to its prior probability times its own evidence.

* **BP-EKF** projects a 3D Gaussian at each candidate pose. It matches the
  mean and covariance of the missed and updated components, including the
  spread between their means.
* **BP-PF** keeps a separate particle cloud per type per track. It integrates
  over all UE and landmark pairs in blocks. The two particle counts can
  differ. Visibility and the full radio likelihood are evaluated at each
  pair. After reporting weighted moments it resamples informative updates
  with a Gaussian smoothing kernel and compensating shrinkage. A constant
  likelihood preserves the cloud and the reported moments.

The solver's `birth[j]` is the probability that path j came from a new
landmark. Its `unused[j]` also includes clutter. The new landmark's type
and location are obtained from the fitted birth components weighted by
the predicted UE distribution and their intensity relative to clutter.
It enters the map after this scan's UE factors are formed. It can supply
a position constraint when observed again.

BP uses a factorized approximation to the joint UE and landmark posterior.
Its log scores are relative to clutter, so their absolute values are not
comparable to RFS scan normalizers. Association on a graph with cycles is
approximate. The output reports the iteration count and convergence flag
for each graph.

## GTSAM iSAM2

The [incremental estimator](../radio_slam/isam2/smoother.py) receives the same
configuration and `Scan` records as the other methods. The only known
transmitter position is the base station. No row indicates which path is
direct or supplies a feature ID, a type, a map size or a reference pose.

### Continuous graph

[GTSAM iSAM2](https://github.com/borglab/gtsam/blob/4.3.0/gtsam/nonlinear/ISAM2.h)
maintains a receiver variable for each timestamp and a 3D point for each
reobserved landmark. A Gaussian prior anchors the first receiver. For an
elapsed interval Δt, the motion factor penalizes the difference between
the new state and the constant-turn prediction, with wrapped yaw error
and covariance `diag(process_std²) Δt`. The predicted mean initializes the
new variable. Its uncertainty is already represented by the transition
and earlier factors. A scan at the initial time reuses the first pose.

The [radio factors](../radio_slam/isam2/factors.py) use the five-channel
model above. A direct observation constrains one receiver state. Each
reflection connects the receiver to its VA or SP. For predicted path
`h(x,l)` and observation `z`, the residual is `h(x,l) − z` with both
azimuths wrapped. The full measurement covariance weights that residual.
The Jacobians include height, the −1 yaw derivative of arrival azimuth
and the +1 clock derivative of path length. For a VA with unit mirror
normal n, the derivative of the departure vector with respect to receiver
position is `I − 2 n nᵀ`.

All five coordinates are stochastic in the demo. For an explicitly
deterministic prior or transition coordinate in a replay, the factor
substitutes its specified value or motion equation. Uncertainty from
other coordinates, including yaw in deterministic horizontal motion,
still propagates through that equation.

### Matching an unordered scan

The [global nearest neighbour association code](../radio_slam/isam2/association.py)
predicts each candidate source in measurement space. Let J be its joint
Jacobian with respect to the receiver and point, and P their **joint** marginal covariance
from iSAM2. The innovation covariance `S = J P Jᵀ + R` includes the
receiver–landmark cross terms and that row's measurement covariance R.
For the station only the receiver block is needed. The gate rejects
infeasible or invisible rays and squared Mahalanobis distances above
`gate`.

For path j, the unmatched weight aⱼ is the sum of clutter and new VA and
SP intensities from [birth fitting](../radio_slam/shared/likelihoods.py). This
backend uses `initial_mass` for the first scan and `birth_mass` afterward.
A matching edge has log gain

```text
log N(wrapped residual; 0, S) + log(p_D / (1 − p_D)) + log(w) − log(aⱼ)
```

Here w is one for an established source and the first-hit mode intensity
divided by the total new-or-clutter intensity for a provisional source.
The station uses `los_probability`. Both landmark types use
`detection_probability`. Edges with nonpositive gain can be omitted since
an unmatched choice is always available. Where both VA and SP could
explain the same pair, the larger gain wins.

The GTSAM [DiscreteFactorGraph](https://github.com/borglab/gtsam/blob/4.3.0/gtsam/discrete/DiscreteFactorGraph.h#L191-L208)
represents the smaller side of the remaining bipartite graph as variables.
Each can select an adjacent match or remain unmatched. Pairwise factors
forbid two selections of the same opposite endpoint. Max-product finds a
joint maximum for these weights, allowing at most one direct path and
one observation per track. The weights approximate a scan likelihood
using separate predicted marginals. Ambiguous dense graphs can be
expensive to eliminate.

### Starting and reporting a landmark

After updating the receiver, refit unmatched observations. A provisional
track keeps the feasible types above `existence_threshold` under one
label, the first frame and input row. It expires without a repeat in
the next three scans. For a conditional fit with covariance C, landmark
Jacobian H and pose Jacobian G, the local sensitivity to the first pose
is `D = −C Hᵀ R⁻¹ G`. Propagating the first and current pose marginals
through D accounts for their shared uncertainty while testing the repeat.

A second hit selects a type, adds one diffuse spatial prior and inserts
both original measurements exactly once. The inverse fit supplies an
initial guess. The map reports the point after `isam2_min_hits`
observations (default three). Earlier reports can be requested with two.
The threshold affects readout only. The current model keeps the selected
type and static points in the graph, so an incorrect hard match can
affect later poses even before a point is reported. Each output
covariance is a local Gaussian marginal conditional on these decisions.
Unit track weights mark hard selections and do not quantify uncertainty
over alternative associations.

The solver can revise earlier variables internally. The saved pose and
map for frame k use only observations through k. The comparison scores
those online snapshots. The `converged` field indicates completion of
the discrete assignment, with no iterative BP limit for iSAM2.

## Offline bundle adjustment

[`BundleAdjustment`](../radio_slam/bundle.py) takes a receiver prior, a
known base station and a sequence of unlabelled [`Scan` records](../radio_slam/model.py).
It estimates its own trajectory, path associations, landmark types and
positions. The following example uses the same inputs as the synthetic demo.

```python
from radio_slam import BundleAdjustment
from radio_slam.experiments.simulation import demo_config, simulate

config = demo_config(filter_name="ba")
scans, _ = simulate(config, seed=7, frames=40)
solver = BundleAdjustment(config, min_hits=3)
estimates = solver.solve(scans)
print(estimates[-1].mean, solver.stats)
```

For `demo` and `replay`, select `--filter ba` or its alias
`--bundle-adjustment`. In either 2D or 3D, frame IDs and timestamps must
increase. The first timestamp may equal the prior time. Each scan supplies
the controls for the preceding interval. A scan can supply one covariance
for all paths or one per path. Otherwise BA uses the diagonal variances
from `measurement_std`.

### Association and initialization

1. Propagate the receiver using the controls. At each scan, select at most
   one direct path by gated Gaussian likelihood, accounting for the odds
   of detection and the clutter density. Fit a preliminary trajectory
   from the accepted direct paths and motion constraints.
2. Use the other observations to propose virtual anchors and scattering
   points by inverse geometry. Test each candidate across the sequence
   using pose uncertainty, measurement covariance and the SP visibility
   radius. Each frame contributes the largest positive value of
   `gate − d²`, where `d²` is the squared Mahalanobis distance.
3. Greedily select the highest-scoring candidate supported by at least
   `min_hits` distinct scans and remove its matched observations from
   competition. Repeat until no candidate qualifies. Each observation
   contributes to at most one source. Unused rows are labelled clutter.

### Joint fit and reporting

The unknowns are standardized perturbations of the initial state and
motion increments, plus landmark offsets from the station scaled by
`prior_std` for their types. Integrating the controls reconstructs the
poses. Zero standard deviations impose exact constraints. With these
unknowns collected in **x**, the objective is

```text
½ ‖x‖² + ½ Σᵢ ‖Lᵢ⁻¹ (hᵢ(x) − zᵢ)‖²,    Lᵢ Lᵢᵀ = Rᵢ.
```

The sum includes each assigned observation once, with wrapped azimuth
errors. The direct-path fit initializes the joint solve. Damped Gauss–Newton
uses analytic derivatives and rejects steps with invalid geometry or higher
cost. `solver.stats` records the starting cost, final cost, number of
accepted steps and convergence flag for this joint fit. Each estimate
shares that flag. If the solve exhausts 50 iterations or fails to find
an acceptable step before meeting a stopping tolerance, it returns the
last accepted solution with `converged=False`.

`solve` returns one `Estimate` per scan in input order. Its
`bundle_association` identifies the source of each input row, also saved
as `ba.paths` in `estimates.jsonl`. A landmark appears in the reported
map from its third assigned observation onward by default. The Python
argument `min_hits` controls both track selection and reporting, with a
minimum of two. Later scans can refine even the first pose and the
coordinates of already reported landmarks.

The final fit holds assignments and types fixed. A wrong match can affect
the entire trajectory. Covariances come from the inverse linearized normal
matrix projected into pose and landmark coordinates, conditional on those
choices. The dense solve and comparison of candidates across scans can be
costly for long sequences. The [frame comparison](frame-results.md) labels
BA separately because it has access to future scans.

## Receiver proposals and resampling

The [proposal and resampling routines](../radio_slam/shared/particles.py)
apply to the five particle methods. The generic
`Config` samples the prior and motion transition directly.
The demo uses 64 initial candidates per particle and 32 process candidates
per ancestor. RFS modes use a direct-path guide on the first scan.
With BP, the first graph integrates all initial draws before selecting UE
particles using their scores. This preserves the initial prior for map
initialization even when very few poses fit the direct path.

Later scans use the direct-path guide plus likely landmarks in the most
probable history or the shared BP map. The guide ignores competition and
shares a Jacobian approximation over process draws. The selected backend
resolves competition after proposal selection. A 10% uniform mixture
protects support.
For a group of M candidates and proposal probability q for a selected index,
the particle update adds `-log(M * q)` to its log likelihood and prior log
weight. Set both candidate counts to 1 to disable guidance.

Systematic resampling uses the untouched population when the effective
sample size falls below `resample_ratio * particles`. The reported estimate
uses the pre-resampling posterior. For RFS modes each offspring inherits
the matching map and Poisson mass. The output averages over retained
histories and particles, keeping each landmark type separate. In BP modes,
resampling changes only the receiver cloud. The map is already marginal.
Finite particle counts, truncated associations,
Gaussian fits and thresholded labels can all affect map counts.
