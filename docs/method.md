# How the radio filter works

[Run a lap](../README.md) · [Validation](validation.md)

[RadioSLAM.step](../radio_slam/slam.py) predicts receiver particles once
per scan. Each path can be direct, a return from one existing landmark, a
first detection or clutter. Reobserved landmarks can correct the receiver
pose even when the direct path is missing.

* **RFS maps** use a Rao–Blackwellized particle filter. Each receiver
  particle has a conditional map and receives the likelihood of its own
  association hypotheses.
* **[Shared-map BP](#shared-map-bp)** represents the receiver and landmarks
  with separate beliefs. One association graph sends messages to the
  receiver cloud and to each shared landmark. This differs from `pmb`,
  which runs belief propagation inside every particle's conditional map.

## Which package does what

The installed [RFS_Filters revision](https://github.com/BaiLiping/RFS_Filters/tree/d3385123b78e9f7b09f10db572a28b0ef04fa35b)
supplies common geometry, Gaussian operations and scoring. In the RFS
modes each conditional map holds its own posterior histories.
The radio adapter calls these backend methods directly because a five-channel
reflected path has two angle pairs, a clock term and an unknown physical type.

| Step | Calls into RFS_Filters | Radio-specific work |
| --- | --- | --- |
| [Prediction](../radio_slam/radio.py) | `Model(dimensions=3)`, `births`, `undetected` | Static xyz states, pose-dependent visibility, survival and a separate intensity for each type. |
| [Observation](../radio_slam/geometry.py) | `spherical`, `wrap`, `linearized_update` | Physical path lengths, two angle pairs, analytic landmark derivatives, first-return fitting. |
| [PMBM and GNN-PMB](../radio_slam/association.py) | `make_filter`, `PMBM.children`, `PMBM.prune` | Supply local alternatives and recover the scan normalizer across particles. |
| [PMB](../radio_slam/association.py) | `PMB.belief_propagation`, `PMB.tomb` | Score the Bethe approximation and preserve type probabilities through moment matching. |
| [Readout and scoring](../radio_slam/simulation.py) | `moment_match`, `calculate_gospa(dimensions=3)` | Aggregate by birth label and type, score the two landmark types separately. |

The [BP adapter](../radio_slam/bp.py) calls the point-target association
solver in [BP_Filters 1.1](https://github.com/BaiLiping/BP_Filters/releases/tag/v1.1).
Both packages install from the revisions in [pyproject.toml](../pyproject.toml).

The reference for the RFS formulation is Kim et al.,
[PMBM-Based SLAM Filters in 5G mmWave Vehicular Networks](https://research.chalmers.se/publication/531946/file/531946_Fulltext.pdf),
Sections IV-B and IV-C. This implementation uses its own observation fitting,
proposal sampling, visibility approximation and simulation settings.

## Receiver and path geometry

The state is `[x, y, z, heading_rad, clock_m]`. The prior standard deviations
are in those units. The constant-turn motion integrates the controls over
the true elapsed time, using a continuous straight-line limit at zero turn
rate. The standard deviation of each independent process increment equals
`process_std * sqrt(dt)`. The reported yaw and yaw residuals use circular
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

The [BP adapter](../radio_slam/bp.py) follows the message schedule in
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
[`bp_filters.make_filter`](https://github.com/BaiLiping/BP_Filters/blob/v1.1/bp_filters/filters/__init__.py)
and calls its [`associate` method](https://github.com/BaiLiping/BP_Filters/blob/v1.1/bp_filters/filters/point.py#L99-L102)
once per scan. This entry point accepts the computed graph factors directly.
The standalone trackers' `step` methods expect planar detections. The adapter
handles radio geometry and the continuous 3D beliefs, and
[BP_Filters 1.1](https://github.com/BaiLiping/BP_Filters/blob/v1.1/bp_filters/util/association.py)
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

## Receiver proposals and resampling

The generic `Config` samples the prior and motion transition directly.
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
