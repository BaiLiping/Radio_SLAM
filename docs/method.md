# How the radio filter works

[Run a lap](../README.md) · [Validation](validation.md)

[RadioSLAM.step](../radio_slam/slam.py) runs a Rao–Blackwellized particle
filter. Each particle represents a receiver trajectory and a conditional
random finite set map. A path can be direct, a return from one existing
landmark, a first detection, or clutter. The filter uses the total likelihood
of these explanations to update the receiver weights. Repeated paths can
therefore correct the pose even when the direct path is missing.

## Which package does what

The installed [RFS_Filters revision](https://github.com/BaiLiping/RFS_Filters/tree/d3385123b78e9f7b09f10db572a28b0ef04fa35b)
is shared by all particles. Each map holds its own posterior histories.
The radio adapter calls these backend methods directly because a five-channel
reflected path has two angle pairs, a clock term and an unknown physical type.

| Step | Calls into RFS_Filters | Radio-specific work |
| --- | --- | --- |
| [Prediction](../radio_slam/radio.py) | `Model(dimensions=3)`, `births`, `undetected` | Static xyz states, pose-dependent visibility, survival and a separate intensity for each type. |
| [Observation](../radio_slam/geometry.py) | `spherical`, `wrap`, `linearized_update` | Physical path lengths, two angle pairs, analytic landmark derivatives, first-return fitting. |
| [PMBM and GNN-PMB](../radio_slam/association.py) | `make_filter`, `PMBM.children`, `PMBM.prune` | Supply local alternatives and recover the scan normalizer across particles. |
| [PMB](../radio_slam/association.py) | `PMB.belief_propagation`, `PMB.tomb` | Score the Bethe approximation and preserve type probabilities through moment matching. |
| [Readout and scoring](../radio_slam/simulation.py) | `moment_match`, `calculate_gospa(dimensions=3)` | Aggregate by birth label and type, score the two landmark types separately. |

No MATLAB tracker or assignment solver is bundled. The reference for the
particle and association formulation is Kim et al.,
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
covariance and a Laplace approximation to the evidence. Reobservations use
a gated EKF update with Joseph-form covariance. The gate is a squared
Mahalanobis distance in five measurement coordinates.

For hit j, let eⱼ denote the sum of detection intensities across types and
κⱼ the clutter intensity. Its new-or-clutter factor is **aⱼ = eⱼ + κⱼ**.
If unused by older tracks, the new Bernoulli has existence **eⱼ / aⱼ**.
The relative VA and SP intensities give the conditional type probabilities.
A single path can have both interpretations. It participates once in the
assignment. The known station competes for at most one path and is excluded
from the reported landmark map.

With `scatterer_range` set, SP visibility uses 3D distance at the fitted or
predicted mean. The probability of a miss then depends on type. This also
updates the conditional type probabilities. For an unseen SP the visible
mass is obtained from the noncentral chi-square CDF of the Gaussian inside
the receiver-centered sphere. The filter keeps that thinned mass for each
particle and approximates its spatial shape by the original Gaussian.
With `scatterer_range=None`, all particles share the undetected intensity.

`clutter_density` is a positive intensity per metre and four radians of
measurement volume. An optional `clutter_box` supplies lower and upper world
xyz bounds of independent transient scatterers. The filter adds their
intensity at the fitted SP, using the local likelihood volume and a product
of marginal box probabilities. This approximation neglects correlations
in the truncation integral. The measurement-space floor covers outliers.

## Association evidence and proposals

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

The generic `Config` samples the prior and motion transition directly.
The demo uses 64 initial candidates per particle and 32 process candidates
per ancestor. A cheap direct-path guide considers all measurements. Later
scans also use the most probable history, likely existing landmarks and
their most probable types. This guide ignores competition and shares a
Jacobian approximation over process draws. The RFS backend then resolves
competition for the selected poses. A 10% uniform mixture protects support.
For a group of M candidates and proposal probability q for a selected index,
the particle update adds `-log(M * q)` to its log likelihood and prior log
weight. Set both candidate counts to 1 to disable guidance.

Systematic resampling uses the untouched population when the effective
sample size falls below `resample_ratio * particles`. The reported estimate
uses the pre-resampling posterior. Each offspring inherits the matching map
and Poisson mass. Read-only local Gaussians can be shared until the next
update. The output averages over retained histories and particles, keeping
each landmark type separate. Finite particle counts, truncated associations,
Gaussian fits and thresholded labels can all affect map counts.
