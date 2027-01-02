"""Public radio scan, prior, and posterior data contracts."""

from dataclasses import dataclass
from importlib.util import find_spec
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np
from bayesian_filter.distributions import Gaussian

if TYPE_CHECKING:
    from bp_filters.util.association import Association

RFS_FILTERS = ("pmbm", "gnn-pmb", "pmb")
BP_FILTERS = ("bp-ekf", "bp-pf")
PARTICLE_FILTERS = RFS_FILTERS + BP_FILTERS
FILTERS = PARTICLE_FILTERS + ("isam2",)
# Only FILTERS accept individual Scan objects. BA and Direct-SLAM take sequences.
METHODS = (*FILTERS, "ba", "direct-slam")


def available_filters():
    """Online path filters usable in paired runs on the same scans."""
    return FILTERS if find_spec("gtsam") is not None else PARTICLE_FILTERS


@dataclass(frozen=True)
class Config:
    """Prior and noise standard deviations follow the corresponding state order.

    The receiver state is position followed by heading and clock bias in
    metres. The position and each landmark use the station's two or three axes.
    """

    base_station: tuple[float, ...]
    initial_mean: tuple[float, ...]
    initial_std: tuple[float, ...]
    initial_time: float = 0.0
    particles: int = 64
    # Draw this many prior candidates per particle for a guided first scan.
    initial_candidates: int = 1
    motion_candidates: int = 1
    filter_name: str = "isam2"
    # Independent random walk per sqrt(second), added to the motion prediction.
    process_std: tuple[float, ...] = (0.25, 0.25, 0.25, 0.005, 0.25)
    measurement_std: tuple[float, ...] = (0.2, 0.015, 0.015, 0.015, 0.015)
    los_probability: float = 0.9
    detection_probability: float = 0.9
    scatterer_range: float | None = None
    survival_probability: float = 0.99
    clutter_density: float = 1 / (400 * 4 * np.pi**4)
    # Optional independent Poisson clutter from uniformly distributed 3D scatterers.
    clutter_box: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    box_clutter_rate: float = 1.0
    gate: float = 25.0
    # Two diffuse spatial Poisson priors centered at the known station. VA, SP order.
    prior_std: tuple[float, float] = (150.0, 80.0)
    initial_mass: tuple[float, float] = (4.0, 4.0)
    birth_mass: tuple[float, float] = (0.05, 0.05)
    max_hypotheses: int = 12
    hypothesis_threshold: float = 1e-4
    existence_threshold: float = 1e-4
    extraction_threshold: float = 0.5
    resample_ratio: float = 0.5
    # BP runs one graph per scan, with its own landmark representation.
    bp_landmark_particles: int = 128
    bp_max_iterations: int = 1000
    bp_tolerance: float = 1e-8
    # Two hits add a point to iSAM2. This threshold only controls reporting.
    isam2_min_hits: int = 3

    @property
    def planar(self):
        """Range and two azimuths, with all geometry in the horizontal plane."""
        return self.dimensions == 2

    @property
    def dimensions(self):
        return len(self.base_station)

    def __post_init__(self):
        dim = 2 if np.shape(self.base_station) == (2,) else 3
        for name, size in (
            ("base_station", dim),
            ("initial_mean", dim + 2),
            ("initial_std", dim + 2),
            ("process_std", dim + 2),
            ("measurement_std", 2 * dim - 1),
            ("prior_std", 2),
            ("initial_mass", 2),
            ("birth_mass", 2),
        ):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f"{name} requires {size} finite numbers")
            if name in ("measurement_std", "prior_std") and (value <= 0).any():
                raise ValueError(f"{name} must be positive")
            if name not in ("base_station", "initial_mean") and (value < 0).any():
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, tuple(value.tolist()))
        if self.planar and self.clutter_box is not None:
            raise ValueError("3D box clutter is unavailable for planar tracking")
        if type(self.particles) is not int or self.particles < 2:
            raise ValueError("Use at least two particles for SLAM")
        if type(self.initial_candidates) is not int or self.initial_candidates < 1:
            raise ValueError("initial_candidates must be a positive integer")
        if type(self.motion_candidates) is not int or self.motion_candidates < 1:
            raise ValueError("motion_candidates must be a positive integer")
        if not any(self.initial_std) and not any(self.process_std):
            raise ValueError("Specify uncertainty in the prior or motion")
        if self.filter_name == "direct-slam":
            raise ValueError("Direct-SLAM requires DirectConfig and two-anchor I/Q signals")
        if self.filter_name not in (*FILTERS, "ba"):
            raise ValueError(f"Choose one of {', '.join((*FILTERS, 'ba'))}")
        if type(self.isam2_min_hits) is not int or self.isam2_min_hits < 2:
            raise ValueError("isam2_min_hits must be an integer of at least two")
        if type(self.bp_landmark_particles) is not int or self.bp_landmark_particles < 2:
            raise ValueError("bp_landmark_particles must be an integer of at least two")
        if type(self.bp_max_iterations) is not int or self.bp_max_iterations < 1:
            raise ValueError("bp_max_iterations must be a positive integer")
        if not 0 < self.bp_tolerance < np.inf:
            raise ValueError("bp_tolerance must be positive and finite")
        if type(self.max_hypotheses) is not int or self.max_hypotheses < 1:
            raise ValueError("max_hypotheses must be a positive integer")
        if not np.isfinite(self.initial_time) or not 0 < self.clutter_density < np.inf:
            raise ValueError("Check initial time and clutter density")
        if self.scatterer_range is not None and not 0 < self.scatterer_range < np.inf:
            raise ValueError("scatterer_range must be positive and finite or None")
        if self.clutter_box is not None:
            bounds = np.asarray(self.clutter_box, dtype=float)
            if (
                bounds.shape != (2, 3)
                or not np.isfinite(bounds).all()
                or (bounds[0] >= bounds[1]).any()
            ):
                raise ValueError("clutter_box needs increasing lower and upper xyz bounds")
            object.__setattr__(self, "clutter_box", tuple(tuple(b) for b in bounds.tolist()))
        if not 0 <= self.box_clutter_rate < np.inf:
            raise ValueError("box_clutter_rate must be nonnegative and finite")
        if not 0 < self.gate < np.inf:
            raise ValueError("gate must be finite and positive")
        if not 0 <= self.los_probability < 1 or not 0 <= self.detection_probability < 1:
            raise ValueError("Detection probabilities must be in [0, 1)")
        if not 0 <= self.survival_probability <= 1 or not 0 <= self.resample_ratio <= 1:
            raise ValueError("Survival probability and resampling ratio must be in [0, 1]")
        if (
            not 0 <= self.hypothesis_threshold < 1
            or not 0 <= self.existence_threshold <= self.extraction_threshold < 1
        ):
            raise ValueError("Check pruning and extraction thresholds")


@dataclass(frozen=True)
class Scan:
    """One timestamp and its unordered radio paths. Controls span the preceding interval."""

    frame_id: int
    time_s: float
    measurements: np.ndarray
    speed: float = 0.0
    turn_rate: float = 0.0
    climb_rate: float = 0.0
    covariance: np.ndarray | None = None
    lateral_speed: float = 0.0  # body frame, positive to the left
    planar: bool = False

    def __post_init__(self):
        if (
            not isinstance(self.frame_id, Integral)
            or isinstance(self.frame_id, bool)
            or self.frame_id < 0
        ):
            raise ValueError("frame_id must be a nonnegative integer")
        object.__setattr__(self, "frame_id", int(self.frame_id))
        for name in ("time_s", "speed", "turn_rate", "climb_rate", "lateral_speed"):
            value = getattr(self, name)
            if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            object.__setattr__(self, name, float(value))
        if type(self.planar) is not bool or (self.planar and self.climb_rate):
            raise ValueError("planar must be a boolean and planar scans cannot climb")
        n = 3 if self.planar else 5
        z = np.array(self.measurements, dtype=float, copy=True)
        if z.shape == (0,):
            z = z.reshape(0, n)
        if z.ndim != 2 or z.shape[1] != n or not np.isfinite(z).all():
            raise ValueError(f"Expected a finite (paths, {n}) radio scan")
        z.setflags(write=False)
        object.__setattr__(self, "measurements", z)
        if self.covariance is not None:
            r = np.array(self.covariance, dtype=float, copy=True)
            if not len(z) and r.shape == (0,):
                r = r.reshape(0, n, n)
            if r.shape not in ((n, n), (len(z), n, n)) or not np.isfinite(r).all():
                raise ValueError(f"Expected one finite {n}x{n} covariance or one per path")
            if not np.allclose(r, r.swapaxes(-1, -2), rtol=1e-10, atol=1e-12) or np.any(
                np.linalg.eigvalsh(r) <= 0
            ):
                raise ValueError("Radio covariance must be symmetric positive definite")
            r.setflags(write=False)
            object.__setattr__(self, "covariance", r)


@dataclass(frozen=True)
class Mode:
    """A location conditional on one physical interpretation of a path."""

    kind: str
    probability: float
    state: Gaussian

    def __post_init__(self):
        # Shared hypotheses and resampled offspring must never write through
        # an ancestor's Gaussian or a returned estimate.
        self.state.mean.setflags(write=False)
        self.state.covariance.setflags(write=False)


@dataclass(frozen=True, eq=False)
class Landmark:
    """Marked Bernoulli. The label is the birth frame and path index, or None for the BS."""

    label: tuple[int, int] | None
    existence: float
    modes: tuple[Mode, ...]

    @property
    def best(self):
        return max(self.modes, key=lambda mode: mode.probability)


@dataclass(frozen=True)
class PathMatch:
    """Association decision for one input row. Labels originate at the first observation."""

    kind: str  # BS, VA, SP, new or clutter
    label: tuple[int, int] | None = None
    hits: int = 0


@dataclass(frozen=True)
class Estimate:
    """Estimate at one source frame. Only particle methods have samples and ancestry."""

    frame_id: int
    time_s: float
    mean: np.ndarray
    covariance: np.ndarray
    landmarks: tuple[Landmark, ...]
    particles: np.ndarray | None = None
    weights: np.ndarray | None = None
    log_likelihoods: np.ndarray | None = None
    log_proposal_correction: np.ndarray | None = None
    effective_particles: float | None = None
    ancestors: np.ndarray | None = None
    hypothesis_counts: np.ndarray | None = None
    converged: bool = True
    # One row per predicted landmark. None in row zero denotes the known station.
    bp_labels: tuple[tuple[int, int] | None, ...] = ()
    bp_association: "Association | None" = None
    isam2_association: tuple[PathMatch, ...] | None = None
    bundle_association: tuple[PathMatch, ...] | None = None
