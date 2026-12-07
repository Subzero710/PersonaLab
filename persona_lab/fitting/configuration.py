"""Configuration for one shared-identity fitting session."""

from dataclasses import asdict, dataclass, field
from collections.abc import Mapping

from ..benchmark.configuration import finite_number


GROUPS = ("identity", "expression", "pose", "camera")
CAMERA_MODELS = ("weak-perspective", "perspective")
FOCAL_MODES = ("fixed", "shared", "per-observation")
SOLVERS = ("adam", "levenberg-marquardt")
DEFAULT_SOLVER = "levenberg-marquardt"
GNM_FITTING_REPORT = "https://arxiv.org/html/2607.23687v3#S4.SS2"
ANATOMY_UNAVAILABLE = (
    "GNM Head v3.0 has no released fitting definitions for eyelid and eyeball, dental, "
    "gum or tongue contact. The report and its cited method do not supply GNM-specific "
    "contact masks, posed collision geometry, permitted contact conventions or residual weights."
)

# These low-order components cover the mouth and eyelid/brow motions
# independently probed by the existing benchmark, with room for nearby modes.
DEFAULT_EXPRESSION = (
    *(f"lower_face_region_{i:03d}" for i in range(12)),
    *(f"left_eye_region_{i:03d}" for i in range(6)),
    *(f"right_eye_region_{i:03d}" for i in range(6)),
)


def _sequence(value, name):
    if not isinstance(value, (tuple, list)):
        raise ValueError(f"{name} requires a list or tuple")
    return tuple(value)


def _names(value, name):
    items = _sequence(value, name)
    if any(not isinstance(item, str) or not item for item in items) or len(set(items)) != len(items):
        raise ValueError(f"{name} requires unique nonempty names")
    return items


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


@dataclass(frozen=True, slots=True)
class Stage:
    """One fitting stage. Learning rates apply to Adam."""

    name: str
    iterations: int
    groups: tuple[str, ...]
    learning_rate: float
    group_rates: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Stage name must be nonempty")
        _integer(self.iterations, "Stage iterations", 0)
        groups = _names(self.groups, "Stage groups")
        if not groups or not set(groups) <= set(GROUPS):
            raise ValueError(f"Stage groups must select from {', '.join(GROUPS)}")
        object.__setattr__(self, "groups", groups)
        if finite_number(self.learning_rate, "Learning rate") <= 0:
            raise ValueError("Learning rate must be positive")
        pairs = (
            self.group_rates.items() if isinstance(self.group_rates, Mapping)
            else _sequence(self.group_rates, "Group rates")
        )
        rates = []
        seen = set()
        for pair in pairs:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("Group rates must associate a group with a learning rate")
            name, rate = pair
            rate = finite_number(rate, "Group learning rate")
            if name not in groups or name in seen or rate <= 0:
                raise ValueError("Group learning rates require unique stage groups and positive rates")
            rates.append((name, rate))
            seen.add(name)
        object.__setattr__(self, "group_rates", tuple(rates))


def default_stages():
    return (
        Stage("pose_camera", 30, ("pose", "camera"), 0.018),
        Stage("identity", 70, ("identity", "pose", "camera"), 0.045,
              (("pose", 0.008), ("camera", 0.006))),
        Stage("joint", 100, GROUPS, 0.022,
              (("pose", 0.005), ("camera", 0.004))),
    )


@dataclass(frozen=True, slots=True)
class LevenbergMarquardtConfig:
    """Damping, scaling, convergence and Jacobian controls shared by all stages."""

    initial_damping: float = 1e-3
    minimum_damping: float = 1e-8
    maximum_damping: float = 1e8
    max_trials: int = 12
    acceptance_threshold: float = 1e-4
    diagonal_floor: float = 1e-12
    scaled_gradient_tolerance: float = 1e-10
    jacobian_rows: int = 8
    native_step_tolerance: float | None = None
    scaled_step_tolerance: float | None = None
    arithmetic_dtype: str = "float64"
    fp32_forward: str = "projection"
    fp64_square_root: bool = False
    # None retains historical reverse-mode residual rows. Explicit positive value
    # selects reverse-over-reverse AD columns for native FP64 square-root LM.
    jacobian_columns: int | None = None
    row_compression: bool = False
    rank_aware: bool = False
    rank_relative_tolerance: float | None = None
    rank_diagnostics_every_linearization: bool = False

    @property
    def uses_square_root(self):
        return self.arithmetic_dtype == "float32" or self.fp64_square_root

    def __post_init__(self):
        if type(self.fp64_square_root) is not bool or (self.fp64_square_root and (
                self.arithmetic_dtype != "float64" or self.fp32_forward != "projection")):
            raise ValueError("FP64 square-root requires explicit float64 arithmetic and native geometry")
        if self.fp32_forward not in ("projection", "compensated") or (
                self.fp32_forward == "compensated" and self.arithmetic_dtype != "float32"):
            raise ValueError("Compensated geometry requires an explicit FP32 LM configuration")
        if self.arithmetic_dtype not in ("float32", "float64"):
            raise ValueError("LM arithmetic_dtype must be float32 or float64")
        if self.jacobian_columns is not None:
            _integer(self.jacobian_columns, "Jacobian column batch", 1)
            if not self.fp64_square_root:
                raise ValueError("Jacobian columns require explicit native FP64 square-root LM")
        if type(self.row_compression) is not bool or (self.row_compression and not self.fp64_square_root):
            raise ValueError("QR row compression requires explicit native FP64 square-root LM")
        if type(self.rank_aware) is not bool or (self.rank_aware and not self.fp64_square_root):
            raise ValueError("Rank-aware fitting requires explicit FP64 square-root LM")
        if self.rank_aware and self.native_step_tolerance is None and self.scaled_step_tolerance is None:
            raise ValueError("Rank-aware fitting requires a native or scaled displacement tolerance")
        if type(self.rank_diagnostics_every_linearization) is not bool or (
                self.rank_diagnostics_every_linearization and not self.rank_aware):
            raise ValueError("Every-linearization rank diagnostics require rank-aware fitting")
        if self.rank_relative_tolerance is not None:
            tolerance = finite_number(self.rank_relative_tolerance, "Rank relative tolerance")
            if not self.rank_aware or not 0 < tolerance < 1:
                raise ValueError("A rank relative tolerance in (0, 1) requires rank-aware fitting")
            object.__setattr__(self, "rank_relative_tolerance", tolerance)
        for name in ("max_trials", "jacobian_rows"):
            _integer(getattr(self, name), name, 1)
        for name in (
            "initial_damping", "minimum_damping", "maximum_damping",
            "acceptance_threshold", "diagonal_floor", "scaled_gradient_tolerance",
        ):
            object.__setattr__(self, name, finite_number(getattr(self, name), name))
        if not 0 < self.minimum_damping <= self.initial_damping <= self.maximum_damping:
            raise ValueError("LM damping must satisfy 0 < minimum <= initial <= maximum")
        if not 0 <= self.acceptance_threshold < 1:
            raise ValueError("LM acceptance_threshold must be in [0, 1)")
        if not 0 < self.diagonal_floor <= 1 or self.scaled_gradient_tolerance < 0:
            raise ValueError("LM diagonal_floor must be in (0, 1] and gradient tolerance nonnegative")
        for name in ("native_step_tolerance", "scaled_step_tolerance"):
            value = getattr(self, name)
            if value is not None:
                value = finite_number(value, name)
                if value < 0:
                    raise ValueError(f"{name} must be nonnegative")
                object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class FitConfig:
    """Explicit optimization controls. Empty selections fix the entire group."""

    camera_mode: str = "known"
    camera_model: str | None = None
    train_identity: tuple[str, ...] = ("head",)
    fixed_identity: tuple[str, ...] = ()
    train_expression: tuple[str, ...] = DEFAULT_EXPRESSION
    fixed_expression: tuple[str, ...] = ()
    train_head: bool = True
    train_root: bool = False
    landmark_subset: tuple[int, ...] | None = None
    expression_limit: float | None = 3.0
    identity_weight: float = 1e-6
    expression_weight: float = 2e-5
    pose_weight: float = 0.0
    camera_weight: float = 0.0
    perspective_focal_per_short_edge: float = 1.5
    pose_initializer: str = "grid"
    batch_size: int = 4
    seed: int = 0
    log_every: int = 10
    improvement_tolerance: float | None = None
    gradient_tolerance: float | None = None
    patience: int = 10
    divergence_factor: float = 100.0
    stages: tuple[Stage, ...] = field(default_factory=default_stages)
    solver: str = DEFAULT_SOLVER
    lm: LevenbergMarquardtConfig = field(default_factory=LevenbergMarquardtConfig)
    focal_mode: str = "fixed"
    initial_focal_factor: float | None = None
    # None preserves the legacy train_head selector. An explicit tuple controls all joints.
    train_joints: tuple[str, ...] | None = None
    retain_failed_state: bool = False
    identity_region_weights: tuple[tuple[str, float], ...] = ()
    expression_region_weights: tuple[tuple[str, float], ...] = ()
    anatomical_constraints: tuple[tuple[str, float], ...] = ()
    # Opt-in, authenticated empirical dental envelope; not an official GNM prior.
    dental_envelope: str | None = None
    dental_envelope_sha256: str | None = None
    dental_duality_gap_tolerance: float = 1e-10
    ocular_native_domain: bool = False
    periocular_reference: str | None = None
    periocular_reference_sha256: str | None = None
    periocular_restoration_iterations: int = 60
    periocular_contact_only: bool = False

    def __post_init__(self):
        constraints = self.anatomical_constraints
        if not isinstance(constraints, (Mapping, tuple, list)):
            raise ValueError("anatomical_constraints requires a mapping or a list of name and strength pairs")
        if constraints:
            raise ValueError(f"Unsupported anatomical constraints {constraints!r}. {ANATOMY_UNAVAILABLE}")
        object.__setattr__(self, "anatomical_constraints", ())
        if self.solver not in SOLVERS or not isinstance(self.lm, LevenbergMarquardtConfig):
            raise ValueError("Select a supported solver and a LevenbergMarquardtConfig")
        if type(self.ocular_native_domain) is not bool:
            raise ValueError("ocular_native_domain must be boolean")
        if self.ocular_native_domain and (self.dental_envelope is None or self.train_joints is None
                or set(self.train_joints) != {"head", "left_eye", "right_eye"}):
            raise ValueError("Ocular native domain requires dental constraints and all three head/eye joints")
        if type(self.periocular_contact_only) is not bool:
            raise ValueError("periocular_contact_only must be boolean")
        if self.periocular_contact_only and (self.periocular_reference is not None
                                             or self.periocular_reference_sha256 is not None):
            raise ValueError("Select strict periocular contact or an empirical reference, not both")
        if self.periocular_contact_only and not self.ocular_native_domain:
            raise ValueError("Strict periocular contact requires the native ocular and dental SQP domain")
        if (self.periocular_reference is None) != (self.periocular_reference_sha256 is None):
            raise ValueError("Periocular fitting requires both the reviewed reference and its SHA-256")
        if self.periocular_reference is not None:
            from ..periocular.reference import is_digest
            if (not self.ocular_native_domain or not isinstance(self.periocular_reference, str)
                    or not self.periocular_reference.strip() or not is_digest(self.periocular_reference_sha256)):
                raise ValueError("Periocular reference requires the native ocular and dental SQP domain")
        if self.periocular_enabled:
            _integer(self.periocular_restoration_iterations, "periocular_restoration_iterations", 1)
        if (self.dental_envelope is None) != (self.dental_envelope_sha256 is None):
            raise ValueError("Dental envelope requires both path and SHA-256")
        if self.dental_envelope is not None:
            digest = self.dental_envelope_sha256
            if (not isinstance(self.dental_envelope, str) or not self.dental_envelope
                    or not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError("Invalid dental envelope path or SHA-256")
            if (self.solver != "levenberg-marquardt" or not self.lm.fp64_square_root
                    or self.lm.rank_aware or self.expression_limit is not None
                    or self.improvement_tolerance is not None
                    or self.lm.native_step_tolerance is not None
                    or self.lm.scaled_step_tolerance is not None
                    or self.lm.scaled_gradient_tolerance <= 0
                    or any(getattr(self, f"{group}_weight") != 0 for group in GROUPS)
                    or self.identity_region_weights or self.expression_region_weights):
                raise ValueError("Dental envelope requires zero-prior native FP64 square-root LM, "
                                 "unbounded coefficients and constrained KKT termination, not rank-aware stopping")
            if finite_number(self.dental_duality_gap_tolerance, "dental_duality_gap_tolerance") <= 0:
                raise ValueError("Dental duality gap tolerance must be positive")
        if self.lm.fp64_square_root and self.solver != "levenberg-marquardt":
            raise ValueError("FP64 square-root requires Levenberg-Marquardt")
        if self.lm.fp32_forward == "compensated" and (
                (self.camera_mode, self.camera_model, self.focal_mode, self.solver) !=
                ("estimated", "perspective", "per-observation", "levenberg-marquardt")
                or self.train_root or not self.train_head or self.train_joints is not None
                or any(getattr(self, f"{g}_weight") != 0 for g in GROUPS)):
            raise ValueError("Compensated FP32 requires joint zero-prior estimated perspective fitting")
        if self.camera_mode not in ("known", "estimated"):
            raise ValueError("Camera mode must be known or estimated")
        if self.camera_model is not None and self.camera_model not in CAMERA_MODELS:
            raise ValueError("Camera model must be weak-perspective or perspective")
        if self.camera_mode == "known" and self.camera_model is not None:
            raise ValueError("Known-camera mode uses the camera type of each observation")
        if self.focal_mode not in FOCAL_MODES:
            raise ValueError(f"Focal mode must be one of {', '.join(FOCAL_MODES)}")
        if self.focal_mode == "fixed":
            if self.initial_focal_factor is not None:
                raise ValueError("initial_focal_factor requires trainable focal length")
        else:
            if (self.camera_mode, self.camera_model, self.solver) != (
                "estimated", "perspective", "levenberg-marquardt",
            ):
                raise ValueError("Trainable focal length requires estimated perspective cameras and LM")
            factor = finite_number(self.initial_focal_factor, "Explicit initial focal factor")
            if factor <= 0:
                raise ValueError("Initial focal factor must be positive")
            object.__setattr__(self, "initial_focal_factor", factor)
        if self.pose_initializer not in ("grid", "neutral"):
            raise ValueError("Pose initializer must be grid or neutral")
        for name in ("train_head", "train_root", "retain_failed_state"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.train_joints is not None:
            object.__setattr__(self, "train_joints", _names(self.train_joints, "train_joints"))
        if self.train_root and self.camera_mode != "known":
            raise ValueError("Trainable root translation requires fixed perspective cameras")

        for kind in ("identity", "expression"):
            field_name = f"{kind}_region_weights"
            rows = getattr(self, field_name)
            pairs = tuple(rows.items()) if isinstance(rows, Mapping) else _sequence(rows, field_name)
            if any(not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in pairs):
                raise ValueError(f"{field_name} requires native group and strength pairs")
            _names([name for name, _ in pairs], field_name)
            weights = tuple((name, finite_number(weight, field_name)) for name, weight in pairs)
            if any(weight < 0 for _, weight in weights) or (weights and self.lm.arithmetic_dtype == "float32"):
                raise ValueError("Region weighting requires nonnegative strengths and a non-FP32 LM protocol")
            object.__setattr__(self, field_name, weights)
        for name in ("train_identity", "fixed_identity", "train_expression", "fixed_expression"):
            object.__setattr__(self, name, _names(getattr(self, name), name))
        if self.landmark_subset is not None:
            subset = _sequence(self.landmark_subset, "Landmark subset")
            if any(type(i) is not int or i < 0 for i in subset):
                raise ValueError("Landmark subset indices must be nonnegative integers")
            if not subset or len(set(subset)) != len(subset):
                raise ValueError("Landmark subset must contain at least one index without duplicates")
            object.__setattr__(self, "landmark_subset", subset)

        for name in ("batch_size", "log_every", "patience"):
            _integer(getattr(self, name), name, 1)
        _integer(self.seed, "Seed", 0)
        if self.seed >= 2**64:
            raise ValueError("Seed must be smaller than 2**64")
        for name in ("identity_weight", "expression_weight", "pose_weight", "camera_weight",
                     "improvement_tolerance", "gradient_tolerance"):
            value = getattr(self, name)
            if name.endswith("_tolerance") and value is None:
                continue
            if finite_number(value, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.lm.rank_aware and (
            any(getattr(self, f"{group}_weight") for group in GROUPS)
            or any(weight for _, weight in (*self.identity_region_weights, *self.expression_region_weights))
        ):
            raise ValueError("Rank-aware fitting requires a data-only objective with zero regularization strengths")
        if self.expression_limit is not None and finite_number(self.expression_limit, "expression_limit") <= 0:
            raise ValueError("expression_limit must be positive or null for unbounded fitting")
        if finite_number(self.perspective_focal_per_short_edge, "perspective_focal_per_short_edge") <= 0:
            raise ValueError("perspective_focal_per_short_edge must be positive")
        if finite_number(self.divergence_factor, "Divergence factor") <= 1:
            raise ValueError("Divergence factor must be greater than one")

        stages = _sequence(self.stages, "Stages")
        if (
            not stages or any(not isinstance(stage, Stage) for stage in stages)
            or not any(stage.iterations for stage in stages)
            or len({stage.name for stage in stages}) != len(stages)
        ):
            raise ValueError("Stages require unique names and a positive iteration budget")
        object.__setattr__(self, "stages", stages)
        if self.dental_envelope is not None:
            active = [stage for stage in stages if stage.iterations]
            if (len(active) != 1 or set(active[0].groups) != set(GROUPS)
                    or (self.camera_mode, self.camera_model, self.focal_mode) !=
                    ("estimated", "perspective", "per-observation")):
                raise ValueError("Dental-constrained fitting requires one joint identity/expression/pose/camera stage")

    @property
    def periocular_enabled(self):
        return self.periocular_contact_only or self.periocular_reference is not None

    def coefficient_regularization(self):
        """Describe the native-coordinate L2 term recorded with new fits."""
        return {
            "definition": "weighted_mean_of_squared_native_coefficients",
            "center": 0.0,
            "population_covariance": None,
            "identity": {
                "strength": self.identity_weight,
                "region_overrides": dict(self.identity_region_weights),
                "denominator": "selected_identity_count",
            },
            "expression": {
                "strength": self.expression_weight,
                "region_overrides": dict(self.expression_region_weights),
                "denominator": "observation_count_times_selected_expression_count",
            },
            "reference_for_l2_form": GNM_FITTING_REPORT,
        }

    def to_dict(self):
        """Keep the established fixed-focal configuration representation."""
        options = asdict(self)
        if not self.ocular_native_domain:
            del options["ocular_native_domain"]
        if not self.periocular_contact_only:
            del options["periocular_contact_only"]
        if self.periocular_reference is None:
            del options["periocular_reference"], options["periocular_reference_sha256"]
        if not self.periocular_enabled:
            del options["periocular_restoration_iterations"]
        if not self.anatomical_constraints:
            del options["anatomical_constraints"]
        if self.dental_envelope is None:
            for name in ("dental_envelope", "dental_envelope_sha256", "dental_duality_gap_tolerance"):
                del options[name]
        if self.train_joints is None:
            del options["train_joints"]
        if not self.retain_failed_state:
            del options["retain_failed_state"]
        for kind in ("identity", "expression"):
            field_name = f"{kind}_region_weights"
            if not options[field_name]:
                del options[field_name]
        if not self.lm.row_compression:
            del options["lm"]["row_compression"]
        if not self.lm.rank_aware:
            del options["lm"]["rank_aware"]
        if not self.lm.rank_diagnostics_every_linearization:
            del options["lm"]["rank_diagnostics_every_linearization"]
        if self.lm.rank_relative_tolerance is None:
            del options["lm"]["rank_relative_tolerance"]
        if self.lm.jacobian_columns is None:
            del options["lm"]["jacobian_columns"]
        if self.lm.fp32_forward == "projection":
            del options["lm"]["fp32_forward"]
        if not self.lm.fp64_square_root:
            del options["lm"]["fp64_square_root"]
        if self.lm.arithmetic_dtype == "float64" and not self.lm.fp64_square_root:
            del options["lm"]["arithmetic_dtype"]
        if self.focal_mode == "fixed":
            del options["focal_mode"], options["initial_focal_factor"]
        return options

    @classmethod
    def from_dict(cls, options):
        """Parse the same configuration recorded in the result manifest."""
        if not isinstance(options, dict):
            raise ValueError("Fitting configuration must be a JSON object")
        values = dict(options)
        try:
            unknown = values.keys() - cls.__dataclass_fields__.keys()
            if unknown:
                raise ValueError(f"Unknown fitting options: {', '.join(sorted(unknown))}")
            if "stages" in values:
                stages = _sequence(values["stages"], "Stages")
                if any(not isinstance(item, dict) for item in stages):
                    raise ValueError("Each stage configuration must be an object")
                values["stages"] = tuple(Stage(**item) for item in stages)
            if "lm" in values:
                if not isinstance(values["lm"], dict):
                    raise ValueError("LM configuration must be an object")
                values["lm"] = LevenbergMarquardtConfig(**values["lm"])
            return cls(**values)
        except TypeError as error:
            raise ValueError(f"Invalid fitting configuration: {error}") from error
