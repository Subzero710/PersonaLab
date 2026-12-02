"""Scenario definitions and reproducible, independently keyed random streams."""

from dataclasses import asdict, dataclass, field
import math

import numpy as np
import torch

from ..coordinates import ImageSize
from ..correspondences import DFL_LANDMARK_COUNT, Region


VIEW_AXES = {
    "frontal": (None, 0),
    "three_quarter_left": (1, -35),
    "three_quarter_right": (1, 35),
    "profile_left": (1, -70),
    "profile_right": (1, 70),
    "pitch_up": (0, -18),
    "pitch_down": (0, 18),
    "roll_positive": (2, 15),
    "roll_negative": (2, -15),
}
EXPRESSION_NAMES = (
    "neutral", "smile", "mouth_open", "raise_brows", "eyes_close",
    "eyes_open", "smile_raise_brows",
)
SCENARIO_NOISE = {
    "A": ("clean",),
    "B": ("clean",),
    "C": ("clean",),
    "D": ("small", "moderate"),
    "E": ("structured",),
    "F": ("clean", "small", "moderate", "structured", "combined"),
}
STREAMS = {
    "identity": 0, "expression": 1, "camera": 2, "gaussian": 3,
    "missing": 4, "outlier_indices": 5, "outlier_offsets": 6,
}
IDENTITY_SELECTIONS = ("full", "head")


def rng(seed, stream, subject, observation=0):
    """Use PCG64 and a SeedSequence keyed by indices, independent of call order."""
    key = (STREAMS[stream], subject, observation)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=key)))


def _parse_device(device):
    try:
        device = torch.device(device)
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError("Device must be cpu, cuda, or cuda:INDEX") from error
    if device.type not in ("cpu", "cuda") or (device.type == "cpu" and device.index is not None):
        raise ValueError("Device must be cpu, cuda, or cuda:INDEX")
    return device


def torch_options(dtype, device):
    if dtype not in ("float32", "float64", torch.float32, torch.float64):
        raise ValueError("Expected float32 or float64")
    dtype = {"float32": torch.float32, "float64": torch.float64}.get(dtype, dtype)
    device = _parse_device(device)
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError(f"Requested device {device} is unavailable")
    return dtype, device


def finite_number(value, name):
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{name} must be a finite number")


def interval(value, name, *, allow_fixed=False):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} requires [lower, upper]")
    lower, upper = (finite_number(item, name) for item in value)
    if lower <= 0 or upper < lower or (lower == upper and not allow_fixed):
        raise ValueError(f"{name} requires positive ordered bounds")
    return lower, upper


@dataclass(frozen=True, slots=True)
class ImageNoise:
    gaussian_px: float = 0
    missing: int = 0
    outliers: int = 0
    outlier_radius_px: tuple[float, float] = (8, 18)
    occlude: tuple[str, ...] = ()

    def __post_init__(self):
        if finite_number(self.gaussian_px, "Gaussian standard deviation") < 0:
            raise ValueError("Gaussian standard deviation must be nonnegative")
        if any(type(n) is not int or n < 0 for n in (self.missing, self.outliers)):
            raise ValueError("Missing and outlier counts must be nonnegative integers")
        bounds = interval(self.outlier_radius_px, "Outlier radius", allow_fixed=True)
        object.__setattr__(self, "outlier_radius_px", bounds)
        if not isinstance(self.occlude, (list, tuple)):
            raise ValueError("Occlusion must be a list of anatomical regions")
        regions = tuple(self.occlude)
        if any(not isinstance(region, str) or not region for region in regions):
            raise ValueError("Occlusion regions must be named strings")
        if len(set(regions)) != len(regions):
            raise ValueError("Occlusion regions must be unique")
        object.__setattr__(self, "occlude", regions)


@dataclass(frozen=True, slots=True)
class Noise(ImageNoise):
    """Keep the established DFL-specific configuration validation."""

    def __post_init__(self):
        super(Noise, self).__post_init__()
        if self.missing + self.outliers > DFL_LANDMARK_COUNT:
            raise ValueError("Missing and outlier counts exceed 68 slots")
        object.__setattr__(self, "occlude", tuple(Region(region).value for region in self.occlude))


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    scenario: str
    subjects: int
    observations_per_subject: int
    seed: int
    camera: str
    image_size: tuple[int, int]
    identity_half_range: float
    expression_strength: tuple[float, float]
    expressions: tuple[str, ...]
    view_degrees: dict[str, float]
    distance_m: tuple[float, float]
    weak_scale_per_short_edge: tuple[float, float]
    noise: dict[str, Noise]
    dtype: str
    device: str
    identity_selection: str | None = None
    gaussian_noise_px: float | None = None
    perspective_focal_factors: tuple[float, ...] | None = None

    def metadata(self):
        metadata = asdict(self)
        # Omission denotes the original full-native protocol and retains its dataset ID.
        for name in ("identity_selection", "gaussian_noise_px", "perspective_focal_factors"):
            if metadata[name] is None:
                del metadata[name]
        return metadata

    def schedule(self, index):
        """Return view, expression, camera type and noise profile for one index."""
        views = tuple(name for name in VIEW_AXES if name in self.view_degrees)
        view = views[index % len(views)]
        expression = self.expressions[(index + index // len(views)) % len(self.expressions)]
        camera = self.camera
        if camera == "both":
            camera = ("perspective", "weak-perspective")[index % 2]
        profiles = SCENARIO_NOISE[self.scenario] if self.gaussian_noise_px is None else ("gaussian",)
        return view, expression, camera, profiles[index % len(profiles)]


def _resolve_views(value, scenario):
    names = ("frontal",) if scenario == "A" else tuple(VIEW_AXES)
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"Scenario {scenario} requires these views: {', '.join(names)}")
    angles = {}
    for name in names:
        degrees = finite_number(value[name], name)
        reference = VIEW_AXES[name][1]
        if abs(degrees) >= 90 or (
            degrees != 0 if reference == 0 else degrees * reference <= 0
        ):
            raise ValueError(f"Invalid signed angle for {name}")
        angles[name] = degrees
    if scenario != "A":
        for side in ("left", "right"):
            quarter = abs(angles[f"three_quarter_{side}"])
            profile = abs(angles[f"profile_{side}"])
            if not 20 <= quarter <= 55 or not 60 <= profile < 90:
                raise ValueError("Three-quarter yaw requires 20–55° and profile yaw 60–<90°")
        for name in ("pitch_up", "pitch_down", "roll_positive", "roll_negative"):
            if not 5 <= abs(angles[name]) <= 35:
                raise ValueError(f"{name} requires a magnitude from 5 through 35 degrees")
    return angles


def _resolve_noise(value, scenario, gaussian_noise_px=None):
    profiles = SCENARIO_NOISE[scenario] if gaussian_noise_px is None else ("gaussian",)
    if not isinstance(value, dict) or set(value) != set(profiles):
        raise ValueError(f"Scenario {scenario} requires these noise profiles: {', '.join(profiles)}")
    noise = {}
    for name, options in value.items():
        if isinstance(options, Noise):
            noise[name] = options
        elif isinstance(options, dict):
            try:
                noise[name] = Noise(**options)
            except TypeError as error:
                raise ValueError(f"Unknown fields in the {name} noise profile") from error
        else:
            raise ValueError(f"The {name} noise profile must be an object")
    if gaussian_noise_px is not None and noise["gaussian"] != Noise(gaussian_px=gaussian_noise_px):
        raise ValueError("The Gaussian profile must match the configured deviation and use only Gaussian noise")
    if "clean" in noise:
        clean = noise["clean"]
        if clean.gaussian_px or clean.missing or clean.outliers or clean.occlude:
            raise ValueError("The clean profile must leave every eligible point unchanged")
    if "small" in noise:
        if not 0 < noise["small"].gaussian_px < noise["moderate"].gaussian_px:
            raise ValueError("Gaussian profiles require 0 < small deviation < moderate deviation")
        for name in ("small", "moderate"):
            profile = noise[name]
            if profile.missing or profile.outliers or profile.occlude:
                raise ValueError(f"The {name} profile allows only Gaussian noise")
    if "structured" in noise:
        profile = noise["structured"]
        if profile.gaussian_px or not profile.missing or not profile.outliers:
            raise ValueError("Structured noise requires missing points and outliers and zero Gaussian noise")
    if "combined" in noise:
        profile = noise["combined"]
        if not (profile.gaussian_px and profile.missing and profile.outliers and profile.occlude):
            raise ValueError("Combined noise requires Gaussian noise, missing points, outliers and occlusion")
    return noise


def resolve_config(scenario="F", **overrides):
    """Resolve scenario defaults and reject options that would omit coverage."""
    if not isinstance(scenario, str) or scenario not in SCENARIO_NOISE:
        raise ValueError("Scenario must be A, B, C, D, E, or F")
    single_view = scenario == "A"
    profiles = {
        "clean": Noise(),
        "small": Noise(gaussian_px=0.5),
        "moderate": Noise(gaussian_px=2.0),
        "structured": Noise(missing=4, outliers=3),
        "combined": Noise(gaussian_px=2.0, missing=4, outliers=3, occlude=("eyebrow",)),
    }
    required_expressions = ("neutral",) if scenario in ("A", "B") else EXPRESSION_NAMES
    defaults = {
        "subjects": 5 if scenario == "F" else 1,
        "observations_per_subject": 1 if single_view else len(VIEW_AXES),
        "seed": 42,
        "camera": "perspective" if single_view else "both",
        "image_size": (512, 512),
        "identity_half_range": 0.5,
        "identity_selection": None,
        "gaussian_noise_px": None,
        "perspective_focal_factors": None,
        "expression_strength": (0.8, 1.0),
        "expressions": required_expressions,
        "view_degrees": {
            name: angle for name, (_, angle) in VIEW_AXES.items()
            if not single_view or name == "frontal"
        },
        "distance_m": (0.60, 0.80),
        "weak_scale_per_short_edge": (2.0, 2.4),
        "noise": {name: profiles[name] for name in SCENARIO_NOISE[scenario]},
        "dtype": "float64",
        "device": "cpu",
    }
    if unknown := sorted(overrides.keys() - defaults.keys()):
        raise ValueError(f"Unknown generation options: {', '.join(unknown)}")
    values = defaults | overrides
    if "identity_selection" in overrides and values["identity_selection"] not in IDENTITY_SELECTIONS:
        raise ValueError("Identity selection must be full or head")
    subjects, observations, seed = (values[name] for name in (
        "subjects", "observations_per_subject", "seed",
    ))
    if type(subjects) is not int or not 1 <= subjects < 2**32 or (
        subjects < 2 if scenario == "F" else subjects != 1
    ):
        raise ValueError("Scenario F requires multiple subjects. Scenarios A–E require one.")
    if type(observations) is not int or not 1 <= observations < 2**32 or (
        observations != 1 if single_view else observations < len(VIEW_AXES)
    ):
        raise ValueError("Scenario A requires one observation. Scenarios B–F require at least nine.")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Seed must be an integer in [0, 2**64)")
    camera = values["camera"]
    if camera not in ("perspective", "weak-perspective", "both") or (
        single_view and camera == "both"
    ):
        raise ValueError("Select perspective, weak-perspective, or both for a multi-view scenario")
    if "perspective_focal_factors" in overrides:
        schedule = values["perspective_focal_factors"]
        if camera != "perspective" or not isinstance(schedule, (list, tuple)) or len(schedule) != observations:
            raise ValueError("A focal schedule requires one factor per observation and perspective cameras")
        factors = tuple(finite_number(factor, "Perspective focal factor") for factor in schedule)
        if any(factor <= 0 for factor in factors):
            raise ValueError("Perspective focal factors must be positive")
        values["perspective_focal_factors"] = factors
    if not isinstance(values["image_size"], (tuple, list)) or len(values["image_size"]) != 2:
        raise ValueError("Image size requires [width, height]")
    ImageSize(*values["image_size"])
    values["image_size"] = tuple(values["image_size"])
    half_range = finite_number(values["identity_half_range"], "Identity half-range")
    if not 0 < half_range <= 3:
        raise ValueError("Identity half-range must be within (0, 3], the documented typical range")
    values["identity_half_range"] = half_range
    strength = interval(values["expression_strength"], "Expression strength", allow_fixed=True)
    if strength[1] > 1:
        raise ValueError("Expression strength cannot exceed the defined presets")
    values["expression_strength"] = strength
    expressions = values["expressions"]
    if not isinstance(expressions, (tuple, list)) or len(expressions) != len(required_expressions) or (
        any(name not in expressions for name in required_expressions)
    ):
        raise ValueError(f"Scenario {scenario} requires these expressions: {', '.join(required_expressions)}")
    values["expressions"] = tuple(expressions)
    values["view_degrees"] = _resolve_views(values["view_degrees"], scenario)
    for name in ("distance_m", "weak_scale_per_short_edge"):
        values[name] = interval(values[name], name)
    deviation = None
    if "gaussian_noise_px" in overrides:
        deviation = finite_number(values["gaussian_noise_px"], "Gaussian noise deviation (px)")
        if scenario != "C" or deviation <= 0:
            raise ValueError("Uniform Gaussian noise requires Scenario C and a positive deviation")
        values["gaussian_noise_px"] = deviation
        if "noise" not in overrides:
            values["noise"] = {"gaussian": Noise(gaussian_px=deviation)}
    values["noise"] = _resolve_noise(values["noise"], scenario, deviation)
    if not isinstance(values["dtype"], str) or values["dtype"] not in ("float32", "float64"):
        raise ValueError("Generation dtype must be float32 or float64")
    if not isinstance(values["device"], str):
        raise ValueError("Generation device must be a string")
    _parse_device(values["device"])
    return GenerationConfig(scenario=scenario, **values)



NATIVE_REPRESENTATIONS = ("dfl68", "facepoints620", "oracle620", "oracle2048")
EXPERIMENT_F_CELLS = ("F00", "F10", "F01", "F11")


@dataclass(frozen=True, slots=True)
class NativeCase:
    """One explicit reconstruction comparison, with independent diagnostic selections."""

    label: str
    representation: str
    seed: int
    variables: str = "joint"
    views: int = 3
    parent_views: int | None = None
    camera: str = "known-perspective"
    visibility: str = "oracle"
    scope: str = "joint"
    at: tuple[str, ...] = ("initial", "truth", "final")
    viewpoint: str = "standard"
    expression_protocol: str = "native"
    joints: tuple[str, ...] = ("head",)
    noise: ImageNoise = field(default_factory=ImageNoise)
    noise_seed: int = 1701
    initialization_seeds: dict = field(default_factory=dict)
    region_offsets_px: dict = field(default_factory=dict)
    region_weights: dict = field(default_factory=dict)
    fit_options: dict = field(default_factory=dict)
    perturbation: float | None = None
    hypothetical: bool = False
    joint_parameter_limit: int = 2000
    evaluate_visibility: bool = False
    jacobian: str = "columns"
    differentiation_batch: int = 32
    repetition: int | None = None
    warmup: bool = False
    blocked_reason: str | None = None
    experiment_f: bool = False

    def __post_init__(self):
        if not self.label or not isinstance(self.label, str) or self.representation not in NATIVE_REPRESENTATIONS:
            raise ValueError("Native cases require a label and a supported observation representation")
        if self.variables not in ("identity", "joint", "held-out") or self.camera not in (
                "known-perspective", "known-weak-perspective", "estimated-weak-perspective",
                "estimated-perspective", "estimated-shared-focal"):
            raise ValueError("Unsupported native coordinate or camera configuration")
        if self.visibility not in ("oracle", "fixed_surface") or self.scope not in ("joint", "identity-local", "none"):
            raise ValueError("Unknown visibility or diagnostic scope")
        if self.scope != "none" and (not self.at or set(self.at) - {"initial", "truth", "final"}
                                     or len(set(self.at)) != len(self.at)):
            raise ValueError("Native diagnostics require distinct declared states")
        if type(self.hypothetical) is not bool or type(self.evaluate_visibility) is not bool:
            raise ValueError("Hypothetical coordinates and visibility evaluation require explicit booleans")
        if type(self.joint_parameter_limit) is not int or self.joint_parameter_limit < 1:
            raise ValueError("The joint diagnostic parameter limit must be positive")
        if self.perturbation is not None and (self.scope != "joint" or finite_number(self.perturbation, "Perturbation") <= 0):
            raise ValueError("Positive finite perturbations require joint diagnostics")
        if self.variables == "identity" and not self.camera.startswith("known"):
            raise ValueError("Fixed-nuisance identity fitting requires known cameras")
        if self.representation == "dfl68" and self.visibility != "oracle":
            raise ValueError("DFL68 is defined as an oracle control for native recovery")
        if type(self.views) is not int or self.views < 1 or (self.parent_views is not None and
            (type(self.parent_views) is not int or self.parent_views < self.views)):
            raise ValueError("Native cases require positive views and a containing parent count")
        if self.jacobian not in ("rows", "columns") or type(self.differentiation_batch) is not int or self.differentiation_batch < 1:
            raise ValueError("Select exact Jacobian rows or columns and a positive differentiation batch")
        if self.repetition is not None and (type(self.repetition) is not int or self.repetition < 0):
            raise ValueError("Repetition identifiers must be nonnegative integers")
        if type(self.warmup) is not bool or (self.warmup and self.repetition is None):
            raise ValueError("A warm-up requires an explicitly identified timing repetition")
        if type(self.experiment_f) is not bool or (self.experiment_f and self.label not in EXPERIMENT_F_CELLS):
            raise ValueError("Experiment F rows require an F00, F10, F01 or F11 label")
        if not isinstance(self.noise, ImageNoise):
            raise ValueError("Native cases require an observation corruption configuration")
        if not isinstance(self.initialization_seeds, dict) or set(self.initialization_seeds) - {"identity", "expression", "pose", "camera"}:
            raise ValueError("Specify independent initialization seeds by native parameter block")
        for seed in (self.seed, self.noise_seed, *self.initialization_seeds.values()):
            if type(seed) is not int or not 0 <= seed < 2**64:
                raise ValueError("Native seeds must fit uint64")
        if not isinstance(self.fit_options, dict) or set(self.fit_options) - {
                "identity_weight", "expression_weight", "pose_weight", "camera_weight",
                "identity_region_weights", "expression_region_weights", "expression_limit", "pose_initializer",
                "train_identity", "train_expression", "fixed_identity", "fixed_expression", "anatomical_constraints"}:
            raise ValueError("Native case fit_options use explicit coefficient, prior, bound or initialization settings")
        if self.variables != "joint" and set(self.fit_options) & {"train_identity", "train_expression", "fixed_identity", "fixed_expression"}:
            raise ValueError("Known-nuisance and held-out definitions fix their fitting coordinate sets")
        if len(set(self.joints)) != len(self.joints):
            raise ValueError("Native joints may be selected only once")
        object.__setattr__(self, "at", tuple(self.at))
        object.__setattr__(self, "joints", tuple(self.joints))

    @classmethod
    def from_dict(cls, options):
        if not isinstance(options, dict):
            raise ValueError("Each native fitting case must be an object")
        options = dict(options)
        try:
            if "noise" in options:
                options["noise"] = ImageNoise(**options["noise"])
            return cls(**options)
        except TypeError as error:
            raise ValueError(f"Invalid native fitting case: {error}") from error


_NATIVE_DENSE = ("facepoints620", "oracle620", "oracle2048")


def _experiment_f_cases(record, seeds, jacobian, differentiation_batch):
    from ..fitting.configuration import ANATOMY_UNAVAILABLE

    if not isinstance(record, dict) or set(record) != {"matrix", "identity_weight", "expression_weight"}:
        raise ValueError("Experiment F requires matrix, identity_weight and expression_weight")
    strengths = {name: finite_number(record[name], name) for name in ("identity_weight", "expression_weight")}
    if min(strengths.values()) < 0 or not any(strengths.values()):
        raise ValueError("Experiment F requires nonnegative L2 strengths, with at least one positive")
    if record["matrix"] == "pilot" and tuple(seeds) == (42,):
        conditions = (
            ("oracle620", "oracle", "known-perspective"),
            ("facepoints620", "fixed_surface", "estimated-perspective"),
        )
    elif record["matrix"] == "full" and set(seeds) == {42, 43, 44}:
        conditions = tuple(
            (representation, visibility, camera)
            for representation in _NATIVE_DENSE
            for visibility in ("oracle", "fixed_surface")
            for camera in ("known-perspective", "estimated-perspective")
        )
    else:
        raise ValueError("Experiment F requires matrix pilot with seed 42 or matrix full with seeds 42, 43 and 44")
    return tuple(
        NativeCase(
            cell, representation, seed, camera=camera, visibility=visibility,
            fit_options=strengths.copy() if cell in ("F10", "F11") else {},
            blocked_reason=ANATOMY_UNAVAILABLE if cell in ("F01", "F11") else None,
            jacobian=jacobian, differentiation_batch=differentiation_batch, experiment_f=True,
        )
        for seed in seeds
        for representation, visibility, camera in conditions
        for cell in EXPERIMENT_F_CELLS
    )


def native_cases(args):
    from ..fitting.configuration import ANATOMY_UNAVAILABLE
    from .scalability_cases import native_scalability_cases
    from .storage import read_json

    seeds = args.seeds
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Native studies require nonempty, distinct seeds")
    if args.native_study == "configured":
        if args.native_cases is None:
            raise ValueError("A configured native study requires --native-cases")
        record = read_json(args.native_cases)
        if set(record) == {"experiment_f"}:
            return _experiment_f_cases(record["experiment_f"], seeds, args.native_jacobian,
                                       args.native_differentiation_batch)
        if set(record) != {"cases"} or not isinstance(record["cases"], list) or not record["cases"]:
            raise ValueError("The native case file requires a nonempty cases list or an experiment_f configuration")
        cases = tuple(NativeCase.from_dict(row) for row in record["cases"])
        if any(case.experiment_f for case in cases):
            raise ValueError("Use experiment_f configuration to declare the matched F00 through F11 cases")
        return cases
    if args.native_cases is not None:
        raise ValueError("--native-cases applies only to a configured study")
    study = args.native_study
    out = []

    def add(label, rep, seed, **options):
        settings = {"jacobian": args.native_jacobian, "differentiation_batch": args.native_differentiation_batch}
        out.append(NativeCase(label, rep, seed, **(settings | options)))

    if study in ("smoke", "defects", "scalability", "jacobian-pilot") and tuple(seeds) != (42,):
        raise ValueError(f"The {study} pilot requires --seeds 42")
    if study == "scalability":
        return native_scalability_cases(seeds, pilot=True, jacobian=args.native_jacobian,
                                        differentiation_batch=args.native_differentiation_batch)
    if study == "jacobian-pilot" and (args.native_repetitions is None or args.native_repetitions < 1):
        raise ValueError("Select a positive measured repetition count with --native-repetitions")
    for seed in seeds:
        if study in ("smoke", "mandatory"):
            for rep in _NATIVE_DENSE:
                add("A", rep, seed, variables="identity")
                add("B", rep, seed)
        if study in ("defects", "mandatory"):
            add("D", "dfl68", seed)
            add("C", "oracle2048", seed, camera="estimated-perspective")
            for rep in _NATIVE_DENSE:
                add("E:visible", rep, seed, visibility="fixed_surface", perturbation=1e-4)
        if study == "defects":
            add("G:single-view", "oracle2048", seed, views=1, scope="identity-local")
            add("initialization:nonzero", "facepoints620", seed, initialization_seeds={"identity": 53,
                "expression": 54, "pose": 55}, perturbation=1e-4)
        if study == "mandatory":
            for rep in _NATIVE_DENSE:
                add("C:known", rep, seed)
                add("C:known-weak", rep, seed, camera="known-weak-perspective")
                add("C:weak", rep, seed, camera="estimated-weak-perspective")
                if rep != "oracle2048":
                    add("C:perspective", rep, seed, camera="estimated-perspective")
                add("D:known-nuisance", rep, seed, variables="identity")
                add("D:estimated-nuisance", rep, seed)
                add("E:complete", rep, seed, evaluate_visibility=True)
                add("F:unconstrained", rep, seed)
                add("H", rep, seed, variables="held-out")
            add("D:known-nuisance", "dfl68", seed, variables="identity")
        if study == "jacobian-pilot":
            for rep in ("facepoints620", "oracle2048"):
                for strategy in ("rows", "columns"):
                    for batch in (8, 32):
                        for repeat in range(args.native_repetitions + 1):
                            add("jacobian", rep, seed, scope="none", at=(), jacobian=strategy,
                                differentiation_batch=batch, repetition=repeat, warmup=repeat == 0)
        if study == "extended":
            for level in (0, .25, .5, 1, 2, 4):
                add(f"gaussian:{level}", "facepoints620", seed, noise=ImageNoise(gaussian_px=level))
            add("missing-and-outliers", "oracle2048", seed, noise=ImageNoise(missing=100, outliers=16, occlude=("tongue",)))
            add("region-bias-and-weight", "oracle2048", seed,
                region_offsets_px={"chin": [1., -0.5]}, region_weights={"forehead": 0.5})
            for viewpoint, views in (("frontal", 1), ("wide", 2), ("asymmetric", 3), ("profile", 5), ("repeated", 8)):
                add(f"viewpoint:{viewpoint}", "oracle2048", seed, viewpoint=viewpoint, views=views,
                    scope="identity-local", expression_protocol="repeated" if viewpoint == "repeated" else "native")
            add("initialization:zero", "facepoints620", seed, perturbation=1e-4, camera="estimated-perspective")
            add("initialization:nonzero", "facepoints620", seed, perturbation=1e-4,
                initialization_seeds={"identity": 313, "expression": 314, "pose": 315, "camera": 316},
                camera="estimated-perspective")
            for strategy in ("rows", "columns"):
                for batch in (8, 16, 32, 64, 128):
                    add("jacobian-batches", "oracle2048", seed, scope="none", at=(),
                        jacobian=strategy, differentiation_batch=batch, repetition=1)
    if study == "mandatory":
        if len(seeds) < 2:
            raise ValueError("The mandatory scientific study requires multiple seeds")
        out.extend(native_scalability_cases(seeds, pilot=False, jacobian=args.native_jacobian,
                                            differentiation_batch=args.native_differentiation_batch))
        add("F:constrained", "oracle2048", seeds[0], blocked_reason=ANATOMY_UNAVAILABLE)
    if not out:
        raise ValueError("Select an explicit native study")
    return tuple(out)
