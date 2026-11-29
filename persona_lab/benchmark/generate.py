"""Generate synthetic GNM benchmark scenarios using known camera parameters."""

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
import math
from pathlib import Path
import platform

import numpy as np
import torch

from ..camera import PerspectiveCamera, WeakPerspectiveCamera
from ..coordinates import ImageSize
from ..correspondences import DFL_TO_GNM
from ..fitting.parameters import FitInitialization, ObservationInitialization, resolve_identity_coefficients
from ..gnm_geometry import extract_landmarks
from ..observations import LandmarkObservation
from .configuration import IDENTITY_SELECTIONS, STREAMS, VIEW_AXES, resolve_config, rng, torch_options
from .dataset import (
    SubjectGroundTruth, camera_to_record, observation_id, subject_id, write_dataset,
)
from .model import in_frame, load_benchmark_model, project_dfl
from .noise import perturb, perturb_regions
from .storage import read_json


# These are signed directions measured on the pinned GNM basis using the
# official sparse landmarks. See _expression_signals for the anatomical probes.
_SMILE = {"lower_face_region_005": -1.5, "lower_face_region_004": -0.7}
_BROWS = {
    f"{side}_eye_region_{index:03d}": value
    for side in ("left", "right") for index, value in enumerate((1.0, -1.0))
}
EXPRESSIONS = {
    "neutral": {},
    "smile": _SMILE,
    "mouth_open": {"lower_face_region_000": -1.5},
    "raise_brows": _BROWS,
    "eyes_close": dict.fromkeys(_BROWS, -0.95),
    "eyes_open": dict.fromkeys(_BROWS, 0.75),
    "smile_raise_brows": _SMILE | _BROWS,
}
_CAMERA_Y_M = 0.265
_FOCAL_PER_SHORT_EDGE = 1.4
# Far and near intervals are disjoint and visited by each selected projection type.
_TIER_CENTERS = (0.25, 0.75)
_TIER_HALF_WIDTH = 0.125
_ANATOMY_ATOL_M = 1e-5


def _expression_signals(points):
    x, y, _ = points.T
    lip_center = (y[51] + y[57]) / 2
    return {
        "smile": np.array([y[48] - lip_center, y[54] - lip_center, x[54] - x[48]]),
        "mouth_open": np.array([y[62] - y[66]]),
        "raise_brows": np.array([
            y[17:22].mean() - y[[36, 39]].mean(),
            y[22:27].mean() - y[[42, 45]].mean(),
        ]),
        "eyes_open": np.array([
            y[[37, 38]].mean() - y[[40, 41]].mean(),
            y[[43, 44]].mean() - y[[46, 47]].mean(),
        ]),
    }


def _preset_vectors(model, config):
    vectors = {}
    names = model.head.expression_names
    for preset in config.expressions:
        values = np.zeros(model.head.expression_dim, dtype=model.numpy_dtype)
        for name, coefficient in EXPRESSIONS[preset].items():
            if name not in names:
                raise ValueError(f"GNM is missing expression control {name}")
            values[names.index(name)] = coefficient
        vectors[preset] = values
    return vectors


def _verify_expressions(model, config, identity, presets, rotations, translation, subject):
    if len(presets) == 1:
        return
    before = model.landmarks(identity, presets["neutral"], rotations, translation)
    baseline = _expression_signals(before.cpu().numpy())
    checks = {
        "smile": ("smile",), "mouth_open": ("mouth_open",),
        "raise_brows": ("raise_brows",), "eyes_close": ("eyes_open",),
        "eyes_open": ("eyes_open",), "smile_raise_brows": ("smile", "raise_brows"),
    }
    for preset, signals in checks.items():
        sign = -1 if preset == "eyes_close" else 1
        for strength in set(config.expression_strength):
            moved = model.landmarks(identity, presets[preset] * strength, rotations, translation)
            result = _expression_signals(moved.cpu().numpy())
            if any(
                np.any(sign * (result[signal] - baseline[signal]) <= _ANATOMY_ATOL_M)
                for signal in signals
            ) or (preset == "eyes_close" and np.any(result["eyes_open"] <= 0)):
                raise ValueError(f"{subject} does not satisfy the anatomical probe for {preset}")


def _camera(model, config, kind, subject, index):
    size = ImageSize(*config.image_size)
    short_edge = min(size.width, size.height)
    center = ((size.width - 1) / 2, (size.height - 1) / 2)
    occurrence = index // 2 if config.camera == "both" else index
    tier = _TIER_CENTERS[occurrence % len(_TIER_CENTERS)]
    jitter = rng(config.seed, "camera", subject, index).uniform(-_TIER_HALF_WIDTH, _TIER_HALF_WIDTH)
    fraction = tier + jitter
    rotation = model.reference.new_zeros(3)
    if kind == "perspective":
        low, high = config.distance_m
        depth = low + (high - low) * fraction
        schedule = config.perspective_focal_factors
        factor = _FOCAL_PER_SHORT_EDGE if schedule is None else schedule[index]
        return PerspectiveCamera(
            image_size=size, rotation=rotation,
            translation=model.tensor([0, _CAMERA_Y_M, depth]),
            focal_length=model.tensor([factor * short_edge] * 2),
            principal_point=model.tensor(center),
        )
    low, high = config.weak_scale_per_short_edge
    scale = short_edge * (low + (high - low) * fraction)
    return WeakPerspectiveCamera(
        image_size=size, rotation=rotation,
        translation=model.tensor([center[0], center[1] + scale * _CAMERA_Y_M]),
        scale=model.tensor(scale),
    )


def _sample_identity(model, config, subject, sampled):
    # Draw in native order even in head mode to preserve the seeded full-native stream.
    identity = rng(config.seed, "identity", subject).uniform(
        -config.identity_half_range, config.identity_half_range, size=model.head.identity_dim,
    ).astype(model.numpy_dtype)
    identity[~sampled] = 0
    return identity


def _generate_subject(model, config, mapping, presets, subject, sampled, controlled_identity):
    identifier = subject_id(subject)
    identity = controlled_identity
    if identity is None:
        identity = _sample_identity(model, config, subject, sampled)
    if not np.any(identity):
        raise ValueError(f"Identity sampling produced a neutral coefficient vector for {identifier}")
    neutral = model.neutral(identity)
    if np.array_equal(neutral, model.reference.detach().cpu().numpy()):
        raise ValueError(f"Sampled identity does not change the neutral geometry for {identifier}")
    rest = np.zeros((model.head.num_joints, 3), dtype=model.numpy_dtype)
    translation = np.zeros(3, dtype=model.numpy_dtype)
    _verify_expressions(model, config, identity, presets, rest, translation, identifier)
    head_joint = model.head.joint_names.index("head")
    supported = np.array([entry.supported for entry in mapping.entries])
    enabled = np.array([entry.enabled_by_default for entry in mapping.entries])
    weights = np.ones_like(supported, dtype=model.numpy_dtype)
    arrays = defaultdict(list)
    observations = []
    camera_values = defaultdict(set)
    supported_tensor = torch.from_numpy(supported)
    for index in range(config.observations_per_subject):
        view, preset, camera_kind, profile = config.schedule(index)
        identifier_2d = observation_id(identifier, index)
        camera = _camera(model, config, camera_kind, subject, index)
        strength = rng(config.seed, "expression", subject, index).uniform(*config.expression_strength)
        expression = presets[preset] * strength
        rotations = rest.copy()
        axis, _ = VIEW_AXES[view]
        if axis is not None:
            rotations[head_joint, axis] = math.radians(config.view_degrees[view])
        points = model.landmarks(identity, expression, rotations, translation)
        pixels = project_dfl(points, camera, mapping).cpu()
        frame_mask = in_frame(pixels, camera.image_size, supported_tensor).numpy()
        clean = pixels.numpy()
        noise = perturb(
            clean, supported & enabled & frame_mask, mapping, config.noise[profile],
            seed=config.seed, subject=subject, observation=index,
        )
        fields = {
            "expression": expression, "rotations": rotations, "translation": translation,
            "clean": clean, "weights": weights, "in_frame": frame_mask,
            "supported": supported, "projection_valid": supported,
        } | noise
        for name, value in fields.items():
            arrays[name].append(value)
        camera_record = camera_to_record(camera)
        camera_values[camera_kind].add(
            camera_record["translation"][2] if camera_kind == "perspective" else camera_record["scale"]
        )
        observations.append({
            "id": identifier_2d, "view": view, "expression": preset, "noise_profile": profile,
            "camera": camera_record,
        })
    if len(observations) > 1 and any(len(values) < 2 for values in camera_values.values()):
        raise ValueError(f"Camera distances or scales do not vary in the selected dtype for {identifier}")
    subject_arrays = {name: np.stack(values) for name, values in arrays.items()}
    subject_arrays.update(identity=identity, neutral_vertices=neutral)
    return SubjectGroundTruth(identifier, tuple(observations), subject_arrays)


def generate_dataset(destination, config, *, model_file=None, correspondences=DFL_TO_GNM,
                     identity_coefficients=None):
    """Generate subjects, optionally with a controlled sparse identity for one subject."""
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output already exists: {destination}")
    config = resolve_config(**config.metadata())
    dtype, device = torch_options(config.dtype, config.device)
    model = load_benchmark_model(model_file, dtype=dtype, device=device)
    names = model.metadata["identity_names"]
    selected = (
        resolve_identity_coefficients(model.head, ("head",))
        if config.identity_selection == "head" else tuple(names)
    )
    sampled = np.isin(names, selected)
    identity = None
    provenance = (
        {"identity_coefficient_names": selected} if config.identity_selection is not None else {}
    )
    if identity_coefficients is not None:
        from .configuration import finite_number

        if (
            config.subjects != 1 or not isinstance(identity_coefficients, dict)
            or not identity_coefficients or not identity_coefficients.keys() <= set(names)
        ):
            raise ValueError("A controlled synthetic identity requires one subject and named native coefficients")
        if not identity_coefficients.keys() <= set(selected):
            raise ValueError("Controlled coefficients must belong to the configured identity selection")
        coefficients = {name: finite_number(value, name) for name, value in identity_coefficients.items()}
        if max(map(abs, coefficients.values())) > config.identity_half_range:
            raise ValueError("Controlled coefficients must be within the configured identity range")
        identity = np.asarray([coefficients.get(name, 0.0) for name in names], dtype=model.numpy_dtype)
        provenance["controlled_identity_coefficients"] = coefficients
    presets = _preset_vectors(model, config)
    subjects = (
        _generate_subject(model, config, correspondences, presets, index, sampled, identity)
        for index in range(config.subjects)
    )
    return write_dataset(
        destination, config=config, model=model, mapping=correspondences, subjects=subjects,
        runtime={
            "python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "torch": str(torch.__version__),
            "device": str(model.reference.device),
        },
        generator={
            "rng": "NumPy PCG64 with SeedSequence",
            "rng_streams": STREAMS,
            "expression_base_coefficients": {name: EXPRESSIONS[name] for name in presets},
            "expression_probe_margin_m": _ANATOMY_ATOL_M,
            "view_joint": "head",
            "view_axis": {name: VIEW_AXES[name][0] for name in config.view_degrees},
            "camera_center_y_m": _CAMERA_Y_M,
            "camera_tier_centers": _TIER_CENTERS,
            "camera_tier_half_width": _TIER_HALF_WIDTH,
        } | (
            {"focal_per_short_edge": _FOCAL_PER_SHORT_EDGE} if config.perspective_focal_factors is None
            else {"focal_per_short_edge_schedule": config.perspective_focal_factors}
        ) | provenance,
    )


VIEWPOINTS = {
    "frontal": (0.,), "wide": (0., -55., 55., -70., 70.),
    "asymmetric": (0., -19., 42., 66., 23.), "profile": (-80., 80.),
    "repeated": (0.,),
}


@torch.no_grad()
def native_subject(model, seed, count, *, parent_count=None, viewpoint="standard",
                   camera_model="perspective", shared_focal=False, joints=("head",), expression_protocol="native"):
    """Use the established full-native numerical probe, with explicit nested views."""
    from ..dense_reference import oracle_state

    parent = count if parent_count is None else parent_count
    if type(count) is not int or not 1 <= count <= parent:
        raise ValueError("Native fitting views must form a nonempty prefix of the parent subject")
    if viewpoint not in {"standard", *VIEWPOINTS} or camera_model not in ("weak-perspective", "perspective"):
        raise ValueError("Unknown native benchmark viewpoint or camera model")
    if expression_protocol not in ("native", "neutral", "repeated"):
        raise ValueError("Select a native benchmark expression protocol")
    if shared_focal and camera_model != "perspective":
        raise ValueError("A shared focal coordinate requires perspective cameras")
    if not set(joints) <= set(model.head.joint_names):
        raise ValueError("Synthetic articulations must be native joint names")
    state = oracle_state(model, seed, parent)
    rotations = torch.zeros_like(state.rotations[:count])
    expressions = state.expressions[:count]
    for name in joints:
        index = tuple(model.head.joint_names).index(name)
        rotations[:, index] = state.rotations[:count, index]
    if viewpoint != "standard":
        if "head" not in joints:
            raise ValueError("Explicit viewpoint schedules require the head joint")
        head_index = tuple(model.head.joint_names).index("head")
        rotations[:, head_index] = 0
        rotations[:, head_index, 1] = model.tensor(np.deg2rad(np.resize(VIEWPOINTS[viewpoint], count)))
    if expression_protocol == "neutral":
        expressions = torch.zeros_like(expressions)
    elif expression_protocol == "repeated":
        expressions = expressions[0].expand_as(expressions).clone()
    cameras = state.cameras[:count]
    if viewpoint == "repeated":
        cameras = cameras[:1] * count
        rotations = rotations[:1].expand_as(rotations).clone()
    if shared_focal:
        cameras = tuple(replace(camera, focal_length=cameras[0].focal_length) for camera in cameras)
    if camera_model == "weak-perspective":
        cameras = tuple(WeakPerspectiveCamera(c.image_size, c.rotation,
            c.principal_point + c.focal_length * c.translation[:2] / c.translation[2],
            c.focal_length[0] / c.translation[2]) for c in cameras)
    return replace(state, expressions=expressions, rotations=rotations,
                   translations=state.translations[:count], cameras=cameras)


@torch.no_grad()
def native_observations(model, definition, seed, truth, *, known_cameras, visibility, id_prefix):
    """Project independent full-mesh truth through the chosen observation representation."""
    from ..dense_reference import oracle_observations

    if definition is not None:
        return oracle_observations(model, definition, seed, truth, known_cameras=known_cameras,
                                   visibility=visibility, id_prefix=id_prefix, complete_raster=True)
    if visibility != "oracle":
        raise ValueError("Native DFL68 control requires the complete oracle protocol")
    observations = []
    for i, camera in enumerate(truth.cameras):
        _, landmarks = extract_landmarks(model.head, identity=truth.identity, expression=truth.expressions[i],
                                         rotations=truth.rotations[i], translation=truth.translations[i])
        targets = project_dfl(landmarks, camera, DFL_TO_GNM)
        valid = in_frame(targets, camera.image_size, DFL_TO_GNM.supported_mask(device=targets.device))
        if not bool(valid.all()):
            raise ValueError(f"DFL68 target outside the raster at seed {seed}, view {i}")
        observations.append(LandmarkObservation(observation_id=f"{id_prefix}:{seed}:{i:04d}",
                            image_size=camera.image_size, landmarks=targets, validity=valid,
                            known_camera=camera if known_cameras else None))
    return tuple(observations)


def corrupt_native_observations(model, observations, noise, *, seed, subject,
                                bias_by_region=None, weights_by_region=None):
    """Apply explicit weights/corruptions without modifying the noiseless reference."""
    output = []
    for index, obs in enumerate(observations):
        regions = ([point.region for point in obs.schema.points] if hasattr(obs, "schema")
                   else [entry.region.value for entry in obs.correspondences.entries])
        eligible = obs.validity if hasattr(obs, "schema") else obs.fitting_mask()
        affected = (set(noise.occlude) | set(weights_by_region or {}) | set(bias_by_region or {})) - set(regions)
        if affected:
            raise ValueError(f"Unknown native benchmark regions: {sorted(affected)}")
        corrupted = perturb_regions(obs.landmarks.cpu().numpy(), eligible.cpu().numpy(), regions, noise,
                                    seed=seed, subject=subject, observation=index, bias_by_region=bias_by_region)
        weights = model.tensor([(weights_by_region or {}).get(region, 1.) for region in regions])
        validity = torch.as_tensor(corrupted["validity"], device=model.reference.device)
        output.append(replace(obs, landmarks=model.tensor(corrupted["observed"]), validity=validity, weights=weights))
    return tuple(output)


def native_initialization(model, case, observations, truth, frozen=None):
    if case.variables == "identity":
        if case.initialization_seeds:
            raise ValueError("The known-nuisance control fixes expressions and pose at truth")
        return observations, FitInitialization(observations={
            obs.observation_id: ObservationInitialization(expression=truth.expressions[i],
                rotations=truth.rotations[i], translation=truth.translations[i])
            for i, obs in enumerate(observations)
        })
    seeds = {key: np.random.default_rng(value) for key, value in case.initialization_seeds.items()}
    if frozen is not None and "identity" in seeds:
        raise ValueError("Held-out fitting requires an exactly frozen training identity")
    if case.camera.startswith("known") and "camera" in seeds:
        raise ValueError("Known-camera controls cannot replace cameras using an initialization seed")
    head = model.head
    ref = model.reference
    initial = {}
    selected = [list(head.joint_names).index(name) for name in case.joints]
    prepared = []
    for observation in observations:
        expression = model.tensor(seeds["expression"].normal(0, .05, head.expression_dim)) if "expression" in seeds else None
        pose = None
        if "pose" in seeds:
            pose = ref.new_zeros((head.num_joints, 3))
            pose[selected] = model.tensor(seeds["pose"].normal(0, .03, (len(selected), 3)))
        if "camera" in seeds:
            camera_rng = seeds["camera"]
            size = observation.image_size
            edge = min(size.width, size.height)
            center = ref.new_tensor(((size.width - 1) / 2, (size.height - 1) / 2))
            zero = ref.new_zeros(3)
            if case.camera.endswith("weak-perspective"):
                start = WeakPerspectiveCamera(size, zero, center + model.tensor(camera_rng.normal(0, 5, 2)),
                                              ref.new_tensor(edge * np.exp(camera_rng.normal(0, .05))))
            else:
                xyz = np.array([0., .22, 1.4]) + camera_rng.normal(0, .02, 3)
                start = PerspectiveCamera(size, zero, model.tensor(xyz), ref.new_full((2,), 1.5 * edge), center)
            observation = replace(observation, camera_initialization=start)
        initial[observation.observation_id] = ObservationInitialization(expression=expression, rotations=pose)
        prepared.append(observation)
    identity = frozen
    if "identity" in seeds:
        identity = model.tensor(seeds["identity"].normal(0, .05, head.identity_dim))
    return tuple(prepared), FitInitialization(identity=identity, observations=initial)


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="JSON scenario and generation overrides")
    parser.add_argument("--scenario", choices=tuple("ABCDEF"))
    parser.add_argument("--subjects", type=int)
    parser.add_argument("--observations-per-subject", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--model-file", type=Path)
    parser.add_argument("--camera", choices=("perspective", "weak-perspective", "both"))
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--identity-half-range", type=float)
    parser.add_argument("--identity-selection", choices=IDENTITY_SELECTIONS,
                        help="sample the full native basis or only the native head coefficients")
    parser.add_argument("--gaussian-noise-px", type=float, help="uniform Scenario C Gaussian deviation in pixels")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    try:
        options = read_json(args.config) if args.config is not None else {}
        options.update({
            name: value for name, value in vars(args).items()
            if name not in ("config", "output", "model_file") and value is not None
        })
        config = resolve_config(**options)
        dataset = generate_dataset(args.output, config, model_file=args.model_file)
    except (OSError, RuntimeError, TypeError, ValueError, OverflowError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(
        f"Scenario {config.scenario}: {config.subjects} subjects, "
        f"{config.subjects * config.observations_per_subject} observations, "
        f"dataset {dataset.dataset_id} -> {args.output}"
    )


if __name__ == "__main__":
    main()
