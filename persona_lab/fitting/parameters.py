"""Native GNM selections and gauge-constrained fitting parameters."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property

from gnm.shape import gnm_utils
import torch
from torch import Tensor, nn

from ..benchmark.dataset import _validate_model
from ..benchmark.model import BenchmarkModel
from ..camera import Camera, PerspectiveCamera, WeakPerspectiveCamera, _camera_batch, _rotation_matrix
from ..coordinates import _validate_tensor
from ..gnm_geometry import SparseHeadLandmarks
from .configuration import FitConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservationInitialization:
    """Explicit initial values in the complete native spaces."""

    expression: Tensor | None = None
    rotations: Tensor | None = None
    translation: Tensor | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class FitInitialization:
    identity: Tensor | None = None
    observations: Mapping[str, ObservationInitialization] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ParameterSelection:
    identity: tuple[str, ...]
    expression: tuple[str, ...]
    joints: tuple[str, ...]
    root_translation: bool
    fixed_identity: tuple[str, ...]
    fixed_expression: tuple[str, ...]
    fixed_joints: tuple[str, ...]


@dataclass(frozen=True, slots=True, eq=False)
class TensorState:
    identity: Tensor
    expression: Tensor
    rotations: Tensor
    translation: Tensor
    cameras: tuple[Camera, ...]


# Names of the independent optimizer coordinates, in stable column order.
PARAMETER_GROUPS = {
    "identity": "identity", "expression": "expression", "pose": "pose",
    "root": "pose", "camera_delta": "camera", "shared_log_focal": "camera", "local_log_focal": "camera",
    "camera_native": "camera", "local_focal": "camera",
}
FOCAL_PARAMETERS = ("shared_log_focal", "local_log_focal", "local_focal")
SHARED_PARAMETERS = ("identity", "shared_log_focal")


class InvalidGeometry(ValueError):
    """A parameter state cannot be projected with its configured geometry."""


@dataclass(frozen=True, slots=True, eq=False)
class ParameterValues:
    identity: Tensor | None
    expression: Tensor | None
    pose: Tensor | None
    root: Tensor | None
    camera_delta: Tensor | None
    shared_log_focal: Tensor | None = None
    local_log_focal: Tensor | None = None
    camera_native: Tensor | None = None
    local_focal: Tensor | None = None

    def batch(self, start, stop):
        return replace(self, **{
            name: values[start:stop]
            for name in PARAMETER_GROUPS
            if name not in SHARED_PARAMETERS and (values := getattr(self, name)) is not None
        })


def validate_model(model):
    if not isinstance(model, BenchmarkModel):
        raise ValueError("Use load_benchmark_model to load the verified GNM v3.0 Head")
    _validate_model(model.metadata)
    head = model.head
    dimensions = (
        head.identity_dim, head.expression_dim, head.num_joints, head.num_vertices,
        len(model.triangles),
    )
    if (
        dimensions != (253, 383, 4, 17821, 35324)
        or tuple(head.joint_names) != ("neck", "head", "left_eye", "right_eye")
        or head.version.value != model.metadata["version"]
        or head.variant.value != model.metadata["variant"]
    ):
        raise ValueError("Incompatible GNM v3.0 Head parameter spaces or topology")
    for kind in ("identity", "expression", "joint"):
        if list(getattr(head, f"{kind}_names")) != model.metadata[f"{kind}_names"]:
            raise ValueError(f"GNM {kind} names differ from verified model metadata")
    for kind, field_name in (
        ("identity", "identity_dim"), ("expression", "expression_dim"), ("joint", "num_joints"),
        ("vertex", "num_vertices"),
    ):
        if model.metadata[f"{kind}_count"] != getattr(head, field_name):
            raise ValueError(f"GNM {kind} count differs from verified model metadata")
    if model.metadata["triangle_count"] != dimensions[-1]:
        raise ValueError("GNM triangle count differs from verified model metadata")
    # GNM is an unhashable dataclass and registers its model tensors directly.
    # Recursive Module traversal would try to hash the GNM instance.
    if tuple(head.children()):
        raise ValueError("Expected a flat GNM Head module without submodules")
    if any(tensor.requires_grad for tensor in (
        *head.parameters(recurse=False), *head.buffers(recurse=False),
    )):
        raise ValueError("GNM model tensors must be fixed")
    if model.reference.dtype not in (torch.float32, torch.float64) or (
        model.reference.device.type not in ("cpu", "cuda")
    ):
        raise ValueError("Fitting requires a float32 or float64 CPU or CUDA model")


def _select(names, regions, train, fixed):
    def expand(items):
        selected = set()
        for name in items:
            if name == "all":
                selected.update(range(len(names)))
            elif name in names:
                selected.add(names.index(name))
            elif name in regions:
                selected.update(int(index) for index in regions[name])
            else:
                raise ValueError(f"Unknown native coefficient or region {name!r}")
        return selected

    indices = sorted(expand(train) - expand(fixed))
    return tuple(names[index] for index in indices)


def resolve_identity_coefficients(head, train, fixed=()):
    """Resolve identity coefficients or native regions in model order."""
    return _select(list(head.identity_names), gnm_utils.identity_regions_indices(head), train, fixed)


def resolve_selection(model, config: FitConfig) -> ParameterSelection:
    head = model.head
    identity_names, expression_names = list(head.identity_names), list(head.expression_names)
    identity = resolve_identity_coefficients(head, config.train_identity, config.fixed_identity)
    expression_regions = gnm_utils.expression_regions_indices(head)
    expression = _select(expression_names, expression_regions,
                         config.train_expression, config.fixed_expression)
    if (len(expression) == head.expression_dim and config.expression_weight == 0
            and not config.lm.fp64_square_root):
        raise ValueError("Training the complete expression basis requires positive regularization or explicit FP64 square-root LM")
    for kind, regions in (("identity", gnm_utils.identity_regions_indices(head)),
                          ("expression", expression_regions)):
        overrides = dict(getattr(config, f"{kind}_region_weights"))
        unknown_regions = overrides.keys() - regions.keys()
        if unknown_regions:
            raise ValueError(f"Unknown native {kind} regularization regions: {sorted(unknown_regions)}")
        covered = set()
        for name in overrides:
            members = set(regions[name])
            if covered.intersection(members):
                raise ValueError(f"Overlapping native {kind} regularization regions at {name!r}")
            covered.update(members)
    requested_joints = config.train_joints
    if requested_joints is None:
        requested_joints = ("head",) if config.train_head else ()
    unknown = set(requested_joints) - set(head.joint_names)
    if unknown:
        raise ValueError(f"Unknown native joints: {', '.join(sorted(unknown))}")
    joints = tuple(name for name in head.joint_names if name in requested_joints)
    if config.lm.arithmetic_dtype == "float32" and config.lm.uses_square_root and joints != ("head",):
        raise ValueError("The existing FP32 square-root protocol requires the head joint only")
    return ParameterSelection(
        identity, expression, joints, config.train_root,
        tuple(name for name in identity_names if name not in identity),
        tuple(name for name in expression_names if name not in expression),
        tuple(name for name in head.joint_names if name not in joints),
    )


def native_tensor(value, shape, reference, name):
    if value is None:
        return reference.new_zeros(shape)
    _validate_tensor(value, name, shape, like=reference)
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return value.detach().clone()


def copy_camera(camera: Camera, *, device=None) -> Camera:
    names = ("rotation", "translation")
    if isinstance(camera, PerspectiveCamera):
        names += ("focal_length", "principal_point")
    else:
        names += ("scale",)
    values = {}
    for name in names:
        tensor = getattr(camera, name).detach()
        values[name] = tensor.to(device=device or tensor.device, copy=True)
    return replace(camera, **values)


def observation_camera(obs, config):
    """Resolve a fixed camera or explicit seed; otherwise return the requested model."""
    if config.camera_mode == "known":
        if obs.known_camera is None or obs.camera_initialization is not None:
            raise ValueError(f"{obs.observation_id} requires exactly one fixed known camera")
        camera = obs.known_camera
    else:
        if obs.known_camera is not None:
            raise ValueError(f"{obs.observation_id} has a known camera in estimated-camera mode")
        camera = obs.camera_initialization
        if camera is None:
            if config.camera_model is None:
                raise ValueError(f"{obs.observation_id} requires an explicit estimated camera model")
            return config.camera_model, None

    if _camera_batch(camera, obs.landmarks) or camera.image_size != obs.image_size:
        raise ValueError(f"{obs.observation_id} requires an unbatched camera with its raster size")
    kind = "perspective" if isinstance(camera, PerspectiveCamera) else "weak-perspective"
    if config.camera_model is not None and config.camera_model != kind:
        raise ValueError(f"{obs.observation_id} initial camera contradicts its configured model")
    if config.train_root and kind != "perspective":
        raise ValueError(f"{obs.observation_id} requires a fixed perspective camera to train root translation")
    if config.camera_mode == "estimated" and kind == "perspective" and camera.translation[2] <= 0:
        raise ValueError(f"{obs.observation_id} requires positive initial perspective translation Z")
    return kind, copy_camera(camera)


class FittingParameters:
    """Only selected entries are optimizer leaves. Fixed entries live in the initial state."""

    def __init__(self, model, observations, initial, selection, config, *, geometry=None):
        self.initial = initial
        self.selection = selection
        self.config = config
        self.observation_ids = observations.ids
        self.short_edges = observations.short_edges
        reference = model.reference
        head = model.head
        self.identity_indices = torch.tensor(
            [list(head.identity_names).index(name) for name in selection.identity],
            dtype=torch.long, device=reference.device,
        )
        self.expression_indices = torch.tensor(
            [list(head.expression_names).index(name) for name in selection.expression],
            dtype=torch.long, device=reference.device,
        )
        self.joint_indices = torch.tensor([tuple(head.joint_names).index(name) for name in selection.joints],
                                          dtype=torch.long, device=reference.device)
        self.identity = self._parameter(initial.identity.index_select(0, self.identity_indices))
        self.expression = self._parameter(initial.expression.index_select(1, self.expression_indices))
        initial_pose = initial.rotations.index_select(1, self.joint_indices)
        if config.ocular_native_domain:
            from .ocular_domain import encode_eye_pose
            initial_pose = encode_eye_pose(initial_pose, selection.joints)
        self.pose = self._parameter(initial_pose.flatten(1))
        self.root = nn.Parameter(initial.translation.clone()) if selection.root_translation else None
        precise = config.lm.fp32_forward == "compensated"
        self.camera_delta = (
            nn.Parameter(reference.new_zeros((len(observations), 3)))
            if config.camera_mode == "estimated" and not precise else None
        )
        self.shared_log_focal = (
            nn.Parameter(reference.new_zeros(1)) if config.focal_mode == "shared" else None
        )
        self.local_log_focal = (
            nn.Parameter(reference.new_zeros((len(observations), 1)))
            if config.focal_mode == "per-observation" and not precise else None
        )
        self.camera_native = nn.Parameter(torch.stack([c.translation for c in initial.cameras])) if precise else None
        self.region_weights = {}
        for kind, getter in (("identity", gnm_utils.identity_regions_indices),
                             ("expression", gnm_utils.expression_regions_indices)):
            overrides = dict(getattr(config, f"{kind}_region_weights"))
            if overrides:
                names = tuple(getattr(head, f"{kind}_names"))
                weights = dict.fromkeys(names, getattr(config, f"{kind}_weight"))
                for region, indices in getter(head).items():
                    if region in overrides:
                        weights.update((names[i], overrides[region]) for i in indices)
                self.region_weights[kind] = reference.new_tensor([weights[name] for name in getattr(selection, kind)])
        self.local_focal = nn.Parameter(torch.stack([c.focal_length[:1] for c in initial.cameras])) if precise else None
        self._head = head
        if geometry is not None:
            self.landmark_geometry = geometry
        self._native_camera_batches = {}

    @cached_property
    def fp32_camera_batch(self):
        """Fixed camera fields and rotations, computed once per fit."""
        cameras = self.initial.cameras
        if any(not isinstance(c, PerspectiveCamera) or c.image_size != cameras[0].image_size
               for c in cameras):
            raise ValueError("Batched square-root fitting requires one perspective raster size")
        with torch.no_grad():
            camera = stack_cameras(cameras)
            return camera, _rotation_matrix(camera.rotation)

    @cached_property
    def landmark_geometry(self):
        return SparseHeadLandmarks(self._head)

    @staticmethod
    def _parameter(values):
        return nn.Parameter(values.clone()) if values.numel() else None

    def groups(self):
        groups = {
            "identity": (self.identity,), "expression": (self.expression,),
            "pose": (self.pose, self.root), "camera": (self.camera_delta, self.shared_log_focal, self.local_log_focal,
                                                        self.camera_native, self.local_focal),
        }
        return {name: tuple(p for p in values if p is not None) for name, values in groups.items()}

    @staticmethod
    def _decode_camera(camera, offsets, log_focal, short_edges, identifiers):
        """Decode the same physical camera coordinates for one view or a batch."""
        if offsets is None:
            return camera
        if isinstance(camera, WeakPerspectiveCamera):
            return replace(
                camera, translation=camera.translation + offsets[..., :2] * short_edges[..., None],
                scale=camera.scale * offsets[..., 2].exp(),
            )
        initial_xy, initial_z = camera.translation[..., :2], camera.translation[..., 2:]
        depth = initial_z * offsets[..., 2:].exp()
        if not bool(torch.isfinite(depth).all() & (depth > 0).all()):
            raise InvalidGeometry(f"{identifiers} has invalid estimated perspective translation Z")
        translation = torch.cat((initial_xy + offsets[..., :2] * initial_z, depth), dim=-1)
        if log_focal is None:
            return replace(camera, translation=translation)
        focal = camera.focal_length * log_focal.exp()
        if not bool(torch.isfinite(focal).all() & (focal > 0).all()):
            raise InvalidGeometry(f"{identifiers} has invalid estimated perspective focal length")
        return replace(camera, translation=translation, focal_length=focal)

    def _camera(self, index, offsets, log_focal):
        return self._decode_camera(self.initial.cameras[index], offsets, log_focal,
                                   self.short_edges[index], self.observation_ids[index])

    def native_camera_batches(self, start, stop, values):
        """Group by camera type/raster, retaining the original observation order.

        Cache fixed camera tensors only; all optimized coordinates are decoded
        afresh, in batches, for every residual evaluation.
        """
        if (start, stop) not in self._native_camera_batches:
            groups = defaultdict(list)
            for row, camera in enumerate(self.initial.cameras[start:stop]):
                groups[type(camera), camera.image_size].append(row)
            self._native_camera_batches[start, stop] = tuple(
                (indices, stack_cameras([self.initial.cameras[start + i] for i in indices]))
                for indices in groups.values()
            )
        for indices, camera in self._native_camera_batches[start, stop]:
            offsets = values.camera_delta
            focal = values.local_log_focal if values.local_log_focal is not None else values.shared_log_focal
            # A shared scalar broadcasts; independent shared-coordinate copies
            # (used for Jacobians) and per-view coordinates are gathered.
            edges = self.short_edges[start:stop]
            if len(indices) != stop - start:
                if offsets is not None:
                    offsets = offsets[indices]
                if focal is not None and focal.ndim == 2:
                    focal = focal[indices]
                edges = edges[indices]
            yield indices, self._decode_camera(
                camera, offsets, focal, edges,
                ", ".join(self.observation_ids[start + i] for i in indices),
            )

    def values(self):
        return ParameterValues(*(getattr(self, name) for name in PARAMETER_GROUPS))

    def geometry(self, start, stop, values, *, batched_identity=False):
        identity = self.initial.identity
        if values.identity is not None:
            # Independent copies of shared coordinates are used only during
            # batched differentiation. Ordinary states retain one shared vector.
            if batched_identity or values.identity.ndim == 2:
                identity = identity.expand(stop - start, -1).index_copy(
                    1, self.identity_indices, values.identity.expand(stop - start, -1))
            else:
                identity = identity.index_copy(0, self.identity_indices, values.identity)
        expression = self.initial.expression[start:stop]
        if values.expression is not None:
            expression = expression.index_copy(1, self.expression_indices, values.expression)
        rotations = self.initial.rotations[start:stop]
        if values.pose is not None:
            pose = values.pose.unflatten(-1, (-1, 3))
            if self.config.ocular_native_domain:
                from .ocular_domain import decode_eye_pose
                pose = decode_eye_pose(pose, self.selection.joints)
            rotations = rotations.index_copy(1, self.joint_indices, pose)
        translation = self.initial.translation[start:stop] if values.root is None else values.root
        return identity, expression, rotations, translation

    def state(self, start, stop, values=None):
        if values is None:
            values = self.values().batch(start, stop)
        identity, expression, rotations, translation = self.geometry(start, stop, values)
        if values.camera_native is not None:
            if values.local_focal is None or not bool(
                    torch.isfinite(values.camera_native).all() & torch.isfinite(values.local_focal).all()
                    & (values.camera_native[:, 2] > 0).all() & (values.local_focal > 0).all()):
                raise InvalidGeometry("Invalid native perspective camera coordinates")
            cameras = tuple(replace(self.initial.cameras[index], translation=values.camera_native[row],
                                    focal_length=values.local_focal[row].expand(2))
                            for row, index in enumerate(range(start, stop)))
            return TensorState(identity, expression, rotations, translation, cameras)
        cameras = tuple(
            self._camera(
                index, None if values.camera_delta is None else values.camera_delta[row],
                (values.shared_log_focal[row] if values.shared_log_focal is not None
                 and values.shared_log_focal.ndim == 2 else values.shared_log_focal)
                if values.local_log_focal is None else values.local_log_focal[row],
            )
            for row, index in enumerate(range(start, stop))
        )
        return TensorState(identity, expression, rotations, translation, cameras)

    def focal_factors(self):
        """Normalized focal lengths at a committed state, in observation order."""
        if self.local_focal is not None:
            return tuple((self.local_focal[:, 0] / self.short_edges).tolist())
        log_focal = self.shared_log_focal if self.local_log_focal is None else self.local_log_focal[:, 0]
        if log_focal is None:
            return None
        initial = torch.stack([camera.focal_length[0] for camera in self.initial.cameras])
        dtype = {"float32": torch.float32, "float64": torch.float64}[self.config.lm.arithmetic_dtype]
        return tuple(((initial * log_focal.exp()).to(dtype) / self.short_edges).tolist())

    def penalty_delta(self, name, value, start=0, stop=None):
        if name == "pose":
            return value - self.initial.rotations[start:stop].index_select(1, self.joint_indices).flatten(1)
        if name == "root":
            return value - self.initial.translation[start:stop]
        return value

    def encode(self, state):
        """Express a physical state in this fit's original initialization chart."""
        initial, config = self.initial, self.config
        target = self.values()
        changes = {}
        if target.identity is not None:
            changes["identity"] = state.identity.index_select(0, self.identity_indices)
        if target.expression is not None:
            changes["expression"] = state.expression.index_select(1, self.expression_indices)
        if target.pose is not None:
            pose = state.rotations.index_select(1, self.joint_indices)
            if config.ocular_native_domain:
                from .ocular_domain import encode_eye_pose
                pose = encode_eye_pose(pose, self.selection.joints)
            changes["pose"] = pose.flatten(1)
        if target.root is not None:
            changes["root"] = state.translation
        offsets, focals = [], []
        for i, (first, last) in enumerate(zip(initial.cameras, state.cameras, strict=True)):
            if (type(first) is not type(last) or first.image_size != last.image_size
                    or not torch.equal(first.rotation, last.rotation)):
                raise ValueError(f"{self.observation_ids[i]} is outside the fixed camera chart")
            if target.camera_delta is None:
                continue
            if isinstance(first, PerspectiveCamera):
                xy = (last.translation[:2] - first.translation[:2]) / first.translation[2]
                depth = (last.translation[2] / first.translation[2]).log()
                ratio = last.focal_length / first.focal_length
                tolerance = 16 * torch.finfo(ratio.dtype).eps
                if (not torch.equal(first.principal_point, last.principal_point)
                        or not torch.allclose(ratio, ratio[:1].expand_as(ratio), rtol=tolerance, atol=0)
                        or (config.focal_mode == "fixed" and not torch.equal(first.focal_length, last.focal_length))):
                    raise ValueError(f"{self.observation_ids[i]} intrinsics are outside the fitting chart")
                focals.append(ratio[:1].log())
            else:
                xy = (last.translation - first.translation) / self.short_edges[i]
                depth = (last.scale / first.scale).log()
            offsets.append(torch.cat((xy, depth[None])))
        if offsets:
            changes["camera_delta"] = torch.stack(offsets)
        if config.focal_mode == "shared":
            ratios = torch.stack(focals)
            tolerance = float(16 * torch.finfo(ratios.dtype).eps)
            if not torch.allclose(ratios, ratios[:1].expand_as(ratios), rtol=0, atol=tolerance):
                raise ValueError("Camera state has no shared log focal coordinate in this chart")
            changes["shared_log_focal"] = ratios[0]
        elif config.focal_mode == "per-observation":
            changes["local_log_focal"] = torch.stack(focals)
        if any(not bool(value.isfinite().all()) for value in changes.values()):
            raise ValueError("Physical state has nonfinite fitting coordinates")
        return replace(target, **changes)

    def penalties(self, values=None):
        values = self.values() if values is None else values
        zero = self.initial.identity.new_zeros(())
        terms = {}
        for group in ("identity", "expression", "pose", "camera"):
            if group in self.region_weights:
                value = getattr(values, group)
                terms[group] = zero if value is None else (value.square() * self.region_weights[group]).mean()
                continue
            strength = getattr(self.config, f"{group}_weight")
            if strength == 0:
                terms[group] = zero
                continue
            squares = [
                self.penalty_delta(name, value).square().mean()
                for name, parent in PARAMETER_GROUPS.items()
                if group == parent and name not in FOCAL_PARAMETERS and (value := getattr(values, name)) is not None
            ]
            total = sum(squares[1:], squares[0]) if squares else zero
            terms[group] = total * strength
        return tuple(terms.values())


def stack_cameras(cameras):
    """Stack same-type cameras with a common image size for the projection API."""
    camera = cameras[0]

    def stack(name):
        return torch.stack([getattr(item, name) for item in cameras])

    rotation, translation = stack("rotation"), stack("translation")
    if isinstance(camera, PerspectiveCamera):
        return PerspectiveCamera(camera.image_size, rotation, translation,
                                 stack("focal_length"), stack("principal_point"))
    return WeakPerspectiveCamera(camera.image_size, rotation, translation, stack("scale"))
