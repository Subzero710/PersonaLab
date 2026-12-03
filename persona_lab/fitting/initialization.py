"""Deterministic pose and uncalibrated camera initialization."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import product
import math

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ..camera import PerspectiveCamera, WeakPerspectiveCamera, project, world_to_camera
from ..coordinates import gnm_to_frontal_axes
from ..gnm_geometry import extract_landmarks
from .parameters import (
    FitInitialization, ObservationInitialization, TensorState, native_tensor, observation_camera, resolve_selection,
)


@dataclass(frozen=True, slots=True)
class InitializationChoice:
    strategy: str
    candidate: int
    candidates: int
    admissible: int


def _candidates(model, identity, expression, rotations, translation, grid, batch_size, geometry=None):
    if grid:
        angles = list(product((0, -40, 40, -75, 75), (0, -25, 25), (0, -20, 20)))
        offsets = Rotation.from_euler("yxz", angles, degrees=True).as_rotvec()
        rotations = rotations.expand(len(angles), -1, -1).clone()
        rotations[:, tuple(model.head.joint_names).index("head")] = model.tensor(offsets)
    else:
        rotations = rotations.unsqueeze(0)
    landmarks = []
    for batch in rotations.split(batch_size):
        expressions = expression.expand(len(batch), -1)
        translations = translation.expand(len(batch), -1)
        if geometry is None:
            _, points = extract_landmarks(
                model.head, identity=identity, expression=expressions,
                rotations=batch, translation=translations,
            )
        else:
            points = geometry(identity, expressions, batch, translations)
        landmarks.append(gnm_to_frontal_axes(points))
    return rotations, torch.cat(landmarks)


def _initial_focal(reference, image_size, config):
    edge = min(image_size.width, image_size.height)
    if config.focal_mode == "fixed":
        return reference.new_full((2,), edge * config.perspective_focal_per_short_edge)
    pixels = edge * config.initial_focal_factor
    if not math.isfinite(pixels) or pixels > torch.finfo(reference.dtype).max:
        raise ValueError("Configured initial focal length is outside the finite range of the fitting dtype")
    focal = reference.new_full((2,), pixels)
    if focal[0] <= 0:
        raise ValueError("Configured initial focal length must be positive in the fitting dtype")
    return focal


def _uncalibrated_cameras(axes, targets, weights, gnm_indices, image_size, kind, config):
    """Fit a camera for each viable pose using weighted landmark centroids."""
    zero = axes.new_zeros(3)
    unit = WeakPerspectiveCamera(image_size, zero, zero[:2], axes.new_ones(()))
    pixels = project(axes, unit)[:, gnm_indices]
    observed_center = (weights[:, None] * targets).sum(0)
    projected_center = (weights[:, None] * pixels).sum(1)
    centered = pixels - projected_center[:, None]
    spread = (weights * centered.square().sum(-1)).sum(-1)
    covariance = (weights * (centered * (targets - observed_center)).sum(-1)).sum(-1)
    if not (torch.isfinite(spread) & torch.isfinite(covariance)).all():
        raise ValueError("Nonfinite landmark moments during camera initialization")
    indices = torch.nonzero((spread > 0) & (covariance > 0), as_tuple=True)[0]
    scale = covariance[indices] / spread[indices]
    finite_scale = torch.isfinite(scale) & (scale > 0)
    indices, scale = indices[finite_scale], scale[finite_scale]
    if kind == "weak-perspective":
        return indices, replace(
            unit, scale=scale,
            translation=observed_center - scale[:, None] * projected_center[indices],
        )

    focal = _initial_focal(axes, image_size, config)
    center = axes.new_tensor(((image_size.width - 1) / 2, (image_size.height - 1) / 2))
    centroid_z = (weights * axes[indices][:, gnm_indices, 2]).sum(-1)
    depth = focal[0] / scale - centroid_z
    positive = torch.isfinite(depth) & (depth > 0) & (
        (axes[indices, :, 2] + depth[:, None]) > 0
    ).all(-1)
    indices, depth = indices[positive], depth[positive, None]
    origin = torch.cat((axes.new_zeros((len(depth), 2)), depth), dim=1)
    camera = PerspectiveCamera(image_size, zero, origin, focal, center)
    if not len(indices):
        return indices, camera
    base = project(axes[indices], camera)[:, gnm_indices]
    shifted = replace(camera, translation=torch.cat((axes.new_ones((len(depth), 2)), depth), dim=1))
    slope = project(axes[indices], shifted)[:, gnm_indices] - base
    translation = (weights[:, None] * slope * (targets - base)).sum(1)
    translation = translation / (weights[:, None] * slope.square()).sum(1)
    return indices, replace(camera, translation=torch.cat((translation, depth), dim=1))


def _choose_pose(data, index, candidates, camera, kind, config, strategy, *, dental_mask=None):
    obs = data.observations[index]
    rotations, landmarks = candidates
    original_count = len(landmarks)
    original_indices = torch.arange(original_count, device=landmarks.device)
    if dental_mask is not None:
        original_indices = original_indices[dental_mask]
        if not len(original_indices):
            raise ValueError(f"{obs.observation_id} has no dental-feasible pose initialization")
        rotations, landmarks = rotations[original_indices], landmarks[original_indices]
    mask = data.eligible[index]
    targets, indices, weights = (
        data.pixels[index, mask], data.gnm_indices[index, mask], data.weights[index, mask],
    )
    weights = weights / weights.sum()
    if camera is None:
        candidates, batch_camera = _uncalibrated_cameras(
            landmarks, targets, weights, indices, obs.image_size, kind, config,
        )
    else:
        admissible = torch.ones(len(landmarks), dtype=torch.bool, device=landmarks.device)
        if isinstance(camera, PerspectiveCamera):
            depths = world_to_camera(landmarks, camera.rotation, camera.translation)[..., 2]
            admissible = (depths > 0).all(-1)
        candidates = torch.nonzero(admissible, as_tuple=True)[0]
        batch_camera = camera
    if not len(candidates):
        raise ValueError(f"{obs.observation_id} has no admissible pose and camera initialization")

    projected = project(landmarks[candidates], batch_camera)
    residual = (projected[:, indices] - targets) / data.short_edges[index]
    losses = (weights * residual.square().sum(-1)).sum(-1)
    if not torch.isfinite(losses).all():
        raise ValueError(f"{obs.observation_id} has a nonfinite initialization objective")
    best = int(losses.argmin())
    candidate = int(candidates[best])
    if camera is None:
        camera = replace(batch_camera, translation=batch_camera.translation[best])
        if isinstance(camera, WeakPerspectiveCamera):
            camera = replace(camera, scale=camera.scale[best])
    return rotations[candidate], camera, InitializationChoice(
        strategy, int(original_indices[candidate]), original_count, len(candidates),
    )


@torch.no_grad()
def initialize(model, data, config, initial, *, geometry=None, dental=None):
    if not isinstance(initial, FitInitialization):
        raise ValueError("Expected a FitInitialization with native tensors")
    if not isinstance(initial.observations, Mapping) or set(initial.observations) - set(data.ids) or any(
        not isinstance(item, ObservationInitialization) for item in initial.observations.values()
    ):
        raise ValueError("Observation initialization must reference known fitting IDs")
    ref, head = model.reference, model.head
    identity = native_tensor(initial.identity, (head.identity_dim,), ref, "Initial identity")
    if dental is not None and not dental.metrics.report(dental.neutral(identity))["feasible"]:
        raise ValueError("Initial identity is outside the neutral dental envelope")
    base = ObservationInitialization()
    expressions, rotations, translations, cameras, choices = [], [], [], [], []
    default_candidates = None
    default_dental_mask = None
    for index, obs in enumerate(data.observations):
        kind, camera = observation_camera(obs, config)
        if camera is not None and config.focal_mode != "fixed":
            camera = replace(camera, focal_length=_initial_focal(ref, obs.image_size, config))
        item = initial.observations.get(obs.observation_id, base)
        label = f"{obs.observation_id} initial"
        expression = native_tensor(item.expression, (head.expression_dim,), ref, f"{label} expression")
        pose = native_tensor(item.rotations, (head.num_joints, 3), ref, f"{label} rotations")
        translation = native_tensor(item.translation, (3,), ref, f"{label} translation")
        if config.expression_limit is not None and (expression.abs() > config.expression_limit).any():
            raise ValueError(f"{label} expression exceeds the configured operating range")

        train_head = config.train_head if config.train_joints is None else "head" in config.train_joints
        grid = train_head and config.pose_initializer == "grid" and item.rotations is None
        strategy = "explicit" if item.rotations is not None else ("grid" if grid else "neutral")
        if item is base and default_candidates is not None:
            candidates = default_candidates
            dental_mask = default_dental_mask
        else:
            candidates = _candidates(
                model, identity, expression, pose, translation, grid, config.batch_size, geometry,
            )
            dental_mask = (None if dental is None else dental.feasible_poses(
                identity, expression, candidates[0], translation, config.batch_size))
            if item is base:
                default_candidates = candidates
                default_dental_mask = dental_mask
        try:
            pose, camera, choice = _choose_pose(data, index, candidates, camera, kind, config, strategy,
                                               dental_mask=dental_mask)
        except ValueError as error:
            raise ValueError(f"Initialization for {obs.observation_id}: {error}") from error
        expressions.append(expression)
        rotations.append(pose)
        translations.append(translation)
        cameras.append(camera)
        choices.append(choice)
    state = TensorState(identity, torch.stack(expressions), torch.stack(rotations),
                        torch.stack(translations), tuple(cameras))
    return state, tuple(choices)



def seeded_native_initialization(model, observations, config, seed):
    """Start only selected native coordinates from independently seeded perturbations."""
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Initialization seeds must fit uint64")
    identity_rng, expression_rng, pose_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    selection = resolve_selection(model, config)
    head, ref = model.head, model.reference
    def indices(names, selected):
        return [tuple(names).index(name) for name in selected]

    picked_id = indices(head.identity_names, selection.identity)
    picked_expression = indices(head.expression_names, selection.expression)
    picked_pose = indices(head.joint_names, selection.joints)
    identity = ref.new_zeros(head.identity_dim)
    identity[picked_id] = model.tensor(identity_rng.normal(0, .05, len(picked_id)))
    by_observation = {}
    for obs in observations:
        expression = ref.new_zeros(head.expression_dim)
        expression[picked_expression] = model.tensor(expression_rng.normal(0, .05, len(picked_expression)))
        pose = None
        if picked_pose:
            pose = ref.new_zeros((head.num_joints, 3))
            pose[picked_pose] = model.tensor(pose_rng.normal(0, .03, (len(picked_pose), 3)))
        by_observation[obs.observation_id] = ObservationInitialization(expression=expression, rotations=pose)
    return FitInitialization(identity=identity, observations=by_observation)
