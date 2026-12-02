"""Independent per-view derivatives, evaluated in observation batches.

The independent copies of shared identity have equal values but separate
leaves. The derivative of the sum of corresponding residual rows is then
exactly the per-view derivative, without cross-view Jacobian blocks.
"""
from dataclasses import replace

import torch

from .precise_projection import perspective_residual
from .parameters import InvalidGeometry
from . import precision_geometry as pg
from .losses import _landmark_residuals, _weighted, project_landmark_batches
from ..camera import raster_residual_roundoff
from .jacobian_columns import independent_column_jacobian
from .monitoring import measure_operation


def _require_supported(parameters, layout):
    config = parameters.config
    if config.lm.fp64_square_root:
        if config.solver != "levenberg-marquardt":
            raise ValueError("FP64 square-root requires Levenberg-Marquardt")
        return
    camera_names = ("camera_native", "local_focal") if config.lm.fp32_forward == "compensated" else ("camera_delta", "local_log_focal")
    if (not config.lm.uses_square_root or config.camera_mode != "estimated"
        or config.camera_model != "perspective" or config.focal_mode != "per-observation"
        or not layout.identity or layout.shared_focal or set(layout.names) != {"expression", "pose", *camera_names}
        or any(getattr(config, f"{group}_weight") != 0 for group in ("identity", "expression", "pose", "camera"))):
        raise ValueError("Square-root fitting currently requires the explicit zero-prior joint per-observation perspective protocol")


def _batched_inputs(parameters, start, stop, values):
    """Shared sparse geometry and decoded physical camera for batched fitting."""
    count = stop - start
    initial = parameters.initial
    if (values.identity is None or values.expression is None or values.pose is None
        or values.root is not None or values.shared_log_focal is not None):
        raise ValueError("Square-root projection requires joint per-view perspective fitting")
    identity = initial.identity.expand(count, -1).index_copy(1, parameters.identity_indices,
                                                            values.identity.expand(count, -1))
    expression = initial.expression[start:stop].index_copy(1, parameters.expression_indices, values.expression)
    rotations = initial.rotations[start:stop].index_copy(1, parameters.joint_indices, values.pose[:, None, :])
    camera, matrices = parameters.fp32_camera_batch
    camera = replace(camera, rotation=camera.rotation[start:stop],
                     translation=camera.translation[start:stop],
                     focal_length=camera.focal_length[start:stop],
                     principal_point=camera.principal_point[start:stop])
    if parameters.config.lm.fp32_forward == "compensated":
        if values.camera_native is None or values.local_focal is None:
            raise ValueError("Compensated FP32 requires native camera coordinates")
        translation, focal = values.camera_native, values.local_focal.expand(-1, 2)
    else:
        if values.camera_delta is None or values.local_log_focal is None:
            raise ValueError("Projection-only FP32 requires log camera coordinates")
        offsets = values.camera_delta
        initial_z = camera.translation[:, 2:]
        translation = torch.cat((camera.translation[:, :2] + offsets[:, :2] * initial_z,
                                 initial_z * offsets[:, 2:].exp()), dim=1)
        focal = camera.focal_length * values.local_log_focal.exp()
    camera = replace(camera, translation=translation, focal_length=focal)
    return (identity, expression, rotations, initial.translation[start:stop]), camera, matrices[start:stop]


def fp32_geometry_batch(parameters, start, stop, values):
    args, camera, matrices = _batched_inputs(parameters, start, stop, values)
    landmarks = parameters.landmark_geometry(*args)
    rotated = (landmarks * landmarks.new_tensor((1, -1, -1))) @ matrices.mT
    return rotated, camera, landmarks


def _project_fp64_batch(data, parameters, start, stop, values, *, operations=None, raster_terms=False):
    """The native FP64 forward, shared by residuals and numerical diagnostics."""
    if not parameters.config.lm.fp64_square_root:
        raise ValueError("Select the FP64 square-root protocol explicitly")
    if data.pixels.dtype != torch.float64 or data.pixel_low is not None:
        raise ValueError("FP64 square-root requires native FP64 raster observations")
    args = parameters.geometry(start, stop, values, batched_identity=True)
    if any(t.dtype != torch.float64 for t in args):
        raise ValueError("FP64 square-root requires FP64 geometry")
    with measure_operation(operations, "native_geometry"):
        landmarks = parameters.landmark_geometry(*args)
    with measure_operation(operations, "projection"):
        return project_landmark_batches(landmarks, parameters.native_camera_batches(start, stop, values),
                                        data.ids[start:stop], raster_terms=raster_terms)


def residual_fp64_batch(data, parameters, start, stop, values, *, operations=None):
    """Native GNM sparse forward and standard projection, wholly in FP64."""
    projected = _project_fp64_batch(data, parameters, start, stop, values, operations=operations)
    return _landmark_residuals(projected, data, start, stop)


@torch.no_grad()
def fp64_raster_precision(data, parameters, values, *, operations=None):
    """Re-evaluate both FP64 raster forms; never used for LM acceptance.

    Return uncompressed eligible weighted residuals and the native/compensated
    objective using the same batching and accumulation as evaluate_objective.
    Differences measure only the final two raster operations, not the complete
    nonlinear geometry, projection, Jacobian or objective forward error.
    """
    native_rows, compensated_rows = [], []
    native_loss = data.pixels.new_zeros(())
    compensated_loss = torch.zeros_like(native_loss)
    addition_energy, subtraction_energy = torch.zeros_like(native_loss), torch.zeros_like(native_loss)
    batch = parameters.config.batch_size
    for start in range(0, len(data), batch):
        stop = min(start + batch, len(data))
        terms = _project_fp64_batch(data, parameters, start, stop, values.batch(start, stop),
                                    operations=operations, raster_terms=True)
        indices = data.gnm_indices[start:stop, :, None].expand(-1, -1, 2)
        mask = data.eligible[start:stop, :, None]
        operands = [term.gather(1, indices).masked_fill(~mask, 0) for term in terms]
        observed = data.pixels[start:stop].masked_fill(~mask, 0)
        residuals = raster_residual_roundoff(*operands, observed)
        edge = data.short_edges[start:stop, None, None]
        native, compensated, addition, subtraction = (
            _weighted(residual / edge, data, start, stop, dtype=torch.float64) for residual in residuals
        )
        native_rows.append(native)
        compensated_rows.append(compensated)
        addition_energy = addition_energy + addition.square().sum()
        subtraction_energy = subtraction_energy + subtraction.square().sum()
        native_loss = native_loss + native.square().sum()
        compensated_loss = compensated_loss + compensated.square().sum()
    if not bool(torch.isfinite(native_loss) & torch.isfinite(compensated_loss)
                & torch.isfinite(addition_energy) & torch.isfinite(subtraction_energy)):
        raise FloatingPointError("Nonfinite raster diagnostic objective")
    return (torch.cat(native_rows), torch.cat(compensated_rows),
            float(native_loss), float(compensated_loss),
            float(addition_energy.sqrt()), float(subtraction_energy.sqrt()))


def residual_fp32_batch(data, parameters, start, stop, values):
    """Evaluate one common compensated residual for trials and derivatives."""
    if parameters.config.lm.fp32_forward == "compensated":
        args, camera, matrices = _batched_inputs(parameters, start, stop, values)
        indices = data.gnm_indices[start:stop, :, None].expand(-1, -1, 2)
        eligible = data.eligible[start:stop, :, None]
        with torch.no_grad():
            try:
                projected = pg.projected_pair(pg.landmark_pair(parameters.landmark_geometry, *args),
                    camera.rotation, camera.translation, camera.focal_length, camera.principal_point)
            except ValueError as error:
                raise InvalidGeometry(str(error)) from error
            observed = data.pixels[start:stop]
            low = torch.zeros_like(observed) if data.pixel_low is None else data.pixel_low[start:stop]
            hi, lo = pg.sub(tuple(t.gather(1, indices) for t in projected), (observed, low))
            pixels = (hi + lo).masked_fill(~eligible, 0)
        if torch.is_grad_enabled():
            # Smooth native GNM derivative, not the derivative of rounding-error transforms.
            landmarks = parameters.landmark_geometry(*args)
            rotated = (landmarks * landmarks.new_tensor((1, -1, -1))) @ matrices.mT
            xyz = rotated + camera.translation[:, None, :]
            smooth = (xyz[..., :2] / xyz[..., 2:] * camera.focal_length[:, None, :]).gather(1, indices)
            smooth = smooth.masked_fill(~eligible, 0)
            pixels = pixels + (smooth - smooth.detach())
        return pixels / data.short_edges[start:stop, None, None], pixels
    rotated, camera, _ = fp32_geometry_batch(parameters, start, stop, values)
    indices = data.gnm_indices[start:stop, :, None].expand(-1, -1, 3)
    mapped = rotated.gather(1, indices)
    eligible = data.eligible[start:stop, :, None]
    # Unsupported rows cannot affect the loss; use a finite centered target.
    observed = torch.where(eligible, data.pixels[start:stop], camera.principal_point[:, None, :])
    try:
        pixels = perspective_residual(mapped, camera.translation, camera.focal_length,
                                      camera.principal_point, observed)
    except ValueError as error:
        raise InvalidGeometry(str(error)) from error
    pixels = pixels.masked_fill(~eligible, 0)
    return pixels / data.short_edges[start:stop, None, None], pixels


@torch.enable_grad()
def batch_jacobian(data, parameters, layout, position, start, stop, *,
                   legacy_absolute=False, base=None, operations=None):
    _require_supported(parameters, layout)
    count = stop - start
    width = position.identity.numel()
    point = torch.cat((position.identity.expand(count, -1), position.local[start:stop]), dim=1).detach().requires_grad_()
    base = parameters.values() if base is None else base
    values = replace(base.batch(start, stop), **{
        name: point[:, :width][:, columns] for name, columns in layout.shared_columns()
    }, **{
        name: point[:, width:][:, columns] for name, columns in layout.columns()
    })
    if parameters.config.lm.fp64_square_root:
        if legacy_absolute:
            raise ValueError("FP32 legacy probe is not defined for FP64 square-root")
        normalized, _ = residual_fp64_batch(data, parameters, start, stop, values, operations=operations)
    elif legacy_absolute:
        # Explicit diagnostic only: V6.1-style absolute raster residual.
        rotated, camera, _ = fp32_geometry_batch(parameters, start, stop, values)
        xyz = rotated + camera.translation[:, None, :]
        projected = xyz[..., :2] / xyz[..., 2:] * camera.focal_length[:, None, :] + camera.principal_point[:, None, :]
        normalized, _ = _landmark_residuals(projected, data, start, stop)
    else:
        normalized, _ = residual_fp32_batch(data, parameters, start, stop, values)
    weights = (data.weights[start:stop] / data.weight_sum).sqrt()
    residual = (normalized * weights[..., None]).flatten(1)
    if parameters.config.lm.jacobian_columns is not None:
        jacobian = independent_column_jacobian(residual, point, parameters.config.lm.jacobian_columns)
        if not bool(torch.isfinite(residual).all() & torch.isfinite(jacobian).all()):
            raise FloatingPointError("Nonfinite batched residual or Jacobian")
        return residual.detach(), jacobian
    summed = residual.sum(0)
    rows = parameters.config.lm.jacobian_rows
    m = summed.numel()
    jacobian = residual.new_empty((count, m, point.shape[-1]))
    for begin in range(0, m, rows):
        end = min(begin + rows, m)
        seeds = residual.new_zeros((end - begin, m))
        seeds[:, begin:end].diagonal().fill_(1)
        gradient, = torch.autograd.grad(summed, point, grad_outputs=seeds,
                                        is_grads_batched=True, retain_graph=end < m)
        jacobian[:, begin:end] = gradient.transpose(0, 1)
    if not bool(torch.isfinite(residual).all() & torch.isfinite(jacobian).all()):
        raise FloatingPointError("Nonfinite batched residual or Jacobian")
    return residual.detach(), jacobian.detach()
