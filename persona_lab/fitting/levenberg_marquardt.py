"""Levenberg–Marquardt fitting in the existing native parameterization."""

from dataclasses import dataclass, replace
from functools import partial
import math

import torch

from .losses import lm_dtype, project_landmarks, regularization_residual, weighted_landmark_residuals
from .monitoring import Linearization, OptimizationUpdate, Trial, finite_norm, measure_operation
from .parameters import FOCAL_PARAMETERS, InvalidGeometry, PARAMETER_GROUPS, SHARED_PARAMETERS
from .schur import BlockVector, NormalBlocks, column_scales, damped_schur_step
from .square_root import SquareRootBlocks, compress_observation_rows, rank_aware_blocks, square_root_step
from .batched_jacobian import batch_jacobian, fp64_raster_precision, residual_fp32_batch, residual_fp64_batch
from .jacobian_columns import independent_column_jacobian


def _lm_norm(*values):
    return finite_norm(*values, dtype=values[0].dtype)


@dataclass(frozen=True, slots=True)
class StageCoordinates:
    identity: bool
    names: tuple[str, ...]
    widths: tuple[int, ...]
    shared_focal: bool = False

    @classmethod
    def from_parameters(cls, parameters, groups):
        names = tuple(
            name for name, group in PARAMETER_GROUPS.items()
            if name not in SHARED_PARAMETERS and group in groups and getattr(parameters, name) is not None
        )
        return cls(
            "identity" in groups and parameters.identity is not None,
            names, tuple(getattr(parameters, name).shape[1] for name in names),
            "camera" in groups and parameters.shared_log_focal is not None,
        )

    def pack(self, values, reference, count):
        identity = values.identity.detach() if self.identity else reference.new_empty(0)
        if self.shared_focal:
            identity = torch.cat((identity, values.shared_log_focal.detach()))
        local = (
            torch.cat([getattr(values, name).detach() for name in self.names], dim=1)
            if self.names else reference.new_empty((count, 0))
        )
        return BlockVector(identity, local)

    def unpack(self, values, point):
        changes = {name: point.local[:, columns] for name, columns in self.columns()}
        changes.update((name, point.identity[columns]) for name, columns in self.shared_columns())
        return replace(values, **changes)

    def shared_columns(self):
        if self.identity:
            yield "identity", slice(None, -1 if self.shared_focal else None)
        if self.shared_focal:
            yield "shared_log_focal", slice(-1, None)

    def columns(self):
        start = 0
        for name, width in zip(self.names, self.widths, strict=True):
            stop = start + width
            yield name, slice(start, stop)
            start = stop

    def expression_slice(self):
        return next((columns for name, columns in self.columns() if name == "expression"), None)

    def focal_coordinates(self, vector):
        if self.shared_focal:
            return vector.identity[-1:]
        return next((vector.local[:, columns] for name, columns in self.columns() if name in ("local_log_focal", "local_focal")), None)

    def commit(self, parameters, point):
        for name, columns in self.shared_columns():
            getattr(parameters, name).copy_(point.identity[columns])
        for name, columns in self.columns():
            getattr(parameters, name).copy_(point.local[:, columns])


def observation_residual(data, parameters, layout, base, position, index, point):
    p = position.identity.numel()
    batch = layout.unpack(base.batch(index, index + 1), BlockVector(point[:p], point[None, p:]))
    if parameters.config.lm.uses_square_root:
        dtype = lm_dtype(parameters.config)
        residual = residual_fp64_batch if parameters.config.lm.fp64_square_root else residual_fp32_batch
        normalized, _ = residual(data, parameters, index, index + 1, batch)
        from .losses import _weighted
        return _weighted(normalized, data, index, index + 1, dtype=dtype)
    state = parameters.state(index, index + 1, batch)
    landmarks = parameters.landmark_geometry(state.identity, state.expression, state.rotations, state.translation)
    projected = project_landmarks(landmarks, state.cameras, (data.ids[index],))
    return weighted_landmark_residuals(projected, data, index, index + 1, dtype=lm_dtype(parameters.config))


@torch.enable_grad()
def observation_jacobian(data, parameters, layout, base, position, index):
    point = torch.cat((position.identity, position.local[index])).detach().requires_grad_()
    residual = observation_residual(data, parameters, layout, base, position, index, point)
    if not torch.isfinite(residual).all():
        raise FloatingPointError("Nonfinite landmark residual at the accepted state")
    if parameters.config.lm.jacobian_columns is not None:
        return residual.detach(), independent_column_jacobian(
            residual, point, parameters.config.lm.jacobian_columns)
    count = residual.numel()
    jacobian = residual.new_empty((count, point.numel()))
    rows = parameters.config.lm.jacobian_rows
    for start in range(0, count, rows):
        stop = min(start + rows, count)
        if rows == 1:
            gradient, = torch.autograd.grad(residual[start], point, retain_graph=stop < count)
            jacobian[start] = gradient
            continue
        # Differentiate a bounded group of output rows against just this view's
        # local coordinates and the shared coordinates.
        seeds = residual.new_zeros((stop - start, count))
        seeds[:, start:stop].diagonal().fill_(1)
        gradient, = torch.autograd.grad(
            residual, point, grad_outputs=seeds, is_grads_batched=True,
            retain_graph=stop < count,
        )
        jacobian[start:stop] = gradient
    if not torch.isfinite(jacobian).all():
        raise FloatingPointError("Nonfinite landmark Jacobian at the accepted state")
    return residual.detach(), jacobian


@torch.no_grad()
def normal_blocks(model, data, parameters, layout, base, position, *, operations=None):
    """Accumulate normal blocks in the configured LM precision without keeping view Jacobians."""
    n = len(data)
    p, q = position.identity.numel(), position.local.shape[1]
    ref = model.reference
    identity = ref.new_zeros((p, p), dtype=lm_dtype(parameters.config))
    coupling = ref.new_empty((n, p, q), dtype=lm_dtype(parameters.config))
    local = ref.new_empty((n, q, q), dtype=lm_dtype(parameters.config))
    gradient_a = ref.new_zeros(p, dtype=lm_dtype(parameters.config))
    gradient_b = ref.new_empty((n, q), dtype=lm_dtype(parameters.config))

    for index in range(n):
        if operations is None:
            residual, jacobian = observation_jacobian(data, parameters, layout, base, position, index)
        else:
            with operations.measure("observation_jacobian"):
                residual, jacobian = observation_jacobian(data, parameters, layout, base, position, index)
        hessian = jacobian.mT @ jacobian
        gradient = jacobian.mT @ residual
        identity.add_(hessian[:p, :p])
        gradient_a.add_(gradient[:p])
        coupling[index] = hessian[:p, p:]
        local[index] = hessian[p:, p:]
        gradient_b[index] = gradient[p:]

    # A selected prior is linear in its raw optimizer coordinates. Work on
    # its diagonal directly, with the same full-group denominators as Adam.
    for name, columns in layout.shared_columns():
        prior, slope = regularization_residual(parameters, name, position.identity[columns])
        identity.diagonal()[columns].add_(slope ** 2)
        gradient_a[columns].add_(prior * slope)
    for name, columns in layout.columns():
        prior, slope = regularization_residual(parameters, name, position.local[:, columns])
        local.diagonal(dim1=-2, dim2=-1)[:, columns].add_(slope ** 2)
        gradient_b[:, columns].add_(prior * slope)
    if any(not torch.isfinite(block).all() for block in (identity, coupling, local, gradient_a, gradient_b)):
        raise FloatingPointError("Nonfinite Gauss–Newton normal blocks")
    return NormalBlocks(identity, coupling, local, BlockVector(gradient_a, gradient_b))


def regularization_blocks(parameters, layout, position):
    """Put the residual and its diagonal derivative in the active LM layout."""
    prior = BlockVector(torch.zeros_like(position.identity), torch.zeros_like(position.local))
    slopes = BlockVector(torch.zeros_like(position.identity), torch.zeros_like(position.local))
    for name, columns in layout.shared_columns():
        residual, slope = regularization_residual(parameters, name, position.identity[columns])
        prior.identity[columns], slopes.identity[columns] = residual, slope
    for name, columns in layout.columns():
        residual, slope = regularization_residual(parameters, name, position.local[:, columns])
        prior.local[:, columns], slopes.local[:, columns] = residual, slope
    return prior, slopes


@torch.no_grad()
def square_root_blocks(data, parameters, layout, position, *, operations=None):
    residuals = jacobians = None
    batch = parameters.config.batch_size
    for start in range(0, len(data), batch):
        stop = min(len(data), start + batch)
        if operations is None:
            residual, jacobian = batch_jacobian(data, parameters, layout, position, start, stop)
        else:
            with operations.measure("observation_jacobian_batch"):
                residual, jacobian = batch_jacobian(data, parameters, layout, position, start, stop, operations=operations)
        if operations is not None:
            operations.counts["observation_jacobian"] += stop - start
        if parameters.config.lm.row_compression:
            with measure_operation(operations, "observation_row_compression"):
                residual, jacobian = compress_observation_rows(jacobian, residual)
        if residuals is None:
            residuals = residual.new_empty((len(data), *residual.shape[1:]))
            jacobians = jacobian.new_empty((len(data), *jacobian.shape[1:]))
        residuals[start:stop].copy_(residual)
        jacobians[start:stop].copy_(jacobian)
        del residual, jacobian
    options = {}
    if parameters.config.lm.fp64_square_root:
        prior, slopes = regularization_blocks(parameters, layout, position)
        if bool(slopes.identity.any() | slopes.local.any()):
            options = {"prior_residual": prior, "prior_slope": slopes}
    return SquareRootBlocks.create(jacobians, residuals, position.identity.numel(), batch, **options)


def bound_mask(position, gradient, expression_slice, limit):
    mask = torch.zeros_like(position.local, dtype=torch.bool)
    if expression_slice is not None and limit is not None:
        expression = position.local[:, expression_slice]
        g = gradient.local[:, expression_slice]
        mask[:, expression_slice] = ((expression <= -limit) & (g > 0)) | ((expression >= limit) & (g < 0))
    return mask


def gradient_norms(layout, gradient, fixed_local):
    norms = {
        ("focal" if name in FOCAL_PARAMETERS else name): _lm_norm(2 * gradient.identity[columns])
        for name, columns in layout.shared_columns()
    }
    local = 2 * gradient.local.masked_fill(fixed_local, 0)
    for name, columns in layout.columns():
        group = "focal" if name in FOCAL_PARAMETERS else PARAMETER_GROUPS[name]
        norms[group] = math.hypot(norms.get(group, 0.0), _lm_norm(local[:, columns]))
    if not all(math.isfinite(value) for value in norms.values()):
        raise FloatingPointError("Nonfinite projected gradient norm")
    return norms


def _candidate(position, step, expression_slice, limit):
    identity = (position.identity.to(step.identity.dtype) + step.identity).to(position.identity.dtype)
    local = (position.local.to(step.local.dtype) + step.local).to(position.local.dtype)
    if not torch.isfinite(identity).all() or not torch.isfinite(local).all():
        raise FloatingPointError("Nonfinite trial parameter coordinates")
    if expression_slice is not None and limit is not None:
        local[:, expression_slice].clamp_(-limit, limit)
    return BlockVector(identity, local)


def _effective_step(position, point, dtype=torch.float64):
    return BlockVector(
        point.identity.to(dtype) - position.identity.to(dtype),
        point.local.to(dtype) - position.local.to(dtype),
    )


def _step_norms(effective, scales):
    return (
        _lm_norm(effective.identity, effective.local),
        _lm_norm(effective.identity / scales.identity, effective.local / scales.local),
    )


def _small_step(norms, tolerances):
    return all(tolerance is None or norm <= tolerance
               for norm, tolerance in zip(norms, tolerances, strict=True))


def _focal_norms(layout, vector, scales, *, gradient=False):
    values = layout.focal_coordinates(vector)
    if values is None:
        return None
    scale = layout.focal_coordinates(scales)
    if gradient:
        values = 2 * values
    scaled = values * scale if gradient else values / scale
    return {"native": _lm_norm(values), "scaled": _lm_norm(scaled)}


def _trial_focal_displacement(layout, position, step, scales):
    current = layout.focal_coordinates(position)
    if current is None:
        return None
    focal_step = layout.focal_coordinates(step)
    proposed = (current.to(focal_step.dtype) + focal_step).to(current.dtype)
    update = proposed.to(focal_step.dtype) - current.to(focal_step.dtype)
    return {"native": _lm_norm(update), "scaled": _lm_norm(update / layout.focal_coordinates(scales))}


def _trial_step(model, data, parameters, base, position, layout, system, scales, step,
                expression_slice, current_loss, measurements, *, operations=None):
    norm = scaled = predicted = actual = ratio = None
    try:
        point = _candidate(position, step, expression_slice, parameters.config.expression_limit)
        effective = _effective_step(position, point, system.gradient.identity.dtype)
        norm, scaled = _step_norms(effective, scales)
        reduction = system.predicted_reduction(effective)
        if not math.isfinite(reduction):
            raise FloatingPointError("Nonfinite predicted reduction")
        predicted = reduction
        if predicted <= 0:
            return None, "nonpositive_predicted_reduction", (norm, scaled, predicted, actual, ratio)
        with measure_operation(operations, "trial_objective"):
            values, stats = measurements.evaluate(
                model, data, parameters, candidate=layout.unpack(base, point), least_squares=True,
            )
        actual = current_loss - values.total
        gain = actual / predicted
        if not math.isfinite(gain):
            raise FloatingPointError("Nonfinite acceptance ratio")
        ratio = gain
        if actual <= 0 or ratio < parameters.config.lm.acceptance_threshold:
            return None, "insufficient_reduction", (norm, scaled, predicted, actual, ratio)
    except InvalidGeometry as error:
        return None, f"invalid_geometry: {error}", (norm, scaled, predicted, actual, ratio)
    except FloatingPointError as error:
        return None, f"nonfinite_trial: {error}", (norm, scaled, predicted, actual, ratio)
    return (point, values, stats), "accepted", (norm, scaled, predicted, actual, ratio)


def _precision_limited(values, scaled_norm, reason):
    # Explicit near-roundoff stop, NOT strict convergence. No GT is consulted.
    eps = torch.finfo(torch.float32).eps
    return (reason in ("insufficient_reduction", "nonpositive_predicted_reduction")
            and math.sqrt(values.landmarks) <= 4 * eps
            and scaled_norm <= 8 * eps)


def _raster_trial_evidence(current, candidate, predicted, actual, linearized_motion):
    """Empirical resolution evidence, conditional on stored projection operands.

    No estimated radius is an end-to-end error bound. Require a demonstrated
    sign disagreement between the native and compensated FP64 objectives, in
    addition to the size guards, before any rejected set can be precision-limited.
    """
    r0, c0, f0, g0, _, _ = current
    r1, c1, f1, g1, _, _ = candidate
    eta0, eta1 = _lm_norm(r0 - c0), _lm_norm(r1 - c1)
    native_delta, compensated_delta = f0 - f1, g0 - g1
    native_motion, compensated_motion = _lm_norm(r1 - r0), _lm_norm(c1 - c0)

    def interval(objective, eta):
        norm = math.sqrt(objective)
        return (max(0., norm - eta) ** 2, (norm + eta) ** 2)

    l0, u0 = interval(f0, eta0)
    l1, u1 = interval(f1, eta1)
    low, high = l0 - u1, u0 - l1
    uncertainty = max(abs(low - native_delta), abs(high - native_delta))
    resolution = eta0 + eta1
    consistent = actual is None or actual == native_delta
    # Conditional summation allowance for the stored squared weighted rows.
    # A sequence of at most n+2 rounded FP64 operations on each term is a
    # conservative depth for square, positive sums, batch sums and subtraction.
    u = torch.finfo(r0.dtype).eps / 2
    nu = (r0.numel() + 2) * u
    gamma = nu / (1 - nu)
    ordinary_allowance = gamma / (1 - gamma) * (f0 + f1)
    compensated_allowance = gamma / (1 - gamma) * (g0 + g1)
    # Do not use the normal-number model when a nonzero squared row underflows.
    minimum = math.sqrt(torch.finfo(r0.dtype).tiny)
    normal_squares = all(not bool(((row != 0) & (row.abs() < minimum)).any()) for row in (r0, r1, c0, c1))
    sign_disagreement = normal_squares and (
        (native_delta <= 0 and compensated_delta > compensated_allowance)
        or (native_delta > ordinary_allowance and compensated_delta < -compensated_allowance))
    # The Jacobian, QR factors and upstream geometry are not error-bounded.
    # The linearized size is only a guard, not a certificate of stationarity.
    unresolved = (consistent and normal_squares and resolution > 0 and low <= 0 <= high
                  and max(native_motion, compensated_motion, linearized_motion) <= resolution
                  and predicted is not None and abs(predicted) <= uncertainty
                  and abs(native_delta) <= uncertainty)
    return {
        "uncertainty_kind": "empirical_final_raster_roundoff_only",
        "end_to_end_bound_available": False,
        "jacobian_error_bound_available": False,
        "current_residual_l2": math.sqrt(f0), "candidate_residual_l2": math.sqrt(f1),
        "current_residual_discrepancy_l2": eta0, "candidate_residual_discrepancy_l2": eta1,
        "current_raster_addition_error_l2": current[4], "candidate_raster_addition_error_l2": candidate[4],
        "current_raster_subtraction_error_l2": current[5], "candidate_raster_subtraction_error_l2": candidate[5],
        "current_empirical_objective_interval": [l0, u0], "candidate_empirical_objective_interval": [l1, u1],
        "empirical_reduction_interval": [low, high], "empirical_reduction_uncertainty": uncertainty,
        "actual_reduction": native_delta, "compensated_reduction": compensated_delta,
        "conditional_native_objective_accumulation_allowance": ordinary_allowance,
        "conditional_compensated_objective_accumulation_allowance": compensated_allowance,
        "normal_squared_residuals": normal_squares,
        "predicted_reduction": predicted, "linearized_observation_l2": linearized_motion,
        "native_observation_change_l2": native_motion, "compensated_observation_change_l2": compensated_motion,
        "fixed_jacobian_prediction_residual_perturbation_estimate": 2 * eta0 * linearized_motion,
        "objective_replay_matches": consistent, "sign_disagreement": sign_disagreement,
        "unresolved": unresolved,
    }


def _raster_resolution_reason(tested):
    """Classify only the tested reductions, not end-to-end stationarity.

    An unchanged native raster residual with a nonzero, improving compensated
    displacement is direct evidence of a raster plateau for that candidate.
    It need not occur on the undamped candidate. All tested candidates must
    still satisfy the existing empirical uncertainty guards.
    """
    if not tested or not all(item["unresolved"] for item in tested):
        return "insufficient_evaluation_resolution_evidence"
    if not any(item["kind"] == "rank_aware_undamped" for item in tested):
        return "insufficient_evaluation_resolution_evidence"
    if any(item["sign_disagreement"] and item["kind"] == "rank_aware_undamped"
           for item in tested):
        return "raster_roundoff_changes_reduction_sign"
    if any(item["kind"] == "damped"
           and item["sign_disagreement"]
           and item["objective_replay_matches"]
           and item["normal_squared_residuals"]
           and item["predicted_reduction"] > 0
           and item["actual_reduction"] == 0
           and item["native_observation_change_l2"] == 0
           and item["linearized_observation_l2"] > 0
           and item["compensated_observation_change_l2"] > 0
           and item["compensated_reduction"] > item["conditional_compensated_objective_accumulation_allowance"]
           for item in tested):
        return "observed_raster_plateau_with_compensated_descent"
    return "insufficient_evaluation_resolution_evidence"


def _rank_precision_evidence(data, parameters, layout, base, position, system, tested, current_loss,
                             rank_record, measurements):
    """Inspect every rejected correction at this state, without changing acceptance.

    A missing, nonfinite or contradictory diagnostic is not evidence for a stop.
    The original failure is preserved for invalid geometry and uncertified limits.
    """
    evidence = {"kind": "empirical_final_raster_roundoff_only", "tested": [], "evaluated_states": 0,
                "certified_end_to_end": False, "precision_limited": False}
    rank_record["precision_evidence"] = evidence
    if not tested or any(status not in ("insufficient_reduction", "nonpositive_predicted_reduction")
                         for _, _, status, _, _ in tested):
        evidence["reason"] = "non_resolution_rejection_or_missing_trial"
        return False

    def evaluate(point):
        evidence["evaluated_states"] += 1
        measurements.objective_evaluations += 1
        with measurements.time("objective"), measure_operation(measurements.operations, "fp64_raster_precision"):
            return fp64_raster_precision(data, parameters, layout.unpack(base, point),
                                         operations=measurements.operations)

    try:
        current = evaluate(position)
        if current[2] != current_loss:
            evidence["reason"] = "current_objective_replay_disagrees"
            return False
        for label, point, status, predicted, actual in tested:
            effective = _effective_step(position, point, system.gradient.identity.dtype)
            motion = _lm_norm(system.observation_change(effective))
            record = _raster_trial_evidence(current, evaluate(point), predicted, actual, motion)
            record.update(system.stored_prediction_roundoff_estimate(effective))
            record.update(kind=label, rejection=status)
            evidence["tested"].append(record)
    except (InvalidGeometry, FloatingPointError, OverflowError) as error:
        evidence["reason"] = f"invalid_precision_diagnostic: {error}"
        return False
    eta = _lm_norm(current[0] - current[1])
    for metric in ("equilibrated", "native"):
        gain = rank_record[f"fixed_factor_{metric}_residual_gain_estimate"]
        estimate = eta * gain if gain is not None else None
        evidence[f"current_raster_only_{metric}_correction_uncertainty_estimate"] = (
            estimate if estimate is not None and math.isfinite(estimate) else None)
    evidence["reason"] = _raster_resolution_reason(evidence["tested"])
    evidence["precision_limited"] = evidence["reason"] != "insufficient_evaluation_resolution_evidence"
    return evidence["precision_limited"]


@torch.no_grad()
def fit_stage(model, data, parameters, stage, groups, values, stats, measurements, record):
    config = parameters.config
    options = config.lm
    layout = StageCoordinates.from_parameters(parameters, groups)
    base = parameters.values()
    position = layout.pack(base, model.reference, len(data))
    expression_slice = layout.expression_slice()
    damping = options.initial_damping
    measurements.stage_damping = damping
    operations = measurements.operations
    profile_options = {"operations": operations} if operations is not None else {}
    best, stale = values.total, 0
    square_root = options.uses_square_root
    solve_step = partial(square_root_step, operations=operations) if square_root else damped_schur_step
    scale_columns = (lambda system, floor: system.scales(floor)) if square_root else column_scales
    row_counts = tuple(2 * count for count in data.counts.tolist()) if options.rank_aware else ()
    for index in range(stage.iterations):
        measurements.jacobian_evaluations += 1
        with measurements.time("jacobian"):
            if square_root:
                system = square_root_blocks(data, parameters, layout, position, **profile_options)
            else:
                system = normal_blocks(model, data, parameters, layout, base, position, **profile_options)
        if options.fp64_square_root and index == 0:
            measurements.square_root_stages.append({
                "stage": stage.name, "representation": "square_root_qr", "dtype": str(system.shared.dtype),
                "device": str(system.shared.device), "normal_equations_bytes": 0,
                "shared_parameters": position.identity.numel(), "local_parameters_per_observation": position.local.shape[1],
                "local_coordinate_widths": dict(zip(layout.names, layout.widths, strict=True)),
                "landmark_residual_coordinates": 2 * int(data.counts.sum()),
                "stored_rows_per_observation": system.residual.shape[1],
                "row_compression": options.row_compression,
                "active_prior_coordinates": 0 if system.prior_slope is None else
                    int(torch.count_nonzero(system.prior_slope.identity) + torch.count_nonzero(system.prior_slope.local)),
            })
        if operations is None:
            scales = scale_columns(system, options.diagonal_floor)
        else:
            operations.drain()
            if measurements.normal_system is None and square_root:
                measurements.normal_system = {
                    "representation": "square_root_qr", "normal_equations_bytes": 0,
                    "shared_dimensions": [position.identity.numel()] * 2,
                    "local_dimensions": [position.local.shape[1]] * 2,
                    "local_blocks": len(data), "dtype": str(system.shared.dtype),
                    "local_coordinate_widths": dict(zip(layout.names, layout.widths, strict=True)),
                    "device": str(system.shared.device),
                    "active_trainable_parameters": position.identity.numel() + position.local.numel(),
                    "valid_residual_coordinates": 2 * int(data.counts.sum()),
                    "jacobian_storage_bytes": sum(t.numel() * t.element_size() for t in (system.shared, system.local, system.residual)),
                    "jacobian_observation_batch_size": config.batch_size,
                }
            elif measurements.normal_system is None:
                storage = {
                    name: block.numel() * block.element_size()
                    for name, block in (
                        ("shared", system.identity), ("local", system.local), ("coupling", system.coupling),
                        ("shared_gradient", system.gradient.identity), ("local_gradient", system.gradient.local),
                    )
                }
                measurements.normal_system = {
                    "shared_dimensions": list(system.identity.shape),
                    "local_dimensions": list(system.local.shape[1:]),
                    "local_coordinate_widths": dict(zip(layout.names, layout.widths, strict=True)),
                    "local_blocks": len(system.local),
                    "active_trainable_parameters": position.identity.numel() + position.local.numel(),
                    "valid_residual_coordinates": 2 * int(data.counts.sum()),
                    "normal_equations_bytes": sum(storage.values()), "storage_bytes": storage,
                    "dtype": str(system.gradient.identity.dtype), "device": str(system.identity.device),
                }
            with operations.measure("column_equilibration"):
                scales = scale_columns(system, options.diagonal_floor)
        fixed_local = bound_mask(position, system.gradient, expression_slice, config.expression_limit)
        gradient = system.gradient
        scaled_norm = _lm_norm(
            2 * (scales.identity * gradient.identity),
            2 * (scales.local * gradient.local).masked_fill(fixed_local, 0),
        )
        norms = gradient_norms(layout, gradient, fixed_local)
        projected_norm = math.hypot(*norms.values())
        gradient_ready = scaled_norm <= options.scaled_gradient_tolerance and (
            config.gradient_tolerance is None or projected_norm <= config.gradient_tolerance
        )
        rank_model = rank_trial = None
        rank_record = {"performed": False, "reason": "gradient_not_ready"} if options.rank_aware else None
        if options.rank_aware and (gradient_ready or options.rank_diagnostics_every_linearization):
            with measurements.time("linear_solve"):
                rank_model = rank_aware_blocks(
                    system, scales, fixed_local, row_counts, operations=operations,
                    relative_tolerance=options.rank_relative_tolerance,
                    weak_limit=math.sqrt(options.minimum_damping),
                )
            rank_record = rank_model.diagnostics.copy()
            rank_record.update(performed=True, reason="stationarity" if gradient_ready else "explicit_diagnostics")
        probe_norms = (None, None)
        focal_probe = None
        step_tolerances = (options.native_step_tolerance, options.scaled_step_tolerance)
        check_step = any(tolerance is not None for tolerance in step_tolerances)
        step_ready = not check_step
        precision_limited = False
        tested = []
        if gradient_ready and check_step:
            # Strong damping can make a large unresolved displacement appear small.
            # Probe at the configured damping floor without committing the candidate.
            with measurements.time("linear_solve"):
                probe, _ = solve_step(system, scales, options.minimum_damping, fixed_local)
            point = _candidate(position, probe, expression_slice, config.expression_limit)
            effective = _effective_step(position, point, system.gradient.identity.dtype)
            probe_norms = _step_norms(effective, scales)
            focal_probe = _focal_norms(layout, effective, scales)
            step_ready = _small_step(probe_norms, step_tolerances)
            if rank_model is not None:
                with measure_operation(operations, "rank_aware_displacement"):
                    damped = rank_model.displacement(system, effective, scales)
                _, probe_status, (_, _, predicted_reduction, actual_reduction, _) = _trial_step(
                    model, data, parameters, base, position, layout, system, scales,
                    probe, expression_slice, values.total, measurements, operations=operations,
                )
                damped.update(actual_reduction=actual_reduction, evaluation=probe_status)
                tested.append(("minimum_damping_probe", point, probe_status, predicted_reduction, actual_reduction))
                correction = rank_model.correction
                with measure_operation(operations, "rank_aware_displacement"):
                    undamped = rank_model.displacement(system, correction, scales)
                rank_record.update(minimum_damping_probe=damped, undamped_correction=undamped)
                undamped_ready = _small_step(_step_norms(correction, scales), step_tolerances)
                observable_ready = _small_step(
                    (damped["observable_native_l2"], damped["observable_equilibrated_l2"]), step_tolerances,
                )
                step_ready = undamped_ready and observable_ready and not probe_status.startswith(
                    ("invalid_geometry:", "nonfinite_trial:"),
                )
                if not undamped_ready:
                    rank_trial = correction
                    precision_limited = (
                        observable_ready and probe_status in ("insufficient_reduction", "nonpositive_predicted_reduction")
                        and torch.equal(position.identity + correction.identity, position.identity)
                        and torch.equal(position.local + correction.local, position.local)
                    )
        measurements.linearizations.append(Linearization(
            stage.name, index, values.total, damping, projected_norm, scaled_norm,
            int(fixed_local.sum()), *probe_norms,
            _focal_norms(layout, gradient, scales, gradient=True), focal_probe, rank_record,
        ))
        if index == 0 or len(measurements.updates) % config.log_every == 0:
            record(stage.name, index, values, stats, norms)
        if precision_limited:
            rank_record["termination_reason_code"] = "precision_limited_parameter_rounding"
            return values, stats, "stopped", "precision_limited_parameter_rounding: FP64 rounding prevents the unresolved rank-aware displacement"
        if gradient_ready and step_ready:
            if rank_model is not None and rank_record["nullity"]:
                rank_record["termination_reason_code"] = "observable_stationarity"
                return values, stats, "converged", "observable stationarity reached with numerical data null space"
            if rank_record is not None:
                rank_record["termination_reason_code"] = "strict_convergence"
            reason = "scaled projected gradient and displacement tolerances reached" if check_step else (
                "scaled projected gradient tolerance reached"
            )
            return values, stats, "converged", reason

        trial = 0
        while trial < options.max_trials:
            trial += 1
            undamped_trial = trial == 1 and rank_trial is not None
            trial_damping = 0. if undamped_trial else damping
            try:
                with measurements.time("linear_solve"):
                    step, condition = ((rank_trial, {}) if undamped_trial else
                                       solve_step(system, scales, damping, fixed_local))
            except (FloatingPointError, RuntimeError) as error:
                measurements.add_trial(Trial(
                    stage.name, index, trial, trial_damping, False, str(error), scaled_norm,
                    None, None, None, None, {},
                ))
                raise
            candidate, reason, reductions = _trial_step(
                model, data, parameters, base, position, layout, system, scales, step,
                expression_slice, values.total, measurements, operations=operations,
            )
            native_step, scaled_step, predicted, actual, ratio = reductions
            focal = _trial_focal_displacement(layout, position, step, scales) if native_step is not None else None
            kind = ("rank_aware_undamped" if undamped_trial else "damped") if options.rank_aware else None
            displacement = None
            if (rank_model is not None and native_step is not None and
                    (candidate is not None or reason in ("insufficient_reduction", "nonpositive_predicted_reduction"))):
                point = candidate[0] if candidate is not None else _candidate(position, step, expression_slice, config.expression_limit)
                effective = _effective_step(position, point, system.gradient.identity.dtype)
                with measure_operation(operations, "rank_aware_displacement"):
                    displacement = rank_model.displacement(system, effective, scales)
                if gradient_ready and rank_trial is not None and candidate is None:
                    tested.append((kind, point, reason, predicted, actual))
            elif gradient_ready and rank_trial is not None and candidate is None:
                # Record invalid/nonfinite candidates without attempting to evaluate them again.
                tested.append((kind, None, reason, predicted, actual))
            measurements.add_trial(Trial(
                stage.name, index, trial, trial_damping, candidate is not None, reason, scaled_norm,
                native_step, predicted, actual, ratio, condition, scaled_step, focal, kind, displacement,
            ))
            if candidate is not None:
                position, values, stats = candidate
                layout.commit(parameters, position)
                measurements.last_objective = values
                measurements.accepted_stats = stats
                measurements.updates.append(OptimizationUpdate(
                    stage.name, index + 1, native_step, scaled_step, parameters.focal_factors(),
                ))
                if ratio > 0.75:
                    damping = max(options.minimum_damping, damping / 3)
                elif ratio < 0.25:
                    damping = min(options.maximum_damping, damping * 4)
                measurements.stage_damping = damping
                measurements.trace_accepted_state(parameters, len(data), values)
                break
            if undamped_trial:
                # The undamped candidate uses one trial. The existing damping
                # schedule supplies the remaining trials at this linearization.
                continue
            if damping >= options.maximum_damping:
                if rank_trial is not None and _rank_precision_evidence(
                        data, parameters, layout, base, position, system, tested, values.total, rank_record, measurements):
                    rank_record["termination_reason_code"] = "precision_limited_raster_roundoff"
                    return values, stats, "stopped", "precision_limited_raster_roundoff: tested corrections unresolved at measured FP64 raster resolution"
                if rank_record is not None:
                    rank_record["termination_reason_code"] = "no_acceptable_step"
                if options.arithmetic_dtype == "float32" and _precision_limited(values, scaled_norm, reason):
                    return values, stats, "stopped", "FP32 small-residual stagnation; recovery targets evaluated separately"
                return values, stats, "no_acceptable_step", f"damping limit reached ({reason})"
            damping = min(options.maximum_damping, damping * 4)
            measurements.stage_damping = damping
        else:
            if rank_trial is not None and _rank_precision_evidence(
                    data, parameters, layout, base, position, system, tested, values.total, rank_record, measurements):
                rank_record["termination_reason_code"] = "precision_limited_raster_roundoff"
                return values, stats, "stopped", "precision_limited_raster_roundoff: tested corrections unresolved at measured FP64 raster resolution"
            if rank_record is not None:
                rank_record["termination_reason_code"] = "no_acceptable_step"
            if options.arithmetic_dtype == "float32" and _precision_limited(values, scaled_norm, reason):
                return values, stats, "stopped", "FP32 small-residual stagnation; recovery targets evaluated separately"
            return values, stats, "no_acceptable_step", f"trial-step budget exhausted ({reason})"

        if config.improvement_tolerance is not None:
            if best - values.total > config.improvement_tolerance:
                best, stale = values.total, 0
            else:
                stale += 1
            if stale >= config.patience:
                return values, stats, "stopped", "objective improvement below tolerance"
    if options.rank_aware and measurements.linearizations:
        measurements.linearizations[-1].rank_aware["termination_reason_code"] = "budget_exhausted"
    return values, stats, "budget_exhausted", "iteration budget reached"
