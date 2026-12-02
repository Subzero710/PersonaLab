"""Local Jacobian diagnostics for the active native parameter selection."""

from collections import defaultdict
from dataclasses import replace
from itertools import combinations
import math
from functools import partial

import torch

from ..benchmark.configuration import finite_number
from gnm.shape import gnm_utils
from .configuration import GROUPS
from .initialization import initialize
from .losses import lm_dtype
from .levenberg_marquardt import StageCoordinates, observation_jacobian, observation_residual, regularization_blocks
from .monitoring import measure_operation
from .batched_jacobian import batch_jacobian
from .observations import prepare_observations
from .parameters import (
    PARAMETER_GROUPS, FitInitialization, FittingParameters, TensorState, copy_camera, resolve_selection, validate_model,
)
from .results import ARRAY_FIELDS, FitResult


def _nuisance_basis(nuisance, rtol, svd, atol):
    if not nuisance.shape[1] or not nuisance.shape[0]:
        return nuisance[:, :0]
    u, s, _ = svd(nuisance, full_matrices=False)
    return u[:, s > torch.maximum(s[0] * rtol, s.new_tensor(atol))]


def _remove_nuisance(identity, nuisance, rtol, svd=torch.linalg.svd, *, atol=0.0):
    if not nuisance.shape[1]:
        return identity
    basis = _nuisance_basis(nuisance, rtol, svd, atol)
    return identity - basis @ (basis.mT @ identity)


def _observation_jacobians(data, parameters, layout, base, position, operations=None):
    if not parameters.config.lm.uses_square_root:
        for index in range(len(data)):
            with measure_operation(operations, "diagnostic_jacobian"):
                _, row = observation_jacobian(data, parameters, layout, base, position, index)
            yield row
        return
    batch = parameters.config.batch_size
    for start in range(0, len(data), batch):
        stop = min(len(data), start + batch)
        with measure_operation(operations, "diagnostic_jacobian_batch"):
            _, jacobians = batch_jacobian(data, parameters, layout, position, start, stop,
                                          base=base, operations=operations)
        for row, mask in zip(jacobians, data.eligible[start:stop], strict=True):
            yield row[mask.repeat_interleave(2)]


def _spectrum(matrix, values, threshold):
    width = matrix.shape[1]
    rank = int((values > threshold).sum())
    effective = float(values[0] / values[rank - 1]) if rank else None
    if effective is not None and not math.isfinite(effective):
        effective = None
    return {
        "rank": rank,
        "identity_parameter_count": width,
        "nullity": width - rank,
        "condition_number": effective if rank == width else None,
        "effective_condition_number": effective,
        "implicit_zero_singular_values": width - values.numel(),
        "singular_values": values.tolist() + [0.0] * (width - values.numel()),
        "column_l2": torch.linalg.vector_norm(matrix, dim=0).tolist(),
    }


def _compress(previous, rows, qr=torch.linalg.qr):
    return qr(torch.cat((previous, rows), dim=0), mode="r").R


def _describe(matrix, rows, threshold, rtol, svdvals=torch.linalg.svdvals):
    values = svdvals(matrix)
    record = _spectrum(matrix, values, threshold)
    record["parameter_count"] = record.pop("identity_parameter_count")
    return record | {
        "matrix_dimensions": [rows, matrix.shape[1]], "compressed_dimensions": list(matrix.shape),
        "absolute_threshold": threshold, "nuisance_relative_threshold": rtol,
        "minimum_singular_value": record["singular_values"][-1],
        "maximum_singular_value": record["singular_values"][0],
    }


def _project_with_depth(columns, nuisance, depth_column, rtol, svd=torch.linalg.svd):
    u, singular, vh = svd(nuisance, full_matrices=False)
    keep = singular > singular[0] * rtol
    basis = u[:, keep]
    coefficients = basis.mT @ columns
    depth = -(vh[keep, depth_column] / singular[keep]) @ coefficients
    return columns - basis @ coefficients, depth


def _direction(identity, focal, depth, names, singular):
    count = min(5, len(names))
    indices = torch.topk(identity.abs(), count).indices.tolist()
    return {
        "singular_value": singular, "identity_l2": float(torch.linalg.vector_norm(identity)),
        "largest_identity_loadings": {names[index]: float(identity[index]) for index in indices},
        "log_focal_loadings": focal.tolist(), "compensating_log_depth_by_observation": depth.tolist(),
    }


def _focal_observability(data, parameters, layout, base, position, width, rtol, atol,
                         stage_groups=(), operations=None):
    qr, svd, svdvals, pinv = torch.linalg.qr, torch.linalg.svd, torch.linalg.svdvals, torch.linalg.pinv
    if operations is not None:
        qr = partial(operations.call, "qr", qr)
        svd = partial(operations.call, "svd", svd)
        svdvals = partial(operations.call, "svdvals", svdvals)
        pinv = partial(operations.call, "pinv", pinv)
    names = parameters.selection.identity
    empty = position.identity.new_empty((0, width), dtype=lm_dtype(parameters.config))
    identity_blocks = dict.fromkeys((
        "fixed_nuisance", "after_expression", "after_expression_and_pose", "after_all_nuisance",
    ), empty)
    joint = empty.new_empty((0, width + 1))
    expression = layout.expression_slice()
    locals_ = dict(layout.columns())
    pose = locals_.get("pose")
    depth_column = locals_["camera_native" if parameters.config.lm.fp32_forward == "compensated" else "camera_delta"].start + 2
    depth_rows, distinct_focals, raw_focal_norms = [], [], []
    active_blocks = []
    rows = 0
    for index, jacobian in enumerate(_observation_jacobians(data, parameters, layout, base, position, operations)):
        identity = jacobian[:, :width]
        rows += len(jacobian)
        if layout.shared_focal:
            focal, local = jacobian[:, width:width + 1], jacobian[:, width + 1:]
            other = local
        else:
            local = jacobian[:, width:]
            # Local focal is the final column, after camera translation.
            focal, other = local[:, -1:], local[:, :-1]
        if stage_groups:
            active = [local[:, columns] for name, columns in locals_.items()
                      if PARAMETER_GROUPS[name] in stage_groups]
            if layout.shared_focal and "camera" in stage_groups:
                active.insert(0, focal)
            active_blocks.append(qr(torch.cat(active, dim=1), mode="r").R)
        raw_focal_norms.append(float(torch.linalg.vector_norm(focal)))
        expression_columns = local[:, expression] if expression is not None else local[:, :0]
        pose_columns = local[:, pose] if pose is not None else local[:, :0]
        blocks = {
            "fixed_nuisance": identity,
            "after_expression": _remove_nuisance(identity, expression_columns, rtol, svd),
            "after_expression_and_pose": _remove_nuisance(
                identity, torch.cat((expression_columns, pose_columns), dim=1), rtol, svd,
            ),
        }
        adjusted, depth = _project_with_depth(torch.cat((identity, focal), dim=1), other, depth_column, rtol, svd)
        depth_rows.append(depth)
        if layout.shared_focal:
            joint = _compress(joint, adjusted, qr)
        else:
            blocks["after_all_nuisance"] = _remove_nuisance(identity, local, rtol, svd)
            # Put the focal column first to leave exactly one focal-bearing row
            # per view. Compress the remaining identity-only rows as they arrive.
            reduced = qr(torch.cat((adjusted[:, -1:], adjusted[:, :-1]), dim=1), mode="r").R
            distinct_focals.append(reduced[0])
            joint = _compress(joint, reduced[1:, 1:], qr) if index else reduced[1:, 1:]
        for name, block in blocks.items():
            identity_blocks[name] = _compress(identity_blocks[name], block, qr)
        if operations is not None and (index + 1) % 32 == 0:
            operations.drain()

    depths = torch.stack(depth_rows)
    if layout.shared_focal:
        identity_blocks["after_all_nuisance"] = _remove_nuisance(joint[:, :width], joint[:, width:], rtol, svd)
    else:
        focal_rows = torch.stack(distinct_focals)
        focal_count = len(data)
        joint = torch.cat((
            torch.cat((joint, joint.new_zeros((len(joint), focal_count))), dim=1),
            torch.cat((focal_rows[:, 1:], focal_rows[:, 0].diag()), dim=1),
        ))

    threshold = max(atol, rtol * float(svdvals(identity_blocks["fixed_nuisance"])[0]))
    conditional = _remove_nuisance(joint[:, width:], joint[:, :width], rtol, svd)
    joint_record = _describe(joint, rows, threshold, rtol, svdvals)
    conditional_record = _describe(conditional, rows, threshold, rtol, svdvals)
    _, _, vh = svd(joint, full_matrices=True)

    def describe_direction(direction, singular):
        identity, focal = direction[:width], direction[width:]
        depth = depths[:, :width] @ identity + depths[:, width] * focal
        return _direction(identity, focal, depth, names, singular)

    joint_record["weakest_directions"] = [
        describe_direction(vh[index], joint_record["singular_values"][index])
        for index in range(len(vh) - 1, max(-1, len(vh) - 4), -1)
    ]
    _, _, focal_vh = svd(conditional, full_matrices=True)
    focal_direction = focal_vh[-1]
    identity_direction = -pinv(joint[:, :width], rtol=rtol) @ (joint[:, width:] @ focal_direction)
    conditional_record["weakest_direction"] = describe_direction(
        torch.cat((identity_direction, focal_direction)), conditional_record["minimum_singular_value"],
    )
    focal_names = ["shared_log_focal"] if layout.shared_focal else list(data.ids)
    local_priors = {}
    for name, _ in layout.columns():
        if name in ("local_log_focal", "local_focal"):
            continue
        weight = getattr(parameters.config, f"{PARAMETER_GROUPS[name]}_weight")
        local_priors[name] = weight / getattr(parameters, name).numel()
    result = {
        "absolute_threshold": threshold,
        **{name: _describe(matrix, rows, threshold, rtol, svdvals) for name, matrix in identity_blocks.items()},
        "joint_identity_and_focal": joint_record, "conditional_focal": conditional_record,
        "focal_coordinate_names": focal_names,
        **({"camera_coordinate_units": {"camera_native": "m", "local_focal": "px"}}
           if parameters.config.lm.fp32_forward == "compensated" else {}),
        "fixed_nuisance_focal_column_l2": [math.hypot(*raw_focal_norms)] if layout.shared_focal else raw_focal_norms,
        "local_prior_jtj_diagonal": local_priors, "focal_prior_jtj_diagonal": 0.0,
    }
    if active_blocks:
        shared = int(layout.shared_focal and "camera" in stage_groups)
        local = torch.block_diag(*(block[:, shared:] for block in active_blocks))
        active = torch.cat((torch.cat([block[:, :shared] for block in active_blocks]), local), dim=1)
        result["active_calibration"] = _describe(active, rows, threshold, rtol, svdvals) | {
            "parameter_groups": list(stage_groups),
            "local_coordinates": [name for name in locals_ if PARAMETER_GROUPS[name] in stage_groups],
            "shared_focal": bool(shared),
        }
    if operations is not None:
        result["compressed_tensors"] = {
            name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "device": str(tensor.device),
                   "storage_bytes": tensor.numel() * tensor.element_size()}
            for name, tensor in (identity_blocks | {
                "joint_identity_and_focal": joint, "conditional_focal": conditional,
            }).items()
        }
    return result


def _state(model, data, config, selection, initial, fit, at, *, geometry=None):
    if fit is None:
        if at != "initial":
            raise ValueError("Final-state observability requires a fitted result")
        state, _ = initialize(model, data, config, FitInitialization() if initial is None else initial,
                              geometry=geometry)
        return state
    if (
        initial is not None or not isinstance(fit, FitResult) or fit.config != config
        or fit.model != model.metadata or fit.dtype != model.numpy_dtype.name
        or fit.observation_ids != data.ids or fit.selection != selection
    ):
        raise ValueError("Observability requires the same model, configuration and ordered observations as the fit")
    if fit.runtime.get("dense_observations") != data.dense_provenance():
        raise ValueError("Observability requires the same dense schema, provider and correspondence definition as the fit")
    if at in ("initial", "final"):
        snapshot = getattr(fit, at)
    else:
        snapshot = next((stage.after.state for stage in fit.stage_diagnostics if stage.name == at), None)
    if snapshot is None:
        raise ValueError(f"The fit has no {at} snapshot")
    # Evaluate the nuisance tangent at the actual camera, using local offsets from
    # that camera. Other native coordinates are copied directly from the snapshot.
    return TensorState(
        *(model.tensor(getattr(snapshot, name)) for name in ARRAY_FIELDS),
        tuple(copy_camera(camera, device=model.reference.device) for camera in snapshot.cameras),
    )


@torch.no_grad()
def identity_observability(model, observations, config, *, initial=None, fit=None,
                           at="initial", rtol=1e-6, atol=0.0, operations=None, correspondences=None):
    """Measure unregularized sensitivity at initialization, final fit or focal calibration.

    Use the same landmark weights as fitting. One view is differentiated at a
    time and each stacked identity Jacobian is compressed by QR as views arrive.
    Ranks share max(atol, rtol * largest fixed-nuisance singular value).
    """
    rtol = finite_number(rtol, "Jacobian relative tolerance")
    atol = finite_number(atol, "Jacobian absolute tolerance")
    if not 0 < rtol < 1 or atol < 0:
        raise ValueError("Jacobian tolerances require 0 < rtol < 1 and atol >= 0")
    stage_groups = ()
    if at not in ("initial", "final"):
        stage_groups = next((
            stage.active_groups for stage in fit.stages
            if stage.name == at and stage.status != "skipped"
        ), ()) if isinstance(fit, FitResult) else ()
        if config.focal_mode == "fixed" or stage_groups != ("pose", "camera"):
            raise ValueError("Observability state must be initial, final or a traced focal calibration stage")
    if torch.is_inference_mode_enabled():
        raise ValueError("Jacobian analysis requires PyTorch autograd outside inference mode")
    validate_model(model)
    data = prepare_observations(observations, model.reference, config, model=model,
                                correspondences=correspondences)
    selection = resolve_selection(model, config)
    width = len(selection.identity)
    if not width:
        raise ValueError("Jacobian analysis requires selected identity coefficients")
    geometry = None if data.surface is None else data.surface.sparse_geometry(model)
    state = _state(model, data, config, selection, initial, fit, at, geometry=geometry)
    parameters = FittingParameters(model, data, state, selection, config, geometry=geometry)
    layout = StageCoordinates.from_parameters(parameters, GROUPS)
    base = parameters.values()
    position = layout.pack(base, model.reference, len(data))
    region_weights = parameters.region_weights.get("identity")
    prior_diagonal = (config.identity_weight / width if region_weights is None
                      else (region_weights.to(lm_dtype(config)) / width).tolist())
    if config.focal_mode != "fixed":
        result = {
            "state": at, "observation_ids": list(data.ids), "identity_names": list(selection.identity),
            "identity_parameter_count": width, "relative_tolerance": rtol, "absolute_tolerance": atol,
            "identity_prior_jtj_diagonal": prior_diagonal, "focal_mode": config.focal_mode,
        } | _focal_observability(data, parameters, layout, base, position, width, rtol, atol, stage_groups, operations)
        if stage_groups:
            result["joint_parameter_groups"] = list(GROUPS)
        return result
    expression_slice = layout.expression_slice()

    names = ("fixed_nuisance", "after_expression", "after_all_nuisance")
    compressed = [model.reference.new_empty((0, width), dtype=lm_dtype(config)) for _ in names]
    for index in range(len(data)):
        _, jacobian = observation_jacobian(data, parameters, layout, base, position, index)
        identity, nuisance = jacobian[:, :width], jacobian[:, width:]
        blocks = (
            identity,
            _remove_nuisance(identity, nuisance[:, expression_slice], rtol)
            if expression_slice is not None else identity,
            _remove_nuisance(identity, nuisance, rtol),
        )
        for group, block in enumerate(blocks):
            matrix = torch.cat((compressed[group], block), dim=0)
            compressed[group] = torch.linalg.qr(matrix, mode="r").R

    singular_values = [torch.linalg.svdvals(matrix) for matrix in compressed]
    threshold = max(atol, rtol * float(singular_values[0][0]))
    if not math.isfinite(threshold):
        raise FloatingPointError("Nonfinite observability threshold")
    return {
        "state": at, "observation_ids": list(data.ids), "identity_names": list(selection.identity),
        "identity_parameter_count": width, "relative_tolerance": rtol,
        "absolute_tolerance": atol, "absolute_threshold": threshold,
        "identity_prior_jtj_diagonal": prior_diagonal,
        **{
            name: _spectrum(matrix, values, threshold)
            for name, matrix, values in zip(names, compressed, singular_values, strict=True)
        },
    }



RELATIVE_THRESHOLDS = (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
NUISANCE_RTOL = 1e-12


def _native_svd(matrix, *, full_matrices):
    options = {"driver": "gesvd"} if matrix.device.type == "cuda" else {}
    return torch.linalg.svd(matrix, full_matrices=full_matrices, **options)


def _decompose_error(matrix, right, rank, delta, groups):
    basis = right[:rank]
    observable = basis.mT @ (basis @ delta)
    null = delta - observable
    def energy(v):
        return float(v.square().sum())
    return {
        "total_norm": float(torch.linalg.vector_norm(delta)),
        "observable_norm": float(torch.linalg.vector_norm(observable)),
        "numerical_nullspace_norm": float(torch.linalg.vector_norm(null)),
        "observable_energy": energy(observable), "numerical_nullspace_energy": energy(null),
        "observable_linearized_residual_norm": float(torch.linalg.vector_norm(matrix @ observable)),
        "null_linearized_residual_norm": float(torch.linalg.vector_norm(matrix @ null)),
        "reconstruction_error_norm": float(torch.linalg.vector_norm(observable + null - delta)),
        "orthogonality_error": float(torch.dot(observable, null)),
        "groups": {name: {"observable_energy": energy(observable[indices]),
                          "numerical_nullspace_energy": energy(null[indices])}
                   for name, indices in groups.items()},
    }


def native_spectrum(matrix, rows, *, reference=None, groups=None, delta=None, operations=None):
    """Describe a native-coordinate factor with the spectrum of the original rows."""
    if matrix.ndim != 2 or matrix.dtype != torch.float64 or not 0 < matrix.shape[1] or rows < len(matrix):
        raise ValueError("Native spectra require an FP64 factor and its original residual row count")
    width = matrix.shape[1]
    groups = {} if groups is None else groups
    if delta is not None and (delta.shape != (width,) or delta.dtype != matrix.dtype or delta.device != matrix.device):
        raise ValueError("Recovery error must use the spectrum's native coordinates and device")
    with measure_operation(operations, "observability_svd"):
        _, values, right = _native_svd(matrix, full_matrices=len(matrix) < width)
    lead = float(values[0]) if values.numel() else 0.0
    scale = lead if reference is None else reference
    eps_relative = max(rows, width) * torch.finfo(matrix.dtype).eps
    thresholds = {str(rtol): rtol for rtol in RELATIVE_THRESHOLDS} | {"machine": eps_relative}
    rank_records = {}
    column_norm = torch.linalg.vector_norm(matrix, dim=0)
    for name, relative in thresholds.items():
        absolute = relative * scale
        rank = int((values > absolute).sum())
        observables = right[:rank]
        null = right[rank:]
        condition = float(values[0] / values[rank - 1]) if rank else None
        record = {"rank": rank, "nullity": width - rank, "absolute_cutoff": absolute,
                  "relative_cutoff": relative, "effective_condition_number": condition,
                  "full_space_condition_number": condition if rank == width else None,
                  "full_space_condition_status": "finite" if rank == width else "rank_deficient",
                  "weak_nonzero_columns": torch.nonzero((column_norm <= absolute) & (column_norm > 0))[..., 0].tolist(),
                  "numerical_nullspace_overlap": null.square().sum(0).tolist()}
        if delta is not None:
            with measure_operation(operations, "error_decomposition"):
                record["error_decomposition"] = _decompose_error(matrix, right, rank, delta, groups)
        rank_records[name] = record
    singular = values.tolist() + [0.0] * (width - values.numel())
    group_records = {}
    for name, indices in groups.items():
        if not len(indices):
            group_records[name] = None
            continue
        block = matrix[:, indices]
        options = {"driver": "gesvd"} if block.device.type == "cuda" else {}
        singular_group = torch.linalg.svdvals(block, **options)
        group_records[name] = {
            "column_l2": column_norm[indices].tolist(), "frobenius_l2": float(torch.linalg.vector_norm(column_norm[indices])),
            "singular_values": singular_group.tolist() + [0.0] * (len(indices) - len(singular_group)),
            "ranks_holding_other_groups_fixed": {key: int((singular_group > value["absolute_cutoff"]).sum())
                                                  for key, value in rank_records.items()},
        }
    reference_rank = rank_records["1e-08"]["rank"]
    null = right[reference_rank:]
    cross_group = {}
    with measure_operation(operations, "cross_group_coupling"):
        for (name_a, a), (name_b, b) in combinations(groups.items(), 2):
            if len(a) and len(b):
                coupling = torch.linalg.vector_norm(null[:, a].mT @ null[:, b])
                cross_group[f"{name_a}/{name_b}"] = float(coupling)
    return {
        "matrix_dimensions": [rows, width], "compressed_dimensions": list(matrix.shape),
        "singular_values": singular, "reference_scale": scale,
        "relative_singular_values": [v / scale for v in singular] if scale else None,
        "column_l2": column_norm.tolist(), "zero_columns": torch.nonzero(column_norm == 0)[..., 0].tolist(),
        "groups": group_records,
        "cross_group_nullspace_coupling_at_1e-08": cross_group, "thresholds": rank_records,
    }, right


def _project_out(target, nuisance, operations):
    if not nuisance.shape[1]:
        return target, 0
    with measure_operation(operations, "nuisance_decomposition"):
        basis = _nuisance_basis(nuisance, NUISANCE_RTOL, _native_svd, 0)
        return target - basis @ (basis.mT @ target), basis.shape[1]


def _scope_groups(native_names, selected, regions):
    chosen = {name: i for i, name in enumerate(selected)}
    return {group: [chosen[native_names[k]] for k in members if native_names[k] in chosen]
            for group, members in regions.items()}


def _joint_regularization(joined, joint, right, slopes, delta, operations):
    """Measure prior sensitivity in the data SVD basis without changing that basis."""
    diagonal = torch.cat((slopes.identity, slopes.local.flatten()))
    columns = torch.nonzero(diagonal, as_tuple=True)[0]
    if not columns.numel():
        return {"status": "disabled", "prior_rows": 0, "combined_spectrum": "same_as_data_only"}

    rank = joint["thresholds"]["1e-08"]["rank"]
    null = right[rank:]
    prior = joined.new_zeros((columns.numel(), joined.shape[1]))
    prior[torch.arange(columns.numel(), device=joined.device), columns] = diagonal[columns]
    combined, _ = native_spectrum(
        torch.cat((joined, prior)), joint["matrix_dimensions"][0] + len(prior),
        reference=joint["reference_scale"] or None, operations=operations,
    )
    diagnostics = {
        "status": "evaluated",
        "prior_rows": len(prior),
        "prior_jacobian_diagonal_in_joint_order": diagonal.tolist(),
        "data_basis_relative_cutoff": 1e-8,
        "prior_nullspace_sensitivity_frobenius": float(torch.linalg.vector_norm(null * diagonal)),
        "prior_weakest_observable_sensitivity": float(torch.linalg.vector_norm(right[rank - 1] * diagonal))
        if rank else None,
        "combined_spectrum": combined,
    }
    if delta is not None:
        null_error = null.mT @ (null @ delta)
        diagnostics["prior_sensitivity_to_recovery_error"] = {
            "observable_part_l2": float(torch.linalg.vector_norm(diagonal * (delta - null_error))),
            "nullspace_part_l2": float(torch.linalg.vector_norm(diagonal * null_error)),
        }
    return diagnostics


def _tensor_snapshot(model, value):
    return TensorState(*(model.tensor(getattr(value, name)) for name in ARRAY_FIELDS),
                       tuple(copy_camera(camera, device=model.reference.device) for camera in value.cameras))


def _residual_change(data, parameters, layout, base, position, change):
    norms = []
    for i in range(len(data)):
        start = torch.cat((position.identity, position.local[i]))
        end = start + torch.cat((change.identity, change.local[i]))
        a = observation_residual(data, parameters, layout, base, position, i, start)
        b = observation_residual(data, parameters, layout, base, position, i, end)
        norms.append(float(torch.linalg.vector_norm(b - a)))
    return math.hypot(*norms)


@torch.no_grad()
def native_observability(model, observations, fit, *, at, scope, correspondences=None, truth=None,
                         hypothetical=False, joint_parameter_limit=2000, perturbation=None,
                         operations=None, progress=None):
    """Use the production weighted residual and exact Jacobian at an explicit state.

    Identity-local scope compresses fixed and nuisance-eliminated identity rows
    as they arrive, and describes each view's local coordinates. Joint scope
    allocates the complete row-compressed matrix within the explicit limit.
    Truth must be expressed in the fitting camera chart for recovery analysis.
    """
    if (model.reference.dtype != torch.float64 or not fit.config.lm.fp64_square_root
            or torch.is_inference_mode_enabled()):
        raise ValueError("Native observability requires FP64 square-root fitting and enabled autograd")
    if at not in ("initial", "final", "truth") or scope not in ("identity-local", "joint"):
        raise ValueError("Select an explicit analysis state and scope")
    if type(joint_parameter_limit) is not int or joint_parameter_limit < 1:
        raise ValueError("Joint parameter limit must be positive")
    if perturbation is not None and (scope != "joint" or finite_number(perturbation, "Perturbation") <= 0):
        raise ValueError("Finite perturbations require joint scope and a positive magnitude")
    with torch.autocast(model.reference.device.type, enabled=False):
        return _native_observability(model, observations, fit, at, scope, correspondences, truth, hypothetical,
                                     joint_parameter_limit, perturbation, operations, progress)


def _native_observability(model, observations, fit, at, scope, correspondences, truth, hypothetical,
                          joint_parameter_limit, perturbation, operations, progress):
    from .schur import BlockVector, _scale

    config = fit.config
    validate_model(model)
    data = prepare_observations(observations, model.reference, config, model=model, correspondences=correspondences)
    selected = resolve_selection(model, config)
    anchor = _state(model, data, config, selected, None, fit, "initial")
    if at == "truth":
        if truth is None:
            raise ValueError("Truth-state observability requires independent synthetic truth")
        state = _tensor_snapshot(model, truth)
    else:
        state = _state(model, data, config, selected, None, fit, at)
    actual_groups = {group for stage in fit.stages if stage.status != "skipped" for group in stage.active_groups}
    if hypothetical:
        config = replace(config, train_identity=("all",), fixed_identity=(),
                         train_expression=("all",), fixed_expression=())
        selected = resolve_selection(model, config)
        actual_groups.update(("identity", "expression"))
    geometry = None if data.surface is None else data.surface.sparse_geometry(model)
    parameters = FittingParameters(model, data, replace(state, cameras=anchor.cameras), selected, config, geometry=geometry)
    layout = StageCoordinates.from_parameters(parameters, actual_groups)
    base = parameters.encode(state)
    position = layout.pack(base, model.reference, len(data))
    width = len(selected.identity) if layout.identity else 0
    shared, local = position.identity.numel(), position.local.shape[1]
    dimensions = shared + len(data) * local
    if not dimensions:
        raise ValueError("No active or hypothetical coordinates at this state")
    if scope == "joint" and dimensions > joint_parameter_limit:
        raise ValueError(f"Joint spectrum has {dimensions} columns, above configured limit {joint_parameter_limit}")

    delta = None
    if truth is not None and fit.final is not None:
        left = layout.pack(parameters.encode(_tensor_snapshot(model, fit.final)), model.reference, len(data))
        right = layout.pack(parameters.encode(_tensor_snapshot(model, truth)), model.reference, len(data))
        delta = BlockVector(left.identity - right.identity, left.local - right.local)
    identity_groups = _scope_groups(model.head.identity_names, selected.identity,
                                    gnm_utils.identity_regions_indices(model.head)) if width else {}
    local_columns = defaultdict(list)
    for name, columns in layout.columns():
        local_columns[PARAMETER_GROUPS[name]].extend(range(columns.start, columns.stop))
    expression = local_columns["expression"]
    pose = local_columns["pose"]
    camera = local_columns["camera"]
    expression_groups = _scope_groups(model.head.expression_names, selected.expression,
                                      gnm_utils.expression_regions_indices(model.head)) if expression else {}
    cases = {"fixed_nuisance": [], "after_expression": expression, "after_pose": pose,
             "after_camera": camera, "after_all_nuisance": list(range(local))}
    factors = {name: model.reference.new_empty((0, shared)) for name in cases}
    nuisance_ranks = {name: [] for name in cases}
    joint_factors, local_records, expression_factors = [], [], []
    rows = 0
    for index, jacobian in enumerate(_observation_jacobians(data, parameters, layout, base, position, operations)):
        nrows = len(jacobian)
        rows += nrows
        if nrows > jacobian.shape[1]:
            with measure_operation(operations, "observability_row_compression"):
                jacobian = torch.linalg.qr(jacobian, mode="r").R
        jid, jlocal = jacobian[:, :shared], jacobian[:, shared:]
        if width:
            for name, nuisance in cases.items():
                block, rank = _project_out(jid, jlocal[:, nuisance], operations)
                with measure_operation(operations, "observability_row_compression"):
                    factors[name] = _compress(factors[name], block)
                nuisance_ranks[name].append(rank)
        record = {"observation_id": data.ids[index], "rows": nrows}
        for name, indices in local_columns.items():
            if not indices:
                continue
            groups = expression_groups if name == "expression" else {}
            error = None if delta is None else delta.local[index, indices]
            record[name] = native_spectrum(jlocal[:, indices], nrows, groups=groups, delta=error, operations=operations)[0]
        if expression:
            target = torch.cat((jlocal[:, expression], jid[:, width:]), dim=1)
            block, rank = _project_out(target, jlocal[:, pose + camera], operations)
            record["pose_camera_nuisance_rank"] = rank
            record["pose_camera_nuisance_dimensions"] = len(pose + camera) + int(layout.shared_focal)
            if layout.shared_focal:
                compressed = torch.linalg.qr(block, mode="r").R
                expression_factors.append((compressed, float(compressed[:, -1].square().sum())))
            else:
                expr_error = None if delta is None else delta.local[index, expression]
                record["expression_after_pose_camera"] = native_spectrum(
                    block, nrows, reference=record["expression"]["reference_scale"],
                    groups=expression_groups, delta=expr_error, operations=operations)[0]
        local_records.append(record)
        if scope == "joint":
            joint_factors.append(jacobian)
        if progress is not None:
            progress(index + 1, len(data), data.ids[index])

    identity_records = {}
    if width:
        reference = None
        for name, factor in factors.items():
            target = factor[:, :width]
            eliminate_shared = layout.shared_focal and name in ("after_camera", "after_all_nuisance")
            shared_rank = 0
            if eliminate_shared:
                target, shared_rank = _project_out(target, factor[:, width:], operations)
            metric, _ = native_spectrum(target, rows, reference=reference, groups=identity_groups,
                                        delta=None if delta is None else delta.identity[:width], operations=operations)
            if reference is None:
                reference = metric["reference_scale"]
            identity_records[name] = metric | {
                "local_nuisance_ranks": nuisance_ranks[name], "local_nuisance_dimensions": len(cases[name]),
                "shared_nuisance_rank": shared_rank, "shared_nuisance_dimensions": int(eliminate_shared),
            }
    if expression_factors:
        for index, (factor, _) in enumerate(expression_factors):
            # Retain other observations' shared focal information as one orthogonal row.
            other_energy = sum(item[1] for j, item in enumerate(expression_factors) if j != index)
            padding = torch.cat((factor.new_zeros(len(expression)), factor.new_tensor([math.sqrt(other_energy)])))
            combined = torch.cat((factor, padding[None]), dim=0) if len(data) > 1 else factor
            target, rank = _project_out(combined[:, :-1], combined[:, -1:], operations)
            record = local_records[index]
            record["shared_camera_nuisance_rank"] = rank
            record["expression_after_pose_camera"] = native_spectrum(
                target, rows, reference=record["expression"]["reference_scale"], groups=expression_groups,
                delta=None if delta is None else delta.local[index, expression], operations=operations)[0]

    result = {
        "state": at, "scope": scope, "coordinate_scope": "hypothetical" if hypothetical else "optimized",
        "threshold_definition": "strictly greater than relative cutoff times reference singular value",
        "nuisance_relative_cutoff": NUISANCE_RTOL, "row_scaling": "weighted objective, no column equilibration",
        "residual_rows": rows, "parameter_count": dimensions, "identity_names": list(selected.identity) if width else [],
        "expression_names": list(selected.expression) if expression else [], "joint_names": list(selected.joints),
        "shared_focal": layout.shared_focal, "local_projection_coordinate_widths": dict(zip(layout.names, layout.widths, strict=True)),
        "identity": identity_records, "observations": local_records, "joint": None,
    }
    if scope == "joint":
        lengths = [len(block) for block in joint_factors]
        joined = model.reference.new_zeros((sum(lengths), dimensions))
        first = 0
        joint_groups = dict(identity_groups)
        for i, (block, length) in enumerate(zip(joint_factors, lengths, strict=True)):
            offset = shared + i * local
            joined[first:first + length, :shared] = block[:, :shared]
            joined[first:first + length, offset:offset + local] = block[:, shared:]
            for name, indices in local_columns.items():
                joint_groups[f"{data.ids[i]}:{name}"] = [offset + j for j in indices]
            first += length
        if layout.shared_focal:
            joint_groups["shared_focal"] = [width]
        flat = None if delta is None else torch.cat((delta.identity, delta.local.flatten()))
        joint, right = native_spectrum(joined, rows, groups=joint_groups, delta=flat, operations=operations)
        result["joint"] = joint
        if config.lm.rank_aware:
            diagonal = joined.square().sum(0)
            floor = config.lm.diagonal_floor
            scales = torch.cat((_scale(diagonal[:shared], floor),
                                _scale(diagonal[shared:].reshape(len(data), local), floor).flatten()))
            equilibrated, _ = native_spectrum(
                joined * scales, rows, groups=joint_groups,
                delta=None if flat is None else flat / scales, operations=operations,
            )
            result["joint_equilibrated_data"] = {
                "coordinate_system": "equilibrated_data_coordinates_without_bound_mask",
                "native_to_equilibrated": "divide by column scales",
                "column_scales_in_joint_order": scales.tolist(),
                "spectrum": equilibrated,
            }
        _, slopes = regularization_blocks(parameters, layout, position)
        result["joint_objective_regularization"] = _joint_regularization(joined, joint, right, slopes, flat, operations)
        expr_columns = [shared + i * local + j for i in range(len(data)) for j in expression]
        identity_expression = [*range(width), *expr_columns]
        keep = set(identity_expression)
        if identity_expression:
            nuisance = [i for i in range(dimensions) if i not in keep]
            target, rank = _project_out(joined[:, identity_expression], joined[:, nuisance], operations)
            result["joint_identity_expression_after_pose_camera"] = native_spectrum(
                target, rows, delta=None if flat is None else flat[identity_expression], operations=operations)[0] | {
                    "nuisance_rank": rank, "nuisance_dimensions": len(nuisance),
                }
        if delta is not None and at == "truth":
            result["nonlinear_data_residual_change"] = _residual_change(data, parameters, layout, base, position, delta)
        if perturbation is not None:
            rank = joint["thresholds"]["1e-08"]["rank"]
            probes = {}
            for name, index in (("weakest_observable", rank - 1), ("numerical_null", rank)):
                if (name == "weakest_observable" and rank == 0) or index >= dimensions:
                    probes[name] = None
                    continue
                vector = perturbation * right[index]
                change = BlockVector(vector[:shared], vector[shared:].reshape_as(position.local))
                probes[name] = {
                    "size_native_l2": perturbation, "linearized_residual_norm": float(torch.linalg.vector_norm(joined @ vector)),
                    "nonlinear_residual_norm": _residual_change(data, parameters, layout, base, position, change),
                }
            result["finite_perturbations"] = probes
    return result
