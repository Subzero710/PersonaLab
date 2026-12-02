"""Run the Issue #5 synthetic protocol and consolidate model-independent metrics."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import uuid
from time import perf_counter

from gnm.shape import gnm_utils
import numpy as np
import torch

from ..camera import PerspectiveCamera
from ..dense_reference import oracle_definition
from ..facepoints_audit import load_published_definition
from ..gnm_geometry import root_translation_probe
from ..fitting import FitConfig, FitInitialization, ObservationInitialization, Stage, fit_identity, load_result
from ..fitting.configuration import GNM_FITTING_REPORT, SOLVERS, LevenbergMarquardtConfig
from ..fitting.monitoring import OperationTimings, optimization_record, peak_rss_bytes
from ..fitting.observability import identity_observability, native_observability
from ..fitting.observations import prepare_observations
from ..fitting.parameters import TensorState
from ..fitting.results import ARRAY_FIELDS, FAILED_STATUSES, FitState, _write_result, anatomical_validity_record
from . import camera_calibration, focal_convergence, focal_estimation, focal_scalability, scalability_report
from .configuration import EXPERIMENT_F_CELLS, _parse_device, native_cases, resolve_config
from .dataset import camera_from_record, camera_to_record, load_dataset, native_input_arrays, native_problem
from .evaluate import _pool_expression, _pool_reprojection, _score_observation, evaluate_native_state
from .full_native_camera import (
    STUDY as CAMERA_STUDY,
    add_observation_details, camera_protocol, case_matrix, classify_compatibility, coefficient_floor,
    final_gradient, fitted_camera_prediction, historical_comparison, summarize as summarize_camera_study,
)
from .generate import generate_dataset, native_subject
from .metrics import (
    METRIC_UNITS, fixed_coefficient_error, grouped_coefficient_errors, neutral_geometry_errors,
)
from .model import load_benchmark_model
from .residual_precision import native_linearization_equivalence
from .predictions import ObservationPrediction, SubjectPrediction
from .scalability_cases import COUNTS as V6_COUNTS, PARENT_SIZE, PRIMARY_BATCH_SIZE, STUDY as SCALABILITY_STUDY
from .scalability_monitoring import CaseMeasurements, StudyInterrupted, native_study_source, stream_progress, study_signals
from .storage import (
    digest_arrays, digest_json, exclusive_study, json_bytes, package_study, publish_directory,
    publish_receipt, read_json, verify_receipt, write_json, write_json_atomic,
)


COUNTS = (1, 5, 10, 25, 50, 100)
IDENTITY_STUDIES = ("exact", "convergence", "count", "held-out", "robustness")
CALIBRATION_STUDY = camera_calibration.STUDY
FOCAL_STUDY = focal_estimation.STUDY
CONVERGENCE_STUDY = focal_convergence.STUDY
STRICT_LM = LevenbergMarquardtConfig(
    scaled_gradient_tolerance=1e-12, minimum_damping=1e-12,
    native_step_tolerance=1e-6, scaled_step_tolerance=1e-10,
)
IDENTITY_TARGETS = {
    "trainable_identity_rmse": 1e-4, "neutral_mesh_rms_m": 1e-6,
    "facial_region_rms_m": 1e-6, "reprojection_rms_px": 1e-4,
}
SCALING_COUNTS = (50, 100, 300, 600)
REFERENCE_ID = "d9ed77a6e5f39022b4dedd371749642ed626cb1b68ee008b21f5763920d7832f"
CONTROLLED = {"head_000": 0.42, "head_001": -0.25, "head_002": 0.16}


def _fit_config(solver, budget, overrides, *, original_adam_rates=False):
    default = FitConfig()
    stages = list(default.stages)
    if solver == "adam" and not original_adam_rates:
        joint = stages[-1]
        stages[-1] = replace(
            joint, learning_rate=joint.learning_rate / 10,
            group_rates=tuple((name, rate / 10) for name, rate in joint.group_rates),
        )
    stages = tuple(replace(stage, iterations=count) for stage, count in zip(stages, budget, strict=True))
    return replace(default, solver=solver, stages=stages, **overrides)


def _scoring_geometry(model, state, truth, trainable):
    return {
        "identity": grouped_coefficient_errors(
            state.identity, truth.arrays["identity"], model.metadata["identity_names"],
            trainable=trainable, regions=gnm_utils.identity_regions_indices(model.head),
        ),
        **neutral_geometry_errors(model, state.identity, truth.arrays["neutral_vertices"]),
    }


def _scalability_config(batch_size, *, precision_forward=False, fp64_square_root=False):
    return _fit_config("levenberg-marquardt", focal_convergence.STRATEGIES["J200"], {
        "camera_mode": "estimated", "camera_model": "perspective",
        "focal_mode": "per-observation", "initial_focal_factor": 1.5,
        "batch_size": batch_size, "train_identity": ("head",),
        "lm": replace(STRICT_LM, arithmetic_dtype="float64" if fp64_square_root else "float32",
                      fp64_square_root=fp64_square_root, jacobian_rows=32,
                      fp32_forward="compensated" if precision_forward else "projection"),
        "identity_weight": 0.0, "expression_weight": 0.0, "pose_weight": 0.0, "camera_weight": 0.0,
    })


def _fitted_geometry(model, state, initial, truth, trainable):
    scores = _scoring_geometry(model, state, truth, trainable)
    fixed = ~np.isin(model.metadata["identity_names"], trainable)
    scores["fixed_identity_preserved"] = bool(np.array_equal(initial.identity[fixed], state.identity[fixed]))
    return scores


def _score_scalability_fit(record, model, dataset, subject, fit):
    truth = dataset.ground_truth(subject)
    record.update(
        metric_units=METRIC_UNITS, geometry_aligned=False,
        compatibility=_compatibility(model, truth, fit, _active_groups(fit.config)),
        initial=_scoring_geometry(model, fit.initial, truth, fit.selection.identity),
        final=None,
    )
    if fit.final is not None:
        final = _fitted_geometry(model, fit.final, fit.initial, truth, fit.selection.identity)
        final["training_reprojection_and_nuisance_recovery"] = _score_observations(
            model, dataset, truth, fitted_camera_prediction(fit), "complete",
            trainable_expression=fit.selection.expression,
        )
        final["neutral_vertices_m"] = model.neutral(fit.final.identity).tolist()
        record["final"] = final
    # V5.2 B3 supplies the heterogeneous per-observation camera compatibility checks.
    camera_case = {"condition": "B3", "focal_mode": fit.config.focal_mode}
    focal_estimation.add_diagnostics(record, camera_case, truth, fit, _judge_targets(record["final"]),
                                     study=SCALABILITY_STUDY)
    focal_estimation.complete_record(record, study=SCALABILITY_STUDY)
    record["camera_metrics"] = focal_convergence.camera_diagnostics(record["camera_recovery"])
    record["recovery"]["reprojection"] = record["reference_targets"]["reprojection_rms_px"]["met"]
    record["recovery"]["focal"] = record["focal_recovery"]["target_met"]
    # A failed optimizer is not a successful prediction. Evaluate its last
    # committed state explicitly without changing final/status/recovery counts.
    if fit.final is None and fit.stage_diagnostics:
        boundary = fit.stage_diagnostics[-1].after
        state = boundary.state
        if state is not None and boundary.objective is not None and boundary.error is None:
            prediction = SubjectPrediction(state.identity, {
                key: ObservationPrediction(expression=state.expression[i], rotations=state.rotations[i],
                    translation=state.translation[i], camera=state.cameras[i])
                for i, key in enumerate(fit.observation_ids)
            })
            score = _fitted_geometry(model, state, fit.initial, truth, fit.selection.identity)
            score["training_reprojection_and_nuisance_recovery"] = _score_observations(
                model, dataset, truth, prediction, "complete", trainable_expression=fit.selection.expression,
            )
            cameras = [focal_estimation._camera_row(item, camera_to_record(fit.initial.cameras[i]),
                camera_to_record(state.cameras[i]), fit.config.focal_mode, state.translation[i],
                truth.arrays["translation"][i]) for i, item in enumerate(truth.observations)]
            focal_error = max(row["relative_focal_error"] for row in cameras)
            record["last_accepted_evaluation"] = {
                "status": "evaluated", "termination_status": fit.status,
                "accepted_updates": fit.optimization.accepted_updates,
                "state_kind": "last_accepted" if fit.optimization.accepted_updates else "initial",
                "complete_objective": asdict(boundary.objective),
                "metrics": score, "reference_targets": _judge_targets(score),
                "camera_recovery": cameras,
                "maximum_relative_focal_error": focal_error,
                "focal_target_met": focal_error <= focal_estimation.FOCAL_TARGET,
            }
        else:
            record["last_accepted_evaluation"] = {"status": "unavailable", "reason": boundary.error or fit.reason}
    stages = record["stage_diagnostics"]
    record["optimization"]["initialization_objective_evaluations"] = fit.optimization.objective_evaluations - sum(
        stage["objective_evaluations"] or 0 for stage in stages
    )
    record["optimization"]["boundary_objective_evaluations"] = sum(
        stage["boundary_objective_evaluations"] for stage in stages
    )


def _active_groups(config):
    return {group for stage in config.stages if stage.iterations for group in stage.groups}


def _compatibility(model, truth, fit, groups):
    initial, arrays = fit.initial, truth.arrays
    identity = fixed_coefficient_error(
        initial.identity, arrays["identity"], model.metadata["identity_names"],
        fit.selection.identity if "identity" in groups else (),
    )
    train_expression = fit.selection.expression if "expression" in groups else ()
    expression_names = model.metadata["expression_names"]
    train_columns = np.isin(expression_names, train_expression)
    fixed_joints = np.isin(
        model.metadata["joint_names"], fit.selection.fixed_joints if "pose" in groups
        else model.metadata["joint_names"],
    )
    root_free = fit.selection.root_translation and "pose" in groups
    camera_free = fit.config.camera_mode == "estimated" and "camera" in groups
    observations = []
    for i, camera in enumerate(initial.cameras):
        item = truth.observations[i]
        target = camera_to_record(camera_from_record(
            item["camera"], dtype=camera.rotation.dtype, device=camera.rotation.device,
        ))
        actual = camera_to_record(camera)
        if not camera_free or target["type"] != actual["type"]:
            fields = actual.keys() | target.keys()
        else:
            fields = ("type", "image_size", "rotation")
            if isinstance(camera, PerspectiveCamera):
                fields += ("focal_length", "principal_point") if fit.config.focal_mode == "fixed" else ("principal_point",)
        mismatched_camera = sorted(key for key in fields if actual.get(key) != target.get(key))
        expression = fixed_coefficient_error(
            initial.expression[i], arrays["expression"][i], expression_names, train_expression,
        )
        limit = fit.config.expression_limit
        outside = (np.abs(arrays["expression"][i]) > limit if limit is not None
                   else np.zeros_like(arrays["expression"][i], dtype=bool))
        bounded = [name for name, mask in zip(expression_names, outside & train_columns, strict=True) if mask]
        joints = [
            name for name, fixed, a, b in zip(
                model.metadata["joint_names"], fixed_joints, initial.rotations[i], arrays["rotations"][i], strict=True,
            )
            if fixed and not np.array_equal(a, b)
        ]
        root = not root_free and not np.array_equal(initial.translation[i], arrays["translation"][i])
        observations.append({
            "id": item["id"], "expression": expression, "expression_outside_bounds": bounded,
            "differing_fixed_joints": joints, "differing_fixed_root": root,
            "differing_fixed_camera_fields": mismatched_camera,
            "representable": not (expression["differing_coefficients"] or bounded or joints or root or mismatched_camera),
        })
    return {
        "fully_representable": not identity["differing_coefficients"] and all(
            item["representable"] for item in observations
        ),
        "identity": identity, "observations": observations,
        "full_native_expression_rmse_floor": float(np.sqrt(np.mean([
            item["expression"]["full_native_rmse_floor"] ** 2 for item in observations
        ]))),
    }


def _score_observations(model, dataset, truth, prediction, mode, *, trainable_expression=None):
    observations = [
        _score_observation(
            model, dataset, truth, index, prediction.identity, prediction, mode,
            compare_camera_gauges=mode == "complete", trainable_expression=trainable_expression,
        )
        for index in range(len(truth.observations))
    ]
    return {
        "aggregate": _pool_reprojection(observations), "expression": _pool_expression(observations),
        "observations": observations,
    }


def _held_out(model, job, config, fit, training_truth):
    if fit.final is None:
        return {"status": "training_fit_failed"}
    parent = load_dataset(job["held_out_dataset"])
    subject, = parent.subject_ids
    start = job.get("held_out_start", 100)
    ids = parent.observation_ids(subject)[start:]
    if not ids:
        raise ValueError("Held-out dataset contains no reserved observations")
    held = parent.select_observations(subject, ids)
    truth = held.ground_truth(subject)
    if set(ids) & set(fit.observation_ids) or not np.array_equal(
        truth.arrays["identity"], training_truth.arrays["identity"],
    ) or held.model_metadata != model.metadata:
        raise ValueError("Held-out data must use a separate observation range and the same synthetic identity")
    observations = held.fitting_observations(
        subject, dtype=job["dtype"], device=model.reference.device, include_known_cameras=True,
    )
    initial = FitInitialization(identity=model.tensor(fit.final.identity))
    nuisance_config = replace(config, train_identity=(), stages=(
        Stage("held_out_nuisance", config.stages[-1].iterations, ("expression", "pose"), 0.0022,
              (("pose", 0.0005),)),
    ))
    nuisance_fit = fit_identity(model, observations, nuisance_config, initial=initial)
    conditional = _score_observations(model, held, truth, SubjectPrediction(fit.final.identity), "conditional")
    conditional["diagnostic"] = "oracle_ground_truth_nuisance"
    estimated = None
    if nuisance_fit.final is not None:
        if not np.array_equal(nuisance_fit.final.identity, fit.final.identity):
            raise ValueError("Held-out nuisance fit changed the frozen identity")
        estimated = _score_observations(
            model, held, truth, nuisance_fit.to_prediction(), "known-camera",
            trainable_expression=nuisance_fit.selection.expression,
        )
        estimated["diagnostic"] = "estimated_expression_and_pose"
    return {
        "status": nuisance_fit.status, "reason": nuisance_fit.reason,
        "source_dataset_id": held.source_dataset_id, "evaluation_dataset_id": held.dataset_id,
        "observation_ids": ids, "camera_parameters": "known for both held-out diagnostics",
        "frozen_identity_exact": True if nuisance_fit.final is not None else None,
        "conditional_ground_truth_nuisance": conditional,
        "estimated_expression_and_pose": estimated,
        "runtime": nuisance_fit.runtime, "config": nuisance_config.to_dict(),
    }


def _calibration_diagnostics(record, model, dataset, truth, observations, fit, spectra):
    """Score the frozen-nuisance calibration and the complete fit in their own states."""
    calibration = next((stage for stage in fit.stage_diagnostics if stage.name == "pose_camera"), None)
    after = calibration.after.state if calibration is not None else None
    initial_cameras = [camera_to_record(camera) for camera in fit.initial.cameras]
    states = {}
    for name, state in (("initial", fit.initial), ("post_calibration", after), ("final", fit.final)):
        if state is None:
            states[name] = {"status": "unavailable", "reason": fit.reason}
            continue
        if name == "final":
            training = record["final"]["training_reprojection_and_nuisance_recovery"]
            identity = record["final"]["identity"]
            cameras = record["camera_recovery"]
        else:
            prediction = SubjectPrediction(state.identity, {
                key: ObservationPrediction(
                    expression=state.expression[i], rotations=state.rotations[i],
                    translation=state.translation[i], camera=state.cameras[i],
                ) for i, key in enumerate(fit.observation_ids)
            })
            training = _score_observations(
                model, dataset, truth, prediction, "complete", trainable_expression=fit.selection.expression,
            )
            identity = grouped_coefficient_errors(
                state.identity, truth.arrays["identity"], model.metadata["identity_names"],
                trainable=fit.selection.identity, regions=gnm_utils.identity_regions_indices(model.head),
            )
            cameras = [
                focal_estimation._camera_row(
                    item, initial_cameras[i], camera_to_record(state.cameras[i]),
                    fit.config.focal_mode, state.translation[i], truth.arrays["translation"][i],
                ) for i, item in enumerate(truth.observations)
            ]
        head_angles = [item["pose_recovery"]["joint_rotation_deg"]["head"] for item in training["observations"]]
        states[name] = {
            "status": "evaluated",
            "identity": identity, "expression": training["expression"], "reprojection": training["aggregate"],
            "head_pose_rms_deg": float(np.sqrt(np.mean(np.square(head_angles)))),
            "head_pose_by_observation_deg": dict(zip(fit.observation_ids, head_angles, strict=True)),
            "camera_recovery": focal_convergence.camera_diagnostics(cameras),
            "cameras": cameras,
        }
    record["calibration_diagnostics"] = {
        "status": "evaluated" if after is not None else "unavailable",
        "calibration_active_groups": ["pose", "camera"],
        "joint_active_groups": fit.config.stages[-1].groups,
        "identity_frozen": bool(np.array_equal(fit.initial.identity, after.identity)) if after is not None else None,
        "expression_frozen": bool(np.array_equal(fit.initial.expression, after.expression)) if after is not None else None,
        "states": states,
    }
    if not spectra:
        return
    record["post_calibration_identity_observability"] = None
    if after is None:
        diagnostic = {"status": "unavailable", "reason": fit.reason}
    else:
        try:
            record["post_calibration_identity_observability"] = identity_observability(
                model, observations, fit.config, fit=fit, at="pose_camera",
            )
        except (ArithmeticError, RuntimeError, ValueError) as error:
            diagnostic = {"status": "failed", "reason": str(error)}
        else:
            diagnostic = {"status": "evaluated", "reason": None}
    record["observability_status"]["post_calibration"] = diagnostic


def _run_job(job):
    case_started = perf_counter()
    config = FitConfig.from_dict(job["config"])
    calibration = CALIBRATION_STUDY in job
    camera_study = CALIBRATION_STUDY if calibration else CAMERA_STUDY
    camera_case = job.get(camera_study)
    convergence_case = job.get(CONVERGENCE_STUDY)
    focal_study = CONVERGENCE_STUDY if convergence_case else FOCAL_STUDY
    focal_case = job.get(focal_study)
    if calibration and (config.camera_mode != "estimated" or job["known_pose_diagnostic"]):
        raise ValueError("Camera calibration requires blind initialization and estimated cameras")
    parent = load_dataset(job["dataset"])
    subject, = parent.subject_ids
    ids = parent.observation_ids(subject)[:job["observations"]]
    if len(ids) != job["observations"]:
        raise ValueError("The source dataset does not contain the requested observation count")
    dataset = parent.select_observations(subject, ids)
    provenance = {
        "source_dataset_id": parent.source_dataset_id, "evaluation_dataset_id": dataset.dataset_id,
        "observation_ids": ids,
    }
    if (calibration or focal_case) and json_bytes(provenance) != json_bytes(job["expected_dataset"]):
        label = focal_study if focal_case else "Camera calibration"
        raise ValueError(f"{label} dataset or observation order differs from the generated source: {provenance}")
    started = perf_counter()
    model = load_benchmark_model(job["model_file"], dtype=job["dtype"], device=job["device"])
    load_seconds = perf_counter() - started
    if model.metadata != dataset.model_metadata or not np.array_equal(model.triangles, dataset.triangles):
        raise ValueError("Study dataset and fitting model provenance differ")
    observations = dataset.fitting_observations(
        subject, dtype=job["dtype"], device=model.reference.device,
        include_known_cameras=config.camera_mode == "known",
    )
    initial = None
    if job["known_pose_diagnostic"]:
        if camera_case or focal_case:
            raise ValueError("The full-native camera study requires the normal pose initializer")
        diagnostic = dataset.ground_truth(subject)
        initial = FitInitialization(observations={
            key: ObservationInitialization(rotations=model.tensor(rotation))
            for key, rotation in zip(ids, diagnostic.arrays["rotations"], strict=True)
        })
    fit_options = {"trace_stages": True} if convergence_case else {}
    fit = fit_identity(model, observations, config, initial=initial, **fit_options)
    truth = dataset.ground_truth(subject)
    groups = _active_groups(config)
    train_identity = fit.selection.identity if "identity" in groups else ()
    train_expression = fit.selection.expression if "expression" in groups else ()
    score_initial = _scoring_geometry(model, fit.initial, truth, train_identity)
    record = {
        "case": job["case"], "experiment": job["experiment"], "generation": parent.config.metadata(),
        "seed": job["seed"], "solver": config.solver, "config": config.to_dict(),
        "observations": len(ids), "status": fit.status, "reason": fit.reason, **provenance,
        "model_asset_sha256": model.metadata["asset_sha256"], "geometry_aligned": False,
        "budget": job["budget"], "known_pose_diagnostic": job["known_pose_diagnostic"],
        "selection": asdict(fit.selection), "gauge": fit.gauge,
        "compatibility": _compatibility(model, truth, fit, groups), "metric_units": METRIC_UNITS,
        "initial": score_initial | {
            "reprojection": asdict(fit.initial_reprojection) if fit.initial_reprojection else None,
        },
        "final": None, "runtime": fit.runtime | {"model_loading_seconds": load_seconds},
        "optimization": optimization_record(fit.optimization), "stages": [asdict(stage) for stage in fit.stages],
    }
    if fit.final is not None:
        estimated = config.camera_mode == "estimated"
        score_final = _fitted_geometry(model, fit.final, fit.initial, truth, train_identity)
        prediction = fitted_camera_prediction(fit) if camera_case or focal_case else fit.to_prediction()
        training = _score_observations(
            model, dataset, truth, prediction, "complete" if estimated or camera_case or focal_case else "known-camera",
            trainable_expression=train_expression,
        )
        score_final["training_reprojection_and_nuisance_recovery"] = training
        if camera_case:
            record["camera_comparison"] = add_observation_details(training, truth, fit)
        elif estimated and not focal_case:
            comparable = sum(
                item["camera_recovery"]["translation_comparability"]["status"] == "comparable"
                for item in training["observations"]
            )
            record["camera_comparison"] = {
                "comparable_translation_observations": comparable,
                "non_comparable_translation_observations": len(training["observations"]) - comparable,
            }
        record["final"] = score_final
    diagnostic_started = perf_counter()
    spectra_requested = (job["spectra"] and bool(fit.selection.identity), job.get("final_spectra", False))
    spectra_status = {}
    for at, requested in zip(("initial", "final"), spectra_requested, strict=True):
        if not requested:
            continue
        key = f"{at}_identity_observability"
        record[key] = None
        if getattr(fit, at) is None:
            spectra_status[at] = {"status": "unavailable", "reason": fit.reason}
            continue
        try:
            record[key] = identity_observability(model, observations, config, fit=fit, at=at)
        except (ArithmeticError, RuntimeError, ValueError) as error:
            if not (camera_case or focal_case):
                raise
            spectra_status[at] = {"status": "failed", "reason": str(error)}
        else:
            spectra_status[at] = {"status": "evaluated", "reason": None}
    if job["spectra"] or job.get("final_spectra"):
        record["runtime"]["observability_seconds"] = perf_counter() - diagnostic_started
    if camera_case:
        record["observability_status"] = spectra_status
        record["optimization"]["final_gradient"] = final_gradient(model, observations, fit, config.stages[-1].groups)
        _camera_study_result(record, camera_case, model, fit, study=camera_study)
    if calibration:
        camera_calibration.add_diagnostics(record, fit, _judge_targets(record["final"]))
        mismatched = record["representability_details"]["fixed_focal_gauge_observations"]
        expected = list(ids) if camera_case["calibration_condition"] == "incorrect-fixed-intrinsics" else []
        record.update(dataset_verified=True, focal_calibration_check={
            "matches_expected": mismatched == expected,
            "expected_mismatch_observation_ids": expected, "actual_mismatch_observation_ids": mismatched,
        })
    if focal_case:
        record["observability_status"] = spectra_status
        record["optimization"]["final_gradient"] = final_gradient(model, observations, fit, config.stages[-1].groups)
        record["history"] = [asdict(item) for item in fit.history]
        focal_estimation.add_diagnostics(
            record, focal_case, truth, fit, _judge_targets(record["final"]), study=focal_study,
        )
        focal_estimation.complete_record(record, study=focal_study)
    if convergence_case:
        focal_convergence.add_diagnostics(record, fit)
        if convergence_case["strategy"] == "P100":
            diagnostic_started = perf_counter()
            try:
                _calibration_diagnostics(record, model, dataset, truth, observations, fit, job["spectra"])
            except (ArithmeticError, RuntimeError, ValueError) as error:
                record["calibration_diagnostics"] = {"status": "failed", "reason": str(error)}
            record["runtime"]["calibration_diagnostics_seconds"] = perf_counter() - diagnostic_started
    if job["held_out_dataset"] is not None:
        record["held_out"] = _held_out(model, job, config, fit, truth)
    if "identity_studies" in job:
        record.update(
            identity_studies=job["identity_studies"], convergence_settings=job["convergence_settings"],
            mono_image_underdetermined=len(ids) == 1,
        )
        if set(job["identity_studies"]) & {"exact", "convergence"}:
            record["validation_targets"] = _judge_targets(record["final"])
        record["runtime"].update(
            case_elapsed_seconds=perf_counter() - case_started,
            case_peak_process_rss_bytes=peak_rss_bytes(),
        )
    return record


def _judge_targets(final):
    actual = {} if final is None else {
        "trainable_identity_rmse": final["identity"]["trainable"]["rmse"],
        "neutral_mesh_rms_m": final["neutral_geometry"]["rms_m"],
        "facial_region_rms_m": final["neutral_geometry_regions"]["facial"]["rms_m"],
        "reprojection_rms_px": final["training_reprojection_and_nuisance_recovery"]["aggregate"]["clean"]["rms_px"],
    }
    scores = {
        name: {"maximum": maximum, "actual": actual.get(name),
               "met": actual[name] <= maximum if name in actual and actual[name] is not None else None}
        for name, maximum in IDENTITY_TARGETS.items()
    }
    scores["fixed_identity_preserved"] = {
        "required": True, "met": final["fixed_identity_preserved"] if final is not None else None,
    }
    return scores


def _camera_study_result(record, case, model, fit, *, study=CAMERA_STUDY):
    compatibility = record["compatibility"]
    native_names = model.metadata["identity_names"]
    regions = gnm_utils.identity_regions_indices(model.head)
    eye_and_teeth_names = [native_names[i] for group in ("eyes", "teeth") for i in regions[group]]
    classification = classify_compatibility(compatibility, case, eye_and_teeth_names)
    final = record["final"]
    floor = coefficient_floor(
        record["initial"]["identity"], final["identity"] if final is not None else None,
        compatibility["identity"]["differing_coefficients"],
    )
    targets = _judge_targets(final)
    head_target = targets["trainable_identity_rmse"]
    all_targets_met = all(item["met"] for item in targets.values()) if final is not None else None
    spectrum = record.get("final_identity_observability")
    record.update({
        study: case,
        "execution_status": "failed" if fit.status in FAILED_STATUSES else "completed",
        "converged": fit.status == "converged",
        "representability_status": classification["status"],
        "representability_details": classification,
        "identity_error_floor": floor,
        "scientific_validation": {
            "trainable_identity_matches_known_camera_tolerance": head_target["met"],
            "known_camera_reference_trainable_rmse_maximum": head_target["maximum"],
            "matches_known_camera_recovery_targets": all_targets_met,
            "full_native_identity_representable": not floor["incompatible_fixed_count"],
            "full_native_recovery_at_known_camera_tolerances": (
                False if floor["incompatible_fixed_count"] else all_targets_met
            ),
            "final_effective_identity_jacobian_rank_deficient": (
                spectrum["after_all_nuisance"]["nullity"] > 0 if spectrum is not None else None
            ),
        },
    })
    if "camera_comparison" not in record:
        record["camera_comparison"] = camera_protocol(fit)
    if case["condition"] == "D":
        record["validation_targets"] = targets
    if case["condition"] == "historical":
        record["historical_comparison"] = historical_comparison(record)


def _corrected_jobs(args):
    selected = set(args.identity_studies)
    sources = {}
    dataset_provenance = {}

    def source(scenario, seed, count, noise=0.0, *, camera="both", identity_selection="head", focal_schedule=None):
        key = (scenario, seed, count, noise, camera, identity_selection, focal_schedule)
        if key not in sources:
            suffix = f"head-gaussian-{noise!r}" if camera == "both" and identity_selection == "head" else (
                f"{camera}-{identity_selection or 'legacy'}"
            )
            if focal_schedule is not None:
                suffix += "-heterogeneous-focal"
            path = args.output / "datasets" / f"{scenario}-{seed}-{count}-{suffix}"
            options = {"gaussian_noise_px": noise} if noise else {}
            if identity_selection is not None:
                options.update(identity_selection=identity_selection, dtype=args.dtype, device=args.device)
            if focal_schedule is not None:
                options["perspective_focal_factors"] = focal_schedule
            config = resolve_config(
                scenario, seed=seed, observations_per_subject=count, camera=camera, **options,
            )
            dataset = generate_dataset(path, config, model_file=args.model_file)
            sources[key] = str(path)
            if selected & {CALIBRATION_STUDY, FOCAL_STUDY, CONVERGENCE_STUDY}:
                subject, = dataset.subject_ids
                dataset_provenance[str(path)] = {
                    "source_dataset_id": dataset.source_dataset_id, "evaluation_dataset_id": dataset.dataset_id,
                    "observation_ids": dataset.observation_ids(subject),
                }
        return sources[key]

    def job(name, studies, dataset, seed, count, *, strict=True, held_out=False,
            identity_weight=0.0, expression_weight=0.0, camera_mode="known", camera_model=None,
            joint_budget=None, focal_factor=None, focal_mode="fixed", stage_budgets=None):
        if joint_budget is not None:
            stage_budgets = (0, 0, joint_budget)
        budget = args.lm_iterations if stage_budgets is None else stage_budgets
        overrides = {
            "camera_mode": camera_mode, "camera_model": camera_model, "train_identity": ("head",),
            "identity_weight": identity_weight, "expression_weight": expression_weight,
            "lm": STRICT_LM if strict else LevenbergMarquardtConfig(),
        }
        if stage_budgets is not None:
            overrides.update(pose_weight=0.0, camera_weight=0.0)
        if focal_mode != "fixed":
            overrides.update(focal_mode=focal_mode, initial_focal_factor=focal_factor)
        elif focal_factor is not None:
            overrides["perspective_focal_per_short_edge"] = focal_factor
        config = _fit_config("levenberg-marquardt", budget, overrides)
        both_spectra = args.spectra or "convergence" in studies
        return {
            "case": name, "experiment": "corrected-identity", "identity_studies": studies,
            "convergence_settings": "strict" if strict else "original", "dataset": dataset,
            "seed": seed, "observations": count, "config": config.to_dict(),
            "known_pose_diagnostic": False, "device": args.device, "dtype": args.dtype,
            "model_file": args.model_file, "budget": "fit",
            "held_out_dataset": dataset if held_out else None, "held_out_start": count,
            "spectra": both_spectra or count == 1, "final_spectra": both_spectra,
        }

    for seed in args.seeds:
        exact = [name for name in ("exact", "convergence") if name in selected]
        if exact:
            for scenario in ("B", "C"):
                path = source(scenario, seed, 9)
                yield job(f"exact-{scenario}-{seed}-strict", exact, path, seed, 9)
                if "convergence" in selected:
                    yield job(f"convergence-{scenario}-{seed}-original", ["convergence"], path, seed, 9, strict=False)
        if "count" in selected:
            path = source("C", seed, max(COUNTS))
            for count in COUNTS:
                yield job(f"count-C-{seed}-{count:03}", ["count"], path, seed, count)
        if "held-out" in selected:
            path = source("C", seed, 18)
            yield job(f"held-out-C-{seed}", ["held-out"], path, seed, 9, held_out=True)
        if "robustness" in selected:
            for noise_index, noise in enumerate(args.noise_levels):
                path = source("C", seed, 9, noise)
                for id_index, identity_weight in enumerate(args.identity_weights):
                    for expr_index, expression_weight in enumerate(args.expression_weights):
                        yield job(
                            f"robustness-C-{seed}-{noise_index}-{id_index}-{expr_index}", ["robustness"],
                            path, seed, 9, strict=False, identity_weight=identity_weight,
                            expression_weight=expression_weight,
                        )
    if CAMERA_STUDY in selected:
        for case in case_matrix(args.seeds):
            condition, seed = case["condition"], case["seed"]
            camera, mode = case["camera_model"], case["camera_mode"]
            if condition == "historical":
                name = f"{CAMERA_STUDY}-historical"
                selection = None
            else:
                name = f"{CAMERA_STUDY}-{condition}-{seed}-{camera}"
                selection = "head" if case["identity_ground_truth"] == "head-only" else "full"
            path = source("C", seed, 9, camera=camera, identity_selection=selection)
            yield job(
                name, [CAMERA_STUDY], path, seed, 9,
                camera_mode=mode, camera_model=camera if mode == "estimated" else None,
            ) | {CAMERA_STUDY: case}
    if CALIBRATION_STUDY in selected:
        for case in camera_calibration.case_matrix(args.seeds, args.camera_study_budgets):
            condition, seed, camera = case["condition"], case["seed"], case["camera_model"]
            path = source("C", seed, 9, camera=camera, identity_selection="head")
            yield job(
                f"{CALIBRATION_STUDY}-{condition}-{seed}", [CALIBRATION_STUDY], path, seed, 9,
                camera_mode=case["camera_mode"], camera_model=camera,
                joint_budget=case["joint_lm_budget"], focal_factor=case["focal_factor"],
            ) | {CALIBRATION_STUDY: case, "expected_dataset": dataset_provenance[path]}
    for study in (FOCAL_STUDY, CONVERGENCE_STUDY):
        if study not in selected:
            continue
        cases = focal_estimation.case_matrix(args.seeds, args.focal_study_budget) if study == FOCAL_STUDY else (
            focal_convergence.case_matrix(args.seeds, args.focal_strategies)
        )
        for case in cases:
            condition, seed, mode = case["condition"], case["seed"], case["camera_mode"]
            schedule = focal_estimation.HETEROGENEOUS_FACTORS if case["experiment"] == "B" else None
            path = source("C", seed, 9, camera="perspective", focal_schedule=schedule)
            strategy = case.get("strategy")
            case_name = f"{study}-{condition}-{seed}" + (f"-{strategy}" if strategy is not None else "")
            yield job(
                case_name, [study], path, seed, 9,
                camera_mode=mode, camera_model="perspective" if mode == "estimated" else None,
                joint_budget=case.get("joint_lm_budget"), focal_factor=case["configured_initial_focal_factor"],
                focal_mode=case["focal_mode"], stage_budgets=focal_convergence.STRATEGIES.get(strategy),
            ) | {study: case, "expected_dataset": dataset_provenance[path]}


def _jobs(args):
    parents = {}

    def parent(scenario, seed, count, *, camera="both", controlled=False):
        key = (scenario, seed, count, camera, controlled)
        if key not in parents:
            suffix = "-controlled" if controlled else ""
            path = args.output / "datasets" / f"{scenario}-{seed}-{count}-{camera}{suffix}"
            options = resolve_config(
                scenario, seed=seed, observations_per_subject=count, camera=camera,
                dtype=args.dtype, device=args.device,
            )
            generate_dataset(path, options, model_file=args.model_file,
                             identity_coefficients=CONTROLLED if controlled else None)
            parents[key] = path
        return parents[key]

    def paired(experiment, name, source, seed, count, *, overrides=None, known_pose=False,
               held_out=None, profiling=False, original_adam_rates=False):
        for solver in SOLVERS:
            budget = args.adam_iterations if solver == "adam" else args.lm_iterations
            if profiling:
                budget = (1, 1, 1)
            elif original_adam_rates and solver == "adam":
                budget = (30, 70, 100)
            config = _fit_config(solver, budget, overrides or {}, original_adam_rates=original_adam_rates)
            yield {
                "experiment": experiment, "case": f"{name}-{solver}", "dataset": str(source),
                "seed": seed, "observations": count, "config": config.to_dict(),
                "known_pose_diagnostic": known_pose, "device": args.device, "dtype": args.dtype,
                "model_file": args.model_file, "held_out_dataset": str(held_out) if held_out else None,
                "budget": "profiling_only" if profiling else "fit",
                "spectra": args.spectra and experiment in ("A", "B", "C"),
            }

    selected = set(args.experiments)
    neutral = {"train_expression": ()}
    if "A" in selected:
        controlled = parent("B", 42, 9, controlled=True)
        overrides = neutral | {"train_identity": tuple(CONTROLLED), "identity_weight": 0.0}
        yield from paired("A", "A-known-pose", controlled, 42, 9, known_pose=True,
                          overrides=overrides | {"train_head": False})
        yield from paired("A", "A-unknown-pose", controlled, 42, 9, overrides=overrides)
    if "B" in selected:
        source = parent("B", 42, 9)
        yield from paired("B", "B-neutral", source, 42, 9, overrides=neutral)
        yield from paired("B", "B2-stage-transition", source, 42, 9, original_adam_rates=True,
                          overrides=neutral | {"identity_weight": 0.0})
    if selected & {"C", "D"}:
        source = parent("C", 42, 9)
        if "C" in selected:
            yield from paired("C", "C-variable", source, 42, 9)
            yield from paired("C", "C-single-stage-transition", source, 42, 1, original_adam_rates=True)
        if "D" in selected:
            for label, overrides in (
                ("standard", {}), ("zero-identity", {"identity_weight": 0.0}),
                ("zero-expression", {"expression_weight": 0.0}),
                ("reduced-expression", {"expression_weight": 2e-6}),
                ("zero-identity-and-expression", {"identity_weight": 0.0, "expression_weight": 0.0}),
            ):
                yield from paired("D", f"D-{label}", source, 42, 9, overrides=overrides)
    if selected & {"E", "F"}:
        for scenario in ("B", "C"):
            for seed in args.seeds:
                source = parent(scenario, seed, 100)
                # The generator uses independent seeded streams per view.
                # The first 100 rows are reserved for fitting, including the
                # original seed-42 source manifest. Only the tail is scored.
                held = parent(scenario, seed, 109) if "F" in selected else None
                for count in COUNTS:
                    yield from paired(
                        "E", f"E-{scenario}-{seed}-{count:03}", source, seed, count, held_out=held,
                        overrides={"log_every": 100} | (neutral if scenario == "B" else {}),
                    )
    if "G" in selected:
        for camera in ("weak-perspective", "perspective"):
            yield from paired("G", f"G-{camera}", parent("C", 42, 9, camera=camera), 42, 9,
                              overrides={"camera_mode": "estimated", "camera_model": camera})
    if "H" in selected:
        source = parent("C", 42, 600)
        for count in SCALING_COUNTS:
            yield from paired("H", f"H-{count:03}", source, 42, count, profiling=not args.scaling_full)


def _summarize_counts(records, *, corrected=False):
    cohorts = defaultdict(list)
    curves = defaultdict(list)
    for item in records:
        included = "count" in item.get("identity_studies", ()) if corrected else item["experiment"] == "E"
        if not included or "generation" not in item:
            continue
        scenario, solver, count = item["generation"]["scenario"], item["solver"], item["observations"]
        cohorts[(scenario, solver, count)].append(item)
        curves[(scenario, solver, item["seed"])].append(item)
    aggregates = []
    for (scenario, solver, count), fits in sorted(cohorts.items()):
        completed = [item for item in fits if item["final"] is not None]
        distributions = {
            "identity_rmse": [item["final"]["identity"]["global"]["rmse"] for item in completed],
            "neutral_geometry_rms_m": [item["final"]["neutral_geometry"]["rms_m"] for item in completed],
            "training_rms_px": [
                item["final"]["training_reprojection_and_nuisance_recovery"]["aggregate"]["observed"]["rms_px"]
                for item in completed
            ],
            "optimization_seconds": [item["runtime"]["optimization_seconds"] for item in fits],
        }
        if corrected:
            distributions["trainable_identity_rmse"] = [
                item["final"]["identity"]["trainable"]["rmse"] for item in completed
            ]
        aggregates.append({
            "scenario": scenario, "solver": solver, "observations": count, "runs": len(fits),
            "statuses": {status: sum(item["status"] == status for item in fits)
                         for status in sorted({item["status"] for item in fits})},
            "metrics": {name: {"n": len(values), "mean": float(np.mean(values)), "sd": float(np.std(values))}
                        if values else None for name, values in distributions.items()},
        })
    changes = []
    for (scenario, solver, seed), fits in sorted(curves.items()):
        ordered = sorted(fits, key=lambda item: item["observations"])
        for before, after in zip(ordered, ordered[1:]):
            a, b = before["final"], after["final"]
            changes.append({
                "scenario": scenario, "solver": solver, "seed": seed,
                "from": before["observations"], "to": after["observations"],
                "geometry_rms_change_m": b["neutral_geometry"]["rms_m"] - a["neutral_geometry"]["rms_m"]
                if a is not None and b is not None else None,
            })
    return {"aggregates": aggregates, "adjacent_count_changes": changes}


def _reference_results(path):
    if path is None:
        return {}
    with path.open(encoding="utf-8") as source:
        rows = json.load(source)
    json_bytes(rows)
    if not isinstance(rows, list) or tuple(item["observations"] for item in rows) != COUNTS or any(
        item["source_dataset_id"] != REFERENCE_ID for item in rows
    ):
        raise ValueError("The historical report must contain the original Scenario C seed-42 ordered count study")
    return {item["observations"]: item for item in rows}


def _compare_reference(record, historical):
    record["matches_reference_source_id"] = record["source_dataset_id"] == REFERENCE_ID
    if historical is None:
        return
    matches = record["matches_reference_source_id"] and (
        tuple(record["observation_ids"]) == tuple(historical["observation_ids"])
    )
    comparison = {
        "same_source_and_order": matches, "historical_status": historical["status"],
        "historical_identity_rmse": historical["identity"]["rmse"],
        "historical_neutral_geometry_rms_m": historical["neutral_geometry"]["rms_m"],
        "historical_reprojection_rms_px": historical["final_reprojection"]["rms_px"],
        "historical_optimization_seconds": historical["runtime"]["optimization_seconds"],
        "historical_peak_rss_bytes": historical["runtime"]["peak_process_rss_bytes"],
    }
    if matches and record["final"] is not None:
        final = record["final"]
        comparison["delta_from_historical"] = {
            "identity_rmse": final["identity"]["global"]["rmse"] - comparison["historical_identity_rmse"],
            "neutral_geometry_rms_m": final["neutral_geometry"]["rms_m"] - comparison["historical_neutral_geometry_rms_m"],
            "reprojection_rms_px": (
                final["training_reprojection_and_nuisance_recovery"]["aggregate"]["observed"]["rms_px"]
                - comparison["historical_reprojection_rms_px"]
            ),
        }
    record["historical_comparison"] = comparison


def _run_scalability(args, parser):
    if args.protocol != "corrected-identity" or args.identity_studies != [SCALABILITY_STUDY]:
        parser.error("select focal-scalability alone under --protocol corrected-identity")
    if args.scalability_fp64_qr:
        if args.dtype != "float64" or args.scalability_precision_forward:
            parser.error("FP64 QR requires --dtype float64 without --scalability-precision-forward")
    elif args.dtype != "float32":
        parser.error("focal-scalability requires --dtype float32 or explicit --scalability-fp64-qr --dtype float64")
    if any(getattr(args, name) is not None for name in (
        "experiments", "adam_iterations", "lm_iterations", "noise_levels", "identity_weights",
        "expression_weights", "historical_report", "camera_study_budgets", "focal_study_budget",
        "focal_strategies", "v51_report", "v52_report",
    )) or args.scaling_full:
        parser.error("focal-scalability uses the J200 estimated-camera protocol without historical or sweep overrides")
    args.scalability_counts = tuple(args.scalability_counts or V6_COUNTS)
    if (len(set(args.scalability_counts)) != len(args.scalability_counts)
            or any(not 50 <= count <= PARENT_SIZE for count in args.scalability_counts)):
        parser.error("scalability counts must be unique integers from 50 through 600")
    if args.scalability_batch_size is None:
        args.scalability_batch_size = PRIMARY_BATCH_SIZE
    if not 1 <= args.scalability_batch_size <= PARENT_SIZE:
        parser.error("scalability batch size must be an integer from 1 through 600")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**64 for seed in args.seeds):
        parser.error("study seeds must be unique unsigned 64-bit integers")
    try:
        device = _parse_device(args.device)
    except ValueError as error:
        parser.error(str(error))
    args.device = str(device)
    if args.scalability_profile_kernels and (device.type != "cuda" or not args.scalability_primary_only
            or len(args.seeds) != 1 or len(args.scalability_counts) != 1):
        parser.error("Kernel profiling requires CUDA, --scalability-primary-only and one seed/count")
    if device.type == "cuda" and args.scalability_datasets_in is None:
        parser.error("CUDA focal-scalability requires --scalability-datasets-in from a verified CPU reference")
    if args.scalability_datasets_in is None and args.scalability_datasets_out is None:
        parser.error("Select an explicit persistent --scalability-datasets-in or --scalability-datasets-out directory")
    if args.scalability_datasets_out is not None and (
            args.output.resolve() in args.scalability_datasets_out.resolve().parents
            or Path("outputs").resolve() in (args.scalability_datasets_out.resolve(), *args.scalability_datasets_out.resolve().parents)):
        parser.error("Reference datasets must not be stored inside study outputs")
    if args.model_file is None:
        parser.error("focal-scalability requires --model-file identifying the pinned GNM asset")
    if args.scalability_datasets_out is not None and args.scalability_datasets_out.resolve().exists():
        parser.error("choose a fresh --scalability-datasets-out directory")
    if args.scalability_datasets_out is not None and (
        args.scalability_datasets_out.resolve() in (args.output.resolve(), *args.output.resolve().parents)
    ):
        parser.error("the reference output directory must not contain the study output directory")
    try:
        return focal_scalability.run(args, lambda batch: _scalability_config(batch, precision_forward=args.scalability_precision_forward,
                                         fp64_square_root=args.scalability_fp64_qr),
                                     scalability_report.write_reports)
    except (OSError, ValueError) as error:
        parser.error(str(error))


_NATIVE_STUDIES = ("smoke", "defects", "scalability", "mandatory", "jacobian-pilot", "extended", "configured")
_NATIVE_FORMAT = "personalab-native-fitting-study-v1"


def _native_case_config(case, iterations, batch_size, row_compression, *,
                        rank_aware=False, rank_relative_tolerance=None, rank_diagnostics_every_linearization=False):
    known = case.camera.startswith("known")
    weak = case.camera.endswith("weak-perspective")
    focal = "fixed" if known or weak else ("shared" if case.camera.endswith("shared-focal") else "per-observation")
    fixed = case.variables == "identity"
    groups = ("identity",) if fixed else (("expression", "pose") if case.variables == "held-out"
                                           else ("identity", "expression", "pose"))
    if not known:
        groups += ("camera",)
    lm = LevenbergMarquardtConfig(fp64_square_root=True, row_compression=row_compression,
        jacobian_rows=case.differentiation_batch if case.jacobian == "rows" else 8,
        jacobian_columns=case.differentiation_batch if case.jacobian == "columns" else None,
        native_step_tolerance=1e-7, scaled_gradient_tolerance=1e-12,
        rank_aware=rank_aware, rank_relative_tolerance=rank_relative_tolerance,
        rank_diagnostics_every_linearization=rank_diagnostics_every_linearization)
    config = FitConfig(camera_mode="known" if known else "estimated",
        camera_model=None if known else ("weak-perspective" if weak else "perspective"),
        focal_mode=focal, initial_focal_factor=None if focal == "fixed" else 1.5,
        train_identity=() if case.variables == "held-out" else ("all",),
        train_expression=() if fixed else ("all",), train_joints=() if fixed else case.joints,
        expression_limit=None, identity_weight=0., expression_weight=0., pose_weight=0., camera_weight=0.,
        retain_failed_state=True, batch_size=batch_size, lm=lm, log_every=1,
        stages=(Stage("joint", iterations, groups, 0.02),))
    return replace(config, **case.fit_options)


def _native_definitions(model, cases, release):
    definitions = {"dfl68": None, "oracle620": oracle_definition(model, 620),
                   "oracle2048": oracle_definition(model, 2048)}
    if definitions["oracle620"].entries != definitions["oracle2048"].entries[:620]:
        raise ValueError("The deterministic Oracle620 mapping differs from the Oracle2048 prefix")
    if any(case.representation == "facepoints620" and not case.blocked_reason for case in cases):
        if release is None:
            raise ValueError("Facepoints620 cases require the pinned --facepoints-release")
        definitions["facepoints620"] = load_published_definition(model, release)
    return definitions


def _native_plan(model, cases, definitions, args, provenance):
    computed, plans = {}, []
    def configuration(case):
        return _native_case_config(
            case, args.native_iterations, args.native_batch_size, args.native_row_compression,
            rank_aware=getattr(args, "native_rank_aware", False),
            rank_relative_tolerance=getattr(args, "native_rank_rtol", None),
            rank_diagnostics_every_linearization=getattr(args, "native_rank_diagnostics_every_linearization", False),
        )

    def prepare(case, training=None):
        values = asdict(case)
        effective = {key: value for key, value in values.items() if key not in
                     ("label", "scope", "at", "perturbation", "blocked_reason", "repetition", "warmup",
                      "hypothetical", "joint_parameter_limit", "evaluate_visibility")}
        signature = digest_json(effective)
        if signature not in computed:
            config = configuration(case)
            print(f"Planning {case.representation}, seed {case.seed}, {case.views} views, {case.variables}", flush=True)
            computed[signature] = native_problem(model, case, definitions[case.representation], config,
                                                  provenance, training=training)
        problem = computed[signature]
        identity = problem.fit_identity
        if identity is not None:
            identity = identity | {"timing_repetition": case.repetition, "warmup": case.warmup}
        return replace(problem, case=case, fit_identity=identity)
    for case in cases:
        if case.blocked_reason:
            plans.append((case, None, None))
        elif case.variables == "held-out":
            training = prepare(replace(case, label="B", variables="joint"))
            plans.append((case, prepare(case, training), training))
        else:
            plans.append((case, prepare(case), None))
    unique = set()
    diagnostic = set()
    numbered_repetitions = 0
    manifest = []
    ablations = defaultdict(dict)
    for case, problem, training in plans:
        fit_id = None if problem is None or problem.fit_identity is None else digest_json(problem.fit_identity)
        training_id = None if training is None else digest_json(training.fit_identity)
        reused = fit_id in unique if fit_id is not None else False
        if fit_id is not None:
            unique.add(fit_id)
        if training_id is not None:
            unique.add(training_id)
        reused_diagnostics = 0
        if fit_id and case.scope != "none":
            for at in case.at:
                key = (fit_id, case.scope, at, case.perturbation, case.hypothetical, case.joint_parameter_limit)
                reused_diagnostics += key in diagnostic
                diagnostic.add(key)
        if case.repetition is not None and not case.warmup:
            numbered_repetitions += 1
        config = problem.config if problem is not None else configuration(case)
        record = {"configuration": asdict(case), "fit_id": fit_id, "training_fit_id": training_id,
            "planned_input_id": None if problem is None else digest_json(problem.inputs),
            "initial_parameters_sha256": None if fit_id is None else problem.fit_identity["initial_parameters_sha256"],
            "reused_fit": reused, "reused_diagnostics": reused_diagnostics,
            "fit_configuration": config.to_dict(),
            "coefficient_regularization": config.coefficient_regularization(),
            "anatomical_constraints": ({"status": "unsupported", "selection": None, "strengths": None,
                                          "reason": case.blocked_reason, "source": GNM_FITTING_REPORT}
                                        if case.blocked_reason
                                        else {"status": "disabled", "selection": [], "strengths": {}})}
        if case.experiment_f:
            condition = {key: value for key, value in record["configuration"].items()
                         if key not in ("label", "fit_options", "blocked_reason")}
            match_id = digest_json(condition)
            record["ablation_match_id"] = match_id
            if case.label in ablations[match_id]:
                raise ValueError(f"Duplicate Experiment F cell {case.label} for {match_id}")
            signature = None
            if problem is not None:
                matched_config = replace(config, identity_weight=0., expression_weight=0.)
                signature = digest_json(problem.fit_identity | {
                    "configuration": matched_config.to_dict(),
                    "coefficient_regularization": matched_config.coefficient_regularization(),
                })
            ablations[match_id][case.label] = signature
        manifest.append(record)
    for match_id, cells in ablations.items():
        if (set(cells) != set(EXPERIMENT_F_CELLS) or cells["F00"] is None or cells["F00"] != cells["F10"]
                or cells["F01"] is not None or cells["F11"] is not None):
            raise ValueError(f"Experiment F inputs, initialization or solver settings differ for {match_id}")
    counts = {"case_rows": len(manifest), "unique_planned_fits": len(unique),
              "deferred_held_out_fit_rows": sum(training is not None for _, _, training in plans),
              "equivalent_fit_rows": sum(item["reused_fit"] for item in manifest),
              "unique_planned_diagnostics": len(diagnostic),
              "reused_diagnostic_rows": sum(item["reused_diagnostics"] for item in manifest),
              "timing_repetitions": numbered_repetitions,
              "missing_requirements": [case.blocked_reason for case, _, _ in plans if case.blocked_reason]}
    return plans, {"format": _NATIVE_FORMAT, "source": provenance, "model_asset_sha256": model.metadata["asset_sha256"],
                   "counts": counts, "cases": manifest}


_NATIVE_FIT_FILES = ("result.json", "parameters.npz", "inputs.json", "measurements.npz", "performance.json")


def _persist_native_fit(output, model, problem, log):
    identity = problem.fit_identity
    identifier = digest_json(identity)
    destination = output / "fits" / identifier
    if destination.exists():
        verify_receipt(destination, identity, _NATIVE_FIT_FILES)
        return load_result(destination, model=model), identifier, True
    log(f"Fit {identifier[:12]}: {problem.case.representation}, {problem.case.views} views, seed {problem.case.seed}")
    profile = CaseMeasurements()
    profile.device = model.reference.device
    try:
        def iteration(item):
            log(f"  {item.stage} iteration {item.stage_iteration}, objective {item.losses.total:.8g}, "
                f"RMS {item.reprojection.rms_px:.8g} px, elapsed {item.elapsed_seconds:.3f}s")

        def trial(item):
            method = f" {item.step_kind}" if item.step_kind is not None else ""
            log(f"  trial {item.trial}, iteration {item.stage_iteration}, damping {item.damping:.8g}, "
                f"{item.reason}{method}, gain {item.acceptance_ratio}")

        result = fit_identity(model, problem.observations, problem.config, initial=problem.initialization,
            correspondences=problem.definition, progress=iteration, trial_progress=trial, profile=profile)
        actual_initial = {name: getattr(result.initial, name) for name in ARRAY_FIELDS}
        if (digest_arrays(actual_initial) != identity["initial_parameters_sha256"]
                or json_bytes([camera_to_record(camera) for camera in result.initial.cameras])
                != json_bytes(identity["initial_cameras"])):
            raise ValueError("The production fit initialized outside the declared computation identity")
        profile.start("fit_serialization")
        with publish_directory(destination, completion="receipt.json") as stage:
            _write_result(stage, result)
            data = prepare_observations(problem.observations, model.reference, problem.config, model=model,
                                        correspondences=problem.definition)
            arrays = native_input_arrays(problem.truth, problem.clean, data)
            if digest_arrays(arrays) != problem.inputs["input_arrays_sha256"]:
                raise ValueError("Effective native fit inputs changed during the calculation")
            np.savez_compressed(stage / "measurements.npz", **arrays)
            write_json(stage / "inputs.json", problem.inputs | {
                "correspondences": None if problem.definition is None else problem.definition.to_record(),
            })
            timing, memory = profile.finish()
            profile = None
            write_json(stage / "performance.json", {"seconds": timing, "memory": memory})
            publish_receipt(stage, identity, _NATIVE_FIT_FILES)
    finally:
        if profile is not None:
            profile.finish()
    log(f"  fit {result.status}, {timing['total_case_seconds']:.3f}s, CUDA allocated "
        f"{memory['cuda_peak_allocated_bytes']}, reserved {memory['cuda_peak_reserved_bytes']}")
    return result, identifier, False


def _native_spectrum_artifact(output, model, problem, fit, fit_id, at, log):
    identity = {"fit_id": fit_id, "scope": problem.case.scope, "at": at, "perturbation": problem.case.perturbation,
                "hypothetical": problem.case.hypothetical, "joint_parameter_limit": problem.case.joint_parameter_limit}
    identifier = digest_json(identity)
    path = output / "diagnostics" / identifier
    if path.exists():
        verify_receipt(path, identity, ("observability.json",))
        return {"status": "completed", "id": identifier, "reused": True}
    if ((at != "truth" and getattr(fit, at) is None) or not any(stage.active_groups for stage in fit.stages)):
        return {"status": "unavailable", "reason": fit.reason, "id": None}
    measurements = CaseMeasurements()
    measurements.device = model.reference.device
    operations = OperationTimings(model.reference.device)
    measurements.start(f"{at}_observability")
    try:
        truth = FitState.from_tensors(TensorState(
            identity=problem.truth.identity,
            expression=problem.truth.expressions,
            rotations=problem.truth.rotations,
            translation=problem.truth.translations,
            cameras=problem.truth.cameras,
        ))
        spectrum = native_observability(model, problem.observations, fit, at=at, scope=problem.case.scope,
            correspondences=problem.definition, truth=truth, perturbation=problem.case.perturbation,
            hypothetical=problem.case.hypothetical, joint_parameter_limit=problem.case.joint_parameter_limit,
            operations=operations, progress=lambda count, total, key: log(f"  {at} observation {count}/{total}: {key}"))
        timing, memory = measurements.finish()
        measurements = None
        payload = {"diagnostics": spectrum, "seconds": timing, "memory": memory, "operations": operations.record()}
        with publish_directory(path, completion="receipt.json") as stage:
            write_json(stage / "observability.json", payload)
            publish_receipt(stage, identity, ("observability.json",))
    finally:
        if measurements is not None:
            measurements.finish()
    log(f"  {at} diagnostics {timing['total_case_seconds']:.3f}s, CUDA allocated "
        f"{memory['cuda_peak_allocated_bytes']}, reserved {memory['cuda_peak_reserved_bytes']}")
    return {"status": "completed", "id": identifier, "reused": False}


def _native_evaluation_artifact(output, model, problem, fit, fit_id, definitions):
    refs = {name: definitions[name] for name in ("oracle620", "oracle2048")}
    visibility = problem.case.visibility == "fixed_surface" or problem.case.evaluate_visibility
    identity = {"fit_id": fit_id, "metrics_format": "personalab-native-recovery-metrics-v2", "visibility": visibility,
        "references": {key: digest_json(definition.to_record()) for key, definition in refs.items()}}
    identifier = digest_json(identity)
    path = output / "evaluation" / identifier
    if path.exists():
        verify_receipt(path, identity, ("metrics.json",))
        return {"status": "completed", "id": identifier, "reused": True}
    visibility_cache = {}
    metrics = {at: evaluate_native_state(model, problem.truth, fit, getattr(fit, at),
                problem.observations, problem.clean, correspondences=problem.definition,
                reference_definitions=refs, physical_visibility=visibility, visibility_cache=visibility_cache)
               for at in ("initial", "final")}
    for snapshot in metrics.values():
        if snapshot is not None:
            for observation in snapshot["observations"]:
                full = observation["full_mesh_reprojection"]
                if full["valid_count"] + full["excluded_count"] != model.head.num_vertices:
                    raise ValueError("Full-mesh evaluation did not enumerate the official vertex count")
    metrics["anatomical_validity"] = anatomical_validity_record(
        ground_truth=True, initial=fit.initial is not None, final=fit.final is not None,
    )
    with publish_directory(path, completion="receipt.json") as stage:
        write_json(stage / "metrics.json", metrics)
        publish_receipt(stage, identity, ("metrics.json",))
    return {"status": "completed", "id": identifier, "reused": False}


def _native_equivalence_artifact(output, model, problem, fit, fit_id):
    identity = {"fit_id": fit_id, "phase": "exact_jacobian_linearization"}
    identifier = digest_json(identity)
    path = output / "diagnostics" / identifier
    if path.exists():
        verify_receipt(path, identity, ("equivalence.json",))
        result = read_json(path / "equivalence.json")
        reused = True
    else:
        result = native_linearization_equivalence(model, problem.observations, fit, problem.definition)
        with publish_directory(path, completion="receipt.json") as stage:
            write_json(stage / "equivalence.json", result)
            publish_receipt(stage, identity, ("equivalence.json",))
        reused = False
    if not result["entrywise_jacobian_equivalent"]:
        raise ValueError(f"Exact differentiation equivalence check failed, see {path / 'equivalence.json'}")
    return {"status": "completed", "id": identifier, "reused": reused}


def _run_native_plan(args, model, plans, plan, definitions):
    output = args.output
    archive_status = None
    manifest = {"format": _NATIVE_FORMAT, "status": "running", "exit_code": None, "active": None,
                "archive": None, "source": plan["source"], "cases": []}
    for planned, (case, _, training) in zip(plan["cases"], plans, strict=True):
        stages = {"fit": {"status": "not_run"}, "evaluation": {"status": "not_run"}}
        if training is not None:
            stages["training"] = {"status": "not_run"}
        if case.scope != "none":
            stages.update({f"observability:{at}": {"status": "not_run"} for at in case.at})
        if case.warmup:
            stages["linearization_equivalence"] = {"status": "not_run"}
        manifest["cases"].append({"configuration": asdict(case), "status": "not_run", "stages": stages,
                                  "ablation_match_id": planned.get("ablation_match_id")})
    resume = args.native_action == "resume"
    with exclusive_study(output, resume=resume):
        plan_path = output / "plan.json"
        if resume:
            if json_bytes(read_json(plan_path)) != json_bytes(plan):
                raise ValueError("Resume requires the original configuration, source, model and measured inputs")
        else:
            write_json_atomic(plan_path, plan)
        attempt_dir = output / "attempts" / uuid.uuid4().hex
        attempt_dir.mkdir(parents=True)
        attempt_file = attempt_dir / "manifest.json"
        log_path = attempt_dir / "progress.log"

        def checkpoint():
            write_json_atomic(attempt_file, manifest)

        def log(message):
            stream_progress(log_path, message)

        def stage(index, name, function):
            row = manifest["cases"][index]
            row["stages"][name] = {"status": "running"}
            manifest["active"] = [index, name]
            checkpoint()
            start = perf_counter()
            log(f"  stage {name} starting")
            result = function()
            row["stages"][name] = result | {"elapsed_seconds": perf_counter() - start}
            manifest["active"] = None
            checkpoint()
            log(f"  stage {name} {result['status']} in {row['stages'][name]['elapsed_seconds']:.3f}s")
            return result

        def saved_fit(index, name, problem):
            cache = {}
            def run():
                fit, identifier, reused = _persist_native_fit(output, model, problem, log)
                cache.update(fit=fit, id=identifier)
                return {"status": "completed", "fit_status": fit.status, "fit_reason": fit.reason,
                        "id": identifier, "reused": reused}
            stage(index, name, run)
            return cache["fit"], cache["id"]

        checkpoint()
        log(json_bytes(plan["counts"]).decode("ascii"))
        try:
            with study_signals():
                for index, (case, problem, training) in enumerate(plans):
                    entry = manifest["cases"][index]
                    log(f"[{index + 1}/{len(plans)}] {case.label} | {case.representation} | "
                        f"seed {case.seed} | observations {case.views}")
                    if case.blocked_reason:
                        entry.update(status="blocked_missing_authority", reason=case.blocked_reason)
                        checkpoint()
                        log(f"  blocked: {case.blocked_reason}")
                        continue
                    entry["status"] = "running"
                    if training is not None:
                        result, training_id = saved_fit(index, "training", training)
                        if result.status != "converged":
                            entry.update(status="blocked_training_fit", reason=result.reason, training_fit_id=training_id)
                            checkpoint()
                            continue
                        frozen = model.tensor(result.final.identity)
                        problem = native_problem(model, case, problem.definition, problem.config, plan["source"],
                                                  frozen=frozen, training=training)
                        if set(result.observation_ids) & set(problem.inputs["ordered_ids"]):
                            raise ValueError("Held-out observations overlap training identifiers")
                    fit, identifier = saved_fit(index, "fit", problem)
                    entry.update(fit_id=identifier, fit_status=fit.status, fit_reason=fit.reason)
                    if training is not None and fit.final is not None:
                        if not np.array_equal(fit.initial.identity, fit.final.identity) or not np.array_equal(fit.final.identity, frozen.cpu().numpy()):
                            raise ValueError("Held-out fitting changed the recovered shared identity")
                        entry["frozen_identity_verified"] = True
                    if case.scope != "none":
                        for at in case.at:
                            stage(index, f"observability:{at}", lambda: _native_spectrum_artifact(
                                output, model, problem, fit, identifier, at, log))
                    if case.warmup:
                        stage(index, "linearization_equivalence", lambda: _native_equivalence_artifact(
                            output, model, problem, fit, identifier))
                    stage(index, "evaluation", lambda: _native_evaluation_artifact(
                        output, model, problem, fit, identifier, definitions))
                    entry["status"] = "fit_failed" if fit.status in FAILED_STATUSES else "completed"
                    checkpoint()
                if args.native_study == "smoke" and any(row.get("fit_status") != "converged" for row in manifest["cases"]):
                    manifest.update(status="smoke_failed", exit_code=1)
                elif any(row["ablation_match_id"] and row["status"] != "blocked_missing_authority"
                         and row.get("fit_status") != "converged" for row in manifest["cases"]):
                    manifest.update(status="ablation_failed", exit_code=1)
                elif any(row["status"] == "blocked_missing_authority" for row in manifest["cases"]):
                    manifest.update(status="completed_with_blocked_cases", exit_code=0)
                else:
                    manifest.update(status="completed", exit_code=0)
        except StudyInterrupted as error:
            if manifest["active"] is not None:
                index, name = manifest["active"]
                manifest["cases"][index]["stages"][name].update(status="interrupted", reason=str(error))
                manifest["cases"][index]["status"] = "interrupted"
            else:
                for item in manifest["cases"]:
                    if item["status"] == "running":
                        item["status"] = "interrupted"
            manifest.update(status="interrupted", exit_code=error.exit_code)
            log(f"Interrupted by {error}, preserved outputs in {output}")
            checkpoint()
        except (OSError, RuntimeError, ValueError, ArithmeticError, MemoryError) as error:
            if manifest["active"] is not None:
                index, name = manifest["active"]
                entry = manifest["cases"][index]
                entry["stages"][name].update(status="failed", reason=str(error))
                entry["status"] = "failed"
            manifest.update(status="failed", exit_code=1, error=f"{type(error).__name__}: {error}")
            log(manifest["error"])
        finally:
            # Publish the terminal benchmark status before archiving it. Packaging
            # is independent of convergence and must never erase the benchmark code.
            checkpoint()
            if args.native_archive:
                try:
                    with study_signals():
                        package_study(output, args.native_archive, extra_logs=args.native_validation_logs)
                    archive_status = {"status": "completed", "path": str(args.native_archive)}
                except (OSError, ValueError, StudyInterrupted) as failure:
                    archive_status = {"status": "failed", "reason": str(failure)}
                log(f"Archive status: {archive_status}")
            manifest["archive"] = archive_status
            checkpoint()
    return manifest["exit_code"]


def _native_gauge(model, destination, model_file):
    from ..coordinates import gnm_to_frontal_axes
    from ..camera import project

    state = native_subject(model, 42, 1)
    weak = native_subject(model, 42, 1, camera_model="weak-perspective")
    args = (model.head, state.identity, state.expressions[0], state.rotations[0], state.translations[0])
    delta = model.reference.new_tensor([0.012, -0.015, 0.019])
    pose = gnm_to_frontal_axes(model.head(*args[1:]))
    perspective = state.cameras[0]
    a = project(pose, perspective)
    scale_delta = project(1.25 * pose, replace(perspective, translation=1.25 * perspective.translation)) - a
    b = project(pose, weak.cameras[0])
    weak_scale = replace(weak.cameras[0], scale=weak.cameras[0].scale / 1.25)
    weak_delta = project(1.25 * pose, weak_scale) - b
    focal_shift = replace(perspective, focal_length=1.01 * perspective.focal_length,
                          translation=perspective.translation * delta.new_tensor([1., 1., 1.01]))
    focal_delta = project(pose, focal_shift) - a
    record = {"model": model.metadata, "device": str(model.reference.device), "dtype": str(model.reference.dtype),
              "perspective_global_scale_error_px": float(scale_delta.abs().max()),
              "weak_perspective_global_scale_error_px": float(weak_delta.abs().max()),
              "joint_focal_depth_perturbation_max_px": float(focal_delta.abs().max())}
    arrays = {}
    storage_dtypes = None
    for name, camera in (("perspective", perspective), ("weak-perspective", weak.cameras[0])):
        data = root_translation_probe(*args, delta, camera)
        numeric = {key: value.detach().cpu().numpy() for key, value in data.items() if key != "buffer_dtypes"}
        arrays.update({f"{name}_{key}": value for key, value in numeric.items()})
        discrepancy = np.linalg.norm(numeric["vertex_displacement_discrepancy_m"], axis=1)
        if storage_dtypes is None:
            with np.load(model_file, allow_pickle=False) as archive:
                storage_dtypes = {key: str(archive[key].dtype) for key in data["buffer_dtypes"]}
        record[name] = {"buffer_dtypes": data["buffer_dtypes"], "archive_dtypes": storage_dtypes,
            "skin_weight_sum_min": float(numeric["skin_weight_sums"].min()),
            "skin_weight_sum_max": float(numeric["skin_weight_sums"].max()),
            "max_vertex_discrepancy_m": float(discrepancy.max()),
            "rms_vertex_discrepancy_m": float(np.sqrt(np.mean(discrepancy**2))),
            "native_projection_difference_px": float(np.abs(numeric["native_compensated_discrepancy_px"]).max()),
            "pure_camera_difference_px": float(np.abs(numeric["camera_algebra_discrepancy_px"]).max()),
            "model_prediction_disagreement_px": float(np.abs(numeric["native_compensated_discrepancy_px"]
                                                              - numeric["predicted_compensated_discrepancy_px"]).max())}
    with publish_directory(destination, completion="gauge.json") as stage:
        np.savez_compressed(stage / "gauge.npz", **arrays)
        write_json(stage / "gauge.json", record)
    print(json_bytes(record).decode("ascii"), flush=True)


def _run_native(args):
    if args.native_action == "report":
        print(json.dumps(scalability_report.native_recovery_report(args.output), indent=2, allow_nan=False), flush=True)
        return 0
    if args.native_action == "package":
        if args.native_archive is None:
            raise ValueError("Packaging requires a new --native-archive file")
        with exclusive_study(args.output, resume=True), study_signals():
            package_study(args.output, args.native_archive, extra_logs=args.native_validation_logs)
        print(f"Created {args.native_archive}", flush=True)
        return 0
    if args.dtype != "float64" or args.model_file is None:
        raise ValueError("Native fitting requires explicit FP64 and the pinned --model-file")
    model = load_benchmark_model(args.model_file, dtype=args.dtype, device=args.device)
    if args.native_action == "gauge":
        _native_gauge(model, args.output, args.model_file)
        return 0
    if (args.native_study is None or args.native_revision is None or not args.native_revision.strip()
            or min(args.native_iterations, args.native_batch_size, args.native_differentiation_batch) < 1):
        raise ValueError("Native runs require a declared study and revision, and positive budgets")
    provenance = native_study_source(model, args.native_revision)
    cases = native_cases(args)
    if args.native_study == "scalability" or any(case.parent_views is not None and case.views >= 25 for case in cases):
        if not args.native_row_compression:
            raise ValueError("Select --native-row-compression for this declared large-view protocol")
    definitions = _native_definitions(model, cases, args.facepoints_release)
    plans, plan = _native_plan(model, cases, definitions, args, provenance)
    if args.native_action == "plan":
        with publish_directory(args.output, completion="plan.json") as stage:
            write_json(stage / "plan.json", plan)
        print(json.dumps(plan["counts"], indent=2, allow_nan=False), flush=True)
        return 0
    return _run_native_plan(args, model, plans, plan, definitions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="create a new study directory")
    parser.add_argument("--model-file")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--protocol", choices=("historical", "corrected-identity", "native-recovery"), default="historical")
    parser.add_argument("--native-action", choices=("plan", "run", "resume", "report", "package", "gauge"))
    parser.add_argument("--native-study", choices=_NATIVE_STUDIES)
    parser.add_argument("--native-cases", type=Path)
    parser.add_argument("--native-revision", help="verified caller-side source revision and patch digest")
    parser.add_argument("--native-iterations", type=int, default=150)
    parser.add_argument("--native-batch-size", type=int, default=2)
    parser.add_argument("--native-jacobian", choices=("rows", "columns"), default="columns")
    parser.add_argument("--native-differentiation-batch", type=int, default=32)
    parser.add_argument("--native-row-compression", action="store_true")
    parser.add_argument("--native-rank-aware", action="store_true",
                        help="use rank-aware FP64 convergence diagnostics and a safeguarded undamped data step")
    parser.add_argument("--native-rank-diagnostics-every-linearization", action="store_true",
                        help="explicitly factor every rank-aware linearization for investigation")
    parser.add_argument("--native-rank-rtol", type=float,
                        help="explicit relative solver rank cutoff for --native-rank-aware")
    parser.add_argument("--native-repetitions", type=int)
    parser.add_argument("--native-archive", type=Path)
    parser.add_argument("--native-validation-logs", type=Path)
    parser.add_argument("--facepoints-release", type=Path)
    parser.add_argument("--experiments", choices=tuple("ABCDEFGH"), nargs="+")
    parser.add_argument("--identity-studies", choices=IDENTITY_STUDIES + (
        CAMERA_STUDY, CALIBRATION_STUDY, FOCAL_STUDY, CONVERGENCE_STUDY, SCALABILITY_STUDY,
    ), nargs="+")
    parser.add_argument("--noise-levels", type=float, nargs="+", metavar="PX")
    parser.add_argument("--identity-weights", type=float, nargs="+")
    parser.add_argument("--expression-weights", type=float, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43, 44))
    parser.add_argument("--adam-iterations", type=int, nargs=3)
    parser.add_argument("--lm-iterations", type=int, nargs=3, metavar=("POSE", "IDENTITY", "JOINT"))
    parser.add_argument("--camera-study-budgets", type=int, nargs=2, metavar=("SHORT", "LONG"),
                        help="explicit joint LM budgets for camera-calibration (60 100)")
    parser.add_argument("--focal-study-budget", type=int, metavar="JOINT",
                        help="explicit accepted joint LM update budget for focal-estimation (1–100)")
    parser.add_argument("--v51-report", type=Path, help="V5.1 camera-calibration report for matched focal controls")
    parser.add_argument("--focal-strategies", nargs="+", choices=tuple(focal_convergence.STRATEGIES),
                        help="explicit schedules for focal-convergence (default: all three)")
    parser.add_argument("--v52-report", type=Path, help="archived V5.2 focal-estimation report for matched J100 comparisons")
    parser.add_argument("--scaling-full", action="store_true")
    parser.add_argument("--scalability-counts", type=int, nargs="+", metavar="N")
    parser.add_argument("--scalability-batch-size", type=int, metavar="N")
    parser.add_argument("--scalability-fp64-qr", action="store_true",
                        help="native FP64 geometry, observations, parameters and batched square-root QR")
    parser.add_argument("--scalability-precision-forward", action="store_true",
                        help="Explicit experimental compensated GNM forward and native camera coordinates")
    parser.add_argument("--scalability-primary-only", action="store_true", help="Explicit pilot without the batching sweep")
    parser.add_argument("--scalability-profile-kernels", action="store_true", help="Profile a separate CUDA linearization after the pilot")
    references = parser.add_mutually_exclusive_group()
    references.add_argument("--scalability-datasets-in", type=Path, metavar="DIR")
    references.add_argument("--scalability-datasets-out", type=Path, metavar="DIR")
    parser.add_argument("--spectra", action="store_true",
                        help="initial spectra for A–C or both states in corrected studies")
    parser.add_argument("--historical-report", type=Path, help="the original count-study-v2.json")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (args.native_rank_aware or args.native_rank_rtol is not None
            or args.native_rank_diagnostics_every_linearization) and (
            args.protocol != "native-recovery" or args.native_action not in ("plan", "run", "resume")):
        parser.error("Native rank-aware options apply to native-recovery plan, run and resume")
    if (args.native_rank_rtol is not None or args.native_rank_diagnostics_every_linearization) and not args.native_rank_aware:
        parser.error("Native rank diagnostics and cutoff options require --native-rank-aware")
    if args.worker:
        job = read_json(args.worker)
        if job.get(SCALABILITY_STUDY):
            return focal_scalability.run_worker(job, fit_identity, _score_scalability_fit)
        write_json(Path(job["result"]), _run_job(job))
        return 0
    if args.output is None:
        parser.error("--output is required")
    if args.protocol == "native-recovery":
        if args.native_action is None:
            parser.error("--protocol native-recovery requires an explicit --native-action")
        try:
            with study_signals():
                return _run_native(args)
        except StudyInterrupted as error:
            print(f"Interrupted by {error}", file=sys.stderr, flush=True)
            return error.exit_code
        except (OSError, RuntimeError, ValueError, ArithmeticError) as error:
            parser.exit(1, f"{parser.prog}: {error}\n")
    if args.native_action is not None:
        parser.error("--native-action requires --protocol native-recovery")
    if SCALABILITY_STUDY in (args.identity_studies or ()):
        return _run_scalability(args, parser)
    if args.scalability_primary_only or args.scalability_profile_kernels or args.scalability_precision_forward or args.scalability_fp64_qr or any(getattr(args, name) is not None for name in (
        "scalability_counts", "scalability_batch_size", "scalability_datasets_in", "scalability_datasets_out",
    )):
        parser.error("scalability options require the corrected-identity focal-scalability study")
    if args.model_file is None or not Path(args.model_file).is_file():
        parser.error("--model-file must identify the existing pinned GNM asset")
    corrected = args.protocol == "corrected-identity"
    calibration = CALIBRATION_STUDY in (args.identity_studies or ())
    focal = FOCAL_STUDY in (args.identity_studies or ())
    convergence = CONVERGENCE_STUDY in (args.identity_studies or ())
    if (args.focal_strategies is not None or args.v52_report is not None) and not (corrected and convergence):
        parser.error("--focal-strategies and --v52-report require the corrected-identity focal-convergence study")
    if corrected and convergence:
        if args.identity_studies != [CONVERGENCE_STUDY]:
            parser.error("select focal-convergence as the only identity study")
        if args.lm_iterations is not None:
            parser.error("focal-convergence uses the budgets defined by its explicit strategies")
        if args.device != "cpu" or set(args.seeds) != set(focal_estimation.SEEDS):
            parser.error("focal-convergence requires CPU and seeds 42 43 44")
        args.focal_strategies = args.focal_strategies or tuple(focal_convergence.STRATEGIES)
        if len(set(args.focal_strategies)) != len(args.focal_strategies):
            parser.error("select each focal-convergence strategy once")
        if args.v52_report is not None and "J100" not in args.focal_strategies:
            parser.error("--v52-report requires the J100 strategy")
    if (args.focal_study_budget is not None or args.v51_report is not None) and not (corrected and focal):
        parser.error("--focal-study-budget and --v51-report require the corrected-identity focal-estimation study")
    if corrected and focal:
        if args.identity_studies != [FOCAL_STUDY]:
            parser.error("select focal-estimation as the only identity study")
        if args.focal_study_budget is None or not 1 <= args.focal_study_budget <= 100:
            parser.error("focal-estimation requires --focal-study-budget between 1 and 100")
        if args.lm_iterations is not None:
            parser.error("focal-estimation takes its joint budget from --focal-study-budget exclusively")
        if args.device != "cpu" or set(args.seeds) != set(focal_estimation.SEEDS):
            parser.error("focal-estimation requires CPU and seeds 42 43 44")
    if args.camera_study_budgets is not None and not (corrected and calibration):
        parser.error("--camera-study-budgets requires the corrected-identity camera-calibration study")
    if corrected and calibration:
        if args.identity_studies != [CALIBRATION_STUDY]:
            parser.error("select camera-calibration as the only identity study")
        if tuple(args.camera_study_budgets or ()) != camera_calibration.BUDGETS:
            parser.error("camera-calibration requires --camera-study-budgets 60 100")
        if args.lm_iterations is not None:
            parser.error("camera-calibration takes its joint budgets from --camera-study-budgets exclusively")
        if args.device != "cpu" or set(args.seeds) != set(camera_calibration.SEEDS):
            parser.error("camera-calibration requires CPU and seeds 42 43 44")
    if corrected and args.adam_iterations is not None:
        parser.error("--adam-iterations requires the historical protocol")
    args.adam_iterations = args.adam_iterations or (30, 70, 900)
    if args.lm_iterations is None:
        args.lm_iterations = (0, 0, 30) if corrected else (10, 12, 30)
    if corrected and any(args.lm_iterations[:2]):
        parser.error("corrected identity recovery uses a joint stage, requiring --lm-iterations 0 0 JOINT")
    if any(min(counts) < 0 or not counts[-1] for counts in (args.adam_iterations, args.lm_iterations)):
        parser.error("stage budgets must be nonnegative with a positive joint budget")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**64 for seed in args.seeds):
        parser.error("study seeds must be unique unsigned 64-bit integers")
    if corrected:
        if args.experiments is not None or args.historical_report is not None or args.scaling_full:
            parser.error("historical experiment options require the historical protocol")
        if args.dtype != "float64":
            parser.error("corrected identity recovery requires float64")
        args.identity_studies = args.identity_studies or IDENTITY_STUDIES
        if len(set(args.identity_studies)) != len(args.identity_studies):
            parser.error("select each identity study once")
        if CAMERA_STUDY in args.identity_studies and args.lm_iterations[-1] > 30:
            parser.error(f"{CAMERA_STUDY} allows at most 30 joint LM iterations")
        if len(args.seeds) < 2 and set(args.identity_studies) & {"count", "robustness"}:
            parser.error("corrected count and robustness studies require multiple seeds")
        if "robustness" in args.identity_studies:
            args.noise_levels = args.noise_levels or (0.5, 2.0)
            args.identity_weights = args.identity_weights or (0.0, 1e-6)
            args.expression_weights = args.expression_weights or (0.0, 2e-6, 2e-5)
            for name, values in (
                ("noise levels", args.noise_levels), ("identity weights", args.identity_weights),
                ("expression weights", args.expression_weights),
            ):
                if len(set(values)) != len(values) or len(values) < 2 or any(
                    not np.isfinite(value) or value < 0 for value in values
                ):
                    parser.error(f"robustness {name} require multiple distinct nonnegative finite values")
            if 0 in args.noise_levels or 0 not in args.identity_weights or 0 not in args.expression_weights:
                parser.error("robustness requires positive noise levels and zero baselines for both weights")
    elif args.identity_studies is not None:
        parser.error("--identity-studies requires --protocol corrected-identity")
    if not (corrected and "robustness" in args.identity_studies) and any(
        values is not None for values in (args.noise_levels, args.identity_weights, args.expression_weights)
    ):
        parser.error("noise and weight sweep options require the corrected robustness study")
    args.experiments = args.experiments or tuple("ABCDEFGH")
    if not corrected and set(args.experiments) & {"E", "F"} and (len(args.seeds) < 2 or 42 not in args.seeds):
        parser.error("count studies require seed 42 and at least one additional identity seed")
    args.output = args.output.resolve()
    reference = _reference_results(args.historical_report)
    v51 = None
    if args.v51_report is not None:
        v51 = read_json(args.v51_report)
        if not isinstance(v51, dict) or v51.get("requested_identity_studies") != [CALIBRATION_STUDY] or not isinstance(
            v51.get("cases"), list
        ):
            parser.error("--v51-report requires a detailed V5.1 camera-calibration report")
    v52 = None
    if args.v52_report is not None:
        v52 = read_json(args.v52_report)
        if (not isinstance(v52, dict) or v52.get("requested_identity_studies") != [FOCAL_STUDY]
                or v52.get("focal_study_budget") != 100 or not isinstance(v52.get("cases"), list)
                or not all(isinstance(case, dict) and isinstance(case.get(FOCAL_STUDY), dict)
                           and {"seed", "condition"} <= case[FOCAL_STUDY].keys() for case in v52["cases"])):
            parser.error("--v52-report requires a detailed V5.2 focal-estimation report with a 100-update budget")
        keys = [(case[FOCAL_STUDY]["seed"], case[FOCAL_STUDY]["condition"]) for case in v52["cases"]]
        if len(keys) != len(set(keys)):
            parser.error("--v52-report contains duplicate V5.2 cases")
    args.output.mkdir(parents=True, exist_ok=False)
    jobs_path = args.output / "cases"
    jobs_path.mkdir()
    report = {
        "schema_version": 2, "reference_seed_42_scenario_c_source_id": REFERENCE_ID,
        "protocol": args.protocol, "requested_experiments": () if corrected else args.experiments,
        "device": args.device, "dtype": args.dtype, "metric_units": METRIC_UNITS,
        "seeds": args.seeds, "adam_iterations": args.adam_iterations, "lm_iterations": args.lm_iterations,
        "cases": [],
    }
    if corrected:
        report["requested_identity_studies"] = args.identity_studies
        if "robustness" in args.identity_studies:
            report["robustness_grid"] = {
                "gaussian_noise_px": args.noise_levels, "identity_weights": args.identity_weights,
                "expression_weights": args.expression_weights,
            }
    if calibration:
        report.update(adam_iterations=None, lm_iterations=None, camera_study_budgets=args.camera_study_budgets)
    if focal:
        report.update(adam_iterations=None, lm_iterations=None, focal_study_budget=args.focal_study_budget)
    if convergence:
        report.update(
            adam_iterations=None, lm_iterations=None, focal_strategies=args.focal_strategies,
            strategy_schedules={key: dict(zip(focal_convergence.STAGE_NAMES, budget, strict=True))
                                for key, budget in focal_convergence.STRATEGIES.items()},
        )
    report_path = args.output / "report.json"
    summary_path = args.output / "summary.json"
    failed = False
    for job in (_corrected_jobs(args) if corrected else _jobs(args)):
        path = jobs_path / (job["case"] + ".json")
        job["result"] = str(jobs_path / (job["case"] + ".result.json"))
        write_json(path, job)
        print(f"Running {job['case']}", flush=True)
        worker_options = {"stderr": subprocess.PIPE, "text": True} if calibration or focal or convergence else {}
        process = subprocess.run([sys.executable, "-m", __spec__.name, "--worker", str(path)],
                                 check=False, **worker_options)
        if process.returncode:
            failed = True
            result = {"case": job["case"], "experiment": job["experiment"], "status": "worker_failed",
                      "return_code": process.returncode}
            if focal or convergence:
                study = CONVERGENCE_STUDY if convergence else FOCAL_STUDY
                reason = f"Fitting worker exited with status {process.returncode}"
                if process.stderr.strip():
                    reason = f"{reason}: {process.stderr.strip().splitlines()[-1]}"
                result.update(job["expected_dataset"], dataset_verified=False, config=job["config"],
                              reason=reason, execution_status="failed", converged=None, final=None,
                              reference_targets=_judge_targets(None), worker_stderr=process.stderr,
                              observability_status={at: {"status": "unavailable", "reason": reason}
                                                    for at in ("initial", "final")} if args.spectra else {})
                result[study] = job[study]
            if CAMERA_STUDY in job or CALIBRATION_STUDY in job:
                study = CALIBRATION_STUDY if calibration else CAMERA_STUDY
                reason = f"Fitting worker exited with status {process.returncode}"
                if calibration and process.stderr.strip():
                    reason = f"{reason}: {process.stderr.strip().splitlines()[-1]}"
                result.update({
                    study: job[study], "reason": reason,
                    "execution_status": "failed", "converged": None, "final": None,
                    "representability_status": "unavailable",
                    "observability_status": {
                        at: {"status": "unavailable", "reason": reason} for at in ("initial", "final")
                    } if job["spectra"] else {},
                })
                if calibration:
                    result.update(job["expected_dataset"], dataset_verified=False, config=job["config"],
                                  worker_stderr=process.stderr, reference_targets=_judge_targets(None))
        else:
            result = read_json(Path(job["result"]))
            if result["experiment"] == "E" and result["generation"]["scenario"] == "C" and result["seed"] == 42:
                _compare_reference(result, reference.get(result["observations"]))
            if CAMERA_STUDY in result or CALIBRATION_STUDY in result:
                if (
                    result["execution_status"] == "failed"
                    or result["representability_status"] == "unexpected_incompatibility"
                    or result["optimization"]["final_gradient"]["status"] == "failed"
                    or any(item["status"] == "failed" for item in result["observability_status"].values())
                    or (result.get("historical_comparison") or {}).get("matches_source_dataset_id") is False
                    or (calibration and not result["focal_calibration_check"]["matches_expected"])
                    or (result["final"] is not None and (
                        not result["final"]["fixed_identity_preserved"]
                        or not result["identity_error_floor"]["decomposition"]["valid"]
                    ))
                ):
                    failed = True
            elif FOCAL_STUDY in result or CONVERGENCE_STUDY in result:
                failed |= (
                    result["execution_status"] == "failed"
                    or not result["compatibility"]["matches_experimental_design"]
                    or result["optimization"]["final_gradient"]["status"] == "failed"
                    or any(item["status"] == "failed" for item in result["observability_status"].values())
                )
                if convergence:
                    transition = result["stage_transition"] or {}
                    calibration_diagnostics = result.get("calibration_diagnostics") or {}
                    failed |= (
                        transition.get("status") in ("discontinuous", "unavailable")
                        or calibration_diagnostics.get("status") == "failed"
                        or calibration_diagnostics.get("identity_frozen") is False
                        or calibration_diagnostics.get("expression_frozen") is False
                    )
            elif corrected and (
                result["status"] in FAILED_STATUSES or not result["compatibility"]["fully_representable"]
                or (result.get("held_out") or {}).get("status") in FAILED_STATUSES
            ):
                failed = True
        report["cases"].append(result)
        report["count_study"] = _summarize_counts(report["cases"], corrected=corrected)
        if calibration:
            summary = camera_calibration.summarize(report["cases"])
            report.update({key: summary[key] for key in (
                "comparisons", "optimization_prefix_tolerances", "historical_comparison",
            )})
            failed |= any(
                pair["status"] != "matched" or (pair["optimization_prefix"] or {}).get("status") == "discrepant"
                for comparison in summary["comparisons"] for pair in comparison["pairs"]
            )
        if focal:
            summary = focal_estimation.summarize(report["cases"], v51)
            report.update({key: summary[key] for key in ("comparisons", "aggregates", "historical_comparison")})
        temporary = report_path.with_suffix(".tmp")
        write_json(temporary, report)
        temporary.replace(report_path)
        if calibration or focal or CAMERA_STUDY in result:
            temporary = summary_path.with_suffix(".tmp")
            write_json(temporary, summary if calibration or focal else summarize_camera_study(report["cases"]))
            temporary.replace(summary_path)
    if convergence:
        summary = focal_convergence.summarize(report["cases"], args.focal_strategies, v52)
        for key in ("comparisons", "aggregates", "historical_comparison", "optimization_prefix_tolerances"):
            report[key] = summary[key]
        failed |= any(
            pair["common_prefix"] is None or pair["common_prefix"]["status"] != "matched"
            for pair in summary["comparisons"]["budget_isolation"]
        )
        for path, content in ((report_path, report), (summary_path, summary)):
            temporary = path.with_suffix(".tmp")
            write_json(temporary, content)
            temporary.replace(path)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
