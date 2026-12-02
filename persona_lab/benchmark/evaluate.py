"""Evaluate independently supplied identity and optional observation predictions."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from gnm.shape import gnm_utils
import numpy as np

from ..camera import PerspectiveCamera
from .configuration import torch_options
from .dataset import camera_from_record, camera_to_record, load_dataset
from .metrics import (
    METRIC_UNITS, grouped_coefficient_errors, neutral_geometry_errors, pool_coefficient_errors,
    reprojection_errors, rotation_errors_deg, summarize_pixels, translation_error,
)
from .model import load_benchmark_model, project_dfl
from .predictions import read_predictions
from .storage import publish_directory, write_json


MODES = ("identity-only", "conditional", "known-camera", "complete", "projected")
_REFERENCES = {"clean": "clean", "observed": "observed"}
_NOT_PROVIDED = {"status": "not_provided"}


def _validate_mode(prediction, mode, subject):
    if mode in ("identity-only", "conditional"):
        if prediction.observations:
            raise ValueError(f"{mode} requires identity-only predictions for {subject}")
        return
    if not prediction.observations:
        raise ValueError(f"{mode} requires every observation prediction for {subject}")
    for key, item in prediction.observations.items():
        if mode == "projected":
            if item.projected is None:
                raise ValueError(f"Missing externally projected landmarks for {key}")
        else:
            if item.expression is None or item.rotations is None or item.translation is None:
                raise ValueError(f"Missing expression or pose prediction for {key}")
            if (item.camera is not None) != (mode == "complete"):
                raise ValueError(f"Explicit camera predictions are required only in complete mode: {key}")
            if item.projected is not None:
                raise ValueError(f"Externally projected landmarks require projected mode: {key}")


def _camera_errors(estimate, truth, *, shared_root=None):
    a, b = camera_to_record(estimate), camera_to_record(truth)
    if a["type"] != b["type"] or a["image_size"] != b["image_size"]:
        raise ValueError("Camera predictions must share model and raster size")
    error = {
        "status": "evaluated", "model": a["type"],
        "rotation_deg": float(rotation_errors_deg(a["rotation"], b["rotation"])),
    }
    perspective = isinstance(truth, PerspectiveCamera)
    mismatches = []
    if shared_root is not None:
        fixed = ("rotation", "focal_length", "principal_point") if perspective else ("rotation",)
        mismatches = [name for name in fixed if a[name] != b[name]]
        if not shared_root:
            mismatches.append("root_translation")
        error["fixed_parameters"] = fixed
        error["translation_comparability"] = {
            "status": "not_comparable" if mismatches else "comparable",
            "mismatched_fields": mismatches,
        }
        if mismatches:
            error["status"] = "partially_evaluated"
    translation = None if mismatches else translation_error(a["translation"], b["translation"])
    if perspective:
        error.update(
            translation_l2_m=translation,
            focal_length_abs_px=np.abs(np.array(a["focal_length"]) - b["focal_length"]).tolist(),
            principal_point_abs_px=np.abs(np.array(a["principal_point"]) - b["principal_point"]).tolist(),
        )
    else:
        error.update(
            image_translation_l2_px=translation,
            scale_abs_px_per_m=abs(a["scale"] - b["scale"]),
        )
    return error


def _pose_errors(item, truth, index, joint_names):
    if item.rotations is None:
        return dict(_NOT_PROVIDED)
    angles = rotation_errors_deg(item.rotations, truth["rotations"][index])
    return {
        "status": "evaluated",
        "joint_rotation_deg": dict(zip(joint_names, angles.tolist(), strict=True)),
        "root_translation_l2_m": translation_error(item.translation, truth["translation"][index]),
    }


def _score_observation(model, dataset, truth, index, identity, prediction, mode, *,
                       compare_camera_gauges=False, trainable_expression=None):
    item = truth.observations[index]
    key = item["id"]
    arrays = truth.arrays
    dtype, device = model.reference.dtype, model.reference.device
    fixed_camera = camera_from_record(item["camera"], dtype=dtype, device=device)
    estimate = prediction.observations.get(key)
    camera_recovery = dict(_NOT_PROVIDED)
    if mode == "conditional":
        expression, rotations, translation = (
            arrays[name][index] for name in ("expression", "rotations", "translation")
        )
        camera = fixed_camera
        camera_recovery = {"status": "fixed_known"}
    else:
        expression, rotations, translation = estimate.expression, estimate.rotations, estimate.translation
        camera = fixed_camera
        if estimate.camera is not None:
            camera = camera_from_record(camera_to_record(estimate.camera), dtype=dtype, device=device)
            shared_root = (
                np.array_equal(translation, arrays["translation"][index]) if compare_camera_gauges else None
            )
            camera_recovery = _camera_errors(camera, fixed_camera, shared_root=shared_root)
        elif mode == "known-camera":
            camera_recovery = {"status": "fixed_known"}
    if mode == "projected":
        projected = estimate.projected
    else:
        points = model.landmarks(identity, expression, rotations, translation)
        projected = project_dfl(points, camera, dataset.correspondences).cpu().numpy()
    expression_recovery = dict(_NOT_PROVIDED)
    pose_recovery = dict(_NOT_PROVIDED)
    if estimate is not None:
        pose_recovery = _pose_errors(estimate, arrays, index, model.metadata["joint_names"])
        if estimate.expression is not None:
            groups = grouped_coefficient_errors(
                estimate.expression, arrays["expression"][index], model.metadata["expression_names"],
                trainable=trainable_expression,
            )
            expression_recovery = {"status": "evaluated"} | groups["global"] | groups
    valid = arrays["validity"][index]
    return {
        "id": key, "view": item["view"], "expression_preset": item["expression"],
        "noise_profile": item["noise_profile"],
        "expression_recovery": expression_recovery, "pose_recovery": pose_recovery,
        "camera_recovery": camera_recovery,
        "missing_count": int(arrays["missing"][index].sum()),
        "occluded_count": int(arrays["occluded"][index].sum()),
        "outlier_count": int(arrays["outliers"][index].sum()),
        "reprojection": {
            kind: reprojection_errors(projected, arrays[field][index], valid)
            for kind, field in _REFERENCES.items()
        },
    }


def _pool_reprojection(observations):
    result = {}
    for kind in _REFERENCES:
        metrics = [item["reprojection"][kind] for item in observations]
        values = [value for metric in metrics for value in metric["per_landmark_px"] if value is not None]
        total = sum(metric["valid_count"] + metric["excluded_count"] for metric in metrics)
        result[kind] = summarize_pixels(np.asarray(values, dtype=np.float64), total)
    return result


def _pool_expression(observations):
    scored = [item["expression_recovery"] for item in observations
              if item["expression_recovery"]["status"] == "evaluated"]
    return {
        key: pool_coefficient_errors(item[key] for item in scored)
        for key in ("global", "trainable", "fixed") if scored and key in scored[0]
    }


def _pool_reconstruction(records):
    identities = [record["identity"] for record in records]
    geometry = [record["neutral_geometry"] for record in records]
    # Both vector lengths and mesh vertex counts are constant across a dataset.
    return {
        "identity": pool_coefficient_errors(identities),
        "identity_groups": {
            name: pool_coefficient_errors(record["identity_groups"][name] for record in records)
            for name in records[0]["identity_groups"]
        },
        "neutral_geometry": {
            "mean_m": float(np.mean([item["mean_m"] for item in geometry])),
            "rms_m": float(np.sqrt(np.mean([item["rms_m"] ** 2 for item in geometry]))),
            "max_m": max(item["max_m"] for item in geometry),
            "vertex_count": sum(item["vertex_count"] for item in geometry),
        },
    }


def evaluate_predictions(dataset, predictions, *, mode, model_file=None, device="cpu", subject_ids=None):
    """Return a strict machine-readable report for an external prediction directory."""
    if mode not in MODES:
        raise ValueError(f"Evaluation mode must be one of {', '.join(MODES)}")
    all_subjects = dataset.subject_ids
    selected = all_subjects if subject_ids is None else tuple(subject_ids)
    if not selected or len(set(selected)) != len(selected) or any(key not in all_subjects for key in selected):
        raise ValueError("Select known subjects by unique identifier")
    incoming = read_predictions(predictions, dataset)
    if missing := [key for key in selected if key not in incoming]:
        raise ValueError(f"Missing required prediction subjects: {', '.join(missing)}")
    for key in selected:
        _validate_mode(incoming[key], mode, key)
    dtype, device = torch_options(dataset.config.dtype, device)
    model = load_benchmark_model(model_file, dtype=dtype, device=device)
    if model.metadata != dataset.model_metadata or not np.array_equal(model.triangles, dataset.triangles):
        raise ValueError("Active model, parameter ordering, topology or landmarks differ from the benchmark")
    records = []
    pooled = []
    identity_regions = gnm_utils.identity_regions_indices(model.head)
    for key in selected:
        truth = dataset.ground_truth(key)
        prediction = incoming[key]
        observations = []
        if mode != "identity-only":
            observations = [
                _score_observation(model, dataset, truth, index, prediction.identity, prediction, mode)
                for index in range(len(truth.observations))
            ]
            pooled.extend(observations)
        identity = grouped_coefficient_errors(
            prediction.identity, truth.arrays["identity"], model.metadata["identity_names"],
            regions=identity_regions,
        )
        record = {
            "id": key, "observation_count": len(truth.observations),
            "identity": identity["global"], "identity_groups": identity,
            **neutral_geometry_errors(model, prediction.identity, truth.arrays["neutral_vertices"]),
            "expression_recovery": _pool_expression(observations),
            "reprojection": _pool_reprojection(observations) if observations else None,
            "observations": observations,
        }
        if mode == "identity-only":
            record["parameter_recovery"] = {
                name: dict(_NOT_PROVIDED) for name in ("expression", "pose", "camera")
            }
        records.append(record)
    profiles = dict.fromkeys(item["noise_profile"] for item in pooled)
    return {
        "schema_version": 1, "dataset_id": dataset.dataset_id, "scenario": dataset.config.scenario,
        "source_dataset_id": dataset.source_dataset_id, "evaluation_dataset_id": dataset.dataset_id,
        "model_asset_sha256": model.metadata["asset_sha256"],
        "mode": mode, "dtype": dataset.config.dtype, "evaluation_device": str(model.reference.device),
        "metric_units": METRIC_UNITS, "geometry_aligned": False,
        "omitted_subject_ids": [key for key in all_subjects if key not in selected],
        "subjects": records, "subject_count": len(records), "scored_observation_count": len(pooled),
        "aggregate": _pool_reconstruction(records) | {
            "expression_recovery": _pool_expression(pooled),
            "reprojection": _pool_reprojection(pooled) if pooled else None,
            "reprojection_by_noise_profile": {
                name: _pool_reprojection([item for item in pooled if item["noise_profile"] == name])
                for name in profiles
            },
            **{name: sum(item[name] for item in pooled) for name in (
                "missing_count", "occluded_count", "outlier_count",
            )},
        },
    }


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--model-file", type=Path)
    parser.add_argument("--subject", action="append", help="evaluate only selected subject IDs; repeatable")
    parser.add_argument("--observation-id", action="append",
                        help="evaluate an ordered subset of one subject; repeatable")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    try:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"Output already exists: {args.output}")
        dataset = load_dataset(args.ground_truth)
        if args.observation_id:
            if args.subject is None or len(args.subject) != 1:
                raise ValueError("--observation-id requires exactly one --subject")
            dataset = dataset.select_observations(args.subject[0], args.observation_id)
        report = evaluate_predictions(
            dataset, args.predictions, mode=args.mode,
            model_file=args.model_file, device=args.device, subject_ids=args.subject,
        )
        with publish_directory(args.output, completion="report.json") as stage:
            write_json(stage / "report.json", report)
    except (ArithmeticError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    aggregate = report["aggregate"]
    identity = aggregate["identity"]["rmse"]
    neutral = aggregate["neutral_geometry"]["rms_m"]
    print(
        f"Scenario {report['scenario']} ({args.mode}), {report['subject_count']} subjects: "
        f"identity RMSE {identity:.6g}, neutral vertex RMS {neutral:.6g} m"
    )
    if reprojection := aggregate["reprojection"]:
        for reference, metrics in reprojection.items():
            error = metrics["rms_px"]
            print(f"{reference} reprojection RMS: "
                  + (f"{error:.6g} px ({metrics['valid_count']} points)" if error is not None else "unavailable"))
    print(f"Report written to {args.output / 'report.json'}")


if __name__ == "__main__":
    main()



def _valid_pixel_pairs(points, camera):
    """Project finite positive-depth locations and explicitly mark nonprojectable slots."""
    import torch
    from ..camera import project, world_to_camera
    from ..coordinates import gnm_to_frontal_axes

    axes = gnm_to_frontal_axes(points)
    good = torch.ones(len(points), dtype=torch.bool, device=points.device)
    if isinstance(camera, PerspectiveCamera):
        good = world_to_camera(axes, camera.rotation, camera.translation)[:, 2] > 0
    result = points.new_zeros((len(points), 2))
    if bool(good.any()):
        result[good] = project(axes[good], camera)
    return result, good


def evaluate_native_state(model, truth, fit, snapshot, observations, clean, *,
                          correspondences, reference_definitions, physical_visibility=False, visibility_cache=None):
    """Score actual training targets, independent oracle locations and every native vertex."""
    import torch
    from ..coordinates import gnm_to_frontal_axes
    from ..fitting.observations import prepare_observations
    from ..fitting.parameters import copy_camera
    from ..fitting.results import anatomical_validity_record
    from ..geometry_visibility import surface_visibility
    from ..gnm_geometry import load_sparse_landmarks
    from .metrics import native_coefficient_errors, native_vertex_errors, projection_summary

    if snapshot is None:
        return None
    visibility_cache = {} if visibility_cache is None else visibility_cache
    data = prepare_observations(observations, model.reference, fit.config, model=model,
                                correspondences=correspondences)
    if fit.observation_ids != data.ids or tuple(x.observation_id for x in clean) != data.ids:
        raise ValueError("Metric observation identifiers or ordering differ from the fit")
    support = model.reference.new_zeros((model.head.num_vertices,), dtype=torch.bool)
    if data.surface is None:
        sparse = load_sparse_landmarks(model.head)
        indices = torch.as_tensor(sparse.indices, device=support.device, dtype=torch.long)
        weights = model.tensor(sparse.weights)
        def training_points(mesh):
            return (mesh[indices] * weights[..., None]).sum(dim=-2)
    else:
        indices = torch.as_tensor(data.surface.indices, device=support.device, dtype=torch.long)
        weights = model.tensor(data.surface.weights)
        training_points = data.surface.evaluate
    active_rows = data.gnm_indices[data.eligible].unique()
    support[indices[active_rows][weights[active_rows] > 0]] = True
    references = {name: definition.bind(model) for name, definition in reference_definitions.items()}
    ref_overlap = {}
    for name, bound in references.items():
        index = torch.as_tensor(bound.indices, device=support.device)
        active = torch.as_tensor(bound.weights > 0, device=support.device)
        ref_overlap[name] = int((support[index] & active).any(dim=1).sum())

    def cpu(tensor):
        return tensor.detach().cpu().numpy()
    def summary(x, y, mask):
        return projection_summary(cpu(x), cpu(y), cpu(mask))
    head = model.head
    identity = model.tensor(snapshot.identity)
    expression = model.tensor(snapshot.expression)
    rotations = model.tensor(snapshot.rotations)
    translation = model.tensor(snapshot.translation)
    rest = torch.zeros_like(rotations[0])
    origin = torch.zeros_like(translation[0])
    by_view = []
    with torch.no_grad(), torch.autocast(model.reference.device.type, enabled=False):
        neutral = native_vertex_errors(model, model.neutral(identity), model.neutral(truth.identity))
        for i, (measurement, reference, true_camera) in enumerate(zip(observations, clean, truth.cameras, strict=True)):
            camera = copy_camera(snapshot.cameras[i], device=model.reference.device)
            achieved = head(identity, expression[i], rotations[i], translation[i])
            expected = head(truth.identity, truth.expressions[i], truth.rotations[i], truth.translations[i])
            a, va = _valid_pixel_pairs(achieved, camera)
            b, vb = _valid_pixel_pairs(expected, true_camera)
            both = va & vb
            predicted, valid = _valid_pixel_pairs(training_points(achieved), camera)
            ordered = data.gnm_indices[i]
            active = data.eligible[i] & valid[ordered]
            training = summary(predicted[ordered], measurement.landmarks, active)
            noiseless = summary(predicted[ordered], reference.landmarks, active)
            eval_points = {}
            for name, bound in references.items():
                aa, av = _valid_pixel_pairs(bound.evaluate(achieved), camera)
                bb, bv = _valid_pixel_pairs(bound.evaluate(expected), true_camera)
                eval_points[name] = summary(aa, bb, av & bv)
            visible = occluded = None
            if physical_visibility:
                if i not in visibility_cache:
                    axes = gnm_to_frontal_axes(expected)
                    visibility_cache[i] = surface_visibility(axes, head.triangles, axes, true_camera)
                physical = visibility_cache[i]
                visible = summary(a, b, both & physical.visible)
                occluded = summary(a, b, both & physical.in_raster & physical.occluded)
            if data.surface is not None:
                regions = [point.region for point in measurement.schema.points]
            else:
                regions = [entry.region.value for entry in measurement.correspondences.entries]
            region_summary = {
                label: summary(predicted[ordered], measurement.landmarks,
                               active & torch.tensor([r == label for r in regions], device=active.device))
                for label in dict.fromkeys(regions)
            }
            by_view.append({
                "observation_id": measurement.observation_id, "training_correspondence_reprojection": training,
                "training_regions": region_summary, "noiseless_training_reference_reprojection": noiseless,
                "oracle_evaluation": eval_points, "full_mesh_reprojection": summary(a, b, both),
                "held_out_vertex_reprojection": summary(a, b, both & ~support),
                "visible_full_mesh_reprojection": visible, "occluded_full_mesh_reprojection": occluded,
                "posed_geometry": native_vertex_errors(model, cpu(achieved), cpu(expected)),
                "expression_deformed_geometry": native_vertex_errors(
                    model, cpu(head(identity, expression[i], rest, origin)),
                    cpu(head(truth.identity, truth.expressions[i], rest, origin))),
                "pose_geodesic_deg": dict(zip(head.joint_names,
                    rotation_errors_deg(snapshot.rotations[i], cpu(truth.rotations[i])).tolist(), strict=True)),
                "rotation_vector_error_rad": (snapshot.rotations[i] - cpu(truth.rotations[i])).tolist(),
                "root_translation_error_m": (snapshot.translation[i] - cpu(truth.translations[i])).tolist(),
                "camera": _camera_errors(camera, true_camera),
                "visibility_counts": None if getattr(reference, "visibility", None) is None else {
                    "visible": int((reference.visibility == 1).sum()),
                    "occluded": int((reference.visibility == 0).sum()),
                    "unavailable": int((reference.visibility < 0).sum()),
                },
            })
    return {
        "format": "personalab-native-recovery-metrics-v1", "units": METRIC_UNITS | {"geometry_detail": "mm"},
        "training": "unweighted Euclidean pixels on the actual fixed fitting mask",
        "full_mesh": "all homologous native vertices with positive depth in both perspective cameras; off-raster included",
        "visible_mesh": "truth visibility and raster inclusion; estimate must project with valid depth",
        "held_out_vertices": "native vertices outside the union of all active training support",
        "held_out_vertex_count": int((~support).sum()), "oracle_locations_with_training_vertex_support": ref_overlap,
        "anatomical_constraints": anatomical_validity_record(),
        "identity": native_coefficient_errors(snapshot.identity, cpu(truth.identity), tuple(head.identity_names),
                                             trainable=fit.selection.identity, regions=gnm_utils.identity_regions_indices(head)),
        "expression": native_coefficient_errors(snapshot.expression, cpu(truth.expressions), tuple(head.expression_names),
                                               trainable=fit.selection.expression, regions=gnm_utils.expression_regions_indices(head)),
        "neutral_geometry": neutral, "observations": by_view,
    }
