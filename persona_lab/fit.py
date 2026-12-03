"""Fit one shared GNM v3 identity from explicit dense, DFL or benchmark observations."""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from .benchmark.configuration import torch_options
from .benchmark.dataset import camera_from_record, load_dataset
from .benchmark.model import load_benchmark_model
from .benchmark.predictions import write_predictions
from .benchmark.storage import digest_json, publish_directory, read_json, require_keys, write_json, write_json_atomic
from .dense_dataset import load_dense_dataset
from .dense_fit_diagnostics import write_dense_fit_overlays, write_dense_projections
from .dfl import DFLFaceSample, iter_dataset
from .fitting import FitConfig, FitInitialization, fit_identity, save_result
from .fitting.configuration import FOCAL_MODES, SOLVERS
from .fitting.diagnostics import write_neutral_mesh, write_overlays
from .fitting.initialization import initialize, seeded_native_initialization
from .fitting.observations import prepare_observations
from .fitting.observability import native_observability
from .fitting.monitoring import OperationTimings
from .fitting.results import FAILED_STATUSES, _write_result
from .mediapipe_face import ASSET, PROVIDER, PROVIDER_VERSION, SCHEMAS
from .observations import LandmarkObservation
from .facepoints_fit import (
    SCHEMA as FACEPOINTS_SCHEMA, apply_measurement_weights, load_inputs as load_facepoints_inputs, ordered_samples,
)
from .facepoints_inference import digest as file_sha256
from .surface_correspondences import load_correspondences


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="DeepFaceLab ZIP, JPEG, or directory")
    inputs.add_argument("--benchmark", type=Path, help="Issue #4 benchmark dataset directory")
    inputs.add_argument("--dense-input", type=Path, help="versioned dense observation directory")
    parser.add_argument("--observation-schema", choices=(*SCHEMAS, FACEPOINTS_SCHEMA.identifier))
    parser.add_argument("--facepoints-release", type=Path, help="explicit pinned non-commercial Facepoints release")
    parser.add_argument("--facepoints-native", action="store_true", help="native fitting of authenticated Facepoints")
    parser.add_argument("--initialization-repetition", action="append", type=int, default=[], metavar="SEED",
                        help="independent, explicitly selected native Facepoints initializations")
    parser.add_argument("--facepoints-weights", type=Path, help="explicit native fitting masks and weights by observation ID")
    parser.add_argument("--known-cameras", type=Path, help="explicit native Facepoints cameras by observation ID")
    parser.add_argument("--native-observability", choices=("identity-local", "joint"))
    parser.add_argument("--hypothetical-native-observability", action="store_true")
    parser.add_argument("--joint-diagnostic-parameter-limit", type=_positive_int, default=2000)
    parser.add_argument("--correspondences", type=Path, help="reviewed dense surface definition")
    parser.add_argument("--dense-images", type=Path, help="explicit original extraction input for dense overlays")
    parser.add_argument("--diagnose-only", action="store_true", help="project the initialized dense fit without optimizing")
    parser.add_argument("--subject", help="explicit benchmark subject ID")
    parser.add_argument("--max-images", type=_positive_int)
    parser.add_argument("--require-images", type=_positive_int, help="reject unless exactly N observations are selected")
    parser.add_argument("--require-convergence", action="store_true", help="return failure unless final stage converges; retain the result")
    parser.add_argument("--selection", choices=("first", "sample"), default="first")
    parser.add_argument("--observation-id", action="append", help="ordered observation ID; repeatable")
    parser.add_argument("--model-version", choices=("v3",), default="v3")
    parser.add_argument("--model-file", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--config", type=Path, help="JSON FitConfig")
    parser.add_argument("--solver", choices=SOLVERS, help="fitting solver (default: Levenberg–Marquardt)")
    parser.add_argument("--fp64-qr", action="store_true", help="explicit native FP64 square-root LM with staged priors")
    jacobian = parser.add_mutually_exclusive_group()
    jacobian.add_argument("--jacobian-rows", type=_positive_int, help="LM residual rows per autograd batch")
    jacobian.add_argument("--jacobian-columns", type=_positive_int, help="explicit FP64 QR AD columns per batch")
    parser.add_argument("--camera-mode", choices=("known", "estimated"))
    parser.add_argument("--camera", choices=("weak-perspective", "perspective"))
    parser.add_argument("--focal-mode", choices=FOCAL_MODES)
    parser.add_argument("--initial-focal-factor", type=float, help="initial perspective focal length per short edge")
    parser.add_argument("--batch-size", type=_positive_int)
    parser.add_argument("--iterations", type=int, nargs=3, metavar=("A", "B", "C"))
    parser.add_argument("--learning-rate", type=float, help="override all Adam stage learning rates")
    parser.add_argument("--identity-weight", type=float)
    parser.add_argument("--expression-weight", type=float)
    parser.add_argument("--pose-weight", type=float)
    parser.add_argument("--camera-weight", type=float)
    parser.add_argument("--train-identity", nargs="*", metavar="NAME")
    parser.add_argument("--train-expression", nargs="*", metavar="NAME")
    parser.add_argument("--train-joints", nargs="*", metavar="JOINT")
    parser.add_argument("--unbounded-expression", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--log-every", type=_positive_int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="separate Issue #4 prediction directory")
    parser.add_argument("--neutral-mesh", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overlays", type=_positive_int, help="number of before/after overlay pairs")
    return parser


def _config(args):
    values = read_json(args.config) if args.config else {}
    if (args.input or args.dense_input) and "camera_mode" not in values:
        values["camera_mode"] = "estimated"
    for name in (
        "camera_mode", "batch_size", "identity_weight", "expression_weight", "pose_weight",
        "camera_weight", "train_identity", "train_expression", "train_joints", "seed", "log_every", "solver",
        "focal_mode", "initial_focal_factor",
    ):
        if (value := getattr(args, name)) is not None:
            values[name] = value
    if args.camera is not None:
        values["camera_model"] = args.camera
    if args.fp64_qr or args.jacobian_rows is not None or args.jacobian_columns is not None:
        lm = values.get("lm", {})
        if not isinstance(lm, dict):
            raise ValueError("LM configuration must be a JSON object")
        values["lm"] = dict(lm)
        if args.fp64_qr:
            values["lm"]["fp64_square_root"] = True
        if args.jacobian_rows is not None:
            if values["lm"].get("jacobian_columns") is not None:
                raise ValueError("Explicit row batching conflicts with configured Jacobian columns")
            values["lm"]["jacobian_rows"] = args.jacobian_rows
        if args.jacobian_columns is not None:
            values["lm"]["jacobian_columns"] = args.jacobian_columns
    if args.unbounded_expression:
        values["expression_limit"] = None
    if args.facepoints_native:
        values.setdefault("train_identity", ["all"])
        values.setdefault("train_expression", ["all"])
        values.setdefault("retain_failed_state", True)
    config = FitConfig.from_dict(values)
    if config.lm.fp64_square_root and args.dtype != "float64":
        raise ValueError("FP64 square-root requires --dtype float64")
    if args.input and config.camera_mode != "estimated":
        raise ValueError("DeepFaceLab fitting requires estimated-camera mode")
    if config.camera_mode == "estimated" and config.camera_model is None:
        raise ValueError("Select an estimated camera model with --camera or camera_model")
    stages = config.stages
    if args.iterations is not None:
        if len(stages) != len(args.iterations):
            raise ValueError("--iterations requires a three-stage configuration")
        stages = tuple(replace(stage, iterations=steps)
                       for stage, steps in zip(stages, args.iterations, strict=True))
    if args.learning_rate is not None:
        if config.solver != "adam":
            raise ValueError("--learning-rate requires --solver adam")
        stages = tuple(replace(stage, learning_rate=args.learning_rate, group_rates=())
                       for stage in stages)
    return replace(config, stages=stages)


def _selection(ids, args, seed):
    limit = len(ids) if args.max_images is None else min(args.max_images, len(ids))
    if args.selection == "sample" and limit < len(ids):
        order = np.random.default_rng(seed).choice(len(ids), size=limit, replace=False)
        return tuple(ids[int(index)] for index in sorted(order))
    return ids[:limit]


def _real_input(args, config, dtype, device):
    if args.observation_id:
        selected = ordered_samples(args.input, args.observation_id)
        observations = tuple(LandmarkObservation.from_dfl(sample, dtype=dtype, device=device) for sample in selected)
        return observations, selected, {"source": str(args.input), "selected": len(selected), "selection": "explicit",
                                        **({"dataset_sha256": file_sha256(args.input)} if args.input.is_file() else {})}
    samples = []
    accepted, rejected = 0, 0
    rng = np.random.default_rng(config.seed)
    for item in iter_dataset(args.input):
        if not isinstance(item, DFLFaceSample):
            rejected += 1
            continue
        accepted += 1
        if args.max_images is None or len(samples) < args.max_images:
            samples.append((accepted, item))
        elif args.selection == "sample":
            slot = int(rng.integers(accepted))
            if slot < args.max_images:
                samples[slot] = accepted, item
    selected = tuple(sample for _, sample in sorted(samples))
    observations = tuple(
        LandmarkObservation.from_dfl(sample, dtype=dtype, device=device) for sample in selected
    )
    return observations, selected, {
        "source": str(args.input), "accepted": accepted, "rejected": rejected,
        "selected": len(observations), "selection": args.selection,
    }


def _run(args):
    config = _config(args)
    dtype, device = torch_options(args.dtype, args.device)
    if args.benchmark and args.subject is None:
        raise ValueError("--benchmark requires --subject")
    if not args.benchmark and (args.subject is not None or args.predictions is not None):
        raise ValueError("--subject and --predictions require --benchmark")
    if args.observation_id and (
        args.max_images is not None or args.selection != "first"
    ):
        raise ValueError("--observation-id cannot be combined with sampling or --max-images")
    facepoints = args.observation_schema == FACEPOINTS_SCHEMA.identifier
    if config.dental_envelope is not None and (not args.facepoints_native or args.facepoints_weights is not None
            or config.landmark_subset is not None or args.diagnose_only or args.initialization_repetition):
        raise ValueError("Dental-constrained fitting requires all native real Facepoints without custom weights, "
                         "subsets, diagnostic-only mode or independent reinitializations")
    if facepoints != (args.facepoints_release is not None):
        raise ValueError("Select Facepoints schema and --facepoints-release together")
    if args.facepoints_native:
        if not facepoints or not args.dense_input or not args.dense_images or not config.lm.fp64_square_root:
            raise ValueError("Native Facepoints fitting requires authenticated input, source rasters and explicit FP64 QR")
        if bool(args.known_cameras) != (config.camera_mode == "known"):
            raise ValueError("Native Facepoints known mode requires exactly one explicit camera record per selected ID")
    elif facepoints and (not args.dense_input or not args.dense_images or not args.overlays or args.dtype != "float64"
                         or config.camera_mode != "estimated" or config.landmark_subset is not None):
        raise ValueError("Facepoints paired audit requires dense input, source rasters, overlays, FP64 estimated camera and all slots")
    if not args.facepoints_native and (args.facepoints_weights or args.known_cameras):
        raise ValueError("Explicit Facepoints weights and cameras require --facepoints-native")
    if args.initialization_repetition and (not args.facepoints_native or args.diagnose_only
            or len(set(args.initialization_repetition)) != len(args.initialization_repetition)
            or any(not 0 <= seed < 2**64 for seed in args.initialization_repetition)):
        raise ValueError("Independent native Facepoints initializations require distinct uint64 seeds")
    if args.hypothetical_native_observability and args.native_observability is None:
        raise ValueError("Hypothetical coordinates require an explicit native observability scope")
    if args.native_observability is not None and (not config.lm.fp64_square_root or args.diagnose_only):
        raise ValueError("Native observability requires an optimizing FP64 square-root fit")
    if args.dense_input:
        if args.observation_schema is None or args.correspondences is None:
            raise ValueError("--dense-input requires --observation-schema and --correspondences")
        if (args.overlays and not args.dense_images) or (args.dense_images and not (args.overlays or args.facepoints_native)):
            raise ValueError("Dense overlays require both --overlays and --dense-images")
        if args.diagnose_only and (not args.overlays or args.require_convergence):
            raise ValueError("Dense diagnostics require --overlays and do not optimize")
    elif args.observation_schema or args.correspondences or args.dense_images or args.diagnose_only:
        raise ValueError("Dense schema, mapping and image arguments require --dense-input")
    for path in (args.output, args.predictions):
        if path is not None and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"Output already exists: {path}")
    if args.predictions:
        output, predictions = args.output.resolve(), args.predictions.resolve()
        if output == predictions or output in predictions.parents or predictions in output.parents:
            raise ValueError("Fitting and prediction outputs require independent directories")

    started = perf_counter()
    model = load_benchmark_model(args.model_file, dtype=dtype, device=device)
    load_seconds = perf_counter() - started
    samples = ()
    mapping = None
    uncertainty = None
    if args.benchmark:
        dataset = load_dataset(args.benchmark)
        if model.metadata != dataset.model_metadata:
            raise ValueError("Benchmark and fitting model provenance differ")
        all_ids = dataset.observation_ids(args.subject)
        ids = tuple(args.observation_id) if args.observation_id else _selection(all_ids, args, config.seed)
        evaluation_data = dataset.select_observations(args.subject, ids)
        observations = evaluation_data.fitting_observations(
            args.subject, dtype=dtype, device=model.reference.device,
            include_known_cameras=config.camera_mode == "known",
        )
        source_info = {
            "dataset_id": dataset.dataset_id, "source_dataset_id": dataset.source_dataset_id,
            "evaluation_dataset_id": evaluation_data.dataset_id, "subject": args.subject,
            "selected": len(ids), "selection": "explicit" if args.observation_id else args.selection,
        }
    elif args.dense_input:
        if facepoints:
            schema = FACEPOINTS_SCHEMA
            dataset, mapping, uncertainty, _ = load_facepoints_inputs(
                model, args.dense_input, args.correspondences, args.facepoints_release, args.dense_images)
        else:
            schema = SCHEMAS[args.observation_schema]
            dataset = load_dense_dataset(
                args.dense_input, schema=schema, provider=PROVIDER, provider_version=PROVIDER_VERSION,
                asset=ASSET, device=model.reference.device, dtype=dtype,
            )
            mapping = load_correspondences(args.correspondences, schema)
        all_ids = tuple(attempt.observation_id for attempt in dataset.attempts)
        ids = tuple(args.observation_id) if args.observation_id else _selection(all_ids, args, config.seed)
        observations = dataset.select(ids)
        if facepoints and not args.facepoints_native and ids != all_ids:
            raise ValueError("Facepoints paired experiment requires all audited IDs in order")
        if args.facepoints_native:
            uncertainty = uncertainty[[all_ids.index(identifier) for identifier in ids]]
            if args.facepoints_weights:
                observations = apply_measurement_weights(observations, args.facepoints_weights)
            if args.known_cameras:
                camera_records = read_json(args.known_cameras)
                require_keys(camera_records, set(ids), "Known camera records")
                observations = tuple(replace(obs, known_camera=camera_from_record(camera_records[obs.observation_id],
                    dtype=dtype, device=model.reference.device, image_size=obs.image_size)) for obs in observations)
        source_info = {
            "source": str(args.dense_input), "schema": schema.identifier, "schema_version": schema.version,
            "provider": dataset.provider, "provider_version": dataset.provider_version,
            "asset_sha256": dataset.asset.sha256, "correspondences_sha256": digest_json(mapping.to_record()),
            "selected": len(ids), "failed_extractions": sum(attempt.error is not None for attempt in dataset.attempts),
        }
        if facepoints:
            source_info.update({"dataset_sha256": dataset.configuration["dataset_sha256"],
                                "manifest_sha256": file_sha256(args.dense_input / "manifest.json"),
                                "uncertainty_sha256": file_sha256(args.dense_input / "uncertainty_px.npz"),
                                "weight_policy_sha256": file_sha256(args.facepoints_weights) if args.facepoints_weights else None,
                                "known_camera_records_sha256": file_sha256(args.known_cameras) if args.known_cameras else None})
    else:
        observations, samples, source_info = _real_input(args, config, dtype, model.reference.device)
    if not observations:
        raise ValueError(f"No fitting observations were selected: {source_info}")

    if args.require_images is not None and len(observations) != args.require_images:
        raise ValueError(f"Expected exactly {args.require_images} observations, selected {len(observations)}")

    if args.diagnose_only:
        data = prepare_observations(observations, model.reference, config,
                                    model=model, correspondences=mapping)
        initial, _ = initialize(model, data, config, FitInitialization(),
                                geometry=data.surface.sparse_geometry(model))
        with publish_directory(args.output, completion="dense_mapping_diagnostics.json") as stage:
            write_dense_projections(
                stage, model, observations, data.surface, (("initial", initial),),
                tuple(range(min(args.overlays, len(observations)))), args.dense_images,
            )
        print(f"Projected initialized dense observations -> {args.output}")
        return 0

    def log(item):
        print(f"{item.stage} step {item.stage_iteration} (total {item.iteration}) "
              f"loss={item.losses.total:.6g} RMS={item.reprojection.rms_px:.4f} px", flush=True)

    device = model.reference.device
    if args.facepoints_native and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    result = fit_identity(model, observations, config, progress=log, correspondences=mapping)
    runtime = result.runtime | {
        "input": source_info, "model_loading_seconds": load_seconds,
    }
    if args.facepoints_native:
        runtime["native_observations"] = {
            "measured_visibility_status": "unavailable" if all(o.visibility is None for o in observations) else "supplied",
            "anatomical_constraints_status": runtime["anatomical_validity"]["status"],
            "requested_initialization_repetitions": args.initialization_repetition,
        }
        runtime["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    result = replace(result, runtime=runtime)
    with publish_directory(args.output, completion="result.json") as stage:
        if mapping is not None:
            write_json(stage / "dense_correspondences.json", mapping.to_record())
        if uncertainty is not None:
            np.savez_compressed(stage / "uncertainty_px.npz", std=uncertainty)
            write_json(stage / "uncertainty.json", {"observation_ids": list(result.observation_ids),
                       "unit": "pixels", "sha256": file_sha256(stage / "uncertainty_px.npz")})
        if result.final is not None:
            if args.neutral_mesh:
                write_neutral_mesh(stage / "neutral.obj", model, result)
            if args.overlays and mapping is not None:
                write_dense_fit_overlays(stage, model, result, observations, mapping, args.overlays,
                                         args.dense_images)
            elif args.overlays:
                write_overlays(stage, model, result, observations, args.overlays, samples)
        _write_result(stage, result)
    if args.native_observability is not None:
        for at in ("initial", "final"):
            if getattr(result, at) is None or not any(stage.active_groups for stage in result.stages):
                report = {"status": "unavailable", "reason": result.reason}
            else:
                operations = OperationTimings(device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                start = perf_counter()
                spectrum = native_observability(model, observations, result, at=at, scope=args.native_observability,
                                                 correspondences=mapping, operations=operations,
                                                 hypothetical=args.hypothetical_native_observability,
                                                 joint_parameter_limit=args.joint_diagnostic_parameter_limit)
                report = {"status": "completed", "diagnostics": spectrum, "operations": operations.record(),
                          "elapsed_seconds": perf_counter() - start,
                          "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                          "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None}
            write_json_atomic(args.output / f"observability-{at}.json", report)
    if args.initialization_repetition:
        _initialization_repetitions(args.output, model, observations, config, mapping, result,
                                    args.initialization_repetition, log)
    if result.status in FAILED_STATUSES:
        print(f"Failed fit: {result.reason}", file=sys.stderr)
        return 1

    if args.require_convergence and result.status != "converged":
        print(f"Convergence required: {result.status}: {result.reason}", file=sys.stderr)
        return 1

    if args.predictions:
        write_predictions(args.predictions, evaluation_data, {
            args.subject: result.to_prediction(dtype=evaluation_data.config.dtype),
        })
    initial_rms = result.initial_reprojection.overall.rms_px
    final_rms = result.final_reprojection.overall.rms_px
    print(f"{result.status} with {len(observations)} observations: "
          f"RMS {initial_rms:.4f} -> {final_rms:.4f} px")
    return 0


def _initialization_repetitions(output, model, observations, config, mapping, primary, seeds, progress):
    """Compare independent fitted states on identical authenticated measurements."""
    from .benchmark.metrics import vertex_errors

    reference_mesh = None if primary.final is None else model.neutral(primary.final.identity)
    records = []
    root = output / "initializations"
    root.mkdir()
    for seed in seeds:
        print(f"Independent initialization seed {seed}", flush=True)
        initial = seeded_native_initialization(model, observations, config, seed)
        fit = fit_identity(model, observations, config, initial=initial, progress=progress, correspondences=mapping)
        fit = replace(fit, runtime=fit.runtime | {"initialization_seed": seed,
            "input": primary.runtime["input"]})
        save_result(root / str(seed), fit)
        mesh = None if fit.final is None else model.neutral(fit.final.identity)
        records.append({
            "seed": seed, "fit_status": fit.status, "reason": fit.reason,
            "final_reprojection": None if fit.final_reprojection is None else fit.final_reprojection.overall.rms_px,
            "neutral_difference_from_primary": None if mesh is None or reference_mesh is None else
                vertex_errors(mesh, reference_mesh, detailed=True),
            "identity_difference_l2": None if fit.final is None or primary.final is None else
                float(np.linalg.norm(fit.final.identity - primary.final.identity)),
        })
        write_json_atomic(root / "variability.json", {
            "reference_fit_status": primary.status, "requested_seeds": seeds, "completed_fits": records,
            "interpretation": "Comparison between fitted states in the same native coordinates",
        })


def main(argv: Sequence[str] | None = None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
