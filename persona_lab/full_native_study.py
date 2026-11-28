"""Issue #15 phase 1: clean full-native A/B recovery, not detector accuracy."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from gnm.shape import gnm_utils
import numpy as np
import torch

from .benchmark.dataset import camera_to_record
from .benchmark.model import load_benchmark_model
from .benchmark.storage import digest_arrays, digest_json, write_json
from .camera import project
from .coordinates import gnm_to_frontal_axes
from .dense_observations import DenseObservation, ImageProvenance
from .dense_reference import ASSET, PROVIDER, PROVIDER_VERSION, oracle_definition, oracle_state
from .facepoints_audit import load_published_definition
from .full_native_metrics import coefficient_metrics, vertex_metrics
from .fitting import FitConfig, FitInitialization, LevenbergMarquardtConfig, ObservationInitialization, Stage, fit_identity, save_result
from .fitting.monitoring import peak_rss_bytes
from .fitting.parameters import copy_camera
from .fitting.results import FAILED_STATUSES


@torch.no_grad()
def study_state(model, seed, views):
    """Use the existing deterministic numerical probe, with known zero other joints."""
    state = oracle_state(model, seed, views)
    rotations = torch.zeros_like(state.rotations)
    head = tuple(model.head.joint_names).index("head")
    rotations[:, head] = state.rotations[:, head]
    return replace(state, rotations=rotations)


@torch.no_grad()
def measurements(model, definition, seed, state):
    """Full-mesh targets, not sparse evaluator targets; no real detector or visibility."""
    bound = definition.bind(model)
    if bound.slots != tuple(range(len(definition.schema.points))):
        raise ValueError("Clean native study requires all declared locations")
    configuration = {
        "seed": seed, "views": len(state.cameras), "projection": "perspective",
        "mapping_sha256": digest_json(definition.to_record()),
        "visibility": "oracle, including hidden surfaces; no image visibility measurement",
        "source": "official GNM full-mesh projection, not detector predictions",
    }
    observations = []
    for index, camera in enumerate(state.cameras):
        vertices = model.head(identity=state.identity, expression=state.expressions[index],
                              rotations=state.rotations[index], translation=state.translations[index])
        pixels = project(gnm_to_frontal_axes(bound.evaluate(vertices)), camera)
        valid = ((pixels >= 0) & (pixels < pixels.new_tensor((camera.image_size.width,
                                                              camera.image_size.height)))).all(-1)
        if not bool(valid.all()):
            raise ValueError(f"Oracle target outside raster, seed {seed}, view {index}; no rows removed")
        identifier = f"native:{seed}:{index:04d}"
        observations.append(DenseObservation(
            observation_id=identifier, schema=definition.schema, provider=PROVIDER,
            provider_version=PROVIDER_VERSION, asset=ASSET, extraction=configuration,
            source=ImageProvenance(identifier, None, camera.image_size, kind="synthetic"),
            image_size=camera.image_size, landmarks=pixels, validity=valid, known_camera=camera,
        ))
    return tuple(observations)


def case_config(model, experiment, *, iterations, batch_size, lm):
    """A has exact nuisance parameters; B knows cameras only (other joints fixed zero)."""
    if experiment not in ("A", "B"):
        raise ValueError("Select experiment A or B")
    a = experiment == "A"
    return FitConfig(
        camera_mode="known", train_identity=tuple(model.head.identity_names),
        train_expression=() if a else tuple(model.head.expression_names), train_head=not a,
        identity_weight=0., expression_weight=0., pose_weight=0., camera_weight=0.,
        batch_size=batch_size, lm=lm, log_every=1,
        stages=(Stage("full_native", iterations, ("identity",) if a else
                      ("identity", "expression", "pose"), 0.02),),
    )


def initialization(experiment, observations, state):
    if experiment == "A":
        return FitInitialization(observations={
            obs.observation_id: ObservationInitialization(expression=state.expressions[i],
                rotations=state.rotations[i], translation=state.translations[i])
            for i, obs in enumerate(observations)
        })
    if experiment != "B":
        raise ValueError("Select experiment A or B")
    # No identity, expression or head pose truth is provided to B.
    return FitInitialization()


@torch.no_grad()
def state_metrics(model, truth, snapshot, selection, definition, observations):
    head = model.head
    groups = {name: (mask > 0) for name, mask in zip(head.vertex_group_names,
                  head.vertex_groups.detach().cpu().numpy(), strict=True)}
    ref = model.reference
    zero_expression = ref.new_zeros(head.expression_dim)
    zero_rotation = ref.new_zeros((head.num_joints, 3))
    zero_translation = ref.new_zeros(3)

    def mesh(identity, expression, rotations, translation):
        result = head(identity=identity, expression=expression, rotations=rotations, translation=translation)
        if result.shape != (17821, 3) or not torch.isfinite(result).all():
            raise ValueError("Require finite complete GNM Head mesh")
        return result.detach().cpu().numpy()

    identity = model.tensor(snapshot.identity)
    expression = model.tensor(snapshot.expression)
    rotations = model.tensor(snapshot.rotations)
    translations = model.tensor(snapshot.translation)
    neutral = vertex_metrics(mesh(identity, zero_expression, zero_rotation, zero_translation),
                             mesh(truth.identity, zero_expression, zero_rotation, zero_translation), groups)
    deformed, posed, residuals = [], [], []
    bound = definition.bind(model)
    for i in range(len(truth.cameras)):
        deformed.append(vertex_metrics(mesh(identity, expression[i], zero_rotation, zero_translation),
            mesh(truth.identity, truth.expressions[i], zero_rotation, zero_translation), groups))
        actual_posed = mesh(identity, expression[i], rotations[i], translations[i])
        posed.append(vertex_metrics(actual_posed,
            mesh(truth.identity, truth.expressions[i], truth.rotations[i], truth.translations[i]), groups))
        camera = copy_camera(snapshot.cameras[i], device=model.reference.device)
        native = bound.evaluate(model.tensor(actual_posed))
        pixels = project(gnm_to_frontal_axes(native), camera)
        residuals.append((pixels - observations[i].landmarks).cpu().numpy())
    residuals = np.stack(residuals)
    regions = {region: [i for i, p in enumerate(definition.schema.points) if p.region == region]
               for region in dict.fromkeys(p.region for p in definition.schema.points)}
    def reprojection(values):
        distances = np.linalg.norm(values, axis=-1)
        return {"count": int(distances.size), "rms_px": float(np.sqrt(np.mean(distances**2))),
                "max_px": float(distances.max())}
    reprojection_metrics = {"overall": reprojection(residuals),
        "regions": {name: reprojection(residuals[:, slots]) for name, slots in regions.items()},
        "by_view": [{"overall": reprojection(row),
            "regions": {name: reprojection(row[slots]) for name, slots in regions.items()}} for row in residuals]}
    return {
        "identity": coefficient_metrics(snapshot.identity, truth.identity.cpu().numpy(), tuple(head.identity_names),
                    gnm_utils.identity_regions_indices(head), selection.identity),
        "expression": coefficient_metrics(snapshot.expression, truth.expressions.cpu().numpy(), tuple(head.expression_names),
                    gnm_utils.expression_regions_indices(head), selection.expression),
        "neutral_geometry": neutral, "expression_deformed_geometry_by_view": deformed,
        "posed_geometry_by_view": posed,
        "full_mesh_reprojection": reprojection_metrics,
        "rotation_vector_error_rad": (snapshot.rotations - truth.rotations.cpu().numpy()).tolist(),
        "root_translation_error_m": (snapshot.translation - truth.translations.cpu().numpy()).tolist(),
        "alignment": "none; homologous native vertices in GNM coordinates",
        "anatomical_constraints": "not evaluated in phase 1; no anatomical validity claim",
    }


def run_study(model, output, *, definitions, seeds, views, experiments, iterations, batch_size, lm):
    if model.reference.dtype != torch.float64 or not lm.fp64_square_root:
        raise ValueError("Phase 1 requires native FP64 square-root LM")
    if (not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**64 for seed in seeds)
            or views < 1 or iterations < 1 or batch_size < 1 or not experiments
            or len(set(experiments)) != len(experiments) or set(experiments) - {"A", "B"}):
        raise ValueError("Require unique seeds/experiments and positive views, iterations and batch size")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    cases = []
    report = {
        "format": "personalab-full-native-recovery-phase1-v1", "model": model.metadata,
        "device": str(model.reference.device), "dtype": "float64", "torch": str(torch.__version__),
        "seeds": list(seeds), "views": views, "experiments": list(experiments),
        "iterations": iterations, "batch_size": batch_size, "lm": asdict(lm),
        "representations": {name: {"point_count": len(d.schema.points), "sha256": digest_json(d.to_record())}
                            for name, d in definitions.items()},
        "generation": "existing oracle probe: iid normal std 0.15 for all native identity/expression coefficients; not a validated population distribution; diverse deterministic head poses; other joints and root fixed zero",
        "visibility": "oracle projections include hidden surfaces; no occlusion modeling",
        "regularization": "zero identity/expression/pose/camera weights; existing explicit expression limit +/-3",
        "limitations": ["A/B clean known-camera diagnostic only", "No anatomical constraints or independent anatomical ground truth", "No fitted-state observability, estimated-camera, visibility ablation, scaling or held-out study yet"],
        "cases": cases,
    }
    for name, definition in definitions.items():
        write_json(output / f"{name}_correspondences.json", definition.to_record())
    for seed in seeds:
        truth = study_state(model, seed, views)
        arrays = {"identity": truth.identity.cpu().numpy(), "expression": truth.expressions.cpu().numpy(),
                  "rotations": truth.rotations.cpu().numpy(), "translation": truth.translations.cpu().numpy()}
        cameras = [camera_to_record(camera) for camera in truth.cameras]
        np.savez_compressed(output / f"truth_{seed}.npz", **arrays)
        write_json(output / f"truth_{seed}_cameras.json", {"cameras": cameras})
        state_digest = digest_json({"parameters_sha256": digest_arrays(arrays), "cameras": cameras})
        for name, definition in definitions.items():
            observations = measurements(model, definition, seed, truth)
            targets = np.stack([obs.landmarks.cpu().numpy() for obs in observations])
            np.savez_compressed(output / f"targets_{seed}_{name}.npz", landmarks=targets)
            target_digest = digest_arrays({"landmarks": targets})
            for experiment in experiments:
                case = {"seed": seed, "experiment": experiment, "representation": name,
                        "state_sha256": state_digest, "targets_sha256": target_digest,
                        "points_per_view": len(definition.entries)}
                cases.append(case)
                directory = f"{experiment}_{seed}_{name}"
                print(f"{directory}: starting", flush=True)
                try:
                    config = case_config(model, experiment, iterations=iterations, batch_size=batch_size, lm=lm)
                    result = fit_identity(model, observations, config, correspondences=definition,
                        initial=initialization(experiment, observations, truth),
                        progress=lambda log: print(f"  {log.stage} {log.stage_iteration} RMS {log.reprojection.rms_px:.8g}", flush=True))
                    if len(result.selection.identity) != 253 or len(result.selection.expression) != (0 if experiment == "A" else 383):
                        raise ValueError("Native parameter selection changed")
                    save_result(output / directory, result)
                    case.update({"result": directory, "status": result.status, "fit_status": result.status, "reason": result.reason,
                                 "config": result.config.to_dict(), "selection": asdict(result.selection),
                                 "runtime": result.runtime,
                                 "initial_reprojection": asdict(result.initial_reprojection) if result.initial_reprojection is not None else None,
                                 "final_reprojection": asdict(result.final_reprojection) if result.final_reprojection is not None else None})
                    metrics = {"initial": state_metrics(model, truth, result.initial, result.selection, definition, observations),
                               "final": None if result.final is None else state_metrics(model, truth, result.final, result.selection, definition, observations)}
                    for phase, stats in (("initial", result.initial_reprojection), ("final", result.final_reprojection)):
                        if stats is not None and metrics[phase] is not None:
                            measured = metrics[phase]["full_mesh_reprojection"]["overall"]["rms_px"]
                            if abs(measured - stats.overall.rms_px) > 2e-9:
                                raise ValueError(f"Independent full-mesh reprojection disagrees at {phase}")
                    write_json(output / directory / "recovery_metrics.json", metrics)
                    case["metrics"] = f"{directory}/recovery_metrics.json"
                    if metrics["final"] is not None:
                        case["identity_rmse"] = metrics["final"]["identity"]["overall"]["rmse"]
                        case["expression_rmse"] = metrics["final"]["expression"]["overall"]["rmse"]
                        case["neutral_rms_mm"] = metrics["final"]["neutral_geometry"]["full"]["rms_mm"]
                except (ValueError, RuntimeError, ArithmeticError, OSError) as error:
                    case.update(status="execution_failure", reason=f"{type(error).__name__}: {error}")
                print(f"{directory}: {case['status']} {case['reason']}", flush=True)
                # Preserve every completed/failed case, even if a later case fails.
                write_json(output / "progress.json", report)
    report["elapsed_seconds"] = perf_counter() - start
    report["peak_process_rss_bytes"] = peak_rss_bytes()
    report["converged_cases"] = sum(c["status"] == "converged" for c in cases)
    report["failed_cases"] = sum(c["status"] in (*FAILED_STATUSES, "execution_failure") for c in cases)
    write_json(output / "report.json", report)
    (output / "progress.json").unlink()
    return report["converged_cases"] == len(cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--facepoints-release", required=True, type=Path)
    parser.add_argument("--reference-points", type=int, default=2048)
    parser.add_argument("--views", type=int, default=3)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--experiment", choices=("A", "B"), action="append", required=True)
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=2)
    jac = parser.add_mutually_exclusive_group(required=True)
    jac.add_argument("--jacobian-columns", type=int)
    jac.add_argument("--jacobian-rows", type=int)
    args = parser.parse_args(argv)
    try:
        model = load_benchmark_model(args.model_file, dtype="float64", device=args.device)
        lm = LevenbergMarquardtConfig(fp64_square_root=True,
                                    jacobian_columns=args.jacobian_columns,
                                    jacobian_rows=8 if args.jacobian_rows is None else args.jacobian_rows,
                                    native_step_tolerance=1e-7, scaled_gradient_tolerance=1e-12)
        definitions = {"facepoints620": load_published_definition(model, args.facepoints_release),
                       f"oracle{args.reference_points}": oracle_definition(model, args.reference_points)}
        passed = run_study(model, args.output, definitions=definitions, seeds=args.seed, views=args.views,
                           experiments=args.experiment, iterations=args.iterations, batch_size=args.batch_size, lm=lm)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    if not passed:
        parser.exit(1, "One or more cases did not converge; all case statuses are in report.json.\n")


if __name__ == "__main__":
    main()
