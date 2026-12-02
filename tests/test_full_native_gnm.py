"""Official-model native fitting integration with the pinned GNM asset."""
from dataclasses import replace
import os
from time import perf_counter

import pytest
import torch

from persona_lab.benchmark.configuration import NativeCase, native_cases
from persona_lab.benchmark.fitting_study import _native_case_config
from persona_lab.benchmark.generate import native_initialization, native_observations, native_subject
from persona_lab.benchmark.model import load_benchmark_model
from persona_lab.dense_reference import oracle_definition
from persona_lab.fitting.batched_jacobian import batch_jacobian
from persona_lab.fitting import fit_identity
from persona_lab.fitting.observability import native_observability
from persona_lab.gnm_geometry import root_translation_probe
from persona_lab.fitting.initialization import initialize
from persona_lab.fitting.levenberg_marquardt import StageCoordinates
from persona_lab.fitting.observations import prepare_observations
from persona_lab.fitting.parameters import FittingParameters, resolve_selection


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_full_native_gnm_column_parity(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = load_benchmark_model(os.environ["PERSONALAB_GNM_MODEL_FILE"], dtype="float64", device=device)
    definition = oracle_definition(model, 96)
    case = NativeCase("B", "oracle620", 42, views=2, jacobian="rows", differentiation_batch=32)
    truth = native_subject(model, 42, 2)
    observations = native_observations(model, definition, 42, truth, known_cameras=True, visibility="oracle", id_prefix="native")
    a = observations[0]
    validity = a.validity.clone()
    validity[4] = False
    weights = a.landmarks.new_ones(96)
    weights[7] = 0.3
    observations = (replace(a, validity=validity, weights=weights), observations[1])
    config = _native_case_config(case, 2, 2, False)
    lm = config.lm
    selection = resolve_selection(model, config)
    assert selection.identity == tuple(model.head.identity_names)
    assert selection.expression == tuple(model.head.expression_names)
    assert not selection.fixed_identity and not selection.fixed_expression
    data = prepare_observations(observations, model.reference, config, model=model, correspondences=definition)
    geometry = data.surface.sparse_geometry(model)
    _, init = native_initialization(model, case, observations, truth)
    initial, _ = initialize(model, data, config, init, geometry=geometry)
    assert not initial.identity.count_nonzero() and not initial.expression.count_nonzero()
    a_case = replace(case, label="A", variables="identity")
    aconfig = _native_case_config(a_case, 2, 2, False)
    _, a_init = native_initialization(model, a_case, observations, truth)
    ainitial, _ = initialize(model, data, aconfig, a_init, geometry=geometry)
    torch.testing.assert_close(ainitial.expression, truth.expressions, rtol=0, atol=0)
    torch.testing.assert_close(ainitial.rotations, truth.rotations, rtol=0, atol=0)
    assert not ainitial.identity.count_nonzero()
    def evaluate(cfg, batches):
        params = FittingParameters(model, data, initial, selection, cfg, geometry=geometry)
        layout = StageCoordinates.from_parameters(params, ("identity", "expression", "pose"))
        position = layout.pack(params.values(), model.reference, len(data))
        start = perf_counter()
        results = [batch_jacobian(data, params, layout, position, begin, end) for begin, end in batches]
        if device == "cuda":
            torch.cuda.synchronize()
        print(f"columns={cfg.lm.jacobian_columns}, batches={batches}: {perf_counter()-start:.4f}s")
        return tuple(torch.cat(rows) for rows in zip(*results, strict=True))
    row_residual, row_jacobian = evaluate(config, [(0, 2)])
    column_config = replace(config, lm=replace(lm, jacobian_columns=24))
    column_residual, column_jacobian = evaluate(column_config, [(0, 2)])
    single_residual, single_jacobian = evaluate(column_config, [(0, 1), (1, 2)])
    assert row_jacobian.shape == column_jacobian.shape == (2, 192, 639)
    for residual, jacobian in ((column_residual, column_jacobian), (single_residual, single_jacobian)):
        torch.testing.assert_close(residual, row_residual, atol=1e-13, rtol=1e-10)
        torch.testing.assert_close(jacobian, row_jacobian, atol=2e-12, rtol=1e-9)
        assert not jacobian[0, 8:10].count_nonzero()



@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_root_translation_matches_stored_skin_weight_sums(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = load_benchmark_model(os.environ["PERSONALAB_GNM_MODEL_FILE"], dtype="float64", device=device)
    state = native_subject(model, 42, 1)
    weak = native_subject(model, 42, 1, camera_model="weak-perspective")
    shift = model.reference.new_tensor([.012, -.015, .019])
    args = (model.head, state.identity, state.expressions[0], state.rotations[0], state.translations[0], shift)
    for camera in (state.cameras[0], weak.cameras[0]):
        record = root_translation_probe(*args, camera)
        assert record["actual_displacement_m"].shape == (17821, 3)
        assert record["skin_weight_sums"].shape == (17821,)
        assert all(dtype == "torch.float64" for dtype in record["buffer_dtypes"].values())
        torch.testing.assert_close(record["camera_algebra_discrepancy_px"],
            torch.zeros_like(record["camera_algebra_discrepancy_px"]), atol=2e-8, rtol=0)
        # The FP64 error bound covers hierarchical 4x4 transforms, four
        # skin-weight terms, and finally two subtractions at the native metre scale.
        # The separate prediction contains the actual stored partition-of-unity error.
        scale = float(model.head.template_vertex_positions.abs().max() + shift.abs().max())
        motion_error = 256 * torch.finfo(torch.float64).eps * scale
        torch.testing.assert_close(record["actual_displacement_m"], record["predicted_displacement_m"],
                                   atol=motion_error, rtol=0)
        torch.testing.assert_close(record["native_compensated_discrepancy_px"],
                                   record["predicted_compensated_discrepancy_px"], atol=2e-8, rtol=0)


def test_native_nested_views_and_equal_count_oracle_are_exact_prefixes():
    model = load_benchmark_model(os.environ["PERSONALAB_GNM_MODEL_FILE"], dtype="float64", device="cpu")
    parent = native_subject(model, 42, 25, parent_count=100)
    short = native_subject(model, 42, 3, parent_count=100)
    for name in ("expressions", "rotations", "translations"):
        assert torch.equal(getattr(parent, name)[:3], getattr(short, name))
    assert torch.equal(parent.identity, short.identity)
    for a, b in zip(parent.cameras[:3], short.cameras, strict=True):
        assert torch.equal(a.translation, b.translation)
        assert torch.equal(a.focal_length, b.focal_length)
    assert oracle_definition(model, 620).entries == oracle_definition(model, 2048).entries[:620]


def test_native_held_out_identity_and_fitted_state_observability(tmp_path):
    import numpy as np
    from persona_lab.fitting import load_result, save_result

    model = load_benchmark_model(os.environ["PERSONALAB_GNM_MODEL_FILE"], dtype="float64", device="cpu")
    definition = oracle_definition(model, 96)
    truth = native_subject(model, 42, 1, joints=("head", "left_eye"))
    case = NativeCase("H", "oracle620", 42, variables="held-out", views=1, joints=("left_eye", "head"))
    observations = native_observations(model, definition, 42, truth, known_cameras=True,
                                       visibility="oracle", id_prefix="held-out")
    config = _native_case_config(case, 2, 1, True)
    frozen = truth.identity + .001
    observations, initialization = native_initialization(model, case, observations, truth, frozen=frozen)
    result = fit_identity(model, observations, config, initial=initialization, correspondences=definition)
    assert result.selection.identity == ()
    assert result.selection.joints == ("head", "left_eye")
    assert result.final is not None
    assert np.array_equal(result.initial.identity, result.final.identity)
    assert np.array_equal(result.final.identity, frozen.numpy())
    assert not np.array_equal(result.final.expression, result.initial.expression)
    save_result(tmp_path / "fit", result)
    saved = load_result(tmp_path / "fit", model=model)
    assert np.array_equal(saved.final.identity, frozen.numpy())
    report = native_observability(model, observations, saved, at="final", scope="identity-local",
                                  correspondences=definition)
    assert report["identity"] == {} and report["joint"] is None
    assert report["parameter_count"] == 383 + 6
    assert report["observations"][0]["expression"]["matrix_dimensions"] == [192, 383]



def test_native_study_resumes_completed_fit_after_interrupted_diagnostics(tmp_path, monkeypatch):
    import signal
    from types import SimpleNamespace
    from persona_lab.benchmark import fitting_study as study
    from persona_lab.benchmark.scalability_monitoring import StudyInterrupted
    from persona_lab.benchmark.storage import read_json

    model = load_benchmark_model(os.environ["PERSONALAB_GNM_MODEL_FILE"], dtype="float64", device="cpu")
    definition = oracle_definition(model, 620)
    definitions = {"oracle620": definition, "oracle2048": oracle_definition(model, 2048)}
    args = SimpleNamespace(output=tmp_path / "study", native_action="run", native_study="configured",
        native_iterations=1, native_batch_size=1, native_row_compression=True,
        native_archive=None, native_validation_logs=None)
    one = NativeCase("one", "oracle620", 42, variables="identity", views=1,
                     at=("initial", "final", "truth"), scope="identity-local")
    plans, report = study._native_plan(model, (one, replace(one, label="second comparison")),
                                     definitions, args, {"source": "test fixture"})
    assert report["counts"]["unique_planned_fits"] == 1
    assert report["counts"]["equivalent_fit_rows"] == 1
    assert report["counts"]["unique_planned_diagnostics"] == report["counts"]["reused_diagnostic_rows"] == 3
    actual = study.native_observability

    def interrupted(*args, **kwargs):
        raise StudyInterrupted(signal.SIGINT)

    monkeypatch.setattr(study, "native_observability", interrupted)
    assert study._run_native_plan(args, model, plans, report, definitions) == 130
    manifest, = (args.output / "attempts").glob("*/manifest.json")
    first = read_json(manifest)
    assert first["cases"][0]["stages"]["fit"]["status"] == "completed"
    assert first["cases"][0]["stages"]["observability:initial"]["status"] == "interrupted"
    assert first["cases"][1]["status"] == "not_run"
    identifier = first["cases"][0]["stages"]["fit"]["id"]
    assert (args.output / "fits" / identifier / "receipt.json").is_file()

    monkeypatch.setattr(study, "native_observability", actual)
    args.native_action = "resume"
    assert study._run_native_plan(args, model, plans, report, definitions) == 0
    second_path, = (path for path in (args.output / "attempts").glob("*/manifest.json") if path != manifest)
    final = read_json(second_path)
    assert all(row["stages"]["fit"]["id"] == identifier and row["stages"]["fit"]["reused"] for row in final["cases"])
    for at in ("initial", "final", "truth"):
        key = f"observability:{at}"
        assert all(row["stages"][key]["status"] == "completed" for row in final["cases"])
        assert final["cases"][1]["stages"][key]["reused"]
        diagnostic_id = final["cases"][0]["stages"][key]["id"]
        payload = args.output / "diagnostics" / diagnostic_id
        assert (payload / "receipt.json").is_file()
        diagnostic = read_json(payload / "observability.json")["diagnostics"]
        assert diagnostic["state"] == at
        assert diagnostic["parameter_count"] == 253
        assert diagnostic["identity"]["fixed_nuisance"]["thresholds"]["1e-08"]["error_decomposition"]
    evaluated = final["cases"][0]["stages"]["evaluation"]
    metrics = read_json(args.output / "evaluation" / evaluated["id"] / "metrics.json")
    assert all(state["status"] == "unsupported" and state["metrics"] is None
               for state in metrics["anatomical_validity"]["states"].values())
    assert read_json(manifest) == first


def test_experiment_f_plan_reuses_measurements_but_not_fit_identity(tmp_path):
    from types import SimpleNamespace
    from persona_lab.benchmark import fitting_study as study
    from persona_lab.benchmark.storage import write_json

    case_file = tmp_path / "cases.json"
    write_json(case_file, {"experiment_f": {"matrix": "pilot", "identity_weight": 1e-6,
                                           "expression_weight": 2e-5}})
    args = SimpleNamespace(native_study="configured", native_cases=case_file, seeds=(42,),
                           native_jacobian="columns", native_differentiation_batch=32,
                           native_iterations=1, native_batch_size=1, native_row_compression=True)
    model = load_benchmark_model(os.environ["PERSONALAB_GNM_MODEL_FILE"], dtype="float64", device="cpu")
    cases = tuple(row for row in native_cases(args) if row.representation == "oracle620")
    definitions = {"oracle620": oracle_definition(model, 620)}
    _, plan = study._native_plan(model, cases, definitions, args, {"source": "test fixture"})
    base, regularized, geometry, both = plan["cases"]
    assert base["planned_input_id"] == regularized["planned_input_id"]
    assert base["fit_id"] != regularized["fit_id"]
    assert len({row["ablation_match_id"] for row in plan["cases"]}) == 1
    assert base["coefficient_regularization"]["identity"]["strength"] == 0.
    assert regularized["coefficient_regularization"]["expression"]["strength"] == 2e-5
    assert all(row["anatomical_constraints"]["status"] == "unsupported" and row["fit_id"] is None
               for row in (geometry, both))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_regularized_trial_and_batch_invariance(device):
    import numpy as np

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = load_benchmark_model(os.environ["PERSONALAB_GNM_MODEL_FILE"], dtype="float64", device=device)
    definition = oracle_definition(model, 96)
    case = NativeCase("regularized", "oracle620", 42, views=2,
        initialization_seeds={"identity": 81, "expression": 82},
        fit_options={"identity_weight": 1e-6, "expression_weight": 2e-5,
                     "identity_region_weights": {"eyes": 0.}, "expression_region_weights": {"tongue": 0.}})
    truth = native_subject(model, case.seed, case.views)
    observations = native_observations(model, definition, case.seed, truth, known_cameras=True,
                                       visibility="oracle", id_prefix="regularized")
    observations, init = native_initialization(model, case, observations, truth)
    id_weights = np.array([0. if name.startswith("eyes_") else 1e-6 for name in model.head.identity_names])
    exp_weights = np.array([0. if name.startswith("tongue_") else 2e-5 for name in model.head.expression_names])
    fits = []
    for batch in (1, 2):
        config = _native_case_config(case, 1, batch, True)
        fit = fit_identity(model, observations, config, initial=init, correspondences=definition)
        assert fit.final is not None, fit.reason
        start, end = fit.optimization.initial_objective, fit.optimization.final_objective
        for loss, state in ((start, fit.initial), (end, fit.final)):
            assert loss.identity == pytest.approx(np.mean(id_weights * state.identity**2), rel=1e-13)
            assert loss.expression == pytest.approx(np.mean(exp_weights * state.expression**2), rel=1e-13)
            assert loss.anatomy == 0.
            assert loss.total == pytest.approx(loss.landmarks + loss.identity + loss.expression, rel=1e-13)
        trial, = [trial for trial in fit.optimization.trials if trial.accepted]
        assert trial.actual_reduction == pytest.approx(start.total - end.total, rel=1e-12)
        assert trial.acceptance_ratio == pytest.approx(trial.actual_reduction / trial.predicted_reduction, rel=1e-12)
        fits.append(fit)
    for field in ("identity", "expression"):
        np.testing.assert_allclose(getattr(fits[0].final, field), getattr(fits[1].final, field),
                                   atol=2e-10, rtol=1e-9)



def test_native_cpu_cuda_geometry_and_gauge_agreement():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    values = []
    for device in ("cpu", "cuda:0"):
        model = load_benchmark_model(os.environ["PERSONALAB_GNM_MODEL_FILE"], dtype="float64", device=device)
        state = native_subject(model, 42, 1)
        args = state.identity, state.expressions[0], state.rotations[0], state.translations[0]
        probe = root_translation_probe(model.head, *args, model.reference.new_tensor([.012, -.015, .019]), state.cameras[0])
        values.append((model.head(*args).cpu(), probe["native_compensated_discrepancy_px"].cpu()))
    torch.testing.assert_close(values[0][0], values[1][0], rtol=1e-12, atol=1e-13)
    torch.testing.assert_close(values[0][1], values[1][1], rtol=0, atol=2e-8)
