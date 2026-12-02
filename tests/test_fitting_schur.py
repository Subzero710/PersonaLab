"""Compare production block algebra to small dense systems."""

import json
from types import SimpleNamespace

import pytest
import torch

from persona_lab.camera import raster_residual_roundoff
from persona_lab.fitting import levenberg_marquardt
from persona_lab.fitting.configuration import FitConfig, LevenbergMarquardtConfig, Stage
from persona_lab.fitting.levenberg_marquardt import StageCoordinates, _trial_step, bound_mask
from persona_lab.fitting.losses import LossValues
from persona_lab.fitting.monitoring import FitMeasurements, OperationTimings, optimization_record
from persona_lab.fitting.parameters import ParameterValues
from persona_lab.fitting.results import _decode_optimization
from persona_lab.fitting.schur import BlockVector, NormalBlocks, column_scales, damped_schur_step
from persona_lab.fitting.square_root import SquareRootBlocks


def _problem(p, q, *, rank_deficient=False):
    reference = torch.empty(0, dtype=torch.float64)
    rng = torch.Generator().manual_seed(346)
    n, rows = 3, 6
    a = torch.randn((n, rows, p), generator=rng, dtype=reference.dtype)
    b = torch.randn((n, rows, q), generator=rng, dtype=reference.dtype)
    if rank_deficient:
        a[..., -1] = a[..., 0] * 1e-7
        b[..., -1] = b[..., 0]
    # Each image contributes a different weight to the same identity and
    # has independent nuisance variables.
    weight = reference.new_tensor((0.02, 0.9, 0.08)).sqrt().reshape(n, 1, 1)
    a, b = a * weight, b * weight
    offsets = torch.randn((n, rows, 1), generator=rng, dtype=reference.dtype) * weight
    penalty = 0.0 if rank_deficient else 0.14
    prior = reference.new_full((p,), 0.7)
    global_hessian = (a.mT @ a).sum(0) + penalty * torch.eye(p, dtype=reference.dtype)
    gradient_a = (a.mT @ offsets).sum(0).squeeze(-1) + penalty * prior
    system = NormalBlocks(
        global_hessian, a.mT @ b, b.mT @ b, BlockVector(gradient_a, (b.mT @ offsets).squeeze(-1)),
    )
    dense = reference.new_zeros((n * rows + p, p + n * q))
    for index in range(n):
        view = slice(index * rows, (index + 1) * rows)
        dense[view, :p] = a[index]
        dense[view, p + index * q:p + (index + 1) * q] = b[index]
    dense[n * rows:, :p] = penalty ** 0.5 * torch.eye(p, dtype=reference.dtype)
    residuals = torch.cat((offsets.flatten(), penalty ** 0.5 * prior))
    return system, dense, residuals


@pytest.mark.parametrize("p,q,rank_deficient", [(3, 2, False), (0, 3, False), (3, 0, False), (3, 2, True)])
@pytest.mark.parametrize("damping", [1e-5, 0.3])
def test_schur_matches_dense_damped_normal_system(p, q, rank_deficient, damping):
    system, dense, residuals = _problem(p, q, rank_deficient=rank_deficient)
    scales = column_scales(system, 1e-12)
    fixed = torch.zeros_like(scales.local, dtype=torch.bool)
    if q and not rank_deficient:
        fixed[0, -1] = True
    step, conditions = damped_schur_step(system, scales, damping, fixed)
    scale = torch.cat((scales.identity, scales.local.masked_fill(fixed, 0).flatten()))
    jacobian = dense * scale
    matrix = jacobian.mT @ jacobian + damping * torch.eye(jacobian.shape[1], dtype=jacobian.dtype)
    expected = scale * torch.linalg.solve(matrix, -(jacobian.mT @ residuals))
    actual = torch.cat((step.identity, step.local.flatten()))
    torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-9)
    assert not step.local[fixed].any()
    assert all(value >= 1 for value in conditions.values())
    predicted = residuals.square().sum() - (residuals + dense @ actual).square().sum()
    assert system.predicted_reduction(step) == pytest.approx(float(predicted), abs=2e-12)


def test_rank_zero_block_stays_zero_under_damping():
    dtype = torch.float64
    system = NormalBlocks(
        torch.zeros((2, 2), dtype=dtype), torch.zeros((2, 2, 1), dtype=dtype),
        torch.zeros((2, 1, 1), dtype=dtype),
        BlockVector(torch.zeros(2, dtype=dtype), torch.zeros((2, 1), dtype=dtype)),
    )
    scales = column_scales(system, 1e-12)
    step, _ = damped_schur_step(system, scales, 1e-8, torch.zeros((2, 1), dtype=torch.bool))
    assert not step.identity.any() and not step.local.any()


def test_factorization_failure_is_explicit():
    system, _, _ = _problem(1, 1)
    scales = column_scales(system, 1e-12)
    system.local[0, 0, 0] = -100
    with pytest.raises(FloatingPointError, match="Cholesky factorization failed for local"):
        damped_schur_step(system, scales, 1e-4, torch.zeros_like(scales.local, dtype=torch.bool))


@pytest.mark.parametrize("instrumented", [False, True])
def test_acceptance_uses_projected_step_in_the_model_dtype(instrumented):
    identity = torch.empty(0, dtype=torch.float32)
    expression = torch.tensor([[0.9]], dtype=torch.float32)
    position = BlockVector(identity, expression)
    step = BlockVector(identity.double(), torch.tensor([[0.8]], dtype=torch.float64))
    blocks = NormalBlocks(
        identity.double().reshape(0, 0), identity.double().reshape(1, 0, 1),
        step.local.new_ones((1, 1, 1)), BlockVector(step.identity, step.local.new_full((1, 1), -5)),
    )
    layout = StageCoordinates(False, ("expression",), (1,))
    base = ParameterValues(None, expression, None, None, None)
    parameters = SimpleNamespace(config=SimpleNamespace(
        expression_limit=1.0, lm=LevenbergMarquardtConfig(),
    ))

    old_coordinate = expression.item()
    target = old_coordinate + 5

    evaluations = []
    def evaluate(*args, candidate, **kwargs):
        evaluations.append(candidate.expression.item())
        assert candidate.expression.item() == 1.0
        return SimpleNamespace(total=(candidate.expression.item() - target) ** 2), None

    scales = BlockVector(step.identity, step.local.new_full((1, 1), 2))
    operations = OperationTimings(torch.device("cpu")) if instrumented else None
    result, reason, (norm, scaled, predicted, actual, ratio) = _trial_step(
        None, None, parameters, base, position, layout, blocks, scales, step, slice(0, 1),
        (old_coordinate - target) ** 2, SimpleNamespace(evaluate=evaluate), operations=operations,
    )
    expected = 1.0 - old_coordinate
    assert result is not None and reason == "accepted"
    assert float(base.expression[0, 0]) == old_coordinate
    assert norm == expected
    assert scaled == expected / 2
    assert predicted == pytest.approx(10 * expected - expected ** 2)
    assert actual == pytest.approx(predicted)
    assert ratio == pytest.approx(1)
    assert evaluations == [1.0]
    if operations is not None:
        assert operations.record()["calls"] == {"trial_objective": 1}


def test_bound_mask_only_freezes_outward_expression_directions():
    identity = torch.empty(0, dtype=torch.float64)
    local = identity.new_tensor([[-1, -1, 1, 1, 0, 1]])
    gradient = identity.new_tensor([[1, -1, 1, -1, 2, -3]])
    mask = bound_mask(BlockVector(identity, local), BlockVector(identity, gradient), slice(0, 5), 1.0)
    assert mask.tolist() == [[True, False, False, True, False, False]]


@pytest.mark.parametrize("mode", ["legacy", "rank_aware", "rejected", "rounding"])
def test_observable_displacement_guards_fp64_stationarity(monkeypatch, mode):
    reference = torch.empty(0, dtype=torch.float64)
    design = reference.new_tensor([[1., 1., 0.], [0., 1e-7, 0.]])
    origin = reference.new_tensor([2e16, 2e16, 3.] if mode == "rounding" else [0., 0., 3.])
    target = reference.new_tensor([0., 1e-9])
    stage = Stage("joint", 2, ("identity",), .01)
    options = LevenbergMarquardtConfig(
        fp64_square_root=True, rank_aware=mode != "legacy", native_step_tolerance=1e-7,
        scaled_gradient_tolerance=1e-12, initial_damping=1e-8, max_trials=1,
    )
    config = FitConfig(lm=options, stages=(stage,), identity_weight=0., expression_weight=0.)
    values = ParameterValues(origin.clone(), None, None, None, None)
    parameters = SimpleNamespace(
        identity=values.identity,
        config=config,
        values=lambda: values,
        focal_factors=lambda: None,
    )

    class Data:
        counts = torch.tensor([1])

        def __len__(self):
            return 1

    def residual(coordinates):
        displacement = coordinates - origin
        r = design @ displacement - target
        if mode == "rejected":
            r = r + reference.new_tensor([1., 0.]) * (1000. * displacement[1] ** 2)
        return r

    def linearize(data, parameters, layout, position):
        return SquareRootBlocks.create(design[None], residual(position.identity)[None], 3, 1)

    measurements = FitMeasurements(torch.device("cpu"))
    def evaluate(*args, candidate, **kwargs):
        loss = float(residual(candidate.identity).square().sum())
        return LossValues(loss, loss, 0., 0., 0., 0.), None

    monkeypatch.setattr(levenberg_marquardt, "square_root_blocks", linearize)
    monkeypatch.setattr(measurements, "evaluate", evaluate)
    # This analytic nonlinear fixture has no raster addition. Its diagnostic
    # reports identical FP64 evaluations, not fabricated resolution evidence.
    def precision(data, parameters, values, **kwargs):
        r = residual(values.identity)
        loss = float(r.square().sum())
        return r, r, loss, loss, 0., 0.
    monkeypatch.setattr(levenberg_marquardt, "fp64_raster_precision", precision)
    loss = float(target.square().sum())
    initial = measurements.initial_objective = LossValues(loss, loss, 0., 0., 0., 0.)
    final, _, status, reason = levenberg_marquardt.fit_stage(
        SimpleNamespace(reference=reference), Data(), parameters, stage, stage.groups,
        initial, None, measurements, lambda *args: None,
    )
    first = measurements.linearizations[0]
    assert first.scaled_gradient_norm < options.scaled_gradient_tolerance
    assert first.minimum_damping_probe_native_norm < options.native_step_tolerance
    if mode == "legacy":
        assert status == "converged" and not measurements.trials
        return
    assert first.rank_aware["nullity"] == 1
    correction = first.rank_aware["undamped_correction"]
    assert correction["observable_native_l2"] > .01
    assert correction["linearized_observation_l2"] == pytest.approx(1e-9, rel=1e-12, abs=0.)
    if mode == "rounding":
        assert status == "stopped" and "rounding" in reason and not measurements.trials
    else:
        trial, = measurements.trials
        assert trial.step_kind == "rank_aware_undamped" and trial.damping == 0.
        assert trial.predicted_reduction == pytest.approx(initial.total, rel=1e-12, abs=0.)
        if mode == "rank_aware":
            assert trial.accepted and status == "converged" and "null space" in reason
            assert trial.actual_reduction == pytest.approx(trial.predicted_reduction, rel=1e-12, abs=0.)
            assert trial.displacement["numerical_null_native_l2"] < 1e-14
            assert final.total < 1e-30
            torch.testing.assert_close(parameters.identity, reference.new_tensor([-.01, .01, 3.]))
        else:
            assert not trial.accepted and trial.actual_reduction < 0 and status == "no_acceptable_step"
            assert final.total == initial.total
            assert not first.rank_aware["precision_evidence"]["precision_limited"]
    assert parameters.identity[-1] == origin[-1]
    record = json.loads(json.dumps(optimization_record(measurements.diagnostics()), allow_nan=False))
    decoded = _decode_optimization(record, config, 1, legacy=False)
    assert decoded.linearizations[0].rank_aware == first.rank_aware
    assert decoded.trials == tuple(measurements.trials)
    if mode != "rank_aware":
        assert torch.equal(parameters.identity, origin)


@pytest.mark.parametrize("diagnostics", [False, True])
def test_rank_factorization_is_deferred_until_stationarity(monkeypatch, diagnostics):
    reference = torch.empty(0, dtype=torch.float64)
    stage = Stage("joint", 1, ("identity",), .01)
    options = LevenbergMarquardtConfig(fp64_square_root=True, rank_aware=True,
        rank_diagnostics_every_linearization=diagnostics, native_step_tolerance=1e-7,
        scaled_gradient_tolerance=1e-12)
    config = FitConfig(lm=options, stages=(stage,), identity_weight=0., expression_weight=0.)
    values = ParameterValues(reference.new_tensor([0., 0.]), None, None, None, None)
    parameters = SimpleNamespace(identity=values.identity, config=config, values=lambda: values,
                                 focal_factors=lambda: None)

    class Data:
        counts = torch.tensor([1])
        def __len__(self):
            return 1

    design = torch.eye(2, dtype=reference.dtype)
    target = reference.new_tensor([1., 2.])
    def residual(point):
        return design @ point - target
    def linearize(data, parameters, layout, position, *, operations=None):
        return SquareRootBlocks.create(design[None], residual(position.identity)[None], 2, 1)
    def evaluate(*args, candidate, **kwargs):
        loss = float(residual(candidate.identity).square().sum())
        return LossValues(loss, loss, 0., 0., 0., 0.), None
    measurements = FitMeasurements(torch.device("cpu"), profile_operations=True)
    monkeypatch.setattr(levenberg_marquardt, "square_root_blocks", linearize)
    monkeypatch.setattr(measurements, "evaluate", evaluate)
    initial = LossValues(5., 5., 0., 0., 0., 0.)
    final, _, status, _ = levenberg_marquardt.fit_stage(
        SimpleNamespace(reference=reference), Data(), parameters, stage, stage.groups,
        initial, None, measurements, lambda *args: None,
    )
    assert final.total < initial.total and status == "budget_exhausted"
    record = measurements.linearizations[0].rank_aware
    assert record["performed"] is diagnostics
    assert record["reason"] == ("explicit_diagnostics" if diagnostics else "gradient_not_ready")
    assert measurements.operations.record()["calls"].get("rank_aware_shared_svd", 0) == int(diagnostics)
    assert measurements.trials[0].accepted
    assert FitConfig.from_dict(config.to_dict()) == config


def test_rank_aware_raster_precision_limit_is_distinct_from_convergence(monkeypatch):
    reference = torch.empty(0, dtype=torch.float64)
    # Two nearly parallel columns, a true numerical null coordinate and a
    # retained weak direction. The native raster residual is almost orthogonal
    # to the retained span; its significant native correction is sub-ULP in
    # observations, unlike the resolvable weak-mode test above.
    strong = reference.new_tensor([1., -1., 0., 0.])
    weak = reference.new_tensor([1., 1., -1.75, 0.])
    design = torch.stack((strong, strong + 1e-11 * weak, torch.zeros_like(strong)), dim=1)
    h = 2.**-52
    product0 = h * reference.new_tensor([.9, .9, .6, 0.])
    offset = torch.ones_like(product0)
    origin = reference.new_tensor([0., 0., 3.])
    stage = Stage("joint", 2, ("identity",), .01)
    options = LevenbergMarquardtConfig(fp64_square_root=True, rank_aware=True,
        native_step_tolerance=1e-7, scaled_gradient_tolerance=1e-12,
        initial_damping=1e-8, max_trials=2)
    config = FitConfig(lm=options, stages=(stage,), identity_weight=0., expression_weight=0.)
    values = ParameterValues(origin.clone(), None, None, None, None)
    parameters = SimpleNamespace(identity=values.identity, config=config, values=lambda: values,
                                 focal_factors=lambda: None)

    class Data:
        counts = torch.tensor([2])
        def __len__(self):
            return 1

    def precision(data, parameters, values, **kwargs):
        p = product0 + design @ (values.identity - origin)
        r, c, a, b = raster_residual_roundoff(p + offset, p, offset, offset)
        return r, c, float(r.square().sum()), float(c.square().sum()), float(a.norm()), float(b.norm())
    def linearize(data, parameters, layout, position):
        r = precision(None, None, SimpleNamespace(identity=position.identity))[0]
        return SquareRootBlocks.create(design[None], r[None], 3, 1)
    def evaluate(*args, candidate, **kwargs):
        loss = precision(None, None, candidate)[2]
        return LossValues(loss, loss, 0., 0., 0., 0.), None
    measurements = FitMeasurements(torch.device("cpu"))
    monkeypatch.setattr(levenberg_marquardt, "square_root_blocks", linearize)
    monkeypatch.setattr(levenberg_marquardt, "fp64_raster_precision", precision)
    monkeypatch.setattr(measurements, "evaluate", evaluate)
    loss = precision(None, None, values)[2]
    initial = LossValues(loss, loss, 0., 0., 0., 0.)
    final, _, status, reason = levenberg_marquardt.fit_stage(
        SimpleNamespace(reference=reference), Data(), parameters, stage, stage.groups,
        initial, None, measurements, lambda *args: None,
    )
    rank = measurements.linearizations[0].rank_aware
    assert rank["rank"] == 2 and rank["nullity"] == 1
    assert rank["undamped_correction"]["observable_native_l2"] > options.native_step_tolerance
    assert status == "stopped" and reason.startswith("precision_limited_raster_roundoff:")
    assert rank["termination_reason_code"] == "precision_limited_raster_roundoff"
    assert rank["precision_evidence"]["precision_limited"]
    assert not rank["precision_evidence"]["certified_end_to_end"]
    assert all(not trial.accepted for trial in measurements.trials)
    assert torch.equal(parameters.identity, origin) and final == initial
    records = optimization_record(measurements.diagnostics())
    decoded = _decode_optimization(json.loads(json.dumps(records, allow_nan=False)), config, 1, legacy=False)
    assert decoded.linearizations[0].rank_aware == rank


@pytest.mark.parametrize("kind", ["resolvable", "nonlinear", "no_roundoff", "replay_mismatch"])
def test_raster_evidence_rejects_counterexamples(kind):
    dtype = torch.float64
    r0 = torch.tensor([1e-16], dtype=dtype)
    c0 = torch.tensor([1.5e-16], dtype=dtype)
    r1 = r0.clone()
    c1 = torch.tensor([.5e-16], dtype=dtype)
    predicted, actual, motion = 1e-33, 0., 5e-17
    if kind == "resolvable":
        motion = 1e-10
    elif kind == "nonlinear":
        r1 = c1 = torch.tensor([1e-7], dtype=dtype)
        actual = float(r0.square().sum() - r1.square().sum())
    elif kind == "no_roundoff":
        c0, c1 = r0, r1
    else:
        actual = -1.
    def state(r, c):
        return r, c, float(r.square().sum()), float(c.square().sum()), 0., 0.
    evidence = levenberg_marquardt._raster_trial_evidence(state(r0, c0), state(r1, c1), predicted, actual, motion)
    assert not evidence["unresolved"]


@pytest.mark.parametrize("kind,expected", [
    ("plateau", "observed_raster_plateau_with_compensated_descent"),
    ("undamped_sign", "raster_roundoff_changes_reduction_sign"),
    ("resolvable_undamped", "insufficient_evaluation_resolution_evidence"),
    ("no_undamped", "insufficient_evaluation_resolution_evidence"),
    ("zero_prediction", "insufficient_evaluation_resolution_evidence"),
    ("no_motion", "insufficient_evaluation_resolution_evidence"),
    ("no_compensated_descent", "insufficient_evaluation_resolution_evidence"),
    ("native_motion", "insufficient_evaluation_resolution_evidence"),
    ("replay_mismatch", "insufficient_evaluation_resolution_evidence"),
])
def test_raster_plateau_evidence_requires_unresolved_tested_reductions(kind, expected):
    r0 = torch.tensor([1e-16], dtype=torch.float64)
    c0 = torch.tensor([1.5e-16], dtype=torch.float64)
    def state(r, c):
        return r, c, float(r.square().sum()), float(c.square().sum()), 0., 0.
    current = state(r0, c0)
    # The undamped step worsens both evaluations. The damped step has a
    # strictly improving compensated residual but an unchanged raster residual.
    undamped = state(r0 + 1e-17, c0 + 1e-17)
    damped = state(r0.clone(), c0 - 1e-17)
    def evidence(candidate, name, predicted=1e-33, motion=1e-17, actual=None):
        if actual is None:
            actual = current[2] - candidate[2]
        return levenberg_marquardt._raster_trial_evidence(
            current, candidate, predicted, actual, motion) | {"kind": name}
    u = evidence(undamped, "rank_aware_undamped")
    d = evidence(damped, "damped")
    assert u["unresolved"] and not u["sign_disagreement"]
    assert d["unresolved"] and d["sign_disagreement"]
    assert d["native_observation_change_l2"] == 0
    assert d["compensated_observation_change_l2"] > 0
    tested = [u, d]
    if kind == "undamped_sign":
        tested[0] = evidence(damped, "rank_aware_undamped")
    elif kind == "resolvable_undamped":
        tested[0] = evidence(undamped, "rank_aware_undamped", motion=1e-10)
    elif kind == "no_undamped":
        tested = [d]
    elif kind == "zero_prediction":
        tested[1] = evidence(damped, "damped", predicted=0.)
    elif kind == "no_motion":
        tested[1] = evidence(damped, "damped", motion=0.)
    elif kind == "no_compensated_descent":
        tested[1] = evidence(current, "damped")
    elif kind == "native_motion":
        tested[1] = evidence(state(r0 + 1e-18, c0 - 1e-17), "damped")
    elif kind == "replay_mismatch":
        tested[1] = evidence(damped, "damped", actual=-1.)
    assert levenberg_marquardt._raster_resolution_reason(tested) == expected
