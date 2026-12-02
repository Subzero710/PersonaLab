"""Dense least-squares oracles for V7 staged, regularized square-root QR."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from persona_lab.fitting.configuration import FitConfig, LevenbergMarquardtConfig
from persona_lab.fitting.levenberg_marquardt import StageCoordinates, regularization_blocks
from persona_lab.fitting.losses import regularization_residual
from persona_lab.fitting.observability import _joint_regularization, native_spectrum
from persona_lab.fitting import parameters as fitting_parameters
from persona_lab.fitting.schur import BlockVector
from persona_lab.fitting.square_root import SquareRootBlocks, compress_observation_rows, square_root_step


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('p,q', [(4, 3), (0, 3), (4, 0)])
@pytest.mark.parametrize('batch', [1, 3, 5])
@pytest.mark.parametrize('compression', [False, True])
def test_regularized_qr_matches_dense(device, p, q, batch, compression):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    n, m = 5, 12
    gen = torch.Generator().manual_seed(71)
    def rand(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.float64).to(device)
    a, b, r = rand(n, m, p), rand(n, m, q), rand(n, m)
    residual = BlockVector(rand(p), rand(n, q))
    slope = BlockVector(rand(p).abs(), rand(n, q).abs())
    if p:
        slope.identity[-1] = residual.identity[-1] = 0
    if q:
        slope.local[:, -1] = residual.local[:, -1] = 0
    j = torch.cat((a, b), -1)
    rr, jj = compress_observation_rows(j, r) if compression else (r, j)
    torch.testing.assert_close(rr.square().sum(), r.square().sum(), rtol=1e-12, atol=1e-12)
    system = SquareRootBlocks.create(jj, rr, p, batch,
                                     prior_residual=residual, prior_slope=slope)
    scales = system.scales(1e-12)
    fixed = torch.zeros_like(b[:, 0], dtype=torch.bool)
    if q:
        fixed[0, 0] = True
    damping = 3e-4
    step, _ = square_root_step(system, scales, damping, fixed)
    assert step.identity.dtype == step.local.dtype == torch.float64
    assert torch.equal(step.local[fixed], torch.zeros_like(step.local[fixed]))
    # Independent dense reference, confined to this test.
    matrix = torch.cat((a.flatten(0, 1), torch.block_diag(*b)), dim=1).cpu()
    slope_vector = torch.cat((slope.identity, slope.local.flatten())).cpu()
    matrix = torch.cat((matrix, torch.diag(slope_vector)))
    target = torch.cat((r.flatten(), residual.identity, residual.local.flatten())).cpu()
    actual = torch.cat((step.identity, step.local.flatten())).cpu()
    gradient = torch.cat((system.gradient.identity, system.gradient.local.flatten())).cpu()
    torch.testing.assert_close(gradient, matrix.T @ target, rtol=1e-12, atol=1e-12)
    raw_scale = torch.cat((scales.identity, scales.local.flatten())).cpu()
    torch.testing.assert_close(raw_scale, matrix.square().sum(0).rsqrt(), rtol=1e-12, atol=1e-12)
    scale = torch.cat((scales.identity, scales.local.masked_fill(fixed, 0).flatten())).cpu()
    augmented = torch.cat((matrix * scale, torch.eye(matrix.shape[1], dtype=matrix.dtype) * damping**.5))
    rhs = torch.cat((-target, torch.zeros(matrix.shape[1], dtype=matrix.dtype)))
    expected = torch.linalg.lstsq(augmented, rhs, driver='gels').solution * scale
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)
    reduction = float(target.square().sum() - (target + matrix @ actual).square().sum())
    assert reduction > 0
    assert system.predicted_reduction(step) == pytest.approx(reduction, rel=1e-11, abs=1e-11)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_native_l2_residual_gradient_and_view_accounting(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = FitConfig(identity_weight=0.8, expression_weight=0.3,
                       lm=LevenbergMarquardtConfig(fp64_square_root=True))
    identity = torch.tensor([0.5, -1.5], device=device, dtype=torch.float64, requires_grad=True)
    expression = identity.new_tensor([[0.2, -0.3], [0.1, 0.5]], requires_grad=True)
    weights = identity.new_tensor([0.8, 0.0])
    parameters = SimpleNamespace(config=config, identity=identity, expression=expression,
                                 region_weights={"identity": weights}, penalty_delta=lambda name, value, *_: value)
    layout = StageCoordinates(True, ("expression",), (2,))
    residual, slopes = regularization_blocks(parameters, layout, BlockVector(identity, expression))
    torch.testing.assert_close(residual.identity.square().sum(), identity.new_tensor(0.1))
    torch.testing.assert_close(residual.local.square().sum(), identity.new_tensor(0.02925))
    gradient = torch.autograd.grad(residual.identity.square().sum() + residual.local.square().sum(),
                                   (identity, expression))
    torch.testing.assert_close(gradient[0], identity.new_tensor([0.4, 0.0]), rtol=1e-14, atol=1e-15)
    torch.testing.assert_close(gradient[1], 0.15 * expression, rtol=1e-14, atol=1e-15)
    torch.testing.assert_close(slopes.identity, identity.new_tensor([0.4, 0.0]).sqrt())
    torch.testing.assert_close(slopes.local, torch.full_like(expression, 0.075 ** 0.5))
    jacobian = torch.autograd.functional.jacobian(
        lambda value: regularization_residual(parameters, "expression", value)[0].flatten(), expression,
    ).flatten(1)
    torch.testing.assert_close(jacobian, torch.eye(4, device=device, dtype=torch.float64) * 0.075 ** 0.5)

    split = torch.cat([regularization_residual(parameters, "expression", expression[i:i + 1], i, i + 1)[0]
                       for i in range(len(expression))])
    torch.testing.assert_close(split, residual.local, rtol=0, atol=0)
    parameters.expression = expression.repeat(2, 1)
    repeated, _ = regularization_blocks(parameters, layout, BlockVector(identity, parameters.expression))
    torch.testing.assert_close(repeated.identity, residual.identity, rtol=0, atol=0)
    torch.testing.assert_close(repeated.local.square().sum(), residual.local.square().sum())
    parameters.config = replace(config, identity_weight=0., expression_weight=0.)
    parameters.region_weights = {}
    zero, slopes = regularization_blocks(parameters, layout, BlockVector(identity, parameters.expression))
    assert not any(torch.count_nonzero(block) for block in (zero.identity, zero.local, slopes.identity, slopes.local))


def test_regularization_reports_data_nullspace_without_increasing_data_rank():
    data = torch.tensor([[2., 0., 0.], [0., 1., 0.]], dtype=torch.float64)
    data_spectrum, right = native_spectrum(data, 2)
    slopes = BlockVector(data.new_tensor([0.]), data.new_tensor([[0., 0.5]]))
    diagnostic = _joint_regularization(data, data_spectrum, right, slopes, data.new_tensor([1., 2., 3.]), None)
    assert data_spectrum["thresholds"]["1e-08"]["rank"] == 2
    assert diagnostic["combined_spectrum"]["thresholds"]["1e-08"]["rank"] == 3
    assert diagnostic["prior_nullspace_sensitivity_frobenius"] == 0.5
    assert diagnostic["prior_weakest_observable_sensitivity"] == 0.0
    assert diagnostic["prior_sensitivity_to_recovery_error"] == {
        "observable_part_l2": 0.0, "nullspace_part_l2": 1.5,
    }


@pytest.mark.parametrize("bad", [-1., float("nan"), float("inf")])
def test_invalid_native_regularization_settings_fail(bad):
    with pytest.raises(ValueError):
        FitConfig(identity_weight=bad)
    with pytest.raises(ValueError):
        FitConfig(expression_region_weights={"tongue": bad})


def test_native_anatomy_is_explicitly_disabled_or_rejected():
    disabled = FitConfig.from_dict({"anatomical_constraints": {}})
    assert disabled.anatomical_constraints == ()
    assert FitConfig.from_dict(disabled.to_dict()) == disabled
    for strength in (1., 0.):
        with pytest.raises(ValueError, match="Unsupported anatomical constraints"):
            FitConfig.from_dict({"anatomical_constraints": {"eyelid_eyeball": strength}})


def test_overlapping_native_region_overrides_fail(monkeypatch):
    groups = fitting_parameters.gnm_utils
    monkeypatch.setattr(groups, "identity_regions_indices", lambda _: {"head": [0], "alias": [0]})
    monkeypatch.setattr(groups, "expression_regions_indices", lambda _: {})
    head = SimpleNamespace(identity_names=("head_000",), expression_names=("pupils_000",), expression_dim=1)
    config = FitConfig(train_expression=(), identity_region_weights={"head": 0.1, "alias": 0.2})
    with pytest.raises(ValueError, match="Overlapping native identity regularization regions"):
        fitting_parameters.resolve_selection(SimpleNamespace(head=head), config)
