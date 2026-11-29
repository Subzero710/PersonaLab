"""Exact independent AD columns, including structurally unobserved coordinates."""
from dataclasses import replace

import pytest
import torch

from persona_lab.fitting.configuration import FitConfig, LevenbergMarquardtConfig
from persona_lab.fitting.jacobian_columns import independent_column_jacobian
from persona_lab.fitting.square_root import SquareRootBlocks, square_root_step


@pytest.mark.parametrize("chunk", [1, 3, 16])
@pytest.mark.parametrize("batch", [1, 3])
def test_columns_equal_independent_row_derivatives(chunk, batch):
    generator = torch.Generator().manual_seed(42)
    point = torch.randn(batch, 7, dtype=torch.float64, generator=generator).requires_grad_()
    def residual(x):
        a, b, c, d, e, f, unused = x.unbind(-1)
        return torch.stack((a.sin()+b*c, (a*d).exp(), b+e**2, d*f, c+e, a*0, f.cos()), dim=-1)
    expected = torch.stack([torch.autograd.functional.jacobian(residual, row.detach()) for row in point])
    actual = independent_column_jacobian(residual(point), point, chunk)
    torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-13)
    assert not actual[..., -1].count_nonzero()
    assert not actual[:, 5].count_nonzero()


def test_unbatched_columns():
    point = torch.tensor([0.3, -0.2, 0.9], dtype=torch.float64, requires_grad=True)
    residual = torch.stack((point[0]*point[1], point[0].cos()+point[2]))
    expected = torch.tensor([[-0.2, 0.3, 0.], [-torch.sin(point[0]).item(), 0., 1.]], dtype=point.dtype)
    torch.testing.assert_close(independent_column_jacobian(residual, point, 2), expected, atol=1e-14, rtol=0)


def test_explicit_column_config():
    with pytest.raises(ValueError, match="FP64"):
        LevenbergMarquardtConfig(jacobian_columns=16)
    with pytest.raises(ValueError):
        LevenbergMarquardtConfig(fp64_square_root=True, jacobian_columns=0)
    lm = LevenbergMarquardtConfig(fp64_square_root=True, jacobian_columns=16)
    config = FitConfig(lm=lm)
    assert FitConfig.from_dict(config.to_dict()) == config
    assert config.to_dict()["lm"]["jacobian_columns"] == 16
    assert "jacobian_columns" not in FitConfig().to_dict()["lm"]
    assert "jacobian_columns" not in replace(config, lm=replace(lm, jacobian_columns=None)).to_dict()["lm"]


@pytest.mark.parametrize("batch", [1, 3])
def test_full_width_rank_deficient_qr(batch):
    # Expanded widths, exact null columns, fewer residuals than local parameters.
    # Dense augmented least-squares is used only as an independent test reference.
    p, q, n, m = 253, 386, 3, 24
    rng = torch.Generator().manual_seed(15)
    j = torch.randn(n, m, p+q, dtype=torch.float64, generator=rng)
    j[..., 220:p] = 0
    j[..., p+351:p+383] = 0
    r = torch.randn(n, m, dtype=torch.float64, generator=rng)
    system = SquareRootBlocks.create(j, r, p, batch)
    scales = system.scales(1e-12)
    damping = 1e-3
    fixed = torch.zeros_like(scales.local, dtype=torch.bool)
    step, _ = square_root_step(system, scales, damping, fixed)
    a, b = j[..., :p], j[..., p:]
    full = torch.cat((a.flatten(0, 1), torch.block_diag(*b)), dim=1)
    scale = torch.cat((scales.identity, scales.local.flatten()))
    augmented = torch.cat((full * scale, torch.eye(p+n*q, dtype=j.dtype) * damping**0.5))
    rhs = torch.cat((-r.flatten(), torch.zeros(p+n*q, dtype=j.dtype)))
    expected = torch.linalg.lstsq(augmented, rhs, driver="gels").solution * scale
    actual = torch.cat((step.identity, step.local.flatten()))
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(step.identity[220:p], torch.zeros_like(step.identity[220:p]), rtol=0, atol=1e-8)
    torch.testing.assert_close(step.local[:, 351:383], torch.zeros_like(step.local[:, 351:383]), rtol=0, atol=1e-8)


def test_full_native_metrics_preserve_fixed_and_unobservable_errors():
    import numpy as np
    from types import SimpleNamespace
    from persona_lab.benchmark.metrics import native_coefficient_errors, native_vertex_errors, projection_summary
    names = tuple(f"p{i}" for i in range(253))
    truth = np.ones(253)
    predicted = truth.copy()
    predicted[-80:] = 0.
    result = native_coefficient_errors(predicted, truth, names, regions={"head": range(170), "teeth": range(173,253)},
                                       trainable=names[:170])
    assert result["global"]["coefficient_count"] == 253
    assert result["global"]["rmse"] == pytest.approx((80/253)**.5)
    assert result["teeth"]["rmse"] == 1.
    assert result["trainable"]["rmse"] == 0.
    assert result["fixed"]["coefficient_count"] == 83
    assert result["signed_errors_native_order"][-80:] == [-1.]*80
    x = np.zeros((17821,3))
    y = x.copy()
    y[:, 1] = 0.001
    model = SimpleNamespace(head=SimpleNamespace(num_vertices=17821, vertex_group_names=("all", "empty"),
                                  vertex_groups=torch.stack((torch.ones(17821), torch.zeros(17821)))))
    metrics = native_vertex_errors(model, y, x)
    assert metrics["full"]["vertex_count"] == 17821
    assert metrics["full"]["rms_mm"] == pytest.approx(1.)
    assert metrics["groups"]["empty"] is None
    projection = projection_summary(y[:, :2], x[:, :2], np.ones(17821, dtype=bool))
    assert projection["valid_count"] == 17821
    assert projection["rms_px"] == pytest.approx(.001)
    missing = projection_summary(y[:, :2], x[:, :2], np.zeros(17821, dtype=bool))
    assert missing["rms_px"] is None
