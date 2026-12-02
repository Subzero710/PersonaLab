"""FP64 QR algebra and explicit protocol selection without a GNM asset."""
from dataclasses import replace
import unittest

import pytest
import torch

from persona_lab.fitting.configuration import FitConfig, LevenbergMarquardtConfig, Stage, GROUPS
from persona_lab.fitting.schur import BlockVector
from persona_lab.fitting.square_root import (
    SquareRootBlocks, compress_observation_rows, rank_aware_blocks, square_root_step,
)
from persona_lab.benchmark.scalability_cases import case_matrix
from persona_lab.benchmark.scalability_report import _paired_rows


class SquareRootFP64Tests(unittest.TestCase):
    def _compare(self, device, batch):
        rng = torch.Generator().manual_seed(43)
        a = torch.randn(5, 16, 4, generator=rng, dtype=torch.float64)
        b = torch.randn(5, 16, 3, generator=rng, dtype=torch.float64)
        r = torch.randn(5, 16, generator=rng, dtype=torch.float64)
        a[..., 1] = a[..., 0] + 1e-6 * a[..., 1]
        a, b, r = (t.to(device) for t in (a, b, r))
        system = SquareRootBlocks.create(torch.cat((a, b), dim=-1), r, 4, batch)
        scales = system.scales(1e-12)
        fixed = torch.zeros_like(scales.local, dtype=torch.bool)
        fixed[0, 1] = True
        damping = 1e-12
        step, _ = square_root_step(system, scales, damping, fixed)
        self.assertEqual(step.identity.dtype, torch.float64)
        self.assertEqual(step.local.device, torch.device(device))
        self.assertTrue(torch.all(step.local[fixed] == 0))
        # Independent dense augmented QR, test only. No normal equations.
        j = torch.cat((a.flatten(0, 1), torch.block_diag(*b)), dim=1).cpu()
        scale = torch.cat((scales.identity, scales.local.masked_fill(fixed, 0).flatten())).cpu()
        augmented = torch.cat((j * scale, torch.eye(j.shape[1], dtype=j.dtype) * damping**.5))
        rhs = torch.cat((-r.flatten().cpu(), torch.zeros(j.shape[1], dtype=j.dtype)))
        expected = torch.linalg.lstsq(augmented, rhs, driver='gels').solution * scale
        actual = torch.cat((step.identity, step.local.flatten())).cpu()
        torch.testing.assert_close(actual, expected, rtol=2e-8, atol=2e-8)
        reference = float(r.square().sum().cpu() - (r.flatten().cpu() + j @ actual).square().sum())
        self.assertAlmostEqual(system.predicted_reduction(step), reference, delta=1e-8)
        self.assertGreater(reference, 0)

    def test_cpu(self):
        for batch in (1, 2, 5):
            with self.subTest(batch=batch):
                self._compare('cpu', batch)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda(self):
        self._compare('cuda:0', 2)

    def test_mixed_precision_rejected(self):
        with self.assertRaises(ValueError):
            SquareRootBlocks.create(torch.zeros(2, 4, 3, dtype=torch.float64), torch.zeros(2, 4), 1, 2)

    def test_explicit_config_and_roundtrip(self):
        lm = LevenbergMarquardtConfig(fp64_square_root=True)
        config = FitConfig(camera_mode='estimated', camera_model='perspective', focal_mode='per-observation',
                           initial_focal_factor=1.5, identity_weight=0, expression_weight=0,
                           stages=(Stage('joint', 200, GROUPS, .02),), lm=lm)
        self.assertTrue(config.lm.uses_square_root)
        self.assertEqual(config.to_dict()['lm']['arithmetic_dtype'], 'float64')
        self.assertEqual(FitConfig.from_dict(config.to_dict()), config)
        self.assertFalse(FitConfig().lm.uses_square_root)
        self.assertNotIn('fp64_square_root', FitConfig().to_dict()['lm'])
        with self.assertRaises(ValueError):
            replace(lm, arithmetic_dtype='float32')
        regularized = replace(config, identity_weight=1e-6, expression_weight=2e-5,
                              stages=FitConfig().stages)
        self.assertEqual(FitConfig.from_dict(regularized.to_dict()), regularized)
        with self.assertRaises(ValueError):
            replace(config, solver='adam')

    def test_batch32_primary_reuse(self):
        rows = case_matrix(seeds=(42,), counts=(100,), devices=('cpu',), batch_size=32, dtype='float64')
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r['dtype'] == 'float64' for r in rows))
        self.assertEqual(rows[-1]['reuse_case'], rows[0]['case'])
        records = [r | {'report_case': 'report.json#/cases/0' if 'reuse_case' in r else f'report.json#/cases/{i}'}
                   for i, r in enumerate(rows)]
        self.assertEqual(len(list(_paired_rows(records))), 5)



def test_compressed_wide_rank_deficient_system_preserves_predictions():
    jac = torch.tensor([[[1., 2., 2., 0.], [0., 0., 0., 0.]]], dtype=torch.float64)
    residual = jac.new_tensor([[3., -1.]])
    r, j = compress_observation_rows(jac, residual)
    point = BlockVector(jac.new_tensor([.25, .125]), jac.new_tensor([[.5, .7]]))
    before, after = (SquareRootBlocks.create(matrix, values, 2, 1)
                     for matrix, values in ((jac, residual), (j, r)))
    assert after.predicted_reduction(point) == before.predicted_reduction(point)
    for _, system in enumerate((before, after)):
        scales = system.scales(1e-12)
        step, _ = square_root_step(system, scales, 1e-4, torch.zeros_like(scales.local, dtype=torch.bool))
        assert step.local[0, -1] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("scenario", ["full_rank", "poorly_conditioned", "coupled_null",
                                     "local_only", "shared_wide", "rank_zero"])
@pytest.mark.parametrize("compression", [False, True])
def test_rank_aware_step_and_projection_match_dense_svd(device, scenario, compression):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    n = 3
    p, q, m = {
        "local_only": (0, 3, 10), "shared_wide": (5, 0, 1),
    }.get(scenario, (3, 3, 10))
    rng = torch.Generator().manual_seed(92)
    a = torch.randn(n, m, p, dtype=torch.float64, generator=rng)
    b = torch.randn(n, m, q, dtype=torch.float64, generator=rng)
    if scenario == "poorly_conditioned":
        a[..., 1] = a[..., 0] + 1e-7 * a[..., 1]
        a[..., 2] *= 1e-10
    if scenario == "coupled_null":
        b[..., 1] = b[..., 0]
        b[..., 2] = 0.
        a[..., 0] = b[..., 0] * torch.tensor([1., -2., 3.], dtype=a.dtype)[:, None]
        a[..., 2] = 0.
    if scenario == "rank_zero":
        a.zero_()
        b.zero_()
    r = torch.randn(n, m, dtype=torch.float64, generator=rng)
    dense = torch.cat((a.flatten(0, 1), torch.block_diag(*b)), dim=1)
    jacobian, residual = torch.cat((a, b), dim=-1).to(device), r.to(device)
    if compression:
        residual, jacobian = compress_observation_rows(jacobian, residual)
    fixed = torch.zeros((n, q), dtype=torch.bool, device=device)
    if q:
        fixed[1, -1 if scenario != "coupled_null" else 1] = True
    split = lambda v: BlockVector(v[:p].to(device), v[p:].reshape(n, q).to(device))
    flatten = lambda v: torch.cat((v.identity, v.local.flatten())).cpu()
    for batch in (1, n):
        system = SquareRootBlocks.create(jacobian, residual, p, batch)
        scales = system.scales(1e-12)
        free_scale = flatten(BlockVector(scales.identity, scales.local.masked_fill(fixed, 0)))
        design = dense * free_scale
        free = free_scale > 0
        free_design = design[:, free]

        u, s, vh_free = torch.linalg.svd(
            free_design, full_matrices=False,
        )

        keep = (
            s > torch.finfo(s.dtype).eps
            * max(free_design.shape) * s[0]
        )

        vh = design.new_zeros((s.numel(), design.shape[1]))
        vh[:, free] = vh_free

        expected = -vh[keep].mT @ (
            (u[:, keep].mT @ r.flatten()) / s[keep]
        )

        assert torch.count_nonzero(expected[~free]) == 0
        factors = rank_aware_blocks(
            system, scales, fixed, (m,) * n, relative_tolerance=None, weak_limit=1e-4,
        )
        assert factors.diagnostics["rank"] == int(keep.sum())
        assert factors.diagnostics["nullity"] == int((free_scale > 0).sum() - keep.sum())
        assert torch.count_nonzero(factors.correction.local[fixed]) == 0
        actual = flatten(factors.correction)
        tolerance = 2e-7 if scenario == "poorly_conditioned" else 3e-12
        torch.testing.assert_close(actual / flatten(scales), expected, atol=tolerance, rtol=tolerance)
        change = design @ expected
        expected_reduction = float((-change * (2 * r.flatten() + change)).sum())
        assert system.predicted_reduction(factors.correction) == pytest.approx(
            expected_reduction, rel=tolerance, abs=tolerance,
        )

        y = torch.linspace(-0.6, .9, len(expected), dtype=r.dtype).masked_fill(free_scale == 0, 0)
        observable, null = factors.project(split(y * free_scale), scales)
        visible = flatten(observable) / flatten(scales)
        invisible = flatten(null) / flatten(scales)
        torch.testing.assert_close(visible, vh[keep].mT @ (vh[keep] @ y), atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(visible + invisible, y, atol=5e-14, rtol=5e-14)
        assert abs(float(visible @ invisible)) <= tolerance
        assert torch.linalg.vector_norm(design @ invisible) <= tolerance


def test_rank_aware_config_requires_explicit_data_only_fp64():
    with pytest.raises(ValueError, match="requires explicit FP64"):
        LevenbergMarquardtConfig(rank_aware=True)
    with pytest.raises(ValueError, match="displacement tolerance"):
        LevenbergMarquardtConfig(fp64_square_root=True, rank_aware=True)
    lm = LevenbergMarquardtConfig(fp64_square_root=True, rank_aware=True,
                                  native_step_tolerance=1e-7, rank_relative_tolerance=1e-13)
    with pytest.raises(ValueError, match="data-only"):
        FitConfig(lm=lm)
    config = FitConfig(lm=lm, identity_weight=0., expression_weight=0.)
    with pytest.raises(ValueError, match="data-only"):
        replace(config, identity_region_weights={"eyes": 1e-7})
    assert FitConfig.from_dict(config.to_dict()) == config
    assert "rank_aware" not in FitConfig().to_dict()["lm"]


def test_every_linearization_rank_diagnostics_require_rank_aware_opt_in():
    with pytest.raises(ValueError, match="Every-linearization rank diagnostics"):
        LevenbergMarquardtConfig(rank_diagnostics_every_linearization=True)
    assert "rank_diagnostics_every_linearization" not in FitConfig().to_dict()["lm"]
