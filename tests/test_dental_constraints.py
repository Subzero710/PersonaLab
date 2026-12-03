"""Regression checks for the constrained solver, without generated head data."""

from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from persona_lab.fitting.dental_constraints import DentalConstraints, barrier_rows, _barrier_system
from persona_lab.fitting.square_root import SquareRootBlocks, square_root_step


def test_barrier_rows_match_exact_interval_derivatives():
    point = torch.tensor([.12, -.04], dtype=torch.float64, requires_grad=True)
    j = torch.tensor([[.5, -.8], [-.3, .9], [1., 1.]], dtype=torch.float64)
    lo = torch.tensor([.3, .5, .2], dtype=torch.float64) + j @ point
    hi = torch.tensor([.7, .3, .6], dtype=torch.float64) - j @ point
    mu = .03
    cost = -mu * (lo.log().sum() + hi.log().sum())
    grad, = torch.autograd.grad(cost, point, create_graph=True)
    hess = torch.stack([torch.autograd.grad(grad[i], point, retain_graph=True)[0] for i in range(len(point))])
    residual, jac = barrier_rows((lo.detach(), hi.detach()), j, mu)
    torch.testing.assert_close(jac.mT @ residual, grad.detach())
    torch.testing.assert_close(jac.mT @ jac, hess)
    with pytest.raises(ValueError, match="strictly feasible"):
        barrier_rows((lo.detach() * 0, hi.detach()), j, mu)


def test_block_barrier_counts_neutral_once():
    d = torch.float64
    j = torch.tensor([[[2., .1], [.2, 1.]], [[1., .3], [.2, 2.]]], dtype=d)
    r = torch.tensor([[.2, -.3], [.1, -.4]], dtype=d)
    system = SquareRootBlocks.create(j, r, 1, 2)
    neutral = torch.tensor([.4, .6], dtype=d)
    jn = torch.tensor([[1.], [-.5]], dtype=d)
    posed = torch.tensor([[.3, .6], [.7, .2]], dtype=d)
    jp = torch.tensor([[[1., -.2], [.4, .9]], [[.7, .8], [.3, -.5]]], dtype=d)
    slacks = lambda x: (x, 1 - x)
    mu = .01
    domain = SimpleNamespace(metrics=SimpleNamespace(slacks=slacks))
    augmented = _barrier_system(system, domain, (neutral, jn, posed, jp), mu)
    rn, an = barrier_rows(slacks(neutral), jn, mu)
    rp, ap = barrier_rows(slacks(posed), jp, mu)
    aa = torch.cat((j, ap), 1)
    rr = torch.cat((r, rp), 1)
    dense = torch.zeros((2 * aa.shape[1] + len(rn), 3), dtype=d)
    for i in range(2):
        rows = slice(i*aa.shape[1], (i+1)*aa.shape[1])
        dense[rows, 0] = aa[i, :, 0]
        dense[rows, 1+i] = aa[i, :, 1]
    dense[-len(rn):, :1] = an
    residual = torch.cat((rr.flatten(), rn))
    scales = augmented.scales(1e-12)
    step, _ = square_root_step(augmented, scales, .01, torch.zeros((2, 1), dtype=torch.bool))
    scaling = torch.cat((scales.identity, scales.local.flatten()))
    aj = dense * scaling
    expect = scaling * torch.linalg.lstsq(torch.cat((aj, .1 * torch.eye(3, dtype=d))),
                 torch.cat((-residual, torch.zeros(3, dtype=d)))).solution
    torch.testing.assert_close(torch.cat((step.identity, step.local.flatten())), expect)


def test_actual_native_asset_envelope():
    asset = os.environ.get("PERSONALAB_GNM_MODEL_FILE")
    path = os.environ.get("PERSONALAB_DENTAL_ENVELOPE")
    if asset is None or path is None:
        pytest.skip("This regression requires the authenticated native asset and real Teeth3DS envelope")
    from persona_lab.benchmark.model import load_benchmark_model
    model = load_benchmark_model(asset, dtype="float64", device=os.environ.get("PERSONALAB_TEST_DEVICE", "cpu"))
    domain = DentalConstraints(model, SimpleNamespace(dental_envelope=path,
        dental_envelope_sha256=sha256(Path(path).read_bytes()).hexdigest()))
    head, ref = model.head, model.reference
    identity = ref.new_zeros(head.identity_dim)
    expression = ref.new_zeros((1, head.expression_dim))
    rotations = ref.new_zeros((1, head.num_joints, 3))
    translation = ref.new_zeros((1, 3))
    compact = domain.geometry(identity, expression, rotations, translation)
    full = head(identity[None], expression, rotations, translation)
    torch.testing.assert_close(compact, full[:, domain.metrics.native_tensor], rtol=1e-8, atol=1e-10)
    assert domain.metrics.report(domain.neutral(identity))["feasible"]
    from persona_lab.fitting.jacobian_columns import independent_column_jacobian
    point = identity.detach().requires_grad_()
    jac = independent_column_jacobian(domain.neutral(point), point, 16)
    assert jac.shape == (738, head.identity_dim)
    assert torch.isfinite(jac).all()
    assert torch.count_nonzero(jac) > 0
