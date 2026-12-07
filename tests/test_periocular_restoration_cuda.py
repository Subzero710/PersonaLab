"""FP64 qualification of the restoration algebra (explicit CPU/CUDA tests)."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from persona_lab.fitting.contact_rows import contact_values, restoration_bounds
from persona_lab.fitting.schur import BlockVector
from persona_lab.fitting.sqp import (_CorrectionQR, _project_correction,
    _worst_correction_margin, InequalityBlock, ProjectionBudgetExhausted)


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        if os.environ.get("PERSONALAB_REQUIRE_CUDA_SPATIAL") == "1":
            pytest.fail("CUDA qualification explicitly required")
        pytest.skip("CUDA device unavailable")
    return torch.device(request.param)


def t(data, device):
    return torch.tensor(data, dtype=torch.float64, device=device)


def test_incremental_qr_append_drop(device):
    rng = np.random.default_rng(31)
    matrix = t(rng.normal(size=(64, 15)), device)
    matrix = matrix / matrix.norm(dim=0)
    qr = _CorrectionQR(matrix[:, 0])
    active = []
    for col in range(matrix.shape[1]):
        top, z = qr.split(matrix[:, col])
        qr.append(top, z, z.norm())
        active.append(col)
        if col in (4, 8, 12):
            idx = 1
            qr.remove(idx)
            del active[idx]
        torch.testing.assert_close(qr.q @ qr.r, matrix[:, active], atol=5e-14, rtol=5e-14)
        torch.testing.assert_close(qr.q.mT @ qr.q,
            torch.eye(len(active), dtype=torch.float64, device=device),
            atol=5e-14, rtol=5e-14)


def test_projection_certificate(device):
    # A known optimum, with redundant constraints and nonzero multipliers.
    for seed in range(12):
        rng = np.random.default_rng(seed)
        active = t(rng.normal(size=(8, 24)), device)
        active = torch.linalg.qr(active.mT, mode="reduced").Q.mT
        lam = t(rng.uniform(.3, 1.5, size=8), device)
        optimum = active.mT @ lam
        extra = t(rng.normal(size=(64, 24)), device)
        matrix = torch.cat((extra, active, active[:3]), dim=0)
        slack = -(matrix @ optimum)
        slack[:64] += t(rng.uniform(.1, 3., size=64), device)
        slack[-3:] += .1
        fac = SimpleNamespace(target=torch.zeros_like(optimum),
            step=lambda x: BlockVector(x, x.new_empty((0, 0))),
            row=lambda a, b, obs: a)
        blocks = [InequalityBlock(slack[:35], matrix[:35], None, "a"),
                  InequalityBlock(slack[35:], matrix[35:], None, "b")]
        white, rows, dual = _project_correction(fac, blocks, return_active=True)
        torch.testing.assert_close(white, optimum, atol=1e-10, rtol=1e-10)
        assert bool((dual >= -1e-12).all())
        normals = torch.stack([blocks[k].row(j)[0] for k, j in rows])
        torch.testing.assert_close(white, normals.mT @ dual, atol=1e-10, rtol=1e-10)
        assert float((slack + matrix @ white).min()) >= -1e-12


def test_budget_unknown_not_infeasible(device):
    v = t([0.], device)
    fac = SimpleNamespace(target=v, step=lambda x: BlockVector(x, x.new_empty((0, 0))),
                          row=lambda a, b, obs: a)
    block = InequalityBlock(t([-1.], device), t([[1.]], device), None, "a")
    with pytest.raises(ProjectionBudgetExhausted):
        _project_correction(fac, [block], max_updates=0)
    torch.testing.assert_close(_project_correction(fac, [block], max_updates=1),
                               t([1.], device), atol=1e-14, rtol=0)


def test_batched_margin_checks_ties_and_nan(device):
    step = BlockVector(t([0.], device), t([], device))
    row = lambda v: InequalityBlock(t(v, device), t([[1.], [1.]], device), None, "a")
    assert _worst_correction_margin([row([-2., -2.]), row([-2., 0.])], step) == (-2., (0, 0))
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        _worst_correction_margin([row([-2., 0.]), row([float("nan"), 0.])], step)


def test_vectorized_contact_values_and_jacobian(device):
    rng = np.random.default_rng(11)
    ids = np.arange(30)
    point = t(rng.normal(size=(30, 3)), device).requires_grad_()
    items = []
    for i in range(45):
        n = 2 if i % 3 == 0 else 4
        items.append(SimpleNamespace(vertices=tuple(rng.choice(ids, n, replace=False)),
            weights=tuple(rng.normal(size=n)), direction=tuple(rng.normal(size=3)),
            offset=float(rng.normal())))
    def reference(x):
        return torch.stack([((x[list(item.vertices)] * x.new_tensor(item.weights)[:, None])
                     .sum(0) @ x.new_tensor(item.direction) + item.offset) / .13
                     for item in items])
    actual = lambda x: contact_values(x, ids, items, .13)
    torch.testing.assert_close(actual(point), reference(point), atol=1e-12, rtol=1e-13)
    a = torch.autograd.functional.jacobian(actual, point, vectorize=True)
    b = torch.autograd.functional.jacobian(reference, point, vectorize=True)
    torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-13)


def test_restoration_does_not_relax_individual_contacts(device):
    s = t([-0.2, -0.01, 0., .03], device)
    matrix = t([[1.], [-1.], [1.], [-1.]], device)
    contact = InequalityBlock(s, matrix, None, "periocular_contact")
    shape = InequalityBlock(s, matrix, None, "periocular_stretch_upper")
    a, b = restoration_bounds([contact, shape], .05)
    torch.testing.assert_close(a.slack, t([-.15, 0., 0., .03], device),
                               atol=1e-15, rtol=0)
    torch.testing.assert_close(b.slack, s + .05, atol=0, rtol=0)
    assert a.shared is matrix and b.shared is matrix


def test_rejected_new_contact_reprojects_same_origin(monkeypatch):
    from contextlib import nullcontext
    import persona_lab.fitting.periocular_restore as module

    tensor = lambda x: torch.tensor(x, dtype=torch.float64)
    point = BlockVector(tensor([0., 0.]), tensor([[0.]]))
    fixed = [InequalityBlock(tensor([1.]), tensor([[0., 0.]]), None, "dental")
             for _ in range(4)]
    baseline = InequalityBlock(tensor([-1.]), tensor([[1., 1.]]), None,
                               "periocular_contact")
    new = InequalityBlock(tensor([0.]), tensor([[-1., 0.]]), None,
                          "periocular_contact")
    def snap(p):
        v = max(0., 1. - float(p.identity.sum()) - 1e-12)
        return SimpleNamespace(violation=v, feasible=v == 0., cuts={"original": 1})
    def swept(parameters, layout, origin, candidate, start, end, **kwargs):
        if float(candidate.identity[0]) > 1e-12:
            return {"feasible": False, "reason": "new_or_deeper_penetration_during_restoration"}
        return {"feasible": True}
    calls = []
    def linearize(params, layout, at, cuts):
        calls.append(set(cuts))
        return [baseline if "original" in cuts else new]
    domain = SimpleNamespace(linearize=linearize, snapshot=lambda p, v: snap(v),
        swept=swept, restoration_endpoint_cuts=lambda state, rejection, seen: {"new": 1})
    factor = SimpleNamespace(target=tensor([0., 0.]),
        step=lambda w: BlockVector(w, tensor([[0.]])), row=lambda a,b,o:a)
    data_calls = []
    def data_jac(*a, **k):
        data_calls.append(1)
        return None
    monkeypatch.setattr(module, "square_root_blocks", data_jac)
    monkeypatch.setattr(module, "dental_blocks", lambda *a: list(fixed))
    monkeypatch.setattr(module, "_dental_values", lambda *a: [])
    monkeypatch.setattr(module, "_exact_blocks", lambda *a: fixed)
    monkeypatch.setattr(module, "_scales", lambda *a: None)
    monkeypatch.setattr(module, "depth_guards", lambda *a: [])
    def lp(native, nonlinear, guards, scales, *, log):
        # A test-only stand-in for a verified LP candidate: the second call
        # must include the new cut at the unchanged origin.
        assert nonlinear[0] is baseline
        if len(nonlinear) == 1:
            direction = tensor([.5, .5])
        else:
            assert len(nonlinear) == 2 and nonlinear[1] is new
            direction = tensor([0., 1.])
        return factor.step(direction), 0., {"backend": "test_double"}
    monkeypatch.setattr(module, "solve_restoration_lp", lp)
    layout = SimpleNamespace(unpack=lambda b,p:p, commit=lambda *a:None)
    parameters = SimpleNamespace(values=lambda:None, periocular=domain,
        dental=SimpleNamespace(metrics=None, linearize=lambda *a:None, evaluate=lambda *a:None),
        ocular=SimpleNamespace(linearize=lambda *a:[], report=lambda *a,**k:{"feasible":True}),
        config=SimpleNamespace(periocular_restoration_iterations=3,
            lm=SimpleNamespace(diagonal_floor=1e-12,initial_damping=1e-6)))
    run = SimpleNamespace(dental_trace={}, time=lambda _:nullcontext(),
                          jacobian_evaluations=0, operations=None)
    restored, state, status, reason = module.restore(None, None, parameters, layout,
                                                      point, snap(point), run)
    assert status == "feasible", reason
    assert state.feasible
    torch.testing.assert_close(restored.identity, tensor([0.,1.]), atol=1e-12, rtol=0)
    assert calls == [{"original"}, {"new"}]
    assert len(data_calls) == 1
