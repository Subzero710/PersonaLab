"""Algebraic regressions for joint boundary repair, not synthetic face fits."""
import pytest
import torch

from persona_lab.fitting.schur import BlockVector
from persona_lab.fitting.sqp import InequalityBlock, _project_correction, _second_order


class Metric:
    """Identity QR metric for the explicit mathematical counterexample."""
    def __init__(self, n):
        self.target = torch.zeros(n, dtype=torch.float64)

    def step(self, white):
        return BlockVector(white, white.new_empty((1, 0)))

    def row(self, a, b, obs):
        assert b is None and obs is None
        return a


def block(slacks, normals, name='test'):
    return InequalityBlock(torch.tensor(slacks, dtype=torch.float64),
                           torch.tensor(normals, dtype=torch.float64), None, name)


def test_joint_correction_at_curved_boundary():
    # At (x,y,z)=(1,0,0), y+z-x^2 >= 0 and -y >= 0.
    # Keep x fixed here to isolate the proposed y,z correction algebra.
    metric = Metric(2)
    dental = block([-1.], [[1.,1.]])
    ocular = block([0.], [[-1.,0.]])
    alone = _project_correction(metric, [dental])
    torch.testing.assert_close(alone, torch.tensor([.5,.5], dtype=torch.float64))
    assert float((ocular.slack+ocular.motion(metric.step(alone))).min()) < 0
    joint = _project_correction(metric, [dental,ocular])
    torch.testing.assert_close(joint, torch.tensor([0.,1.],dtype=torch.float64),atol=1e-12,rtol=0)


def test_dual_drops_dependent_weaker_constraint():
    # Raw violations select y >= 1 first, then y >= 2 (scaled by 0.1).
    # The second row is dependent; its stronger bound must replace the first.
    metric=Metric(1)
    constraints=block([-1.,-.2],[[1.],[.1]])
    torch.testing.assert_close(_project_correction(metric,[constraints]),torch.tensor([2.],dtype=torch.float64))


def test_incompatible_halfspaces_stop():
    metric=Metric(1)
    constraints=block([-1.,0.],[[1.],[-1.]])
    with pytest.raises(FloatingPointError,match='Incompatible'):
        _project_correction(metric,[constraints])


def test_already_feasible_zero_is_unchanged():
    metric=Metric(2)
    constraints=block([0.,2.],[[1.,0.],[0.,-1.]])
    assert torch.equal(_project_correction(metric,[constraints]),metric.target)


def test_second_order_protects_other_families():
    metric=Metric(2)
    dental=block([-.25],[[1.,1.]])
    harmless=block([1.],[[0.,0.]])
    ocular=block([0.],[[-1.,0.]])
    original=torch.tensor([1.,0.],dtype=torch.float64)
    corrected=_second_order(metric,[dental,harmless,harmless,harmless,ocular],original)
    delta=corrected-original
    assert float((dental.slack+dental.motion(metric.step(delta))).min())>0
    assert abs(float(delta[0]))<1e-12
    assert float(delta[1])>=.25


def test_correction_in_actual_coupled_block_qr_metric():
    from types import SimpleNamespace
    from persona_lab.fitting.sqp import BlockQR
    dtype=torch.float64
    a=torch.tensor([[[1.],[0.]]],dtype=dtype)
    b=torch.tensor([[[2.],[1.]]],dtype=dtype)
    system=SimpleNamespace(shared=a,local=b,residual=torch.zeros((1,2),dtype=dtype),
                           batch_size=1,prior_slope=None)
    scales=BlockVector(torch.ones(1,dtype=dtype),torch.ones((1,1),dtype=dtype))
    factor=BlockQR(system,scales,1.)
    halfspaces=InequalityBlock(torch.tensor([[-1.,0.]],dtype=dtype),
                               torch.tensor([[[1.],[-1.]]],dtype=dtype),
                               torch.tensor([[[1.],[0.]]],dtype=dtype),'coupled')
    white=_project_correction(factor,[halfspaces])
    step=factor.step(white)
    torch.testing.assert_close(step.identity,torch.zeros(1,dtype=dtype),atol=1e-12,rtol=0)
    torch.testing.assert_close(step.local,torch.ones((1,1),dtype=dtype),atol=1e-12,rtol=0)
