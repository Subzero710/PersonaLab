"""Algebraic regressions for branch separation and selective differentiation."""
import torch
from persona_lab.fitting.dental_boundary_rows import pair_linear_max, _vjp_rows, SelectedRows, violated_dental_keys
from persona_lab.fitting.schur import BlockVector
from persona_lab.fitting.sqp import InequalityBlock, _project_correction, _repair_violation

D = torch.float64


def test_max_branch_direction_at_tie():
    # Two equal diameters share a vertex; the second increases along the step.
    v = torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=D)
    # Use two separate pairs sharing endpoints in an explicitly defined crown;
    # triangle longest pair is 1--2, so use collinear opposite branches instead.
    v = torch.tensor([[0.,0.,0.],[1.,0.,0.],[1.,0.,0.]],dtype=D)
    dv = torch.tensor([[0.,0.,0.],[0.,0.,0.],[.2,0.,0.]],dtype=D)
    diameter, linear, a,b = pair_linear_max(v,dv,torch.arange(3))
    torch.testing.assert_close(diameter,torch.tensor(1.,dtype=D))
    torch.testing.assert_close(linear,torch.tensor(1.2,dtype=D))
    assert (int(a),int(b)) == (0,2)


def test_branch_separation_uses_gap_not_endpoint_max():
    v = torch.tensor([[0.,0.,0.],[1.,0.,0.],[.99,0.,0.]],dtype=D)
    dv = torch.tensor([[0.,0.,0.],[0.,.5,0.],[.02,0.,0.]],dtype=D)
    diameter, linear,a,b=pair_linear_max(v,dv,torch.arange(3))
    assert (int(a),int(b))==(0,2)
    torch.testing.assert_close(linear,torch.tensor(1.01,dtype=D))
    # Actual largest endpoint length is the first pair, unlike linear oracle.
    assert float((v[1]+dv[1]).norm())>float((v[2]+dv[2]).norm())


def test_selected_vjp_is_exact():
    z=torch.tensor([2.,3.,5.],dtype=D,requires_grad=True)
    y=torch.stack([z[0]*z[1],z[1]**2+z[2],z[0]+z[2]**2])
    jac=_vjp_rows(y[[0,2]],z,batch=1)
    torch.testing.assert_close(jac,torch.tensor([[3.,2.,0.],[1.,0.,10.]],dtype=D))


def test_sparse_view_row_uses_only_its_observation():
    b=SelectedRows(torch.tensor([.1],dtype=D),torch.tensor([[2.]],dtype=D),
        torch.tensor([[3.]],dtype=D),1,'dental_selected',((1,279,0),))
    step=BlockVector(torch.tensor([4.],dtype=D),torch.tensor([[100.],[5.]],dtype=D))
    torch.testing.assert_close(b.motion(step),torch.tensor([23.],dtype=D))
    assert b.row(0)[2]==1


def test_violated_keys_keep_neutral_and_view_side():
    def b(x):
        return InequalityBlock(torch.tensor(x,dtype=D),torch.empty(0),None,'test')
    assert violated_dental_keys([b([0.,1.]),b([1.,-.1]),b([[1.,-1.],[2.,3.]]),b([[1.,2.],[-1.,2.]])]) == {
        (None,0,0),(None,1,1),(0,1,0),(1,0,1)}


def test_iterated_repair_checks_all_exact_margins(monkeypatch):
    # g(y)=1-y^2, candidate y=2.  A first-order correction gives y=1.25,
    # which is still infeasible. Repeated corrections are required.
    from contextlib import nullcontext
    from types import SimpleNamespace
    from persona_lab.fitting import dental_boundary_rows
    from persona_lab.fitting.sqp import repair_candidate, _is_feasible
    class Metric:
        target=torch.zeros(1,dtype=D)
        def step(self, white): return BlockVector(white,white.new_empty((1,0)))
        def row(self,a,b,obs): return a
    class Layout:
        def unpack(self,base,point): return point
    def evaluate(w):
        p=w[0]
        one=torch.ones(1,dtype=D)
        blocks=[InequalityBlock((1-p*p).reshape(1),(-2*p).reshape(1,1),None,'dental_neutral_lower')]
        blocks += [InequalityBlock(one,torch.zeros((1,1),dtype=D),None,'harmless') for _ in range(3)]
        return w,w,None,blocks
    def selected(dental,parameters,layout,point,keys):
        return [SelectedRows((1-point.square()),(-2*point).reshape(1,1),None,None,'dental_selected',tuple(keys))]
    monkeypatch.setattr(dental_boundary_rows,'selected_dental_rows',selected)
    w=torch.tensor([2.],dtype=D)
    point,_,rows,exact=evaluate(w)
    run=SimpleNamespace(time=lambda _:nullcontext(),jacobian_evaluations=0)
    p,_,_,after,diag=repair_candidate(Metric(),w,point,rows,exact,evaluate,None,
        SimpleNamespace(values=lambda:None),Layout(),run)
    assert _is_feasible(after)
    assert len(diag)>1
    assert all(r['after']<r['before'] or r['feasible'] for r in diag)
    assert float(p[0])<1.


def test_dual_branch_qp_matches_primal_and_returns_native_multipliers():
    from persona_lab.fitting.sqp import solve_qp,solve_dual_qp
    class Metric:
        target=torch.tensor([-2.,3.],dtype=D)
        def step(self, white): return BlockVector(white,white.new_empty((1,0)))
        def row(self,a,b,obs): return a
    factor=Metric()
    b=InequalityBlock(torch.tensor([0.,1.,.5],dtype=D),torch.tensor([[2.,0.],[0.,-1.],[0.,-.5]],dtype=D),None,'test')
    primal,_,_,_=solve_qp(factor,[b])
    dual,step,active,lam=solve_dual_qp(factor,[b])
    torch.testing.assert_close(primal,dual,atol=1e-9,rtol=0.)
    normals=torch.stack([b.row(i)[0] for _,i in active])
    torch.testing.assert_close(dual-factor.target,normals.mT@lam,atol=1e-12,rtol=0.)
    assert float(lam.min())>=0
    assert float((b.slack+b.motion(step)).min())>=-1e-10
