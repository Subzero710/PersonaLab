"""Numerical regression on the archived real fitting, not synthetic faces."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from persona_lab.fitting.ocular_domain import AffineRows, OcularDomain, axis_angle_to_chart, chart_to_axis_angle
from persona_lab.fitting.sqp import BlockQR, InequalityBlock, solve_qp
from persona_lab.fitting.schur import BlockVector


def real_inputs():
    for key in ('PERSONALAB_OCULAR_AFFINE','PERSONALAB_OCULAR_PREVIOUS_FIT'):
        if key not in os.environ:
            pytest.skip(f'{key} must name the authenticated real fitting input')
    with np.load(os.environ['PERSONALAB_OCULAR_AFFINE'],allow_pickle=False) as f:
        rows={k:torch.from_numpy(f[k].copy()) for k in f.files}
    with np.load(Path(os.environ['PERSONALAB_OCULAR_PREVIOUS_FIT'])/'parameters.npz',allow_pickle=False) as f:
        params={k:torch.from_numpy(f[k].copy()) for k in f.files}
    return rows,params


def test_real_affine_rejects_previous_fit():
    a,p=real_inputs()
    r=AffineRows.from_geometry(a['offset_mm'],a['identity_mm'],a['expression_mm'])
    assert bool((r.slacks(p['initial_identity'])>=0).all())
    assert int((r.slacks(p['final_identity'])<0).sum())==127
    assert bool((r.slacks(p['final_identity'],p['final_expression'])<0).any(dim=1).all())
    assert float(p['final_expression'][:,-1].abs().max())>3


def test_chart_matches_real_rotations():
    _,p=real_inputs()
    original=p['final_rotations'][:,2:4].reshape(-1,3)
    chart=axis_angle_to_chart(original)
    actual=chart_to_axis_angle(chart)
    assert float(actual.norm(dim=-1).max())<=np.pi+1e-12
    np.testing.assert_allclose(Rotation.from_rotvec(actual.numpy()).as_matrix(),
                               Rotation.from_rotvec(original.numpy()).as_matrix(),atol=2e-10,rtol=0)
    zero=torch.zeros(3,dtype=torch.float64,requires_grad=True)
    assert bool(torch.isfinite(torch.autograd.functional.jacobian(chart_to_axis_angle,zero)).all())


def test_block_qp_on_real_ocular_rows():
    a,_=real_inputs()
    # Algebra regression in the real 3 native eye identity directions plus
    # the actual pupil expression direction, with the archived measured error.
    A=a['identity_mm'][:,170:173].contiguous()
    B=a['expression_mm'][:,-1:].contiguous()
    n=len(a['bind_fit_mm']); p=A.shape[-1]
    data=SimpleNamespace(shared=A.expand(n,-1,-1),local=B.expand(n,-1,-1),
                         residual=(a['offset_mm']-a['bind_fit_mm'])/1000,
                         batch_size=2,prior_slope=None)
    data.shared=data.shared/1000;data.local=data.local/1000
    scales=BlockVector(torch.ones(p,dtype=A.dtype),torch.ones(n,1,dtype=A.dtype))
    damping=1e-6
    factor=BlockQR(data,scales,damping)
    # Verify QR algebra against independent dense least squares in this tiny
    # real subspace, never use dense matrices in the production optimizer.
    M=torch.cat([torch.cat((data.shared[i],torch.nn.functional.one_hot(torch.tensor(i),n).to(A.dtype)[None,:]*data.local[i]),-1)
                 for i in range(n)],0)
    R=torch.cat((M,torch.eye(p+n,dtype=A.dtype)*damping**.5),0)
    rhs=torch.cat((-data.residual.flatten(),torch.zeros(p+n,dtype=A.dtype)))
    expected=torch.linalg.lstsq(R,rhs[:,None]).solution[:,0]
    got=factor.step(factor.target)
    torch.testing.assert_close(torch.cat((got.identity,got.local.flatten())),expected,atol=1e-7,rtol=1e-9)
    rows=AffineRows.from_geometry(a['offset_mm'],A,B)
    ai,ae=rows.jacobian(True)
    b=InequalityBlock(rows.slacks(torch.zeros(p,dtype=A.dtype),torch.zeros(n,1,dtype=A.dtype)),
                      ai.expand(n,-1,-1),ae.expand(n,-1,-1),'real_affine')
    white,step,active,multiplier=solve_qp(factor,[b])
    assert len(active)>0 and float(multiplier.min())>=-1e-10
    assert float((b.slack+b.motion(step)).min())>=-1e-10
    assert float((white-factor.target).square().sum())<=float(factor.target.square().sum())+1e-10
    normal=torch.stack([factor.row(*b.row(j)) for i,j in active])
    torch.testing.assert_close(white-factor.target,normal.mT@multiplier,atol=1e-9,rtol=1e-9)
    # QP solves a numerically inset feasible region; check complementarity
    # against that exact region, not the original boundary displaced by 1e-9.
    inset=torch.minimum(b.slack*.5,b.slack.new_full((),1e-9))
    complementarity=sum(abs(float(lam*(b.slack-inset+b.motion(step)).flatten()[j]))
                        for (i,j),lam in zip(active,multiplier,strict=True))
    assert complementarity<1e-10


def test_native_assembly_matches_real_archive():
    a,p=real_inputs()
    if 'PERSONALAB_GNM_MODEL_FILE' not in os.environ:
        pytest.skip('Pinned native model required')
    from persona_lab.benchmark.model import load_benchmark_model
    model=load_benchmark_model(os.environ['PERSONALAB_GNM_MODEL_FILE'],dtype='float64',
                               device=os.environ['PERSONALAB_TEST_DEVICE'])
    domain=OcularDomain(model)
    chart=domain.chart
    torch.testing.assert_close(chart.offset.cpu(),a['offset_mm'],atol=1e-9,rtol=1e-10)
    torch.testing.assert_close((chart.identity*chart.scale[:,None]).cpu(),a['identity_mm'],atol=1e-9,rtol=1e-10)
    torch.testing.assert_close((chart.expression*chart.scale[:,None]).cpu(),a['expression_mm'],atol=1e-9,rtol=1e-10)
    for row in domain.rows():
        assert bool((row.slacks(p['initial_identity'].to(model.reference))>=0).all())
    assert any(bool((row.slacks(p['final_identity'].to(model.reference))<0).any()) for row in domain.surface_rows)
    # Verify the independent articulated forward on the actual feasible
    # initialization saved by the nine-view fitting, not a generated target.
    from persona_lab.fitting.ocular_domain import encode_eye_pose
    state = {k:v.to(model.reference) for k,v in p.items() if k.startswith('initial_')}
    selected=('head','left_eye','right_eye')
    joint_indices=[list(model.head.joint_names).index(name) for name in selected]
    pose=encode_eye_pose(state['initial_rotations'][:,joint_indices],selected).flatten(1)
    def geometry(start,stop,values,*,batched_identity=False):
        identity=state['initial_identity']
        if batched_identity:
            identity=identity.expand(stop-start,-1)
        return identity,state['initial_expression'][start:stop],state['initial_rotations'][start:stop],state['initial_translation'][start:stop]
    parameters=SimpleNamespace(geometry=geometry, observation_ids=tuple(range(len(pose))),
                               selection=SimpleNamespace(joints=selected),config=SimpleNamespace(batch_size=2))
    report=domain.report(parameters,SimpleNamespace(pose=pose),full=True)
    assert report['feasible'],report
    assert report['posed_bind_max_relative_difference']<=1e-6
