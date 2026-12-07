"""Sparse epigraph algebra and actual mandatory GPU backend qualification."""
from types import SimpleNamespace
from dataclasses import dataclass
import os

import numpy as np
import pytest
import torch

from persona_lab.fitting.schur import BlockVector
from persona_lab.fitting.sqp import InequalityBlock
from persona_lab.fitting.restoration_lp import (
    assemble_epigraph, depth_guards, verify_direction, solve_restoration_lp,
    RestorationLPUnresolved)


def t(value, device="cpu"):
    return torch.tensor(value, dtype=torch.float64, device=device)


def test_csr_exact_shared_and_local_layout():
    scales = BlockVector(t([2., 3.]), t([[4., 5.], [6., 7.]]))
    native = [
        InequalityBlock(t([1., 2.]), t([[1., 0.], [0., 2.]]), None, "native"),
        InequalityBlock(t([[3.], [4.]]), t([[[1., 2.]], [[3., 4.]]]),
                        t([[[5., 6.]], [[7., 8.]]]), "posed")
    ]
    # A selected contact block belongs to only one observation.
    @dataclass(frozen=True)
    class SelectedRows:
        slack: torch.Tensor
        shared: torch.Tensor
        local: torch.Tensor
        observation: int
        name: str
        keys: tuple
    nonlinear = [InequalityBlock(t([-1., -2.]), t([[2., 1.], [0., 3.]]), None, "shape"),
                 SelectedRows(t([-.5]), t([[1., 2.]]), t([[3., 4.]]), 1, "contact", ("key",))]
    a, j, offsets, rhs, upper, d = assemble_epigraph(native, nonlinear, [], scales)
    from scipy.sparse import csr_matrix
    actual = csr_matrix((a.numpy(), j.numpy(), offsets.numpy()), shape=(7, d+1)).toarray()
    expected = np.array([[2,0,0,0,0,0,0],[0,6,0,0,0,0,0],
                         [2,6,20,30,0,0,0],[6,12,0,0,42,56,0],
                         [4,3,0,0,0,0,1],[0,9,0,0,0,0,1], [2,6,0,0,18,28,1]])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(rhs.numpy(), [-1,-2,-3,-4,1,2,.5])
    assert float(upper) == 2.


def test_guard_selection_matches_physical_features():
    # Use actual SelectedRows data layout without importing full dental stack.
    from dataclasses import dataclass
    @dataclass(frozen=True)
    class Row:
        name: str
        slack: torch.Tensor
        shared: torch.Tensor
        local: torch.Tensor
        keys: tuple
    keys = ((None,"contact","left","triangle_support",1,2,False),
            (None,"contact","left","vertex_face",3,4,True),
            (None,"contact","left","vertex_face",5,6,False),
            (None,"contact","left","vertex_face",5,7,False),
            (None,"contact","left","restoration_new_pair",8,9,1,2,False))
    row = Row("periocular_contact", t([-.2,-.1,-.05,-.05,.01]),
              t([[1.,0.],[2.,0.],[3.,0.],[4.,0.],[5.,0.]]), None, keys)
    state = SimpleNamespace(contacts={None:SimpleNamespace(interior={
        ("left",3): {"allowed":False,"faces":[4]},
        ("left",5): {"allowed":False,"faces":[6,7]}})})
    guard, = depth_guards([row], state)
    assert guard.keys == (keys[1], keys[4])
    torch.testing.assert_close(guard.slack, t([0.,.01]), rtol=0, atol=0)
    torch.testing.assert_close(guard.shared, row.shared[[1,4]], rtol=0, atol=0)


def problem(device):
    # min t subject to x<=.4, y<=.2, x+y+t>=1, x>=0, y>=0
    scales = BlockVector(t([1.,1.], device), t([[]], device))
    native = [InequalityBlock(t([.4,.2,0.,0.], device),
             t([[-1.,0.],[0.,-1.],[1.,0.],[0.,1.]], device), None, "native")]
    nonlinear = [InequalityBlock(t([-1.], device), t([[1.,1.]], device), None, "contact")]
    return native, nonlinear, [], scales


def test_independent_primal_verification():
    args = problem("cpu")
    step, target, margins = verify_direction(*args, t([.4,.2,.4]), 1.)
    torch.testing.assert_close(step.identity, t([.4,.2]))
    assert target == .4
    assert min(margins) >= -1e-12
    with pytest.raises(RestorationLPUnresolved, match="margin"):
        verify_direction(*args, t([.5,.2,.3]), 1.)
    with pytest.raises(RestorationLPUnresolved, match="strict"):
        verify_direction(*args, t([0.,0.,1.]), 1.)
    with pytest.raises(RestorationLPUnresolved, match="margin"):
        verify_direction(*args, t([.4,.2,.399]), 1.)


def test_cpu_is_not_a_solver_backend():
    with pytest.raises(ValueError, match="CUDA"):
        solve_restoration_lp(*problem("cpu"))


def test_cuopt_gpu_epigraph_known_optimum():
    if not torch.cuda.is_available():
        if os.environ.get("PERSONALAB_REQUIRE_CUDA_SPATIAL") == "1":
            pytest.fail("CUDA explicitly required")
        pytest.skip("CUDA unavailable")
    step, target, report = solve_restoration_lp(*problem("cuda:0"), log=print)
    torch.testing.assert_close(step.identity, t([.4,.2], "cuda:0"), atol=1e-10, rtol=0)
    assert abs(target-.4) <= 1e-10
    assert report["backend"] == "cuopt_pdlp_float64"
    assert report["termination"] == "Optimal"


def test_cuopt_gpu_no_improvement():
    if not torch.cuda.is_available():
        if os.environ.get("PERSONALAB_REQUIRE_CUDA_SPATIAL") == "1":
            pytest.fail("CUDA explicitly required")
        pytest.skip("CUDA unavailable")
    native, nonlinear, guards, scales = problem("cuda:0")
    native.append(InequalityBlock(t([0.,0.],"cuda:0"),t([[-1.,0.],[0.,-1.]],"cuda:0"),
                                  None,"fixed"))
    with pytest.raises(RestorationLPUnresolved, match="No strict"):
        solve_restoration_lp(native, nonlinear, guards, scales, log=print)
