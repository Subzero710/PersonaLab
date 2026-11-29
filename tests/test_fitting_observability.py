"""Native spectra, rank-deficient nuisance elimination and recovery algebra."""

import pytest
import torch

from persona_lab.fitting.observability import _compress, _project_out, native_spectrum


def test_complete_right_nullspace_for_wide_weighted_jacobian():
    matrix = torch.tensor([[2., 1., 0., 0.], [0., 0., 0., 1.]], dtype=torch.float64)
    delta = matrix.new_tensor([2., -1., 5., 3.])
    report, right = native_spectrum(matrix, 2, delta=delta, groups={"a": [0, 1], "b": [2, 3]})
    assert right.shape == (4, 4)
    record = report["thresholds"]["1e-08"]
    assert record["rank"] == 2 and record["nullity"] == 2
    assert record["full_space_condition_number"] is None
    assert report["zero_columns"] == [2]
    assert sum(record["numerical_nullspace_overlap"]) == pytest.approx(2.)
    error = record["error_decomposition"]
    assert error["observable_energy"] + error["numerical_nullspace_energy"] == pytest.approx(39.)
    assert error["reconstruction_error_norm"] == pytest.approx(0., abs=1e-14)
    assert error["orthogonality_error"] == pytest.approx(0., abs=1e-14)
    assert error["null_linearized_residual_norm"] == pytest.approx(0., abs=1e-14)
    assert error["observable_norm"] == pytest.approx((9. + 9./5.) ** .5)


@pytest.mark.parametrize("shared", [False, True])
def test_streamed_nuisance_projection_matches_complete_independent_reference(shared):
    a = torch.tensor([[1., -.5], [3., 1.], [4., 0.], [0., 1.]], dtype=torch.float64)
    b = a.new_tensor([[1.], [1.], [0.], [0.]])
    c = a.new_tensor([[0.], [0.], [1.], [0.]])
    target = (a, a.flip(0))
    locals_ = (torch.cat((b, b), dim=1), torch.cat((c, c), dim=1))
    shared_cols = (c, b)
    factor = a.new_empty((0, 2 + int(shared)))
    for t, n, focal in zip(target, locals_, shared_cols, strict=True):
        blocks = torch.cat((t, focal), dim=1) if shared else t
        t, rank = _project_out(blocks, n, None)
        assert rank == 1
        factor = _compress(factor, t)
    streamed, rank = _project_out(factor[:, :2], factor[:, 2:], None)
    assert rank == int(shared)
    nuisance = torch.block_diag(*locals_)
    if shared:
        nuisance = torch.cat((nuisance, torch.cat(shared_cols)), dim=1)
    # Independent reference using the rank-deficient least squares pseudoinverse.
    full = torch.cat(target)
    expected = full - nuisance @ (torch.linalg.pinv(nuisance, rtol=1e-12) @ full)
    torch.testing.assert_close(torch.linalg.svdvals(streamed), torch.linalg.svdvals(expected), atol=1e-12, rtol=1e-12)
