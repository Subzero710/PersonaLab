"""Exact bounded AD columns for independent per-view residual blocks."""

import torch


@torch.enable_grad()
def independent_column_jacobian(residual, point, column_batch):
    """Return (..., M, P) for independent (..., M) residuals and (..., P) leaves.

    The caller must guarantee independence across leading dimensions. Summing
    the per-view pullback is valid only because there are no cross-view edges.
    Shared coordinates are independent copies with equal values, as in the
    existing batched row implementation. No finite differences or fallback.
    """
    if (type(column_batch) is not int or column_batch < 1 or
            point.ndim not in (1, 2) or residual.ndim != point.ndim or
            point.shape[:-1] != residual.shape[:-1] or not point.shape[-1] or
            not residual.shape[-1] or point.dtype != torch.float64 or
            residual.dtype != point.dtype or residual.device != point.device):
        raise ValueError("Require independent nonempty FP64 blocks and a positive column batch")
    probe = torch.zeros_like(residual, requires_grad=True)
    pulled_back, = torch.autograd.grad(residual, point, grad_outputs=probe, create_graph=True)
    width = point.shape[-1]
    summed = pulled_back.reshape(-1, width).sum(dim=0)
    jacobian = residual.new_empty((*residual.shape, width))
    for start in range(0, width, column_batch):
        stop = min(start + column_batch, width)
        directions = point.new_zeros((stop - start, width))
        directions[:, start:stop].diagonal().fill_(1)
        columns, = torch.autograd.grad(summed, probe, grad_outputs=directions,
                                        is_grads_batched=True, retain_graph=stop < width)
        jacobian[..., start:stop] = columns.movedim(0, -1)
    if not torch.isfinite(jacobian).all():
        raise FloatingPointError("Nonfinite FP64 column Jacobian")
    return jacobian.detach()
