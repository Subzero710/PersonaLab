"""FP32 or FP64 block least-squares: eliminate local coordinates in residual space.

No normal matrix or subtractive Schur complement is formed. Damping is an
explicit augmented residual, and prediction uses the actual rounded step.
"""
from dataclasses import dataclass
import math

import torch

from .monitoring import measure_operation
from .schur import BlockVector, _scale


@dataclass(frozen=True, slots=True)
class SquareRootBlocks:
    shared: torch.Tensor  # (N, M, P)
    local: torch.Tensor  # (N, M, Q)
    residual: torch.Tensor  # (N, M)
    gradient: BlockVector
    batch_size: int
    prior_residual: BlockVector | None = None
    prior_slope: BlockVector | None = None

    @classmethod
    def create(cls, jacobian, residual, width, batch_size, *, prior_residual=None, prior_slope=None):
        if (jacobian.dtype not in (torch.float32, torch.float64)
                or residual.dtype != jacobian.dtype or residual.device != jacobian.device):
            raise ValueError("Square-root requires matching FP32 or FP64 Jacobians and residuals on one device")
        a, b = jacobian[..., :width], jacobian[..., width:]
        gradient = BlockVector(
            (a.mT @ residual.unsqueeze(-1)).squeeze(-1).sum(0),
            (b.mT @ residual.unsqueeze(-1)).squeeze(-1),
        )
        if (prior_residual is None) != (prior_slope is None):
            raise ValueError("Prior residuals and slopes must be supplied together")
        if prior_residual is not None:
            for name in ("identity", "local"):
                expected = getattr(gradient, name)
                for vector in (prior_residual, prior_slope):
                    tensor = getattr(vector, name)
                    if (tensor.shape != expected.shape or tensor.dtype != expected.dtype
                            or tensor.device != expected.device or not torch.isfinite(tensor).all()):
                        raise ValueError("Invalid square-root prior vector")
            gradient = BlockVector(
                gradient.identity + prior_residual.identity * prior_slope.identity,
                gradient.local + prior_residual.local * prior_slope.local,
            )
        return cls(a, b, residual, gradient, batch_size, prior_residual, prior_slope)

    def scales(self, floor):
        a, b = self.shared.square().sum((0, 1)), self.local.square().sum(1)
        if self.prior_slope is not None:
            a = a + self.prior_slope.identity.square()
            b = b + self.prior_slope.local.square()
        return BlockVector(_scale(a, floor), _scale(b, floor))

    def predicted_reduction(self, step):
        delta = (self.shared @ step.identity +
                 (self.local @ step.local.unsqueeze(-1)).squeeze(-1))
        reduction = (-delta * (2 * self.residual + delta)).sum()
        if self.prior_slope is not None:
            for name in ("identity", "local"):
                change = getattr(self.prior_slope, name) * getattr(step, name)
                residual = getattr(self.prior_residual, name)
                reduction = reduction - (change * (2 * residual + change)).sum()
        return float(reduction)


def compress_observation_rows(jacobian, residual):
    """Return the R factor of [J | r], preserving the residual norm for every step."""
    if jacobian.dtype != torch.float64 or residual.dtype != jacobian.dtype:
        raise ValueError("Observation QR compression requires FP64 rows and residuals")
    if jacobian.shape[:-1] != residual.shape or jacobian.device != residual.device:
        raise ValueError("Observation QR compression requires matching batch and row dimensions on one device")
    augmented = torch.cat((jacobian, residual.unsqueeze(-1)), dim=-1)
    triangular = torch.linalg.qr(augmented, mode="r").R
    return triangular[..., -1], triangular[..., :-1]


def square_root_step(system, scales, damping, fixed_local, *, operations=None):
    """Solve augmented, equilibrated block least squares via Householder QR."""
    if not math.isfinite(damping) or damping <= 0:
        raise ValueError("Positive finite damping required")
    a, b, r = system.shared, system.local, system.residual
    n, m, p = a.shape
    q = b.shape[-1]
    scale_b = scales.local.masked_fill(fixed_local, 0)
    root = math.sqrt(damping)
    reduced = []
    local_factors = []
    for start in range(0, n, system.batch_size):
        stop = min(n, start + system.batch_size)
        count = stop - start
        aa = a[start:stop] * scales.identity
        bb = b[start:stop] * scale_b[start:stop, None, :]
        rr = r[start:stop, :, None]
        rhs = torch.cat((aa, rr), dim=-1)
        if q:
            # Local damping rows, with zeros in the shared/residual columns.
            if system.prior_slope is not None:
                # Local prior rows belong to exactly one observation.
                local_prior = torch.diag_embed(system.prior_slope.local[start:stop] * scale_b[start:stop])
                prior_rhs = torch.cat((rhs.new_zeros((count, q, p)),
                                       system.prior_residual.local[start:stop, :, None]), dim=-1)
                bb = torch.cat((bb, local_prior), dim=1)
                rhs = torch.cat((rhs, prior_rhs), dim=1)
            augmented = torch.cat((bb, torch.eye(q, device=b.device, dtype=b.dtype).expand(count, q, q) * root), dim=1)
            rhs = torch.cat((rhs, rhs.new_zeros((count, q, p + 1))), dim=1)
            with measure_operation(operations, "local_qr"):
                reflectors, tau = torch.geqrf(augmented)
                rotated = torch.ormqr(reflectors, tau, rhs, left=True, transpose=True)
            local_factors.append((reflectors[:, :q].triu(), rotated[:, :q]))
            rhs = rotated[:, q:]
        reduced.append(rhs.reshape(-1, p + 1))
    # Shared damping occurs once, not once per observation.
    if p:
        shared_damping = torch.cat((torch.eye(p, device=a.device, dtype=a.dtype) * root, a.new_zeros((p, 1))), dim=1)
        if system.prior_slope is not None:
            # Shared priors, like shared damping, are included only once.
            reduced.append(torch.cat((torch.diag(system.prior_slope.identity * scales.identity),
                                      system.prior_residual.identity[:, None]), dim=1))
        augmented = torch.cat((*reduced, shared_damping), dim=0)
        # QR of the augmented residual column as well avoids normal products.
        with measure_operation(operations, "shared_qr"):
            triangular = torch.linalg.qr(augmented, mode="r").R
        with measure_operation(operations, "shared_triangular_solve"):
            ya = torch.linalg.solve_triangular(triangular[:p, :p], -triangular[:p, p:], upper=True).squeeze(-1)
    else:
        ya = a.new_empty(0)
    local_steps = []
    for triangular, top in local_factors:
        rhs = -(top[..., :p] @ ya + top[..., p]).unsqueeze(-1)
        with measure_operation(operations, "local_triangular_solve"):
            local_steps.append(torch.linalg.solve_triangular(triangular, rhs, upper=True).squeeze(-1))
    yb = torch.cat(local_steps) if q else b.new_empty((n, 0))
    step = BlockVector(ya * scales.identity, yb * scale_b)
    if not torch.isfinite(step.identity).all() or not torch.isfinite(step.local).all():
        raise FloatingPointError("Nonfinite square-root LM step")
    return step, {}
