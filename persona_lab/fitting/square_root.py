"""FP32 or FP64 block least-squares: eliminate local coordinates in residual space.

No normal matrix or subtractive Schur complement is formed. Damping is an
explicit augmented residual, and prediction uses the actual rounded step.
"""
from dataclasses import dataclass
import math

import torch

from .monitoring import finite_norm, measure_operation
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

    def observation_change(self, step):
        return self.shared @ step.identity + (self.local @ step.local.unsqueeze(-1)).squeeze(-1)

    def stored_prediction_roundoff_estimate(self, step):
        """Conditional arithmetic estimate for stored data-only blocks, not AD/QR error.

        The absolute dot products account for cancellation in J delta. The
        estimates use ordinary FP64, not outward-rounded interval arithmetic.
        """
        if self.residual.dtype != torch.float64 or self.prior_slope is not None:
            raise ValueError("Stored prediction diagnostics require FP64 data-only blocks")
        u = torch.finfo(self.residual.dtype).eps / 2
        depth = self.shared.shape[-1] + self.local.shape[-1] + 2
        gamma = depth * u / (1 - depth * u)
        error_sq = prediction_error = term_sum = 0.
        for start in range(0, len(self.residual), self.batch_size):
            stop = min(start + self.batch_size, len(self.residual))
            a, b, r = self.shared[start:stop], self.local[start:stop], self.residual[start:stop]
            local = step.local[start:stop].unsqueeze(-1)
            delta = a @ step.identity + (b @ local).squeeze(-1)
            magnitude = a.abs() @ step.identity.abs() + (b.abs() @ local.abs()).squeeze(-1)
            error = gamma * magnitude
            error_sq += float(error.square().sum())
            prediction_error += float((2 * (r + delta).abs() * error + error.square()).sum())
            term_sum += float((delta.abs() * (2 * r.abs() + delta.abs())).sum())
        nu = (self.residual.numel() + 4) * u
        prediction_error += nu / (1 - nu) * term_sum
        return {"stored_block_observation_roundoff_estimate": math.sqrt(error_sq) if math.isfinite(error_sq) else None,
                "stored_block_prediction_roundoff_estimate": prediction_error if math.isfinite(prediction_error) else None}

    def predicted_reduction(self, step):
        delta = self.observation_change(step)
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


def _rank_svd(matrix, rows, columns, relative_tolerance, *, reference=None, complete_right=False):
    """Keep a full right basis only for an underdetermined shared block."""
    if min(matrix.shape):
        driver = {"driver": "gesvd"} if matrix.device.type == "cuda" else {}
        left, singular, right = torch.linalg.svd(
            matrix, full_matrices=complete_right and matrix.shape[0] < matrix.shape[1], **driver,
        )
    else:
        left = matrix[:, :0]
        singular = matrix.new_empty(0)
        right = (torch.eye(matrix.shape[1], dtype=matrix.dtype, device=matrix.device)
                 if complete_right else matrix.new_empty((0, matrix.shape[1])))
    leading = float(singular[0]) if singular.numel() else 0.
    reference = leading if reference is None else reference
    rtol = torch.finfo(matrix.dtype).eps * max(rows, columns) if relative_tolerance is None else relative_tolerance
    cutoff = reference * rtol
    rank = int((singular > cutoff).sum())
    smallest = float(singular[rank - 1]) if rank else None
    condition = leading / smallest if smallest else None
    return left[:, :rank], singular[:rank], right, {
        "rank": rank, "free_columns": columns, "rows": rows, "reference_norm": reference,
        "relative_cutoff": rtol, "absolute_cutoff": cutoff, "largest_singular_value": leading,
        "smallest_retained_singular_value": smallest,
        "retained_condition": condition if condition is not None and math.isfinite(condition) else None,
    }


@dataclass(frozen=True, slots=True)
class RankAwareBlocks:
    """Numerical row and null spaces of the free equilibrated block system."""

    correction: BlockVector
    local_rows: tuple[torch.Tensor, ...]
    coupled_null: torch.Tensor
    weak_shared: torch.Tensor
    weak_local: tuple[torch.Tensor, ...]
    fixed_local: torch.Tensor
    diagnostics: dict

    def project(self, step, scales):
        """Project in the equilibrated metric and map both parts back to native units."""
        shared = step.identity / scales.identity
        local = (step.local / scales.local).masked_fill(self.fixed_local, 0)
        flat = torch.cat((shared, local.flatten()))
        coupled = self.coupled_null @ (self.coupled_null.mT @ flat)
        shared_null, local_coupled = coupled.split((shared.numel(), local.numel()))
        local_null = torch.stack([value - basis @ (basis.mT @ value) for value, basis in
                                  zip(local, self.local_rows, strict=True)]) + local_coupled.reshape_as(local)
        local_null = local_null.masked_fill(self.fixed_local, 0)
        return (
            BlockVector((shared - shared_null) * scales.identity, (local - local_null) * scales.local),
            BlockVector(shared_null * scales.identity, local_null * scales.local),
        )

    def displacement(self, system, step, scales):
        visible, invisible = self.project(step, scales)
        shared = visible.identity / scales.identity
        local = visible.local / scales.local
        weak_shared = self.weak_shared @ (self.weak_shared.mT @ shared)
        weak_local = torch.stack([basis @ (basis.mT @ value) for basis, value in
                                  zip(self.weak_local, local, strict=True)])
        return {
            "total_native_l2": finite_norm(step.identity, step.local),
            "total_equilibrated_l2": finite_norm(step.identity / scales.identity, step.local / scales.local),
            "observable_native_l2": finite_norm(visible.identity, visible.local),
            "observable_equilibrated_l2": finite_norm(shared, local),
            "numerical_null_native_l2": finite_norm(invisible.identity, invisible.local),
            "numerical_null_equilibrated_l2": finite_norm(invisible.identity / scales.identity,
                                                         invisible.local / scales.local),
            "weak_block_native_l2": finite_norm(weak_shared * scales.identity, weak_local * scales.local),
            "weak_block_equilibrated_l2": finite_norm(weak_shared, weak_local),
            "linearized_observation_l2": finite_norm(system.observation_change(step)),
            "null_part_observation_l2": finite_norm(system.observation_change(invisible)),
            "predicted_reduction": system.predicted_reduction(step),
        }


def rank_aware_blocks(system, scales, fixed_local, row_counts, *, relative_tolerance, weak_limit, operations=None):
    """Solve the free, undamped data problem in the equilibrated minimum-step metric."""
    if system.residual.dtype != torch.float64 or system.prior_slope is not None:
        raise ValueError("Rank-aware least squares requires FP64 data-only residuals")
    a, b, r = system.shared, system.local, system.residual
    n, _, p = a.shape
    q = b.shape[-1]
    if len(row_counts) != n or fixed_local.shape != (n, q):
        raise ValueError("Rank-aware blocks require original row counts and local bound masks")

    scale_b = scales.local.masked_fill(fixed_local, 0)
    reduced = a.new_empty((0, p + 1))
    shared_energy = a.new_zeros(())
    local_rows, weak_local, local_stats = [], [], []
    coupling, particular = [], []
    free_counts = (q - fixed_local.sum(dim=1)).tolist()
    for index, (rows, free) in enumerate(zip(row_counts, free_counts, strict=True)):
        aa, bb = a[index] * scales.identity, b[index] * scale_b[index]
        shared_energy = shared_energy + aa.square().sum()
        rhs = torch.cat((aa, r[index, :, None]), dim=1)
        with measure_operation(operations, "rank_aware_local_svd"):
            left, singular, right, info = _rank_svd(bb, rows, free, relative_tolerance)
        basis = right[:len(singular)].mT.masked_fill(fixed_local[index, :, None], 0)
        top = left.mT @ rhs
        back = -(basis / singular) @ top
        coupling.append(back[:, :p])
        particular.append(back[:, p])
        local_rows.append(basis)
        weak_local.append(basis[:, singular <= weak_limit])
        local_stats.append(info)
        if p:
            # Compress the residual-space Schur factor incrementally.
            with measure_operation(operations, "rank_aware_shared_qr"):
                reduced = torch.linalg.qr(torch.cat((reduced, rhs - left @ top)), mode="r").R
    coupling = torch.stack(coupling)
    particular = torch.stack(particular)
    with measure_operation(operations, "rank_aware_shared_svd"):
        left, singular, right, shared_info = _rank_svd(
            reduced[:, :p], sum(row_counts), p, relative_tolerance,
            reference=float(shared_energy.sqrt()), complete_right=True,
        )
    shared_basis = right[:len(singular)].mT
    shared_particular = -shared_basis @ ((left.mT @ reduced[:, p]) / singular)
    local_particular = particular + coupling @ shared_particular
    shared_null = right[len(singular):].mT
    null_lift = torch.cat((shared_null, (coupling @ shared_null).reshape(n * q, shared_null.shape[1])))
    with measure_operation(operations, "rank_aware_null_qr"):
        if shared_null.shape[1]:
            null_lift = torch.linalg.qr(null_lift, mode="reduced").Q
    # The particular solution already uses each local row space. Remove the
    # coupled shared/local null space to select the joint minimum-step solution.
    flat = torch.cat((shared_particular, local_particular.flatten()))
    with measure_operation(operations, "rank_aware_coupled_null_projection"):
        y = flat - null_lift @ (null_lift.mT @ flat)
    ya, yb = y.split((p, n * q))
    correction = BlockVector(ya * scales.identity, yb.reshape(n, q) * scale_b)
    finite_norm(correction.identity, correction.local)
    rank = shared_info["rank"] + sum(info["rank"] for info in local_stats)
    free = p + sum(free_counts)
    # Fixed-factor perturbation estimate: shared projection and the final
    # coupled-null projection are contractions in equilibrated coordinates.
    # The local lift satisfies ||C||_2 <= ||C||_F. This does not bound errors
    # in the computed factors, rank decisions, or the nonlinear forward map.
    with measure_operation(operations, "rank_aware_residual_gain"):
        local_gain = max((1. / info["smallest_retained_singular_value"]
                          for info in local_stats if info["rank"]), default=0.)
        shared_gain = 1. / shared_info["smallest_retained_singular_value"] if shared_info["rank"] else 0.
        coupling_norm = float(torch.linalg.vector_norm(coupling))
        gain = local_gain + math.hypot(1., coupling_norm) * shared_gain if shared_gain else local_gain
        max_scale = max(float(scales.identity.max()) if p else 0., float(scale_b.max()) if q else 0.)
        native_gain = gain * max_scale
    return RankAwareBlocks(
        correction, tuple(local_rows), null_lift, shared_basis[:, singular <= weak_limit],
        tuple(weak_local), fixed_local,
        {"coordinate_system": "equilibrated_free_parameters", "rank": rank, "free_columns": free,
         "nullity": free - rank, "weak_block_singular_limit": weak_limit,
         "shared_reference": "unprojected_shared_frobenius_norm",
         "fixed_factor_equilibrated_residual_gain_estimate": gain if math.isfinite(gain) else None,
         "fixed_factor_native_residual_gain_estimate": native_gain if math.isfinite(native_gain) else None,
         "reduced_shared": shared_info, "local": local_stats},
    )
