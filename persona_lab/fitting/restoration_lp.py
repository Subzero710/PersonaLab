"""One sparse GPU epigraph LP per restoration origin/working set.

The LP is a direction generator, not a nonlinear feasibility certificate.
All original margins are independently checked after the solve.
"""
from dataclasses import replace
from pathlib import Path
import os
import subprocess
import tempfile

import numpy as np
import torch

from .schur import BlockVector


class RestorationLPUnresolved(FloatingPointError):
    pass


def depth_guards(rows, state):
    """Keep hard rows only for new cuts and unique existing depth branches.

    Frozen SAT support witnesses are merit rows, not individual physical
    penetration depths. Tied closest-face branches are not a conjunction.
    Exact endpoint and continuous guards are still required for every contact.
    """
    result = []
    for row in rows:
        if row.name != "periocular_contact":
            continue
        selected = []
        for i, key in enumerate(row.keys):
            obs, _, side, kind, *native = key
            if kind in ("restoration_new_pair", "restoration_new_vertex"):
                selected.append(i)
            elif kind == "vertex_face":
                vertex, face, smooth = native
                record = state.contacts[obs].interior.get((side, vertex))
                if record is not None and not record["allowed"] and smooth and record["faces"] == [face]:
                    selected.append(i)
        if selected:
            idx = torch.as_tensor(selected, dtype=torch.long, device=row.slack.device)
            result.append(replace(row, slack=row.slack[idx].clamp_min(0.),
                                  shared=row.shared[idx],
                                  local=None if row.local is None else row.local[idx],
                                  keys=tuple(row.keys[i] for i in selected)))
    return result


def assemble_epigraph(native, nonlinear, guards, scales):
    """CSR with shared/local columns, plus one epigraph variable.

    Build in tensors on the caller device. No global dense matrix or
    per-coefficient Python loop; only mathematically zero entries removed.
    CPU use is restricted to algebra tests; solve_restoration_lp requires CUDA.
    """
    p = scales.identity.numel()
    n, q = scales.local.shape
    d = p + n*q
    ref = scales.identity
    if ref.dtype != torch.float64 or scales.local.dtype != ref.dtype:
        raise ValueError("Restoration LP requires FP64")
    values, columns, counts, bounds = [], [], [], []
    shared_columns = torch.arange(p, device=ref.device)
    local_columns = torch.arange(q, device=ref.device)

    def emit(row, slack, a, b, obs, merit):
        m = slack.numel()
        if not m:
            return
        a = a.reshape(m, p)*scales.identity
        coeff = [a]
        cols = [shared_columns.expand(m, -1)]
        if b is not None:
            coeff.append(b.reshape(m, q)*scales.local[obs])
            cols.append((local_columns+p+q*obs).expand(m, -1))
        if merit:
            coeff.append(ref.new_ones((m, 1)))
            cols.append(torch.full((m, 1), d, dtype=torch.long, device=ref.device))
        c = torch.cat(coeff, dim=1)
        j = torch.cat(cols, dim=1)
        nz = c != 0
        values.append(c[nz])
        columns.append(j[nz])
        counts.append(nz.sum(dim=1))
        bounds.append(-slack.reshape(-1))

    for group, merit in ((native, False), (nonlinear, True), (guards, False)):
        for row in group:
            if row.local is None:
                emit(row, row.slack, row.shared, None, None, merit)
            elif row.local.ndim == 2:
                emit(row, row.slack, row.shared, row.local, row.observation, merit)
            elif row.local.ndim == 3:
                for obs in range(n):
                    emit(row, row.slack[obs], row.shared[obs], row.local[obs], obs, merit)
            else:
                raise ValueError("Unexpected restoration row layout")
    a = torch.cat(values)
    j = torch.cat(columns)
    rhs = torch.cat(bounds)
    offsets = torch.cat((j.new_zeros(1), torch.cat(counts).cumsum(0)))
    if max(a.numel(), rhs.numel(), d+1) > np.iinfo(np.int32).max:
        raise ValueError("Restoration LP exceeds cuOpt int32 CSR capacity")
    if not bool(torch.isfinite(a).all() & torch.isfinite(rhs).all()):
        raise FloatingPointError("Nonfinite restoration LP coefficients")
    upper = torch.stack([(-r.slack.min()).clamp_min(0.) for r in nonlinear]).max()
    # x=0, t=upper is a known feasible starting solution. Confirm every
    # hard inequality is feasible at that point, not an inferred lower bound.
    hard = [r.slack.min() for r in (*native, *guards)]
    if hard and not bool((torch.stack(hard) >= 0).all()):
        raise RestorationLPUnresolved("Hard restoration rows exclude the known origin")
    return a, j.to(torch.int32), offsets.to(torch.int32), rhs, upper, d


def verify_direction(native, nonlinear, guards, scales, solution, upper, *, tolerance=1e-12):
    p = scales.identity.numel()
    d = p+scales.local.numel()
    if solution.shape != (d+1,) or not bool(torch.isfinite(solution).all()):
        raise RestorationLPUnresolved("No finite complete primal solution")
    t = float(solution[-1])
    if t < -tolerance or t > upper+tolerance:
        raise RestorationLPUnresolved("Epigraph bounds violated")
    step = BlockVector(solution[:p]*scales.identity,
                       solution[p:d].reshape_as(scales.local)*scales.local)
    def minimum(rows, extra=0.):
        return min((float((b.slack + b.motion(step) + extra).min()) for b in rows), default=0.)
    margins = [minimum(native), minimum(guards), minimum(nonlinear, t)]
    if not all(np.isfinite(margins)) or min(margins) < -tolerance:
        raise RestorationLPUnresolved(f"Independent linear margin check failed: {margins}")
    if not t < upper-tolerance:
        raise RestorationLPUnresolved("No strict linearized merit reduction at this origin")
    return step, max(0., t), margins


@torch.no_grad()
def solve_restoration_lp(native, nonlinear, guards, scales, *, log=lambda _:None):
    if not scales.identity.is_cuda or scales.identity.device.index != 0:
        raise ValueError("Restoration requires CUDA FP64 on cuda:0")
    a, j, offsets, rhs, upper_t, d = assemble_epigraph(native, nonlinear, guards, scales)
    upper = float(upper_t)
    if not upper > 0:
        raise RestorationLPUnresolved("No positive linearized restoration debt")
    # cuOpt is isolated from the pinned PyTorch CUDA runtime in a dedicated
    # venv. Transfer the sparse problem once, never per solver iteration.
    # The subprocess performs GPU PDLP only; there is no CPU solver fallback.
    with tempfile.TemporaryDirectory(prefix="personalab-restoration-") as directory:
        src, dst = Path(directory)/"problem.npz", Path(directory)/"solution.npz"
        np.savez(src, a=a.cpu().numpy(), j=j.cpu().numpy(),
                 offsets=offsets.cpu().numpy(), rhs=rhs.cpu().numpy(),
                 upper=np.float64(upper), dimension=np.int64(d))
        export = os.environ.get("PERSONALAB_RESTORATION_LP_EXPORT")
        if export:
            import shutil
            import uuid
            dest = Path(export)
            dest.mkdir(parents=True, exist_ok=True)
            with (dest/f"{uuid.uuid4().hex}.npz").open("xb") as stream:
                with src.open("rb") as inp:
                    shutil.copyfileobj(inp, stream)
        log(f"cuOpt PDLP FP64: rows={rhs.numel()}, columns={d+1}, nnz={a.numel()}, origin_debt={upper:.9g}")
        del a, j, offsets, rhs, upper_t
        torch.cuda.empty_cache()
        try:
            subprocess.run(["/opt/cuopt/bin/python", str(Path(__file__).with_name("restoration_cuopt_worker.py")),
                            str(src), str(dst)], check=True, timeout=330)
        except (OSError, subprocess.SubprocessError) as error:
            raise RestorationLPUnresolved(f"CUDA cuOpt execution failed: {error}") from error
        with np.load(dst, allow_pickle=False) as result:
            reason = str(result["status"].item())
            x = result["primal"]
            if x.dtype != np.float64:
                raise RestorationLPUnresolved("cuOpt returned non-FP64 solution")
            solution = torch.from_numpy(x.copy()).to(scales.identity.device)
        log(f"cuOpt termination={reason}")
    if reason not in ("Optimal", "PrimalFeasible", "TimeLimit", "IterationLimit"):
        raise RestorationLPUnresolved(f"cuOpt termination {reason}; no verified improving direction")
    step, target, margins = verify_direction(native, nonlinear, guards, scales, solution, upper)
    return step, target, {"backend": "cuopt_pdlp_float64", "termination": reason,
                          "initial_linearized_debt": upper, "target": target,
                          "minimum_linear_margins": margins,
                          "nonlinear_certificate": False}
