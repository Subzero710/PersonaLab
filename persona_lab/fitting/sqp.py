"""Feasible active-set Gauss-Newton SQP in block QR coordinates.

No barrier continuation or normal equations. The positive LM damping belongs
only to the step model; accepted objective is the unmodified reprojection loss.
The active set is formed lazily, without a dense all-views constraint matrix.
"""
from dataclasses import dataclass, replace
import math

import torch

from .schur import BlockVector


@dataclass(frozen=True)
class InequalityBlock:
    slack: torch.Tensor     # (m,) shared, or (n,m) observation-local
    shared: torch.Tensor    # (m,p) or (n,m,p)
    local: torch.Tensor | None
    name: str

    def motion(self, step):
        value = self.shared @ step.identity
        if self.local is not None:
            value = value + (self.local @ step.local[...,None]).squeeze(-1)
        return value

    def row(self, index):
        if self.local is None:
            return self.shared[index], None, None
        obs, row = divmod(index, self.slack.shape[-1])
        return self.shared[obs,row], self.local[obs,row], obs


class BlockQR:
    """Implicit R for the damped arrowhead least-squares system."""
    def __init__(self, system, scales, damping):
        a, b, r = system.shared, system.local, system.residual
        self.scales = scales
        self.n, _, self.p = a.shape
        self.q = b.shape[-1]
        if not self.p or not self.q or damping <= 0 or system.prior_slope is not None:
            raise ValueError('SQP requires positive damping, shared/local data-only blocks')
        local_factors, tops, reduced = [], [], []
        root = math.sqrt(damping)
        for start in range(0, self.n, system.batch_size):
            stop = min(start+system.batch_size, self.n)
            count = stop-start
            aa = a[start:stop] * scales.identity
            bb = b[start:stop] * scales.local[start:stop,None,:]
            rhs = torch.cat((aa,r[start:stop,:,None]),-1)
            augmented = torch.cat((bb,torch.eye(self.q,device=b.device,dtype=b.dtype).expand(count,-1,-1)*root),1)
            rhs = torch.cat((rhs,rhs.new_zeros((count,self.q,self.p+1))),1)
            refl,tau = torch.geqrf(augmented)
            rotated = torch.ormqr(refl,tau,rhs,left=True,transpose=True)
            local_factors.append(refl[:,:self.q].triu()); tops.append(rotated[:,:self.q])
            reduced.append(rotated[:,self.q:].reshape(-1,self.p+1))
        self.rb = torch.cat(local_factors)
        top = torch.cat(tops)
        self.c = top[...,:self.p]
        damp = torch.cat((torch.eye(self.p,device=a.device,dtype=a.dtype)*root,a.new_zeros((self.p,1))),-1)
        rr = torch.linalg.qr(torch.cat((*reduced,damp)),mode='r').R
        self.ra = rr[:self.p,:self.p]
        self.target = -torch.cat((rr[:self.p,self.p],top[...,self.p].flatten()))
        if not bool(torch.isfinite(self.target).all()):
            raise FloatingPointError('Nonfinite SQP QR target')

    def step(self, white):
        xa,xb = white[:self.p],white[self.p:].reshape(self.n,self.q)
        ya = torch.linalg.solve_triangular(self.ra,xa[:,None],upper=True).squeeze(-1)
        yb = torch.linalg.solve_triangular(self.rb,(xb-self.c@ya)[...,None],upper=True).squeeze(-1)
        return BlockVector(ya*self.scales.identity,yb*self.scales.local)

    def row(self, a, b, obs):
        rhs = a*self.scales.identity
        wb = rhs.new_zeros((self.n,self.q))
        if b is not None:
            wb[obs] = torch.linalg.solve_triangular(self.rb[obs].mT,(b*self.scales.local[obs])[:,None],upper=False).squeeze(-1)
            rhs = rhs-self.c[obs].mT@wb[obs]
        wa = torch.linalg.solve_triangular(self.ra.mT,rhs[:,None],upper=False).squeeze(-1)
        return torch.cat((wa,wb.flatten()))


def _active_solution(target, rows, rhs):
    if not rows:
        return target, target.new_empty(0)
    w = torch.stack(rows)
    # Normalize rows before QR; multipliers are returned in original units.
    norm = torch.linalg.vector_norm(w,dim=-1)
    if not bool((norm>0).all() & torch.isfinite(norm).all()):
        raise FloatingPointError('Zero/nonfinite active constraint normal')
    w = w/norm[:,None]
    q,r = torch.linalg.qr(w.mT,mode='reduced')
    if r.shape[0]!=r.shape[1] or bool((r.diagonal().abs()<=torch.finfo(r.dtype).eps*max(w.shape)).any()):
        raise FloatingPointError('Dependent active inequality normals in SQP')
    z = torch.linalg.solve_triangular(r.mT,(rhs/norm-w@target)[:,None],upper=False).squeeze(-1)
    multiplier = torch.linalg.solve_triangular(r,z[:,None],upper=True).squeeze(-1)/norm
    return target+q@z,multiplier


def solve_qp(factor, blocks, *, tolerance=1e-10, max_updates=4096):
    """Primal feasible active-set projection of the unconstrained QR target.

    Start from zero (the current nonlinear iterate is feasible). Add the first
    blocking halfspace and remove constraints with negative dual multipliers.
    All rows are checked before accepting a QP result. Tolerance is numerical.
    """
    if any(not bool(torch.isfinite(b.slack).all()) or float(b.slack.min()) < 0 for b in blocks):
        raise ValueError('SQP QP requires a feasible current iterate')
    # Keep a numerical cushion inside the actual constraints where possible.
    # This is not a physical envelope expansion; actual acceptance is stricter.
    working_slacks = [b.slack - torch.minimum(b.slack*.5, b.slack.new_full((), 10*tolerance)) for b in blocks]
    x = torch.zeros_like(factor.target)
    active, rows, rhs = [], [], []
    for _ in range(max_updates):
        opt, lam = _active_solution(factor.target,rows,torch.stack(rhs) if rhs else x.new_empty(0))
        current, candidate = factor.step(x),factor.step(opt)
        fraction, blocker = 1.,None
        for k,block in enumerate(blocks):
            s = (working_slacks[k]+block.motion(current)).flatten()
            t = (working_slacks[k]+block.motion(candidate)).flatten()
            if float(s.min()) < -tolerance:
                raise FloatingPointError('QP active-set path lost linear feasibility')
            ratio = torch.where(t < -tolerance,s.clamp_min(0)/(s-t).clamp_min(torch.finfo(s.dtype).tiny),torch.inf)
            for i,j in active:
                if i==k:
                    ratio[j]=torch.inf
            val, idx=ratio.min(0)
            if float(val)<fraction:
                fraction,blocker=float(val),(k,int(idx))
        if blocker is not None:
            x=x+(opt-x)*fraction
            k,j=blocker
            row=factor.row(*blocks[k].row(j))
            active.append(blocker);rows.append(row);rhs.append(-working_slacks[k].flatten()[j])
            continue
        x=opt
        if active and float(lam.min()) < -tolerance:
            idx=int(lam.argmin())
            del active[idx],rows[idx],rhs[idx]
            continue
        step=factor.step(x)
        if any(float((b.slack+b.motion(step)).min()) < -tolerance for b in blocks):
            raise FloatingPointError('SQP QP solution violates a linear inequality')
        if not bool(torch.isfinite(x).all() & torch.isfinite(lam).all()):
            raise FloatingPointError('Nonfinite SQP solution')
        return x,step,active,lam
    raise FloatingPointError('SQP active-set update budget exhausted')


def dental_blocks(metrics, linear):
    neutral, jn, posed, jp = linear
    p = jn.shape[-1]
    lo,hi = metrics.slacks(neutral)
    pl,ph = metrics.slacks(posed)
    return [InequalityBlock(lo,jn,None,'dental_neutral_lower'),
            InequalityBlock(hi,-jn,None,'dental_neutral_upper'),
            InequalityBlock(pl,jp[...,:p],jp[...,p:],'dental_posed_lower'),
            InequalityBlock(ph,-jp[...,:p],-jp[...,p:],'dental_posed_upper')]


def kkt(system, scales, blocks, active, multiplier):
    """Half squared data loss stationarity at the actual current iterate."""
    a,b=system.gradient.identity.clone(),system.gradient.local.clone()
    complementarity=0.
    for (i,j),lam in zip(active,multiplier,strict=True):
        row=blocks[i]; da,db,obs=row.row(j)
        a -= lam*da
        if db is not None:
            b[obs] -= lam*db
        complementarity += abs(float(lam*row.slack.flatten()[j]))
    from .monitoring import finite_norm
    return {'native_stationarity':finite_norm(a,b),
            'scaled_stationarity':finite_norm(a*scales.identity,b*scales.local),
            'complementarity':complementarity,
            'dual_violation':max(0.,-float(multiplier.min())) if len(multiplier) else 0.,
            'active_constraints':len(active),
            'active_multipliers':[{'family':blocks[i].name,'flat_index':j,
                'multiplier':float(lam),'slack':float(blocks[i].slack.flatten()[j]),
                **({'branch_key':list(blocks[i].keys[j])} if hasattr(blocks[i], 'keys') else {})}
                for (i,j),lam in zip(active,multiplier,strict=True)]}


def _scales(system, blocks, floor):
    from .schur import _scale
    a,b=system.shared.square().sum((0,1)),system.local.square().sum(1)
    for row in blocks:
        if row.local is None:
            a+=row.shared.square().sum(0)
        elif row.local.ndim == 2:
            a+=row.shared.square().sum(0)
            b[row.observation]+=row.local.square().sum(0)
        else:
            # Expanded constant ocular Jacobians share storage. Summation over
            # views is mathematically exact and avoids materializing them.
            if row.shared.stride(0)==0:
                a+=len(row.slack)*row.shared[0].square().sum(0)
            else:
                a+=row.shared.square().sum((0,1))
            if row.local.stride(0)==0:
                b+=row.local[0].square().sum(0)
            else:
                b+=row.local.square().sum(1)
    return BlockVector(_scale(a,floor),_scale(b,floor))


def _dental_values(metrics, rows):
    lo,hi=metrics.slacks(rows)
    return (lo[0],hi[0],lo[1:],hi[1:])


def _exact_blocks(ocular, parameters, values, blocks, dental_slacks):
    """Keep the established block ordering and constant ocular normals."""
    ns, ps = ocular.slacks(parameters, values)
    eye = [v for i in range(len(ns)) for v in (ns[i], ps[i])] + list(ps[len(ns):])
    slacks = (*dental_slacks, *eye)
    if len(slacks) != len(blocks) or any(s.shape != b.slack.shape for s,b in zip(slacks,blocks,strict=True)):
        raise ValueError('SQP exact inequality layout mismatch')
    return [replace(b, slack=s) for b,s in zip(blocks,slacks,strict=True)]


class ProjectionBudgetExhausted(FloatingPointError):
    """No feasibility conclusion can be drawn from this outcome."""


class _CorrectionQR:
    """Thin QR of unit active normals, maintained in native FP64 coordinates.

    Append uses twice-orthogonalized modified Gram-Schmidt; removal factors
    only the small surviving columns of R, not the full ambient-space matrix.
    No normal equations are formed. The caller checks final primal and dual
    conditions in the original coordinates.
    """
    def __init__(self, template):
        self.q = template.new_empty((template.numel(), 0))
        self.r = template.new_empty((0, 0))

    def split(self, normal):
        top = self.q.mT @ normal
        z = normal - self.q @ top
        extra = self.q.mT @ z
        z = z - self.q @ extra
        top = top + extra
        return top, z

    def append(self, top, z, length):
        k = self.r.shape[0]
        r = self.r.new_zeros((k+1, k+1))
        r[:k, :k] = self.r
        r[:k, k] = top
        r[k, k] = length
        self.q = torch.cat((self.q, (z / length)[:, None]), dim=1)
        self.r = r

    def remove(self, index):
        k = self.r.shape[0]
        if k == 1:
            self.q = self.q[:, :0]
            self.r = self.r[:0, :0]
            return
        surviving = torch.cat((self.r[:, :index], self.r[:, index+1:]), dim=1)
        q, self.r = torch.linalg.qr(surviving, mode='reduced')
        self.q = self.q @ q


def _worst_correction_margin(blocks, step):
    # One host transfer for all block minima/indices and finite flags. The
    # block order and first-minimum tie rule are unchanged.
    minima, indices, finite = [], [], []
    for block in blocks:
        slack = (block.slack + block.motion(step)).flatten()
        value, index = slack.min(0)
        minima.append(value)
        indices.append(index)
        finite.append(torch.isfinite(slack).all())
    values = torch.stack(minima)
    ids = torch.stack(indices)
    valid = torch.stack(finite).all()
    value, block = values.min(0)
    # Transfer integers separately from FP64 values to preserve exact indices.
    status = torch.stack((valid.to(torch.long), block, ids.gather(0, block.reshape(1))[0]))
    ok, k, j = status.tolist()
    if not ok:
        raise FloatingPointError('Nonfinite correction margins')
    return float(value), (k, j)


def _project_correction(factor, blocks, *, tolerance=1e-12, max_updates=4096, return_active=False):
    """Dual active-set projection of zero onto possibly infeasible halfspaces.

    Same QR metric, inequalities and update rule as the original projection;
    active QR is updated rather than reconstructed at every insertion.
    Budget exhaustion is not an infeasibility certificate.
    """
    x = torch.zeros_like(factor.target)
    active, normals, lengths = [], [], []
    multipliers = x.new_empty(0)
    qr = _CorrectionQR(x)
    updates = 0
    if not blocks:
        return (x, [], multipliers) if return_active else x
    while True:
        step = factor.step(x)
        worst, key = _worst_correction_margin(blocks, step)
        if worst >= -tolerance:
            if normals:
                w = torch.stack(normals)
                residual = x - w.mT @ multipliers
                eps = torch.finfo(x.dtype).eps * max(w.shape) * max(
                    1., float(x.norm()), float(multipliers.norm()))
                if float(residual.norm()) > 64*eps or float(multipliers.min()) < -64*eps:
                    raise FloatingPointError('Dual correction stationarity or multiplier sign lost')
            if return_active:
                scale = torch.stack(lengths) if lengths else x.new_empty(0)
                return x, active, multipliers / scale
            return x
        if updates >= max_updates:
            raise ProjectionBudgetExhausted('Dual correction update budget exhausted')
        if key in active:
            raise FloatingPointError('Active correction margin lost numerical feasibility')
        k, j = key
        normal = factor.row(*blocks[k].row(j))
        length = normal.norm()
        if not bool(torch.isfinite(length) & (length > 0)):
            raise FloatingPointError('Inconsistent zero or nonfinite correction normal')
        normal = normal / length
        rhs = -blocks[k].slack.flatten()[j] / length
        pending = x.new_zeros(())
        while updates < max_updates:
            updates += 1
            top, z = qr.split(normal)
            if normals:
                coeff = torch.linalg.solve_triangular(qr.r, top[:, None], upper=True).squeeze(-1)
                ratios = torch.where(coeff > 0, multipliers.clamp_min(0) /
                                     coeff.clamp_min(torch.finfo(x.dtype).tiny), torch.inf)
                dual, drop = ratios.min(0)
                valid_rank = (qr.r.diagonal().abs() >
                              torch.finfo(x.dtype).eps * max(x.numel(), len(normals))).all()
            else:
                coeff, dual, drop = x.new_empty(0), x.new_full((), math.inf), x.new_zeros((), dtype=torch.long)
                valid_rank = x.new_ones((), dtype=torch.bool)
            rank_tol = torch.finfo(x.dtype).eps * max(x.numel(), len(normals)+1)
            z2 = z.square().sum()
            primal = torch.where(z2 > rank_tol**2,
                                 (rhs - normal @ x).clamp_min(0.) / z2, torch.inf)
            t = torch.minimum(primal, dual)
            # Consolidate the dependent host decisions into one transfer.
            flags = torch.stack((valid_rank, torch.isfinite(t), primal <= dual,
                                 torch.isfinite(z2)))
            ok_rank, ok_step, insert, ok_z = flags.tolist()
            if not ok_rank:
                raise FloatingPointError('Dependent correction active set')
            if not ok_step or not ok_z:
                raise FloatingPointError('Incompatible or numerically unresolved correction halfspaces')
            x = x + t*z
            multipliers = multipliers - t*coeff
            pending = pending + t
            if insert:
                qr.append(top, z, z2.sqrt())
                active.append(key)
                normals.append(normal)
                lengths.append(length)
                multipliers = torch.cat((multipliers, pending[None]))
                break
            idx = int(drop)
            qr.remove(idx)
            del active[idx], normals[idx], lengths[idx]
            multipliers = torch.cat((multipliers[:idx], multipliers[idx+1:]))
        else:
            raise ProjectionBudgetExhausted('Dual correction update budget exhausted')
        if not bool(torch.isfinite(x).all() & torch.isfinite(multipliers).all()):
            raise FloatingPointError('Nonfinite dual correction')

def _second_order(factor, blocks, white):
    # Numerical cushion on the strictly positive dental inequalities only;
    # the exact domain and the final full-mesh checks remain unchanged.
    guarded = [replace(b, slack=b.slack-torch.where(b.slack>0,
                torch.minimum(b.slack*.5,b.slack.new_full((),1e-10)),b.slack.new_full((),1e-10)))
               if i<4 else b for i,b in enumerate(blocks)]
    correction = _project_correction(factor, guarded)
    if float(correction.norm()) > float(white.norm()):
        raise FloatingPointError('Second-order correction exceeds trial step norm')
    return white + correction


def _is_feasible(blocks):
    return all(bool(torch.isfinite(b.slack).all()) and
               (float(b.slack.min()) > 0 if i<4 else float(b.slack.min()) >= 0)
               for i,b in enumerate(blocks))



def solve_dual_qp(factor, blocks, *, tolerance=1e-10):
    """Project the QR target on the feasible halfspaces by dual active set.

    This is the QP solver for every branch-separation pass. The earlier
    primal solver is retained for the historical probe only. Dual insertion
    can drop weaker dependent constraints introduced by redundant branches.
    """
    if any(not bool(b.slack.isfinite().all()) or float(b.slack.min()) < 0 for b in blocks):
        raise ValueError('Branch QP requires a feasible current iterate')
    target_step = factor.step(factor.target)
    shifted = [replace(b, slack=b.slack - torch.minimum(b.slack*.5,
                     b.slack.new_full((),10*tolerance)) + b.motion(target_step)) for b in blocks]
    offset, active, lam = _project_correction(factor,shifted,tolerance=tolerance,return_active=True)
    white = factor.target + offset
    step = factor.step(white)
    if any(not bool((b.slack+b.motion(step)).isfinite().all()) or
           float((b.slack+b.motion(step)).min()) < -tolerance for b in blocks):
        raise FloatingPointError('Branch QP lost linear feasibility in QR coordinates')
    return white,step,active,lam


def solve_branch_qp(factor, blocks, dental, parameters, layout, position, run, *, separate=None):
    """Cut generation for all linearized lower pair ratios / upper diameters.

    All branch cuts are necessary inequalities of the existing domain. The
    dual QP is solved again until separation finds no violated branch.
    A failure or exhausted separation is explicit, never an unconstrained step.
    """
    from .dental_boundary_rows import diameter_branch_cuts
    extended = list(blocks)
    seen, diagnostics = set(), []
    for pass_index in range(16):
        with run.time('linear_solve'):
            white, step, active, lam = solve_dual_qp(factor, extended)
        with run.time('jacobian'):
            cuts, records = diameter_branch_cuts(dental, parameters, layout, position,
                                                 step, blocks, seen)
        diagnostics.extend(records)
        if separate is not None:
            cuts.extend(separate(step))
        if not cuts:
            return white, step, active, lam, extended, diagnostics, pass_index+1
        extended.extend(cuts)
    raise FloatingPointError('Diameter branch separation budget exhausted')


def _repair_violation(blocks):
    # The strict dental test at zero is independent from this numerical merit.
    if any(not bool(b.slack.isfinite().all()) for b in blocks):
        return math.inf
    return max(0., *(-float(b.slack.min()) for b in blocks))


def repair_candidate(factor, white, point, rows, exact, evaluate_white,
                     dental, parameters, layout, run, *, max_corrections=8, snapshot=None):
    """Sequential selective QR-metric repair with complete exact checks.

    Initially only violated dental rows are differentiated. Newly violated
    dental rows are added to the working set on subsequent corrections. The
    affine ocular domain is included in every projection. This is a working-set
    repair, NOT a projection onto all nonlinear inequalities in one operation.
    """
    from .dental_boundary_rows import selected_dental_rows, violated_dental_keys
    original = white
    seen = set()
    diagnostics = []
    proposed = layout.unpack(parameters.values(), point)
    for index in range(max_corrections):
        peri = snapshot(point, proposed) if snapshot is not None else None
        if _is_feasible(exact) and (peri is None or peri.feasible):
            break
        if any(not bool(b.slack.isfinite().all()) for b in exact):
            raise FloatingPointError('Nonfinite exact repair margin')
        seen.update(violated_dental_keys(exact))
        old = max(_repair_violation(exact), 0. if peri is None else peri.violation)
        if not math.isfinite(old):
            raise FloatingPointError("Undefined nonlinear repair geometry")
        with run.time('jacobian'):
            # Count a selective linearization separately from main data Jacobians.
            if seen:
                run.jacobian_evaluations += 1
            selected = selected_dental_rows(dental, parameters, layout, point, seen)
            peri_rows = [] if peri is None else parameters.periocular.linearize(parameters, layout, point, peri.cuts)
        guarded = [replace(b, slack=b.slack-torch.where(b.slack>0,
                   torch.minimum(b.slack*.5,b.slack.new_full((),1e-10)),
                   b.slack.new_full((),1e-10))) for b in selected]
        with run.time('linear_solve'):
            correction = _project_correction(factor, guarded+exact[4:]+peri_rows)
        candidate = white+correction
        if float((candidate-original).norm()) > float(original.norm()):
            diagnostics.append(dict(iteration=index+1, status='correction_norm_exceeded',
                                    selected_dental_rows=len(seen), before=old))
            break
        new_point, new_proposed, new_rows, new_exact = evaluate_white(candidate)
        new_peri = snapshot(new_point, new_proposed) if snapshot is not None else None
        new = max(_repair_violation(new_exact), 0. if new_peri is None else new_peri.violation)
        feasible = _is_feasible(new_exact) and (new_peri is None or new_peri.feasible)
        improved = feasible or (math.isfinite(new) and new < old)
        diagnostics.append(dict(iteration=index+1, selected_dental_rows=len(seen),
                                before=old, after=new if math.isfinite(new) else None, feasible=feasible,
                                status='improved' if improved else 'no_violation_decrease'))
        if not improved:
            break
        white,point,proposed,rows,exact = candidate,new_point,new_proposed,new_rows,new_exact
    return point,proposed,rows,exact,diagnostics


def _boundary_diagnostics(blocks, predicted, before, after, dental, ocular, ids):
    """Log the worst violated row per family and the first in stable row order.

    These are endpoint tests, not an assertion about temporal crossing order.
    """
    result=[]
    for k,(b,p,c,a) in enumerate(zip(blocks,predicted,before,after,strict=True)):
        cf,af,pf,sf=c.slack.flatten(),a.slack.flatten(),p.flatten(),b.slack.flatten()
        bad = ((cf<=0)|(af<=0)|(pf<=0)) if k<4 else ((cf<0)|(af<0)|(pf<0))
        bad = bad | ~torch.isfinite(cf) | ~torch.isfinite(af) | ~torch.isfinite(pf)
        if not bool(bad.any()):
            continue
        ii = bad.nonzero().flatten()
        worst=int(ii[torch.minimum(cf[ii],af[ii]).nan_to_num(nan=-torch.inf).argmin()])
        crossing=torch.where((sf>=0)&(pf<0),sf/(sf-pf),torch.inf)
        earliest=int(crossing.argmin()) if bool(torch.isfinite(crossing).any()) else None
        selected={int(ii[0]),worst}
        if earliest is not None:
            selected.add(earliest)
        for j in sorted(selected):
            obs,row = (None,j) if b.local is None else divmod(j,b.slack.shape[-1])
            if k<4:
                key = dict(zip(('region','jaw','identifier','metric'),dental.metrics.keys[row]))
                side = 'lower' if k%2==0 else 'upper'
            else:
                key,side = ocular.describe_inequality(b.name,row)
            def finite(v):
                v=float(v); return v if math.isfinite(v) else None
            result.append(dict(family=b.name,flat_index=j,view='neutral' if obs is None else ids[obs],
                measure=key,side=side,initial_slack=finite(b.slack.flatten()[j]),
                predicted_slack=finite(pf[j]),predicted_crossing_fraction=finite(crossing[j]),before_correction=finite(cf[j]),
                after_correction=finite(af[j]),violated_rows=int(ii.numel()),
                first_in_row_order=j==int(ii[0]),worst_endpoint=j==worst,
                first_linear_crossing_in_family=j==earliest))
    return result


@torch.no_grad()
def smooth_active_dental(parameters, values, active, multiplier, blocks=None):
    """Certify unique maximizing branches for active dental metrics.

    For upper diameters and lower pair ratios, the explicit conjunction of
    smooth branch inequalities permits branch multipliers even at ties.
    Remaining nonsmooth ties are unresolved and cannot certify convergence.
    """
    dental = parameters.dental; metrics = dental.metrics
    selected = {}
    count = len(metrics.keys)
    for (family, index), lam in zip(active, multiplier, strict=True):
        if float(lam) == 0:
            continue
        if family >= 4:
            if blocks is not None and blocks[family].name == 'dental_diameter_branch':
                ob,metric,side,*vertices = blocks[family].keys[index]
                obs = -1 if ob is None else ob
                selected.setdefault(obs,set()).add((metric,side,tuple(vertices)))
            continue
        obs, metric = (-1, index) if family < 2 else divmod(index, count)
        selected.setdefault(obs,set()).add((metric,family%2,()))
    issues=[]
    if not selected:
        return issues
    alpha, beta, rotations, translation = parameters.geometry(0,len(parameters.observation_ids),values)
    ref=alpha
    crown_keys=[k[:2]+(k[2],) for k in metrics.keys[:256:8]]
    crown_lookup={(jaw,fdi):i for i,(_,jaw,fdi) in enumerate(crown_keys)}
    def diameter_unique(mesh, ids):
        pts=mesh[torch.unique(ids)]
        ii,jj=torch.triu_indices(len(pts),len(pts),offset=1,device=pts.device)
        d=torch.cdist(pts,pts,compute_mode='donot_use_mm_for_euclid_dist')[ii,jj]
        if d.numel()<2:
            return False
        top=d.topk(2).values
        return float(top[0]-top[1])>64*torch.finfo(d.dtype).eps*max(1.,float(top[0]))
    for obs, indices in selected.items():
        if obs==-1:
            mesh=dental.geometry(alpha,ref.new_zeros((1,dental.head.expression_dim)),
                                  ref.new_zeros((1,dental.head.num_joints,3)),ref.new_zeros((1,3)))[0]*1000
        else:
            mesh=dental.geometry(alpha,beta[obs:obs+1],rotations[obs:obs+1],translation[obs:obs+1])[0]*1000
        diameter_crowns=set(); area_crowns=set(); eigen_crowns=set(); arches=set()
        for index,side,vertices in indices:
            region,jaw,identifier,metric=metrics.keys[index]
            # Upper diameters and lower pair ratios are conjunctions of smooth
            # pair-specific inequalities. A maximizing branch is a valid
            # gradient even at a tie. The oracle also adds competing branches.
            if vertices and any(float((mesh[a]-mesh[b]).norm())<=0
                                for a,b in zip(vertices[::2],vertices[1::2])):
                issues.append([obs,'zero_length_active_diameter_branch',index])
            if region=='arch':
                if side==0: arches.add(0 if jaw=='upper' else 1)
                continue
            if region=='pair':
                a,b=(crown_lookup[jaw,k] for k in identifier.split('-'))
                area_crowns.update((a,b))
                if metric=='distance_over_mean_diameter' and side==1: diameter_crowns.update((a,b))
                continue
            c=crown_lookup[jaw,identifier]
            if (metric=='diameter_mm' and side==0) or metric in ('area_over_diameter_sq','rms_radius_over_diameter'):
                diameter_crowns.add(c)
            if metric!='diameter_mm': area_crowns.add(c)
            if metric.endswith('_variance_fraction'): eigen_crowns.add(c)
        for c in sorted(diameter_crowns):
            if not diameter_unique(mesh,metrics.vertex[c]): issues.append([obs,'crown_diameter_tie',c])
        for a in sorted(arches):
            if not diameter_unique(mesh,metrics.arches[a]): issues.append([obs,'arch_diameter_tie',a])
        for c in sorted(area_crowns):
            x=mesh[metrics.face[c][metrics.valid[c]]]
            x=x-x[0,0]
            w=torch.linalg.vector_norm(torch.linalg.cross(x[:,1]-x[:,0],x[:,2]-x[:,0],dim=-1),dim=-1)*.5
            if bool((w<=0).any()): issues.append([obs,'zero_area_triangle',c]);continue
            if c in eigen_crowns:
                center=(w[:,None]*x.mean(-2)).sum(0)/w.sum();x=x-center
                ss=x.sum(-2)
                cov=((x.mT@x+ss[:,:,None]*ss[:,None,:])*w[:,None,None]).sum(0)/(12*w.sum())
                ev=torch.linalg.eigvalsh(cov)
                if float(ev.diff().abs().min())<=64*torch.finfo(ev.dtype).eps*max(1.,float(ev.abs().max())):
                    issues.append([obs,'covariance_eigenvalue_tie',c])
    return issues


@torch.no_grad()
def fit_sqp_stage(model,data,parameters,stage,groups,values,stats,run,record, *, on_accept=None, on_restore=None):
    from .levenberg_marquardt import StageCoordinates,square_root_blocks,_candidate,_effective_step,_step_norms
    from .monitoring import Trial,Linearization,OptimizationUpdate
    from .parameters import InvalidGeometry
    config=parameters.config; opts=config.lm; dental=parameters.dental; ocular=parameters.ocular
    layout=StageCoordinates.from_parameters(parameters,groups); base=parameters.values()
    position=layout.pack(base,model.reference,len(data)); damping=opts.initial_damping
    run.stage_damping=damping
    trace=run.dental_trace
    peri = getattr(parameters, 'periocular', None)
    if peri is not None:
        from .periocular_restore import restore
        start = peri.snapshot(parameters, layout.unpack(base, position))
        position, start, restored, reason = restore(
            model, data, parameters, layout, position, start, run, on_update=on_restore)
        base = parameters.values()
        if trace['periocular_restoration']['initial_violation'] != 0.:
            values, stats = run.evaluate(model, data, parameters, least_squares=True)
            run.last_objective, run.accepted_stats = values, stats
        if restored != 'feasible':
            return values, stats, 'no_acceptable_step', reason
    cached_point, cached_snapshot = None, None

    def snapshot(at, proposed):
        nonlocal cached_point, cached_snapshot
        if cached_point is not at:
            cached_snapshot = peri.snapshot(parameters, proposed)
            cached_point = at
        return cached_snapshot

    def guarded_rows(rows):
        if any(float(row.slack.min()) < -1e-12 for row in rows):
            raise FloatingPointError('Nonlinear working inequality disagrees with exact feasibility')
        return [replace(row, slack=row.slack.clamp_min(0.)) for row in rows]

    for index in range(stage.iterations+1):
        run.jacobian_evaluations+=1
        with run.time('jacobian'):
            system=square_root_blocks(data,parameters,layout,position,operations=run.operations)
            linear=dental.linearize(parameters,layout,position)
            blocks=dental_blocks(dental.metrics,linear)+ocular.linearize(parameters,layout,position)
            peri_rows = []
            if peri is not None:
                start = snapshot(position, layout.unpack(base, position))
                if not start.feasible:
                    raise ValueError('Committed SQP iterate violates the nonlinear periocular domain')
                peri_rows = guarded_rows(peri.linearize(parameters, layout, position, start.cuts))
            scales=_scales(system,blocks+peri_rows,opts.diagonal_floor)
        current=torch.cat((linear[0][None],linear[2]))
        if not dental.metrics.report(current)['feasible'] or not ocular.report(parameters,layout.unpack(base,position))['feasible']:
            raise ValueError('Current SQP iterate is not feasible')
        accepted=False
        for trial in range(1,opts.max_trials+1):
            with run.time('linear_solve'):
                factor=BlockQR(system,scales,damping)
            seen = set() if peri is None else set(start.cuts)
            contact_separation = []

            def separate(step):
                with run.time('jacobian'):
                    cuts = peri.separate_shape(parameters, layout, position, step, seen)
                    if cuts:
                        return guarded_rows(cuts)
                    cuts, event = peri.separate_contact(parameters, layout, position, step, start, seen)
                    if event is not None:
                        contact_separation.append(event)
                    return guarded_rows(cuts)

            white,step,active,lam,qp_blocks,branch_records,branch_passes=solve_branch_qp(
                factor,blocks+peri_rows,dental,parameters,layout,position,run,
                separate=separate if peri is not None else None)
            report=kkt(system,scales,qp_blocks,active,lam)
            if peri is not None:
                report['periocular_contact_separation'] = contact_separation
                report['periocular_qp_rows'] = sum(b.slack.numel() for b in qp_blocks
                                                   if b.name.startswith('periocular_'))
            report['diameter_branch_cuts']=branch_records
            report['diameter_branch_separation_passes']=branch_passes
            report['diameter_directional_geometry_evaluations']=branch_passes*(len(data)+1)
            if trial==1:
                # Multipliers are for selected smooth branches of dental metrics.
                # Without a nonsmooth certificate do not label them full KKT.
                report.update(stage=stage.name,iteration=index,accepted_updates=len(run.updates),
                              **dental.metrics.report(current),
                              ocular=ocular.report(parameters,layout.unpack(base,position)),
                              branch_stationarity_only=True)
                trace['linearizations'].append(report)
                run.linearizations.append(Linearization(stage.name,index,values.total,damping,
                    report['native_stationarity'],report['scaled_stationarity'],0,None,None))
                record(stage.name,index,values,stats,{'sqp_scaled_stationarity':report['scaled_stationarity'],
                                                      'sqp_complementarity':report['complementarity']})
                if (report['scaled_stationarity']<=opts.scaled_gradient_tolerance and
                        report['complementarity']<=config.dental_duality_gap_tolerance and
                        report['dual_violation']<=opts.scaled_gradient_tolerance and
                        (config.gradient_tolerance is None or report['native_stationarity']<=config.gradient_tolerance)):
                    issues=smooth_active_dental(parameters,layout.unpack(base,position),active,lam,qp_blocks)
                    peri_issues = [list(qp_blocks[i].keys[j]) for (i,j), multiplier in zip(active, lam, strict=True)
                                   if qp_blocks[i].name.startswith('periocular_') and float(multiplier) != 0.
                                   and not qp_blocks[i].keys[j][-1]]
                    report['unresolved_nonsmooth_active_metrics']=issues
                    if peri is not None:
                        report['unresolved_periocular_active_constraints'] = peri_issues
                    if issues or peri_issues:
                        return values,stats,'stopped','SQP branch stationarity reached; nonsmooth KKT not certified'
                    report['branch_stationarity_only']=False
                    return values,stats,'converged','SQP feasibility and smooth KKT tolerances reached'
                if index==stage.iterations:
                    return values,stats,'budget_exhausted','SQP iteration budget reached (last state relinearized)'
            fraction=1.
            for backtrack in range(32):
                norm=scaled=pred=actual=ratio=None
                reason='infeasible_sqp_trial'
                candidate=None
                diagnostic={'diameter_branch_cuts':branch_records if backtrack==0 else [],
                            'diameter_branch_separation_passes':branch_passes if backtrack==0 else 0}
                try:
                    def evaluate_white(w):
                        point=_candidate(position,factor.step(w),None,None)
                        proposed=layout.unpack(base,point)
                        dental_rows=dental.evaluate(parameters,proposed)
                        exact=_exact_blocks(ocular,parameters,proposed,blocks,_dental_values(dental.metrics,dental_rows))
                        return point,proposed,dental_rows,exact
                    w=white*fraction
                    point,proposed,rows,before=evaluate_white(w)
                    after=before
                    effective=_effective_step(position,point)
                    predicted=[b.slack+b.motion(effective) for b in blocks]
                    trial_peri = snapshot(point, proposed) if peri is not None else None
                    if not _is_feasible(before) or (trial_peri is not None and not trial_peri.feasible):
                        # Candidate, not previous accepted point: curved dental
                        # normals must be differentiated at the repair origin.
                        try:
                            point,proposed,rows,after,repairs=repair_candidate(
                                factor,w,point,rows,before,evaluate_white,dental,parameters,layout,run,
                                snapshot=snapshot if peri is not None else None)
                            trial_peri = snapshot(point, proposed) if peri is not None else None
                            repaired = _is_feasible(after) and (trial_peri is None or trial_peri.feasible)
                            diagnostic['correction_iterations']=repairs
                            diagnostic['correction_status']='feasible' if repaired else 'incomplete'
                        except (FloatingPointError,ValueError) as error:
                            diagnostic['correction_status']='failed'
                            diagnostic['correction_error']=str(error)
                    diagnostic['boundaries']=_boundary_diagnostics(blocks,predicted,before,after,dental,ocular,parameters.observation_ids)
                    if not _is_feasible(after):
                        dental_bad=not _is_feasible(after[:4])
                        ocular_bad=any(not bool(b.slack.isfinite().all()) or float(b.slack.min())<0 for b in after[4:])
                        reason=('infeasible_dental_and_ocular' if dental_bad and ocular_bad else
                                'infeasible_dental' if dental_bad else 'infeasible_ocular_affine')
                    elif trial_peri is not None and not trial_peri.feasible:
                        reason='infeasible_periocular_endpoint'
                        diagnostic['periocular_endpoint'] = peri.report(trial_peri, parameters.observation_ids)
                    else:
                        # Full independent native forward remains mandatory.
                        eye_report=ocular.report(parameters,proposed,full=True)
                        if not eye_report['feasible']:
                            diagnostic['ocular_full_failure']=eye_report
                            reason='infeasible_ocular_articulated'
                        elif not dental.metrics.report(rows)['feasible']:
                            reason='infeasible_dental_exact'
                        elif peri is not None and not (swept := peri.swept(
                                parameters, layout, position, point, start, trial_peri))['feasible']:
                            diagnostic['periocular_swept'] = swept
                            reason='infeasible_periocular_swept'
                        else:
                            if peri is not None:
                                diagnostic['periocular_swept'] = swept
                            effective=_effective_step(position,point)
                            norm,scaled=_step_norms(effective,scales)
                            pred=system.predicted_reduction(effective)
                            if pred>0 and math.isfinite(pred):
                                trial_values,trial_stats=run.evaluate(model,data,parameters,candidate=proposed,least_squares=True)
                                actual=values.total-trial_values.total;ratio=actual/pred
                                if actual>0 and ratio>=opts.acceptance_threshold and math.isfinite(ratio):
                                    if backtrack==31:
                                        reason='last_backtrack_recompute_direction'
                                    else:
                                        candidate=(point,trial_values,trial_stats,rows,eye_report);reason='accepted_sqp_feasible'
                                else:
                                    reason='insufficient_data_reduction'
                            else:
                                reason='nonpositive_data_prediction'
                except (InvalidGeometry,FloatingPointError,ValueError) as error:
                    reason=f'invalid_sqp_trial: {error}'
                def finite(x): return x if x is not None and math.isfinite(x) else None
                run.add_trial(Trial(stage.name,index,(trial-1)*32+backtrack+1,damping,candidate is not None,reason,
                    report['scaled_stationarity'],finite(norm),finite(pred),finite(actual),finite(ratio),
                    {'fraction':fraction,'active_constraints':float(report['active_constraints'])},finite(scaled),step_kind='feasible_sqp',displacement=diagnostic))
                if candidate is not None:
                    position,values,stats,rows,eye_report=candidate
                    layout.commit(parameters,position);run.last_objective=values;run.accepted_stats=stats
                    run.updates.append(OptimizationUpdate(stage.name,index+1,norm,scaled,parameters.focal_factors()))
                    trace['accepted'].append({'stage':stage.name,'iteration':index+1,'accepted_updates':len(run.updates),
                        'objective':values.total,**dental.metrics.report(rows),
                        'ocular':eye_report})
                    if peri is not None:
                        trace['accepted'][-1]['periocular'] = {
                            'feasible': trial_peri.feasible,
                            'contact_candidates': sum(sum(c.candidates.values()) for c in trial_peri.contacts.values()),
                        }
                    if fraction==1. and ratio>.75: damping=max(opts.minimum_damping,damping/3)
                    elif fraction<1. or ratio<.25: damping=min(opts.maximum_damping,damping*4)
                    run.stage_damping=damping;run.trace_accepted_state(parameters,len(data),values)
                    if on_accept is not None:
                        on_accept(position, values, stats, damping, {
                            'origin_iteration': index, 'damping_used': run.trials[-1].damping,
                            'fraction': fraction, 'qp_at_origin': report,
                            'trial': run.trials[-1]})
                    accepted=True;break
                fraction*=.5
            if accepted: break
            if damping>=opts.maximum_damping: break
            damping=min(opts.maximum_damping,damping*4);run.stage_damping=damping
        if not accepted:
            return values,stats,'no_acceptable_step',f'feasible SQP line search failed ({reason})'
    raise AssertionError('Unreachable SQP termination')
