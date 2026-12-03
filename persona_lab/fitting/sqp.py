"""Feasible active-set Gauss-Newton SQP in block QR coordinates.

No barrier continuation or normal equations. The positive LM damping belongs
only to the step model; accepted objective is the unmodified reprojection loss.
The active set is formed lazily, without a dense all-views constraint matrix.
"""
from dataclasses import dataclass
import math

import torch

from .schur import BlockVector
from .dental_constraints import FEASIBILITY_RTOL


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
                'multiplier':float(lam),'slack':float(blocks[i].slack.flatten()[j])}
                for (i,j),lam in zip(active,multiplier,strict=True)]}


def _scales(system, blocks, floor):
    from .schur import _scale
    a,b=system.shared.square().sum((0,1)),system.local.square().sum(1)
    for row in blocks:
        if row.local is None:
            a+=row.shared.square().sum(0)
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


def _second_order(factor, blocks, white, exact_slacks):
    """Minimum QR-metric normal correction for violated curved boundaries.

    Acceptance still checks every exact inequality; a singular/incompatible
    correction is not accepted. The constrained line search then shortens the
    same SQP direction. No penalty or unconstrained solver is used.
    """
    rows,rhs=[],[]
    for k,slack in enumerate(exact_slacks):
        for j in (slack.flatten()<=0).nonzero().flatten().tolist():
            rows.append(factor.row(*blocks[k].row(j)))
            rhs.append(-slack.flatten()[j]+FEASIBILITY_RTOL*0.01)
    if not rows:
        return white
    # Nonlinear curvature can activate dependent constraints. Solve their
    # compatible least-norm correction by SVD, never invert normal products.
    if len(rows)>white.numel():
        return None
    w=torch.stack(rows); target=torch.stack(rhs)
    u,s,vt=torch.linalg.svd(w,full_matrices=False)
    retain=s>torch.finfo(s.dtype).eps*max(w.shape)*s[0]
    if not bool(retain.any()):
        return None
    correction=vt[retain].mT@((u[:,retain].mT@target)/s[retain])
    if float((w@correction-target).abs().max())>1e-10 or not bool(torch.isfinite(correction).all()):
        return None
    # Second-order correction must remain a correction, not a new long step.
    if float(correction.norm())>float(white.norm()):
        return None
    return white+correction


@torch.no_grad()
def smooth_active_dental(parameters, values, active, multiplier):
    """Certify unique maximizing branches for active dental metrics.

    This is deliberately not a generalized nonsmooth KKT solver. Ties are
    reported as unresolved and cannot produce a convergence certificate.
    """
    dental = parameters.dental; metrics = dental.metrics
    selected = {}
    count = len(metrics.keys)
    for (family, index), lam in zip(active, multiplier, strict=True):
        if family >= 4 or float(lam) == 0:
            continue
        obs, metric = (-1, index) if family < 2 else divmod(index, count)
        selected.setdefault(obs,set()).add(metric)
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
        for index in indices:
            region,jaw,identifier,metric=metrics.keys[index]
            if region=='arch':
                arches.add(0 if jaw=='upper' else 1);continue
            if region=='pair':
                a,b=(crown_lookup[jaw,k] for k in identifier.split('-'))
                area_crowns.update((a,b))
                if metric=='distance_over_mean_diameter': diameter_crowns.update((a,b))
                continue
            c=crown_lookup[jaw,identifier]
            if metric in ('diameter_mm','area_over_diameter_sq','rms_radius_over_diameter'):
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
def fit_sqp_stage(model,data,parameters,stage,groups,values,stats,run,record):
    from .levenberg_marquardt import StageCoordinates,square_root_blocks,_candidate,_effective_step,_step_norms
    from .monitoring import Trial,Linearization,OptimizationUpdate
    from .parameters import InvalidGeometry
    config=parameters.config; opts=config.lm; dental=parameters.dental; ocular=parameters.ocular
    layout=StageCoordinates.from_parameters(parameters,groups); base=parameters.values()
    position=layout.pack(base,model.reference,len(data)); damping=opts.initial_damping
    run.stage_damping=damping
    trace=run.dental_trace
    for index in range(stage.iterations+1):
        run.jacobian_evaluations+=1
        with run.time('jacobian'):
            system=square_root_blocks(data,parameters,layout,position,operations=run.operations)
            linear=dental.linearize(parameters,layout,position)
            blocks=dental_blocks(dental.metrics,linear)+ocular.linearize(parameters,layout,position)
            scales=_scales(system,blocks,opts.diagonal_floor)
        current=torch.cat((linear[0][None],linear[2]))
        if not dental.metrics.report(current)['feasible'] or not ocular.report(parameters,layout.unpack(base,position))['feasible']:
            raise ValueError('Current SQP iterate is not feasible')
        accepted=False
        for trial in range(1,opts.max_trials+1):
            with run.time('linear_solve'):
                factor=BlockQR(system,scales,damping)
                white,step,active,lam=solve_qp(factor,blocks)
                report=kkt(system,scales,blocks,active,lam)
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
                    issues=smooth_active_dental(parameters,layout.unpack(base,position),active,lam)
                    report['unresolved_nonsmooth_active_metrics']=issues
                    if issues:
                        return values,stats,'stopped','SQP branch stationarity reached; nonsmooth dental KKT not certified'
                    report['branch_stationarity_only']=False
                    return values,stats,'converged','SQP feasibility and smooth KKT tolerances reached'
                if index==stage.iterations:
                    return values,stats,'budget_exhausted','SQP iteration budget reached (last state relinearized)'
            fraction=1.
            for backtrack in range(32):
                norm=scaled=pred=actual=ratio=None
                reason='infeasible_sqp_trial'
                candidate=None
                try:
                    def evaluate_white(w):
                        point=_candidate(position,factor.step(w),None,None)
                        proposed=layout.unpack(base,point)
                        dental_rows=dental.evaluate(parameters,proposed)
                        return point,proposed,dental_rows
                    w=white*fraction
                    point,proposed,rows=evaluate_white(w)
                    if not dental.metrics.report(rows)['feasible']:
                        corrected=_second_order(factor,blocks,w,_dental_values(dental.metrics,rows))
                        if corrected is not None:
                            point,proposed,rows=evaluate_white(corrected)
                    # Full ocular check is mandatory before commit, including
                    # independent GNM forward in each posed eye frame.
                    eye_report = ocular.report(parameters,proposed,full=True) if dental.metrics.report(rows)['feasible'] else None
                    if eye_report is not None and eye_report['feasible']:
                        effective=_effective_step(position,point)
                        norm,scaled=_step_norms(effective,scales)
                        pred=system.predicted_reduction(effective)
                        if pred>0 and math.isfinite(pred):
                            trial_values,trial_stats=run.evaluate(model,data,parameters,candidate=proposed,least_squares=True)
                            actual=values.total-trial_values.total;ratio=actual/pred
                            if actual>0 and ratio>=opts.acceptance_threshold and math.isfinite(ratio):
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
                    {'fraction':fraction,'active_constraints':float(report['active_constraints'])},finite(scaled),step_kind='feasible_sqp'))
                if candidate is not None:
                    position,values,stats,rows,eye_report=candidate
                    layout.commit(parameters,position);run.last_objective=values;run.accepted_stats=stats
                    run.updates.append(OptimizationUpdate(stage.name,index+1,norm,scaled,parameters.focal_factors()))
                    trace['accepted'].append({'stage':stage.name,'iteration':index+1,'accepted_updates':len(run.updates),
                        'objective':values.total,**dental.metrics.report(rows),
                        'ocular':eye_report})
                    if ratio>.75: damping=max(opts.minimum_damping,damping/3)
                    elif ratio<.25: damping=min(opts.maximum_damping,damping*4)
                    run.stage_damping=damping;run.trace_accepted_state(parameters,len(data),values)
                    accepted=True;break
                fraction*=.5
            if accepted: break
            if damping>=opts.maximum_damping: break
            damping=min(opts.maximum_damping,damping*4);run.stage_damping=damping
        if not accepted:
            return values,stats,'no_acceptable_step',f'feasible SQP line search failed ({reason})'
    raise AssertionError('Unreachable SQP termination')
