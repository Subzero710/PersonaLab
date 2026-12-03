"""Selective dental VJPs and lazy branch cuts for max-diameter constraints.

The full 738-metric evaluator remains the authority for nonlinear feasibility.
For a lower distance/mean-diameter bound L, c >= L*(da+db)/2 must hold
for EVERY pair of diameter branches. We separate its linearization without
materializing the Cartesian product. Upper diameter bounds use the same max
oracle. Other nonsmooth composite metrics retain the existing branch check;
this module does not claim a general nonsmooth stationarity certificate.
"""
from dataclasses import dataclass
import torch

from .dental_constraints import FEASIBILITY_RTOL
from .schur import BlockVector


@dataclass(frozen=True)
class SelectedRows:
    slack: torch.Tensor
    shared: torch.Tensor
    local: torch.Tensor | None
    observation: int | None
    name: str
    keys: tuple

    def motion(self, step):
        result = self.shared @ step.identity
        if self.local is not None:
            result = result + self.local @ step.local[self.observation]
        return result

    def row(self, index):
        return self.shared[index], (None if self.local is None else self.local[index]), self.observation


def _state_function(dental, parameters, layout, position, obs):
    p = position.identity.numel()
    base = parameters.values()
    if obs is None:
        def mesh(z):
            v = layout.unpack(base.batch(0, 1), BlockVector(z, position.local[:1]))
            alpha = parameters.geometry(0, 1, v)[0]
            return dental.geometry(alpha, alpha.new_zeros((1, dental.head.expression_dim)),
                alpha.new_zeros((1, dental.head.num_joints, 3)), alpha.new_zeros((1, 3)))[0]
        return position.identity.detach(), mesh
    def mesh(z):
        values = layout.unpack(base.batch(obs, obs+1), BlockVector(z[:p], z[None,p:]))
        args = parameters.geometry(obs, obs+1, values, batched_identity=True)
        return dental.geometry(*args)[0]
    return torch.cat((position.identity, position.local[obs])).detach(), mesh


def _vjp_rows(output, point, batch=16):
    """Differentiate selected scalar outputs, never all 738 rows for repair."""
    out = []
    for start in range(0, output.numel(), batch):
        stop = min(start+batch, output.numel())
        seed = output.new_zeros((stop-start, output.numel()))
        seed[:, start:stop].diagonal().fill_(1)
        jac, = torch.autograd.grad(output, point, seed, is_grads_batched=True,
                                   retain_graph=stop < output.numel())
        out.append(jac)
    result = torch.cat(out)
    if not bool(result.isfinite().all()):
        raise FloatingPointError('Nonfinite selected dental VJP')
    return result.detach()


def _row_block(slack, jac, p, obs, name, keys):
    return SelectedRows(slack.detach(), jac[:, :p], None if obs is None else jac[:, p:], obs, name, tuple(keys))


def violated_dental_keys(blocks):
    result = set()
    for k, b in enumerate(blocks[:4]):
        for flat in (b.slack.flatten() <= 0).nonzero().flatten().tolist():
            obs, metric = (None, flat) if k < 2 else divmod(flat, b.slack.shape[-1])
            result.add((obs, metric, k % 2))
    return result


@torch.enable_grad()
def selected_dental_rows(dental, parameters, layout, position, keys):
    """Exact scalar rows at the current repair origin, batched by mesh."""
    p = position.identity.numel()
    result = []
    for obs in sorted({k[0] for k in keys}, key=lambda x: -1 if x is None else x):
        group = sorted(k for k in keys if k[0] == obs)
        point, fn = _state_function(dental, parameters, layout, position, obs)
        point = point.requires_grad_()
        values = dental.metrics(fn(point)[None])[0] / dental.metrics.scale
        lo, hi = dental.metrics.slacks(values)
        output = torch.stack([(lo if side == 0 else hi)[metric] for _, metric, side in group])
        jac = _vjp_rows(output, point)
        result.append(_row_block(output, jac, p, obs, 'dental_selected', group))
    return result


def _centers(metrics, v):
    x = v[metrics.face]
    origin = x[:, 0, 0, :]
    x = x - origin[:, None, None, :]
    weights = torch.linalg.vector_norm(torch.linalg.cross(x[:, :, 1]-x[:, :, 0],
                        x[:, :, 2]-x[:, :, 0], dim=-1), dim=-1)*.5*metrics.valid
    return (weights[..., None]*x.mean(-2)).sum(-2)/weights.sum(-1)[:,None] + origin


def pair_linear_max(v, dv, ids):
    """Exact separation of max of linearized pair lengths (not max at endpoint)."""
    ii, jj = torch.triu_indices(ids.shape[-1], ids.shape[-1], 1, device=v.device)
    a, b = ids[..., ii], ids[..., jj]
    delta, motion = v[a]-v[b], dv[a]-dv[b]
    distance = torch.linalg.vector_norm(delta, dim=-1)
    slope = (delta*motion).sum(-1)/torch.where(distance > 0, distance, torch.ones_like(distance))
    # At zero the directional derivative is the norm of the relative velocity.
    # Such a pair cannot supply a differentiable branch cut if it wins.
    slope = torch.where(distance > 0, slope, motion.norm(dim=-1))
    linear = distance+slope
    best = linear.argmax(-1, keepdim=True)
    def pick(x): return x.gather(-1, best).squeeze(-1)
    if bool((pick(distance) <= 0).any()):
        raise FloatingPointError('Winning linearized diameter branch is nondifferentiable at zero length')
    return distance.max(-1).values, pick(linear), pick(a), pick(b)


@torch.enable_grad()
def diameter_branch_cuts(dental, parameters, layout, position, step, exact, seen, tolerance=1e-10):
    """Separate every linearized lower pair-ratio / upper diameter halfspace.

    Cut slack is normalized in the same units as the existing constraint at
    the current maximum; its denominator is held fixed for this linear model.
    At each call choose the most restrictive pair(s) in each crown/arch.
    """
    metrics = dental.metrics
    p = position.identity.numel()
    result, records = [], []
    for obs in [None, *range(len(parameters.observation_ids))]:
        point, mesh_fn = _state_function(dental, parameters, layout, position, obs)
        direction = step.identity if obs is None else torch.cat((step.identity, step.local[obs]))
        def primitives(z):
            v = mesh_fn(z)*1000
            return v, _centers(metrics, v)
        (v, center), (dv, dc) = torch.autograd.functional.jvp(primitives, point, direction, strict=False)
        if not bool(v.isfinite().all() & dv.isfinite().all() & center.isfinite().all() & dc.isfinite().all()):
            raise FloatingPointError('Nonfinite directional dental geometry')
        diam, dlin, ai, bi = pair_linear_max(v, dv, metrics.vertex)
        ma, mb = metrics.pair.unbind(-1)
        indices = torch.arange(len(ma), device=v.device)*2+257
        lo = exact[0].slack if obs is None else exact[2].slack[obs]
        hi = exact[1].slack if obs is None else exact[3].slack[obs]
        mean = (diam[ma]+diam[mb])*.5
        L = metrics.lower[indices]-FEASIBILITY_RTOL*metrics.scale[indices]
        gap = center[ma]-center[mb]
        c = gap.norm(dim=-1)
        cdot = (gap*(dc[ma]-dc[mb])).sum(-1)/c
        base_slack = lo[indices]
        den = metrics.scale[indices]*mean
        predicted = base_slack + (cdot-L*((dlin[ma]+dlin[mb])*.5-mean))/den
        specs=[]
        for i in (predicted < -tolerance).nonzero().flatten().tolist():
            a,b = int(ma[i]),int(mb[i]); idx=int(indices[i])
            verts=(int(ai[a]),int(bi[a]),int(ai[b]),int(bi[b]))
            key=(obs,idx,0,*verts)
            if key in seen:
                raise FloatingPointError('Repeated violated diameter branch cut')
            seen.add(key)
            # s = original slack plus the difference between true max and this branch.
            branch_mean = ((v[verts[0]]-v[verts[1]]).norm()+(v[verts[2]]-v[verts[3]]).norm())*.5
            slack=base_slack[i]+L[i]*(mean[i]-branch_mean)/den[i]
            specs.append((key, slack, den[i], L[i], (a,b), float(predicted[i])))
        crown_indices=torch.arange(len(diam),device=v.device)*8
        upper_pred=hi[crown_indices]+(diam-dlin)/metrics.scale[crown_indices]
        for i in (upper_pred < -tolerance).nonzero().flatten().tolist():
            idx=int(crown_indices[i]); verts=(int(ai[i]),int(bi[i])); key=(obs,idx,1,*verts)
            if key in seen: raise FloatingPointError('Repeated violated diameter branch cut')
            seen.add(key)
            slack=hi[idx]+(diam[i]-(v[verts[0]]-v[verts[1]]).norm())/metrics.scale[idx]
            specs.append((key,slack,metrics.scale[idx],None,None,float(upper_pred[i])))
        for i, ids in enumerate(metrics.arches):
            d, dl, a, b=pair_linear_max(v,dv,ids)
            idx=len(metrics.keys)-2+i
            pred=hi[idx]+(d-dl)/metrics.scale[idx]
            if float(pred)<-tolerance:
                verts=(int(a),int(b));key=(obs,idx,1,*verts)
                if key in seen: raise FloatingPointError('Repeated violated diameter branch cut')
                seen.add(key)
                slack=hi[idx]+(d-(v[a]-v[b]).norm())/metrics.scale[idx]
                specs.append((key,slack,metrics.scale[idx],None,None,float(pred)))
        if not specs: continue
        point=point.requires_grad_(); vv,cc=primitives(point)
        outputs=[]
        for key,slack,denom,lower,crowns,pred in specs:
            a,b,*others=key[3:]
            d=(vv[a]-vv[b]).norm()
            if others:
                d=(d+(vv[others[0]]-vv[others[1]]).norm())*.5
                ca,cb=crowns
                outputs.append(((cc[ca]-cc[cb]).norm()-lower*d)/denom)
            else:
                outputs.append(-d/denom)
            records.append(dict(view='neutral' if obs is None else parameters.observation_ids[obs],
                metric=list(metrics.keys[key[1]]), side='lower' if key[2]==0 else 'upper',
                native_vertices=[int(metrics.native[j]) for j in key[3:]],
                slack=float(slack), predicted_slack=pred))
        jac=_vjp_rows(torch.stack(outputs),point)
        result.append(_row_block(torch.stack([s[1] for s in specs]),jac,p,obs,'dental_diameter_branch',
                                 [s[0] for s in specs]))
    return result, records


@torch.no_grad()
def pair_branch_snapshot(dental, parameters, layout, position, metric_key):
    """Record exact native maximizing pairs on the neutral replay endpoint."""
    metrics = dental.metrics
    idx = metrics.keys.index(metric_key)
    if metric_key[0] != 'pair' or metric_key[3] != 'distance_over_mean_diameter':
        raise ValueError('Expected inter-crown distance/diameter metric')
    crowns = metrics.pair[(idx-256)//2]
    point, fn = _state_function(dental, parameters, layout, position, None)
    mesh = fn(point)*1000
    result = []
    for crown in crowns.tolist():
        ids = torch.unique(metrics.vertex[crown])
        i,j = torch.triu_indices(len(ids),len(ids),1,device=ids.device)
        distances = (mesh[ids[i]]-mesh[ids[j]]).norm(dim=-1)
        best, order = distances.topk(2)
        pairs = torch.stack((ids[i[order]],ids[j[order]]),-1)
        result.append(dict(fdi=metrics.keys[crown*8][2],diameters_mm=best.tolist(),
                           gap_mm=float(best[0]-best[1]),
                           native_pairs=[[int(metrics.native[k]) for k in pair] for pair in pairs.tolist()]))
    return result
