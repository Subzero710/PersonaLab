"""Operational native ocular geometry domain, not a clinical population envelope.

The published typical native coefficient range is used only to compute support
intervals of affine geometric measurements. No identity or periocular expression
coordinate is clipped or bounded. The pupil range is explicitly documented in
GNM Head v3, section 3.7.3. All eye vertices participate in the domain.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch

from .ocular_affine import ASSET_SHA256, measurement_chart
from .dental_constraints import FEASIBILITY_RTOL


# This is a chart of rotations, NOT clinical duction or torsion limits.
# GNM axes: X lateral, Y up, Z forward. R = Ry(h) Rx(v) Rz(t).
CHART_LIMITS = (math.pi / 2, math.pi / 2, math.pi)


def chart_to_axis_angle(chart):
    """Quaternion product, principal axis-angle with finite derivative at zero."""
    h, v, t = (chart * .5).unbind(-1)
    ch, sh, cv, sv, ct, st = h.cos(), h.sin(), v.cos(), v.sin(), t.cos(), t.sin()
    w = ch * cv * ct + sh * sv * st
    xyz = torch.stack((ch * sv * ct + sh * cv * st,
                       sh * cv * ct - ch * sv * st,
                       ch * cv * st - sh * sv * ct), -1)
    sign = torch.where(w < 0, -1., 1.)
    w, xyz = w * sign, xyz * sign[..., None]
    # The inactive branch must also be finite for reverse-over-reverse AD.
    squared = xyz.square().sum(-1)
    norm = squared.clamp_min(torch.finfo(chart.dtype).eps ** 2).sqrt()
    factor = 2 * torch.atan2(norm, w) / norm
    factor = torch.where(squared < torch.finfo(chart.dtype).eps,
                         2 + squared / 3, factor)
    return xyz * factor[..., None]


def axis_angle_to_chart(rotations):
    from scipy.spatial.transform import Rotation
    original = rotations.shape
    result = Rotation.from_rotvec(rotations.detach().cpu().numpy().reshape(-1, 3)).as_euler('YXZ')
    return rotations.new_tensor(result.reshape(original))


def decode_eye_pose(pose, selected_joint_names):
    return torch.stack([chart_to_axis_angle(pose[..., i, :]) if name in ('left_eye', 'right_eye')
                        else pose[..., i, :] for i, name in enumerate(selected_joint_names)], -2)


def encode_eye_pose(pose, selected_joint_names):
    return torch.stack([axis_angle_to_chart(pose[..., i, :]) if name in ('left_eye', 'right_eye')
                        else pose[..., i, :] for i, name in enumerate(selected_joint_names)], -2)


@dataclass(frozen=True)
class AffineRows:
    offset: torch.Tensor
    identity: torch.Tensor
    expression: torch.Tensor
    neutral_radius: torch.Tensor
    bind_radius: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def from_geometry(cls, offset, ai, ae):
        # Exact interval support of each row on the documented typical box.
        # We enforce measurements, not membership in that coefficient box.
        nr = 3 * ai.abs().sum(-1)
        br = nr + 3 * ae.abs().sum(-1)
        scale = torch.maximum((offset.abs() + br), torch.ones_like(offset))
        return cls(offset, ai / scale[:, None], ae / scale[:, None],
                   nr / scale, br / scale, scale)

    def slacks(self, identity, expression=None):
        delta = identity @ self.identity.mT
        radius = self.neutral_radius if expression is None else self.bind_radius
        if expression is not None:
            delta = delta + expression @ self.expression.mT
        return torch.cat((radius + delta, radius - delta), -1) + FEASIBILITY_RTOL

    def jacobian(self, posed):
        a, b = self.identity, self.expression
        return torch.cat((a, -a)), torch.cat((b, -b)) if posed else None


class OcularDomain:
    def __init__(self, model):
        head, ref = model.head, model.reference
        if model.metadata['asset_sha256'] != ASSET_SHA256 or ref.dtype != torch.float64:
            raise ValueError('Ocular domain requires the pinned FP64 GNM asset')
        masks = head.vertex_groups.detach().cpu().numpy()
        chart, regions = measurement_chart(ref.detach().cpu().numpy(), masks, list(head.vertex_group_names))
        self.head = head
        self.ref = ref
        self.names = [m.name for m in chart]
        # Precompute exact fixed affine rows from the model buffers, on its device.
        ai, ae = head.vertex_identity_basis, head.expression_basis
        def measures(values):
            result = torch.stack([(values[..., m.positive.tolist(), :].mean(-2) -
                                  values[..., m.negative.tolist(), :].mean(-2)) @ ref.new_tensor(m.direction)
                                 for m in chart], -1)
            return (result.mT.contiguous() if result.ndim == 2 else result) * 1000
        self.chart = AffineRows.from_geometry(measures(ref), measures(ai), measures(ae))
        self.regions = []
        self.surface_rows = []
        for side in ('left', 'right'):
            eye = torch.as_tensor(regions[side][0], dtype=torch.long, device=ref.device)
            joint = list(head.joint_names).index(side + '_eye')
            # Bind-pose affine shape constraints apply to articulated geometry
            # exactly only when these vertices follow a single rigid joint.
            weights = head.skinning_weights[:, eye]
            expected = torch.zeros_like(weights); expected[joint] = 1
            if not torch.equal(weights, expected):
                raise ValueError(f'{side} eye is not rigidly skinned; posed ocular domain not established')
            if head.pose_correctives_regressor is not None:
                corrections = head.pose_correctives_regressor.reshape(-1, head.num_vertices, 3)[:, eye]
                if bool(corrections.any()):
                    raise ValueError(f'{side} eye has pose correctives; posed ocular domain not established')
            def centered(values):
                selected = values.index_select(-2, eye)
                return (selected - selected.mean(-2, keepdim=True)).flatten(-2) * 1000
            row = AffineRows.from_geometry(centered(ref), centered(ai).mT.contiguous(), centered(ae).mT.contiguous())
            self.regions.append((side, eye, joint))
            self.surface_rows.append(row)
        # Signed transverse pupil chords must remain nonnegative and may not
        # exceed their homologous native iris chords. These are geometric
        # consequences of the documented pupil interpolation, not a population
        # diameter interval. Include all eight XY meridians.
        lookup = {name: i for i, name in enumerate(self.names)}
        iris, pupil = [], []
        for side in ('left', 'right'):
            for axis in ('x', 'y', 'xy_1', 'xy_2', 'xy_3', 'xy_5', 'xy_6', 'xy_7'):
                iris.append(lookup[f'{side}/irises/{axis}'])
                pupil.append(lookup[f'{side}/pupils/{axis}'])
        pidx = torch.as_tensor(pupil, device=ref.device)
        iidx = torch.as_tensor(iris, device=ref.device)
        scale = self.chart.scale
        t = self.chart.offset
        a = self.chart.identity * scale[:, None]
        e = self.chart.expression * scale[:, None]
        self.pupil_offsets = torch.cat((t[pidx], t[iidx]-t[pidx]))
        self.pupil_identity = torch.cat((a[pidx], a[iidx]-a[pidx]))
        self.pupil_expression = torch.cat((e[pidx], e[iidx]-e[pidx]))
        self.pupil_scale = torch.maximum(self.pupil_offsets.abs(), torch.ones_like(self.pupil_offsets))
        self.pupil_offsets /= self.pupil_scale
        self.pupil_identity /= self.pupil_scale[:,None]
        self.pupil_expression /= self.pupil_scale[:,None]
        self.pupil = list(head.expression_names).index('pupils_000')
        self.expression_count = head.expression_dim
        self.identity_count = head.identity_dim

    def rows(self):
        return (self.chart, *self.surface_rows)

    def slacks(self, parameters, values):
        alpha, beta, _, _ = parameters.geometry(0, len(parameters.observation_ids), values)
        neutral = [row.slacks(alpha) for row in self.rows()]
        posed = [row.slacks(alpha, beta) for row in self.rows()]
        neutral.append(self.pupil_offsets + alpha @ self.pupil_identity.mT)
        posed.append(self.pupil_offsets + alpha @ self.pupil_identity.mT + beta @ self.pupil_expression.mT)
        pupil = beta[:, self.pupil:self.pupil+1] / 3
        posed.append(torch.cat((1 + pupil, 1 - pupil), -1))
        if values.pose is None:
            raise ValueError('Ocular domain requires all three trainable joints')
        chart = values.pose.reshape(len(beta), -1, 3)
        selected = parameters.selection.joints
        limits = chart.new_tensor(CHART_LIMITS)
        for side, _, _ in self.regions:
            a = chart[:, selected.index(side+'_eye')] / limits
            posed.append(torch.cat((1+a, 1-a), -1))
        return neutral, posed

    def linearize(self, parameters, layout, position):
        """Constant Jacobians; shared and per-observation block structure."""
        from .sqp import InequalityBlock
        values = layout.unpack(parameters.values(), position)
        ns, ps = self.slacks(parameters, values)
        p, q = position.identity.numel(), position.local.shape[-1]
        if not layout.identity or layout.shared_focal:
            raise ValueError('Ocular domain requires full shared identity')
        expr = layout.expression_slice()
        pose = dict(layout.columns())['pose']
        n = len(ps[0])
        blocks = []
        for i, row in enumerate(self.rows()):
            ai, ae = row.jacobian(True)
            local = ai.new_zeros((len(ai), q))
            local[:, expr] = ae[:, parameters.expression_indices]
            shared = ai[:, parameters.identity_indices]
            blocks.append(InequalityBlock(ns[i], shared, None, f'ocular_neutral_{i}'))
            blocks.append(InequalityBlock(ps[i], shared.expand(n,-1,-1), local.expand(n,-1,-1), f'ocular_bind_{i}'))
        j = len(self.rows())
        shared = self.pupil_identity[:, parameters.identity_indices]
        local = shared.new_zeros((len(shared),q))
        local[:,expr] = self.pupil_expression[:,parameters.expression_indices]
        blocks.append(InequalityBlock(ns[j], shared, None, 'ocular_pupil_iris_neutral'))
        blocks.append(InequalityBlock(ps[j], shared.expand(n,-1,-1), local.expand(n,-1,-1), 'ocular_pupil_iris_bind'))
        for i, slacks in enumerate(ps[j+1:]):
            width = slacks.shape[-1] // 2
            local = position.local.new_zeros((2*width, q))
            if i == 0:
                col = expr.start + int((parameters.expression_indices == self.pupil).nonzero().item())
                local[0, col], local[1, col] = 1/3, -1/3
            else:
                side = self.regions[i-1][0]
                col = pose.start + 3 * parameters.selection.joints.index(side+'_eye')
                diag = torch.diag(1 / local.new_tensor(CHART_LIMITS))
                local[:3, col:col+3], local[3:, col:col+3] = diag, -diag
            shared = local.new_zeros((len(local), p))
            blocks.append(InequalityBlock(slacks, shared.expand(n,-1,-1), local.expand(n,-1,-1), f'ocular_chart_{i}'))
        return blocks

    def describe_inequality(self, family, row):
        """Resolve an inequality row to its fixed native geometric definition."""
        if family.startswith(('ocular_neutral_', 'ocular_bind_')):
            index=int(family.rsplit('_',1)[1])
            width=len(self.rows()[index].offset)
            side='lower' if row<width else 'upper'
            j=row%width
            if index==0:
                return {'name':self.names[j]},side
            eye_side,eye,_=self.regions[index-1]
            return {'name':'centered_vertex_coordinate','eye':eye_side,
                    'native_vertex':int(eye[j//3]),'axis':'xyz'[j%3]},side
        if family.startswith('ocular_pupil_iris_'):
            eye=('left','right')[(row%16)//8]
            axis=('x','y','xy_1','xy_2','xy_3','xy_5','xy_6','xy_7')[row%8]
            return {'name':'pupil_chord' if row<16 else 'iris_minus_pupil_chord',
                    'eye':eye,'axis':axis},'lower'
        if family=='ocular_chart_0':
            return {'name':'pupils_000'}, 'lower' if row==0 else 'upper'
        if family in ('ocular_chart_1','ocular_chart_2'):
            return {'name':'rotation_chart','eye':self.regions[int(family[-1])-1][0],
                    'axis':('horizontal','vertical','torsion')[row%3]},'lower' if row<3 else 'upper'
        raise ValueError(f'Unknown ocular inequality {family}')

    @torch.no_grad()
    def report(self, parameters, values, *, full=False):
        ns, ps = self.slacks(parameters, values)
        tensors = (*ns, *ps)
        finite = all(bool(torch.isfinite(x).all()) for x in tensors)
        minimum = min(float(x.min()) for x in tensors) if finite else None
        result = {'feasible': finite and minimum >= 0, 'minimum_normalized_slack': minimum,
                  'constraints': sum(x.numel() for x in tensors),
                  'source': 'GNM README typical range: analytic geometric support; pupil: report v3 section 3.7.3',
                  'clinical_envelope': False, 'contacts_enforced': False,
                  'rotation_limits': 'forward-hemisphere chart; not clinical duction/torsion limits'}
        if not result['feasible'] or not full:
            return result
        from gnm.shape import gnm_common
        alpha, beta, rotations, translation = parameters.geometry(0, len(parameters.observation_ids), values, batched_identity=True)
        joints = self.head.joint_positions_bind_pose(alpha)
        matrices = gnm_common.axis_angle_to_rotation_matrix(rotations)
        world = gnm_common.joint_transforms_world_from_rotation_matrices(joints, matrices, translation,
                                                                         self.head.joint_parent_indices)
        maxdiff = 0.
        failures=[]
        result['articulated_failures']=failures
        def check_surface(actual, expected, radius, side, eye, views):
            if not bool(torch.isfinite(actual).all() & torch.isfinite(expected).all()):
                failures.append({'check':'nonfinite_local_coordinates','eye':side,'views':list(views)})
                result['feasible']=False
                return
            slack=radius+FEASIBILITY_RTOL-actual.abs()
            difference=(actual-expected).abs()
            for k,view in enumerate(views):
                ss=slack.reshape(len(views),-1)[k]
                dd=difference.reshape(len(views),-1)[k]
                for name, vec, threshold in (('surface_bound',ss,0.),('bind_replay_discrepancy',FEASIBILITY_RTOL-dd,0.)):
                    if float(vec.min())<threshold:
                        j=int(vec.argmin())
                        failures.append({'check':name,'eye':side,'view':view,'native_vertex':int(eye[j//3]),
                            'axis':'xyz'[j%3],'side':'upper' if float(actual.reshape(len(views),-1)[k,j])>=0 else 'lower',
                            'normalized_slack':float(vec[j]),'actual_displacement':float(actual.reshape(len(views),-1)[k,j]),
                            'expected_displacement':float(expected.reshape(len(views),-1)[k,j])})
        ref = self.ref
        neutral = self.head(alpha[0], ref.new_zeros(self.expression_count),
                            ref.new_zeros((self.head.num_joints,3)), ref.new_zeros(3))
        if not bool(torch.isfinite(neutral).all()):
            result['feasible'] = False; failures.append({'check':'nonfinite_mesh','view':'neutral'}); return result
        result['neutral_eye_extent_mm'] = {}
        for (side, eye, _), row in zip(self.regions,self.surface_rows,strict=True):
            selected=neutral[eye]
            local=selected-selected.mean(-2,keepdim=True)
            actual=(local.flatten()*1000-row.offset)/row.scale
            expected=alpha[0]@row.identity.mT
            maxdiff=max(maxdiff,float((actual-expected).abs().max()))
            check_surface(actual,expected,row.neutral_radius,side,eye,('neutral',))
            if not bool((actual.abs()<=row.neutral_radius+FEASIBILITY_RTOL).all()):
                result['feasible']=False
            result['neutral_eye_extent_mm'][side]=((selected.amax(0)-selected.amin(0))*1000).tolist()
        for start in range(0, len(beta), parameters.config.batch_size):
            stop = min(start+parameters.config.batch_size, len(beta))
            mesh = self.head(alpha[start:stop], beta[start:stop], rotations[start:stop], translation[start:stop])
            if not bool(torch.isfinite(mesh).all()):
                result['feasible'] = False; failures.append({'check':'nonfinite_mesh','views':list(parameters.observation_ids[start:stop])}); return result
            for (side, eye, joint), row in zip(self.regions, self.surface_rows, strict=True):
                selected = mesh[:, eye]
                local = (selected-selected.mean(-2,keepdim=True)) @ world[start:stop,joint,:3,:3]
                delta = local.flatten(-2)*1000 - row.offset
                actual = delta / row.scale
                expected = alpha[start:stop] @ row.identity.mT + beta[start:stop] @ row.expression.mT
                maxdiff = max(maxdiff, float((actual-expected).abs().max()))
                check_surface(actual,expected,row.bind_radius,side,eye,parameters.observation_ids[start:stop])
                if not bool((actual.abs() <= row.bind_radius + FEASIBILITY_RTOL).all()):
                    result['feasible'] = False
        result['posed_bind_max_relative_difference'] = maxdiff if math.isfinite(maxdiff) else None
        if not math.isfinite(maxdiff) or maxdiff > FEASIBILITY_RTOL:
            result['feasible'] = False
        return result
