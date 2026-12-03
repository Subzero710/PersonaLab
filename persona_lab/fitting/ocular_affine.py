"""Exact native bind-pose ocular affine measurements and constraint compiler.

No clinical bounds are inferred from the GNM template.  The CLI exports the
measurement chart and coverage on the pinned model and existing real fit.
The calibrated interval compiler is separate from measurement construction.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import hashlib
import json
import math

import numpy as np
from scipy.linalg import svd, qr

ASSET_SHA256 = '61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb'
SIDES = ('left', 'right')
REGIONS = ('eye_exteriors', 'eye_interiors', 'scleras', 'irises', 'pupils')
GROUP_COUNTS = dict(zip(REGIONS, (386, 385, 240, 145, 49), strict=True))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


@dataclass(frozen=True)
class Measurement:
    name: str
    positive: np.ndarray
    negative: np.ndarray
    direction: np.ndarray
    kind: str
    extent_vertices: np.ndarray | None = None

    def evaluate(self, vertices):
        # Equal fixed weights. All input geometry is in metres.
        difference = vertices[..., self.positive, :].mean(-2) - vertices[..., self.negative, :].mean(-2)
        return 1000 * (difference @ self.direction)

    def record(self):
        return {'name': self.name, 'positive_vertices': self.positive.tolist(),
                'negative_vertices': self.negative.tolist(), 'direction': self.direction.tolist(),
                'kind': self.kind, 'unit': 'mm',
                'extent_vertices': None if self.extent_vertices is None else self.extent_vertices.tolist()}


def measurement_chart(template, masks, names):
    """Fixed signed chords and centroid offsets, NOT moving extrema.

    X/Y/Z are the published GNM native axes. Meridians are in the native XY
    plane; the names do not assert that a clinical axis has been homologated.
    """
    require(template.shape == (17821, 3) and np.isfinite(template).all(), 'Bad template')
    require(masks.shape == (len(names), len(template)) and len(set(names)) == len(names), 'Bad groups')
    groups = dict(zip(names, masks, strict=True))
    needed = {'eyes', 'skin', 'eye_sockets', *REGIONS,
              *(side+'_eye' for side in SIDES), *(side+'_orbital_region' for side in SIDES)}
    require(needed <= groups.keys(), 'Missing native eye groups')
    require(all(np.isin(groups[g], (0, 1)).all() for g in needed), 'Expected binary anatomical masks')
    group = {k: v.astype(bool) for k, v in groups.items() if k in needed}
    require(np.array_equal(group['eyes'], group['left_eye'] | group['right_eye']) and
            not (group['left_eye'] & group['right_eye']).any(), 'Inconsistent eye partition')
    rows, regions = [], {}
    axes = [('x', np.array([1., 0., 0.])), ('y', np.array([0., 1., 0.])), ('z', np.array([0., 0., 1.]))]
    # Measurement selection, not population bounds. Eight fixed transverse axes,
    # of which X and Y already occur above; additional oblique meridians sample XZ/YZ.
    directions = axes + [(f'xy_{i}', np.array([math.cos(i*math.pi/8), math.sin(i*math.pi/8), 0.]))
                         for i in (1, 2, 3, 5, 6, 7)]
    directions += [(f'{plane}_{i}', np.array([math.cos(i*math.pi/4), 0., math.sin(i*math.pi/4)])
                    if plane == 'xz' else np.array([0., math.cos(i*math.pi/4), math.sin(i*math.pi/4)]))
                   for plane in ('xz', 'yz') for i in (1, 3)]
    for side in SIDES:
        eye = np.flatnonzero(group[side+'_eye'])
        orbit = np.flatnonzero(group[side+'_orbital_region'] & group['skin'])
        socket = np.flatnonzero(group[side+'_orbital_region'] & group['eye_sockets'])
        require(len(eye) == 771 and len(orbit) == 668 and len(socket) > 0, 'Unexpected eye/orbit partition')
        regions[side] = (eye, orbit, socket)
        for name in REGIONS:
            ids = np.flatnonzero(group[side+'_eye'] & group[name])
            require(len(ids) == GROUP_COUNTS[name], f'Unexpected {side} {name} membership')
            for label, direction in directions:
                projected = template[ids] @ direction
                i, j = ids[projected.argmax()], ids[projected.argmin()]
                require(i != j, f'Degenerate reference chord: {side}/{name}/{label}')
                rows.append(Measurement(f'{side}/{name}/{label}', np.array([i]), np.array([j]), direction, 'signed_chord', ids))
        for name, anchor in (('orbit', orbit), ('socket', socket)):
            for label, direction in axes:
                rows.append(Measurement(f'{side}/center_to_{name}/{label}', eye, anchor, direction, 'fixed_vertex_centroid_offset'))
    return rows, regions


def true_extent(row, vertices):
    """Global support width along a fixed axis, not the template chord."""
    require(row.extent_vertices is not None, 'Extent requires an anatomical vertex set')
    projected = vertices[..., row.extent_vertices, :] @ row.direction
    return 1000 * (projected.max(-1) - projected.min(-1))


def support_pairs(row, vertices):
    """Exact separation oracle for the affine upper-width inequalities.

    Return every exactly tied active pair, not just one maximizing branch.
    Called at each QP candidate; all previously generated cuts can be retained.
    """
    require(vertices.ndim == 2 and row.extent_vertices is not None, 'One native geometry required')
    ids = row.extent_vertices
    projected = vertices[ids] @ row.direction
    require(np.isfinite(projected).all(), 'Nonfinite support projection')
    positive = ids[projected == projected.max()]
    negative = ids[projected == projected.min()]
    return [Measurement(f'{row.name}/support/{i}-{j}', np.array([i]), np.array([j]),
                        row.direction, 'upper_extent_cut') for i in positive for j in negative]


def coverage_measurement(label, regions):
    side, vertex_or_offset, axis = label
    eye, orbit, socket = regions[side]
    direction = np.eye(3)[axis]
    if isinstance(vertex_or_offset, int):
        return Measurement(f'{side}/relative_vertex/{vertex_or_offset}/{axis}',
                           np.array([vertex_or_offset]), eye, direction, 'coverage_candidate')
    require(vertex_or_offset in ('center_to_orbit', 'center_to_socket'), 'Unknown relative coordinate')
    return Measurement(f'{side}/coverage/{vertex_or_offset}/{axis}', eye,
                       orbit if vertex_or_offset == 'center_to_orbit' else socket,
                       direction, 'coverage_candidate')


def compile_measurements(rows, template, identity_basis, expression_basis):
    require(identity_basis.shape == (253, 17821, 3), 'Unexpected identity basis')
    require(expression_basis.shape == (383, 17821, 3), 'Unexpected expression basis')
    offset = np.array([m.evaluate(template) for m in rows], dtype=np.float64)
    identity = np.stack([m.evaluate(identity_basis) for m in rows])
    expression = np.stack([m.evaluate(expression_basis) for m in rows])
    require(all(np.isfinite(a).all() for a in (offset, identity, expression)), 'Nonfinite affine rows')
    return offset, identity, expression


def deformation_map(regions, basis):
    """Relative coordinates in mm, including globe/orbit/socket center offsets.

    All native columns are retained. The centered globe geometry is not the
    same as a complete periocular skin/contact model.
    """
    blocks, labels = [], []
    for side, (eye, orbit, socket) in regions.items():
        center = basis[:, eye].mean(1)
        relative = basis[:, eye] - center[:, None]
        blocks.append(relative.reshape(len(basis), -1).T * 1000)
        labels.extend((side, int(v), axis) for v in eye for axis in range(3))
        for name, anchor in (('orbit', orbit), ('socket', socket)):
            blocks.append((center - basis[:, anchor].mean(1)).T * 1000)
            labels.extend((side, 'center_to_'+name, axis) for axis in range(3))
    return np.concatenate(blocks), labels


def numerical_rank(singular, shape):
    # FP64 numerical rank, not a population or physical admissibility threshold.
    cutoff = float(singular[0] * np.finfo(np.float64).eps * max(shape)) if len(singular) else 0.
    return int(np.count_nonzero(singular > cutoff)), cutoff


def coverage(A, D):
    """Test relative-deformation coverage, not just coefficient rank.

    Whiten by D's retained singular values: the singular values of A V/S
    measure sensitivity per unit Euclidean relative displacement. The physical
    operating intervals must later be included in this analysis.
    """
    require(A.ndim == D.ndim == 2 and A.shape[1] == D.shape[1], 'Inconsistent coverage matrices')
    require(np.isfinite(A).all() and np.isfinite(D).all(), 'Nonfinite coverage matrices')
    _, sd, vt = svd(D, full_matrices=False, lapack_driver='gesvd')
    rd, td = numerical_rank(sd, D.shape)
    require(rd > 0, 'No relative eye displacement in model basis')
    # A and D are in the same fixed native reference chart.
    lift = vt[:rd].T / sd[:rd]
    W = A @ lift
    _, sw, vtw = svd(W, full_matrices=True, lapack_driver='gesvd')
    rw, tw = numerical_rank(sw, W.shape)
    hidden = lift @ vtw[rw:].T
    # Suggest a minimum independent set of additional relative-coordinate rows
    # using rank-revealing QR. They are NOT automatically calibrated constraints.
    hidden_motion = D @ hidden
    if hidden.shape[1]:
        _, _, pivot = qr(hidden_motion.T, mode='economic', pivoting=True)
        suggested = pivot[:hidden.shape[1]].astype(int)
    else:
        suggested = np.empty(0, dtype=int)
    residual = A - (A @ vt[:rd].T) @ vt[:rd]
    return {'relative_deformation_rank': rd, 'measurement_rank_on_relative_deformation': rw,
            'uncovered_relative_directions': rd-rw, 'relative_rank_cutoff': td,
            'coverage_rank_cutoff': tw, 'relative_singular_values': sd.tolist(),
            'coverage_singular_values': sw.tolist(),
            'measurement_residual_outside_retained_deformation_space_frobenius': float(np.linalg.norm(residual)),
            'numerically_complete_on_retained_space': rw == rd}, hidden, hidden_motion, suggested


@dataclass(frozen=True)
class AffineInequalities:
    """g = offset + identity @ alpha + expression @ beta >= 0.

    Bounds have no objective weights. The exact constant Jacobians can be
    transferred to FP64 CUDA once. Rows apply in bind pose only.
    """
    names: tuple
    offset: np.ndarray
    identity: np.ndarray
    expression: np.ndarray

    def slacks(self, alpha, beta):
        return self.offset + alpha @ self.identity.T + beta @ self.expression.T

    def torch(self, device):
        import torch
        return tuple(torch.as_tensor(a, dtype=torch.float64, device=device)
                     for a in (self.offset, self.identity, self.expression))


def compile_intervals(rows, offset, identity, expression, calibration):
    """Compile independently homologated bounds. Missing bounds are an error.

    Each record must give a measured lower/upper in mm and a nonempty source.
    Only explicitly selected calibrated rows are compiled. Caller must check
    coverage and initial feasibility before enabling them in a fitting stage.
    """
    by_name = {m.name: i for i, m in enumerate(rows)}
    require(len(by_name) == len(rows), 'Duplicate measurement names')
    require(isinstance(calibration, list) and calibration, 'Calibrated intervals required')
    seen, names, constants, ai, ae = set(), [], [], [], []
    for row in calibration:
        require(set(row) == {'measurement', 'lower_mm', 'upper_mm', 'source'}, 'Invalid calibration record')
        name, lo, hi, source = (row[k] for k in ('measurement', 'lower_mm', 'upper_mm', 'source'))
        require(name in by_name and name not in seen and isinstance(source, str) and source.strip(), 'Missing/duplicate calibration or source')
        require(type(lo) in (float, int) and type(hi) in (float, int) and math.isfinite(lo) and math.isfinite(hi) and lo <= hi, 'Invalid calibrated interval')
        seen.add(name)
        i = by_name[name]
        names.extend((name+'/lower', name+'/upper'))
        constants.extend((offset[i]-lo, hi-offset[i]))
        ai.extend((identity[i], -identity[i])); ae.extend((expression[i], -expression[i]))
    return AffineInequalities(tuple(names), np.asarray(constants), np.stack(ai), np.stack(ae))


def compile_extent_upper(row, upper_mm, source, vertices, template, identity_basis, expression_basis):
    """Generate active affine cuts for an explicitly calibrated upper extent.

    Enforcing only the returned cuts is NOT a certificate: the caller must
    separate all extent constraints again at every trial, and add new cuts.
    """
    require(type(upper_mm) in (float, int) and math.isfinite(upper_mm) and upper_mm > 0 and
            isinstance(source, str) and source.strip(), 'Calibrated positive upper extent required')
    cuts = support_pairs(row, vertices)
    offset, ai, ae = compile_measurements(cuts, template, identity_basis, expression_basis)
    return AffineInequalities(tuple(m.name for m in cuts), upper_mm-offset, -ai, -ae)


def compile_ratio(rows, offset, identity, expression, numerator, denominator, lower, upper, source):
    """Compile ratio bounds without division; positivity is a separate constraint.

    The denominator's strictly positive calibrated lower bound must also be
    enforced by the caller. The source must specify homologous signed chords.
    """
    require(isinstance(source, str) and source.strip() and type(lower) in (int, float) and
            type(upper) in (int, float) and math.isfinite(lower) and math.isfinite(upper) and
            0 <= lower <= upper, 'Explicit ratio calibration required')
    by_name = {m.name: i for i, m in enumerate(rows)}
    require(numerator in by_name and denominator in by_name and numerator != denominator, 'Unknown ratio rows')
    a, b = by_name[numerator], by_name[denominator]
    def combine(x):
        return np.stack((x[a]-lower*x[b], upper*x[b]-x[a]))
    return AffineInequalities((f'{numerator}/{denominator}/lower', f'{numerator}/{denominator}/upper'),
                              combine(offset), combine(identity), combine(expression))


def read_obj(path, triangles):
    vertices, faces = [], []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if p and p[0] == 'v':
            require(len(p) == 4, 'Expected XYZ OBJ vertices')
            vertices.append([float(x) for x in p[1:]])
        elif p and p[0] == 'f':
            require(len(p) == 4, 'Expected triangulated OBJ')
            faces.append([int(x.split('/')[0])-1 for x in p[1:]])
    vertices = np.asarray(vertices, dtype=np.float64)
    require(vertices.shape == (17821, 3) and np.isfinite(vertices).all() and
            np.array_equal(np.asarray(faces), triangles), 'OBJ topology/geometry mismatch')
    return vertices


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-file', required=True, type=Path)
    parser.add_argument('--fit', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    require(not args.output.exists(), 'Output already exists')
    require(digest(args.model_file) == ASSET_SHA256, 'GNM asset SHA-256 mismatch')
    manifest = json.loads((args.fit/'result.json').read_text())
    require(manifest['model']['asset_sha256'] == ASSET_SHA256, 'Fit asset mismatch')
    require(len(manifest['observation_ids']) == 9, 'Expected the existing nine-view real fitting')
    require(manifest['runtime']['input']['schema'] == 'facepoints-620-dfl', 'Expected real Facepoints input')
    with np.load(args.model_file, allow_pickle=False) as data:
        template = data['template_vertex_positions'].astype(np.float64)
        triangles = data['triangles']
        masks = data['vertex_groups']
        names = data['vertex_group_names'].tolist()
        identity = data['vertex_identity_basis'].astype(np.float64)
        expression = data['expression_basis'].astype(np.float64)
        require(data['identity_names'].tolist() == manifest['model']['identity_names'] and
                data['expression_names'].tolist() == manifest['model']['expression_names'], 'Native coefficient order mismatch')
    require(triangles.shape == (35324, 3), 'Unexpected native topology')
    rows, regions = measurement_chart(template, masks, names)
    offset, ai, ae = compile_measurements(rows, template, identity, expression)
    with np.load(args.fit/'parameters.npz', allow_pickle=False) as p:
        alpha, beta = p['final_identity'], p['final_expression']
    require(alpha.shape == (253,) and beta.shape == (9, 383) and np.isfinite(alpha).all() and np.isfinite(beta).all(), 'Bad real fit parameters')
    neutral = offset + ai @ alpha
    posed_bind = neutral[None] + beta @ ae.T
    # Compare against an independently exported neutral mesh. OBJ precision
    # and the skinning-weight sums can differ from the unposed affine chart;
    # report the discrepancy rather than silently forcing equality.
    mesh = read_obj(args.fit/'neutral.obj', triangles)
    direct = np.array([m.evaluate(mesh) for m in rows])
    D_i, labels = deformation_map(regions, identity)
    D_e, _ = deformation_map(regions, expression)
    reports, arrays, extra = {}, {}, {}
    for key, A, D in (('neutral', ai, D_i), ('bind', np.concatenate((ai, ae), 1), np.concatenate((D_i, D_e), 1))):
        report, hidden, motion, suggested = coverage(A, D)
        report['additional_measurement_candidates'] = [list(labels[i]) for i in suggested]
        reports[key] = report
        for i in suggested:
            m = coverage_measurement(labels[i], regions)
            extra[m.name] = m
        arrays[key+'_uncovered_directions'] = hidden
        arrays[key+'_uncovered_relative_motion'] = motion
    # Extend the measurement chart only as a candidate for later homology.
    # Do not silently interpret these additional rows as clinically calibrated.
    complete_rows = rows + list(extra.values())
    co, ci, ce = compile_measurements(complete_rows, template, identity, expression)
    completed = {}
    for key, A, D in (('neutral', ci, D_i), ('bind', np.concatenate((ci, ce), 1), np.concatenate((D_i, D_e), 1))):
        report, hidden, motion, suggested = coverage(A, D)
        completed[key] = report
        arrays[key+'_remaining_uncovered_directions'] = hidden
        arrays[key+'_remaining_uncovered_relative_motion'] = motion
    extent_rows = [m for m in rows if m.extent_vertices is not None]
    native_neutral = template + np.tensordot(alpha, identity, axes=1)
    native_bind = native_neutral[None] + np.tensordot(beta, expression, axes=1)
    extents = {'names': [m.name for m in extent_rows],
               'template_mm': [float(true_extent(m, template)) for m in extent_rows],
               'exported_neutral_mm': [float(true_extent(m, mesh)) for m in extent_rows],
               'bind_neutral_mm': [float(true_extent(m, native_neutral)) for m in extent_rows],
               'bind_observations_mm': np.stack([true_extent(m, native_bind) for m in extent_rows], -1).tolist()}
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output/'global_extents.json', extents)
    np.savez_compressed(args.output/'affine_rows.npz', offset_mm=offset, identity_mm=ai, expression_mm=ae,
                        neutral_fit_mm=neutral, bind_fit_mm=posed_bind, exported_neutral_mm=direct,
                        completed_offset_mm=co, completed_identity_mm=ci, completed_expression_mm=ce, **arrays)
    save_json(args.output/'measurements.json', {'asset_sha256': ASSET_SHA256, 'topology_sha256': manifest['model']['topology_sha256'],
              'status': 'native_chart_unhomologated_no_clinical_intervals', 'measurements': [m.record() for m in rows],
              'additional_unhomologated_measurements': [m.record() for m in extra.values()],
              'identity_names': manifest['model']['identity_names'], 'expression_names': manifest['model']['expression_names'],
              'observation_ids': manifest['observation_ids'], 'relative_coordinate_labels': labels})
    save_json(args.output/'control.json', {'measurements': len(rows), 'identity_columns': 253, 'expression_columns': 383,
              'coverage': reports, 'coverage_after_adding_candidates': completed,
              'additional_unhomologated_measurements': len(extra), 'fit_status': manifest['status'],
              'exported_neutral_vs_bind_max_abs_mm': float(np.max(np.abs(direct-neutral))),
              'fit_inputs_sha256': {n:digest(args.fit/n) for n in ('result.json', 'parameters.npz', 'neutral.obj')},
              'clinical_calibration_complete': False, 'solver_modified': False})
    print(json.dumps({'measurements': len(rows), 'neutral_uncovered': reports['neutral']['uncovered_relative_directions'],
                      'bind_uncovered': reports['bind']['uncovered_relative_directions'],
                      'output': str(args.output)}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
