"""Audit ten full native meshes with no use of SQP linearizations."""
import argparse
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..benchmark.model import load_benchmark_model
from ..benchmark.storage import validate_arrays, write_json
from ..periocular.geometry import (SIDES, areas, deformation_gradient, dihedral,
                                   numerical_length, valid_triangles, wrap)
from ..periocular.reference import checked_bytes
from .dental_constraints import DentalConstraints
from .ocular_domain import OcularDomain, encode_eye_pose
from .parameters import ParameterValues
from .periocular_domain import PeriocularDomain


@torch.no_grad()
def audit(model, config, arrays, ids):
    head = model.head
    n = len(ids)
    validate_arrays(arrays, {
        'identity': (np.float64, (head.identity_dim,)),
        'expression': (np.float64, (n, head.expression_dim)),
        'rotations': (np.float64, (n, head.num_joints, 3)),
        'translation': (np.float64, (n, 3)),
    }, "native periocular state")
    identity, expression, rotations, translation = (model.tensor(arrays[k]) for k in
                                                     ('identity', 'expression', 'rotations', 'translation'))
    joint_names = ('head', 'left_eye', 'right_eye')
    joint_indices = [list(head.joint_names).index(name) for name in joint_names]
    pose = encode_eye_pose(rotations[:, joint_indices], joint_names).flatten(1)

    def geometry(start, stop, values, *, batched_identity=False):
        shared = identity.expand(stop - start, -1) if batched_identity else identity
        return shared, expression[start:stop], rotations[start:stop], translation[start:stop]

    parameters = SimpleNamespace(geometry=geometry, observation_ids=tuple(ids),
                                 selection=SimpleNamespace(joints=joint_names), config=config)
    native = ParameterValues(identity, expression, pose, None, None)
    dental = DentalConstraints(model, config).report(parameters, native)
    ocular = OcularDomain(model).report(parameters, native, full=True)
    peri = PeriocularDomain(model, config)
    state = peri.snapshot(parameters, native, exhaustive=True)
    detail = peri.report(state, ids)
    for obs, vertices in state.meshes.items():
        name = "neutral" if obs is None else ids[obs]
        for side in SIDES:
            patch = peri.topology.patches[side]
            recorded = detail["states"][name]["shape"][side]
            reference = peri.template if obs is None else state.meshes[None]
            triangles = peri.topology.faces[patch.faces]
            if peri.contact_only:
                # The diagnostics are measurements, not calibrated inequalities.
                sigmas = np.full((len(triangles), 2), np.nan)
                valid = valid_triangles(reference[triangles], numerical_length(reference))
                if valid.any():
                    gradients = deformation_gradient(reference[triangles[valid]], vertices[triangles[valid]])
                    finite = np.isfinite(gradients).all(axis=(1, 2))
                    rows = np.flatnonzero(valid)[finite]
                    sigmas[rows] = np.linalg.svd(gradients[finite], compute_uv=False)[:, ::-1]
            else:
                sigmas = np.sqrt(np.maximum(0., state.shapes[obs][side].eigenvalues))
            recorded["triangle_metrics"] = [
                {"face": int(face), "sigmas": pair.tolist() if np.isfinite(pair).all() else None,
                 "area_m2": float(area),
                 "anisotropy": float(pair[1]/pair[0]) if pair[0] > 0 and np.isfinite(pair).all() else None}
                for face, pair, area in zip(patch.faces, sigmas, areas(vertices[triangles]), strict=True)]
            with np.errstate(divide='ignore', invalid='ignore'):
                observed_angle = dihedral(vertices[patch.hinge_vertices])
                reference_angle = dihedral(reference[patch.hinge_vertices])
                change = wrap(observed_angle - reference_angle)
            recorded["hinge_metrics"] = [
                {"edge": hinge[:2].tolist(), "faces": faces.tolist(),
                 "angle_rad": float(angle) if np.isfinite(angle) else None,
                 "change_rad": float(delta) if np.isfinite(delta) else None}
                for hinge, faces, angle, delta in zip(patch.hinge_vertices, patch.hinge_faces,
                                                     observed_angle, change, strict=True)]
    feasible = bool(state.feasible and ocular["feasible"] and
                    dental["all"]["feasible"] and dental["compact"]["feasible"])
    return {"schema_version": 1, "kind": "independent_periocular_mesh_audit",
            "asset_sha256": model.metadata["asset_sha256"], "topology_sha256": model.metadata["topology_sha256"],
            "observation_ids": list(ids), "bvh_checked_against_all_aabb_pairs": True,
            "dental": dental, "ocular": ocular, "periocular": detail,
            "feasible_for_enabled_constraints": feasible,
            "feasible_for_reviewed_constraints": None if peri.contact_only else feasible}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model-file', 'native-state', 'observations', 'dental-envelope', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('native-sha256', 'observations-sha256', 'dental-sha256', 'device'):
        parser.add_argument('--' + name, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--reference', type=Path)
    mode.add_argument('--periocular-contact-only', action='store_true')
    parser.add_argument('--reference-sha256')
    args = parser.parse_args()
    if (args.reference is None) != (args.reference_sha256 is None):
        parser.error('Supply both the reviewed reference and its SHA-256, or strict contact only')
    ids = json.loads(checked_bytes(args.observations, args.observations_sha256))
    if (not isinstance(ids, list) or len(ids) != 9 or not all(isinstance(s, str) and s for s in ids)
            or len(set(ids)) != 9):
        parser.error('Expected an authenticated list of the nine observation identifiers')
    device = torch.device(args.device)
    if device.type != 'cuda':
        parser.error('Native periocular qualification requires CUDA')
    source = checked_bytes(args.native_state, args.native_sha256)
    with np.load(io.BytesIO(source), allow_pickle=False) as data:
        if len(set(data.files)) != len(data.files):
            parser.error('Duplicate array in native state')
        arrays = {key: data[key] for key in data.files}
    model = load_benchmark_model(args.model_file, dtype=torch.float64, device=device)
    config = SimpleNamespace(batch_size=2, dental_envelope=args.dental_envelope,
                             dental_envelope_sha256=args.dental_sha256,
                             periocular_reference=args.reference, periocular_reference_sha256=args.reference_sha256,
                             periocular_contact_only=args.periocular_contact_only)
    if args.output.exists():
        raise FileExistsError(args.output)
    report = audit(model, config, arrays, ids)
    report['native_sha256'] = args.native_sha256
    write_json(args.output, report)
    if not report['feasible_for_enabled_constraints']:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
