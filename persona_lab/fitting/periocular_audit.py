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
from ..periocular.geometry import SIDES, areas, dihedral, wrap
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
            shape = state.shapes[obs][side]
            sigmas = np.sqrt(np.maximum(0., shape.eigenvalues))
            recorded["triangle_metrics"] = [
                {"face": int(face), "sigmas": pair.tolist(), "area_m2": float(area),
                 "anisotropy": float(pair[1]/pair[0]) if pair[0] > 0 else None}
                for face, pair, area in zip(patch.faces, sigmas, areas(vertices[peri.topology.faces[patch.faces]]), strict=True)]
            reference = peri.template if obs is None else state.meshes[None]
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
    return {"schema_version": 1, "kind": "independent_periocular_mesh_audit",
            "asset_sha256": model.metadata["asset_sha256"], "topology_sha256": model.metadata["topology_sha256"],
            "observation_ids": list(ids), "bvh_checked_against_all_aabb_pairs": True,
            "dental": dental, "ocular": ocular, "periocular": detail,
            "feasible_for_reviewed_constraints": bool(state.feasible and ocular["feasible"] and
                                                       dental["all"]["feasible"] and dental["compact"]["feasible"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model-file', 'native-state', 'observations', 'reference', 'dental-envelope', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('native-sha256', 'observations-sha256', 'reference-sha256', 'dental-sha256', 'device'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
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
                             periocular_reference=args.reference, periocular_reference_sha256=args.reference_sha256)
    if args.output.exists():
        raise FileExistsError(args.output)
    report = audit(model, config, arrays, ids)
    report['native_sha256'] = args.native_sha256
    write_json(args.output, report)
    if not report['feasible_for_reviewed_constraints']:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
