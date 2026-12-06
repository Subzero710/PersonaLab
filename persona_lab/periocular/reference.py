"""Generate and validate an empirical periocular reference from reviewed captures."""
import argparse
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path

import numpy as np

from .geometry import (SIDES, angle_uncertainty, dihedral, native_topology,
                       stretch_intervals, wrap)


ASSET_SHA256 = "61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb"
PHASES = ("neutral", "posed")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def is_digest(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def checked_bytes(path, expected):
    require(is_digest(expected), "An explicit SHA-256 is required")
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == expected, f"SHA-256 mismatch for {path}")
    return raw


def verify_file(root, record):
    name = Path(record["path"])
    require(not name.is_absolute() and ".." not in name.parts, "Expected relative evidence path")
    path = (root / name).resolve(strict=True)
    require(path.is_relative_to(root.resolve()), "Evidence path escapes its manifest directory")
    with path.open("rb") as stream:
        require(file_digest(stream, "sha256").hexdigest() == record["sha256"],
                f"Evidence SHA-256 mismatch for {name}")
    return path


def require_text(record, fields):
    require(all(isinstance(record.get(k), str) and record[k].strip() for k in fields),
            f"Missing evidence fields {fields}")


def check_contact(record, topology):
    require_text(record, ("reviewer", "protocol", "evidence_sha256"))
    require(is_digest(record["evidence_sha256"]), "Missing contact evidence SHA-256")
    require(record.get("boundary") == "nonpenetration_with_tangency",
            "Contact review must explicitly define tangency and nonpenetration")
    require(set(record.get("by_side", {})) == set(SIDES), "Contact review requires both eyes")
    skin = set(topology.skin.tolist())
    skin_vertices = set(topology.faces[topology.skin].flatten().tolist())
    for side, exceptions in record["by_side"].items():
        globe = set(topology.globes[side].tolist())
        require(set(exceptions) == {"crossings", "interior"}, f"Unsupported {side} contact exception")
        seen = set()
        for row in exceptions["crossings"]:
            require_text(row, ("anatomical_reason", "evidence_sha256"))
            pair = (row["skin_face"], row["globe_face"])
            bound = row.get("maximum_support_overlap_m")
            require(pair[0] in skin and pair[1] in globe and pair not in seen
                    and is_digest(row["evidence_sha256"])
                    and row.get("metric") == "sat_support_overlap_v1"
                    and type(bound) in (float, int) and np.isfinite(bound) and bound > 0,
                    f"Invalid {side} crossing exception: measured maximum_support_overlap_m required")
            seen.add(pair)
        seen = set()
        for row in exceptions["interior"]:
            require_text(row, ("anatomical_reason", "evidence_sha256"))
            vertex, depth = row["skin_vertex"], row["maximum_depth_m"]
            require(vertex in skin_vertices and vertex not in seen and is_digest(row["evidence_sha256"])
                    and type(depth) in (float, int) and np.isfinite(depth) and depth > 0,
                    f"Invalid {side} inclusion exception")
            seen.add(vertex)


def validate_reference(record, topology, asset_sha256, topology_sha256):
    require(record.get("schema_version") == 1 and record.get("kind") == "empirical_periocular_reference",
            "A reviewed periocular reference is required")
    require(record.get("asset_sha256") == asset_sha256 and record.get("topology_sha256") == topology_sha256,
            "Reference and native GNM asset/topology differ")
    require(record.get("length_unit") == "m" and record.get("angle_unit") == "rad",
            "Expected metres and radians")
    require(is_digest(record.get("review_sha256")), "Missing reviewed homologation manifest SHA-256")
    evidence = record.get("evidence", [])
    require(bool(evidence) and all(is_digest(item.get("sha256")) for item in evidence),
            "Missing hashed source materials")
    require(set(record.get("bounds", {})) == set(SIDES), "Both eyes must be calibrated independently")
    for side, patch in topology.patches.items():
        by_phase = record["bounds"][side]
        require(set(by_phase) == set(PHASES), f"Missing {side} reference phase")
        for phase in PHASES:
            entry = by_phase[phase]
            require(entry.get("face_ids") == patch.faces.tolist()
                    and entry.get("hinge_vertices") == patch.hinge_vertices.tolist(),
                    f"Reference does not cover the complete {side} {phase} patch")
            low, high, center, half = [np.asarray(entry[k], dtype=np.float64) for k in
                                      ("stretch_lower", "stretch_upper", "angle_center", "angle_half_width")]
            require(low.shape == high.shape == patch.faces.shape
                    and center.shape == half.shape == (len(patch.hinge_vertices),)
                    and all(np.isfinite(a).all() for a in (low, high, center, half))
                    and np.all((0 < low) & (low < high))
                    and np.all((0 < half) & (half < np.pi))
                    and np.all(abs(center) <= np.pi), f"Invalid {side} {phase} reference intervals")
            calibration = set(entry.get("calibration_subjects", []))
            validation = set(entry.get("validation_subjects", []))
            require(bool(calibration) and bool(validation) and not calibration & validation
                    and entry.get("held_out_violations") == 0,
                    f"Unqualified {side} {phase} held-out validation")
    check_contact(record["contact"], topology)
    evidence_hashes = {item["sha256"] for item in evidence}
    contact = record["contact"]
    contact_hashes = {contact["evidence_sha256"]}
    for item in contact["by_side"].values():
        contact_hashes.update(row["evidence_sha256"] for rows in item.values() for row in rows)
    require(contact_hashes <= evidence_hashes, "Contact review lacks recorded evidence")
    return record


def load_reference(path, expected, topology, asset_sha256, topology_sha256):
    raw = checked_bytes(path, expected)
    return validate_reference(json.loads(raw), topology, asset_sha256, topology_sha256)


def covering_arc(angles, errors):
    """Shortest single circular arc covering the supplied uncertainty intervals."""
    intervals = []
    tau = 2 * np.pi
    for angle, error in zip(angles, errors, strict=True):
        require(0 <= error < np.pi, "Angular uncertainty covers an entire circle")
        start = (angle - error) % tau
        end = start + 2 * error
        intervals.append((start, min(end, tau)))
        if end > tau:
            intervals.append((0., end - tau))
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    rotated = [*merged[1:], (merged[0][0] + tau, merged[0][1] + tau)]
    gap, after = max((following[0] - end, following[0]) for (_, end), following in zip(merged, rotated))
    require(0 < gap < tau, "The measurements do not identify a nonzero proper circular interval")
    half = (tau - gap) / 2
    return float(wrap(after + half)), float(half)


def _capture(root, sample, vertex_count, face_count, evidence):
    require_text(sample, ("subject", "side", "frame", "protocol", "mapping_sha256", "source_sha256"))
    require(sample["source_sha256"] in evidence and sample["mapping_sha256"] in evidence,
            "Missing original acquisition or homologation evidence")
    path = verify_file(root, sample)
    with np.load(path, allow_pickle=False) as data:
        vertices, error, mask = data["vertices_m"], data["uncertainty_m"], data["qualified_vertices"]
        faces = data["qualified_faces"]
    require(vertices.dtype == error.dtype == np.float64 and mask.dtype == np.bool_
            and faces.dtype == np.bool_ and faces.shape == (face_count,)
            and vertices.shape == (vertex_count, 3) and error.shape == mask.shape == (vertex_count,)
            and np.isfinite(vertices[mask]).all() and np.isfinite(error[mask]).all() and np.all(error[mask] >= 0),
            f"Invalid mapped vertices or uncertainties for {sample['frame']}")
    return vertices, error, mask, faces


def _measure(patch, triangles, reference, observed):
    f, h = triangles[patch.faces], patch.hinge_vertices
    v0, e0, m0, f0 = reference
    v1, e1, m1, f1 = observed
    ids = np.unique(np.concatenate((f.flatten(), h.flatten())))
    require((m0[ids] & m1[ids]).all(), "A periocular vertex lacks reviewed anatomical correspondence")
    require((f0[patch.faces] & f1[patch.faces]).all(), "A periocular face lacks reviewed homologation")
    low, high = stretch_intervals((v0[f], e0[f]), v1[f], e1[f])
    angle = wrap(dihedral(v1[h]) - dihedral(v0[h]))
    error = angle_uncertainty(v0[h], e0[h]) + angle_uncertainty(v1[h], e1[h])
    return low, high, angle, error


def generate(review, root, template, topology, asset_hash, topology_hash, review_hash):
    require(review.get("schema_version") == 1, "Unsupported homologation manifest")
    require_text(review, ("reviewer", "homologation_protocol", "uncertainty_protocol"))
    evidence = {}
    for item in review["evidence"]:
        require_text(item, ("source", "license", "kind", "description"))
        verify_file(root, item)
        require(item["sha256"] not in evidence, "Duplicate evidence digest")
        evidence[item["sha256"]] = item
    for exclusion in review["exclusions"]:
        require_text(exclusion, ("frame", "side", "reason", "evidence_sha256"))
        require(exclusion["evidence_sha256"] in evidence, "Exclusion lacks verified evidence")
    contact = review["contact"]
    check_contact(contact, topology)
    contact_hashes = {contact["evidence_sha256"]}
    for item in contact["by_side"].values():
        contact_hashes.update(row["evidence_sha256"] for rows in item.values() for row in rows)
    require(contact_hashes <= evidence.keys(), "Contact review lacks verified evidence")
    records, captures, splits = {}, {}, {}
    samples = review["samples"]
    for sample in samples:
        key = (sample["subject"], sample["side"], sample["frame"])
        require(key not in records and sample["side"] in SIDES and sample["phase"] in PHASES
                and sample["split"] in ("calibration", "validation"), "Invalid capture metadata")
        require(splits.setdefault(sample["subject"], sample["split"]) == sample["split"],
                "Subject split overlaps across eyes or phases")
        captures[key] = _capture(root, sample, len(template), len(topology.faces), evidence)
        records[key] = sample

    bounds = {}
    native = (template, np.zeros(len(template)), np.ones(len(template), dtype=bool),
              np.ones(len(topology.faces), dtype=bool))
    for side, patch in topology.patches.items():
        bounds[side] = {}
        for phase in PHASES:
            groups = {"calibration": [], "validation": []}
            for key, sample in records.items():
                if sample["side"] != side or sample["phase"] != phase:
                    continue
                reference = native
                if phase == "posed":
                    neutral = (sample["subject"], side, sample["neutral_frame"])
                    require(neutral in records and records[neutral]["phase"] == "neutral",
                            "A posed sample needs its observed same-subject neutral frame")
                    reference = captures[neutral]
                groups[sample["split"]].append((sample["subject"], _measure(
                    patch, topology.faces, reference, captures[key])))
            require(all(groups.values()), f"Missing independent {side} {phase} calibration or validation")
            # Stretch and hinge counts differ, so stack each of the four fields separately.
            lows, highs, angles, errors = (np.stack([m[k] for _, m in groups["calibration"]]) for k in range(4))
            lows, highs = np.min(lows, axis=0), np.max(highs, axis=0)
            arcs = np.array([covering_arc(a, e) for a, e in zip(angles.T, errors.T, strict=True)])
            center, half = arcs.T
            for subject, (lower, upper, angle, error) in groups["validation"]:
                if (np.any(lower < lows) or np.any(upper > highs)
                        or np.any(abs(wrap(angle - center)) + error > half)):
                    raise ValueError(f"Held-out {side} {phase} subject {subject} exceeds calibration")
            bounds[side][phase] = {
                "face_ids": patch.faces.tolist(), "hinge_vertices": patch.hinge_vertices.tolist(),
                "stretch_lower": lows.tolist(), "stretch_upper": highs.tolist(),
                "angle_center": center.tolist(), "angle_half_width": half.tolist(),
                "calibration_subjects": sorted({subject for subject, _ in groups["calibration"]}),
                "validation_subjects": sorted({subject for subject, _ in groups["validation"]}),
                "held_out_violations": 0,
            }
    record = {"schema_version": 1, "kind": "empirical_periocular_reference",
              "asset_sha256": asset_hash, "topology_sha256": topology_hash,
              "length_unit": "m", "angle_unit": "rad", "review_sha256": review_hash,
              "evidence": review["evidence"], "exclusions": review["exclusions"], "samples": samples,
              "protocols": {k: review[k] for k in ("reviewer", "homologation_protocol", "uncertainty_protocol")},
              "contact": contact, "bounds": bounds}
    return validate_reference(record, topology, asset_hash, topology_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--review-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from persona_lab.benchmark.storage import digest_arrays
    with args.model_file.open("rb") as stream:
        require(file_digest(stream, "sha256").hexdigest() == ASSET_SHA256, "Native GNM asset SHA-256 mismatch")
    with np.load(args.model_file, allow_pickle=False) as asset:
        topology = native_topology(asset["triangles"], asset["vertex_groups"], asset["vertex_group_names"].tolist())
        topology_hash = digest_arrays({"triangles": asset["triangles"]})
        template = asset["template_vertex_positions"].astype(np.float64)
    review = json.loads(checked_bytes(args.review, args.review_sha256))
    record = generate(review, args.review.parent, template, topology, ASSET_SHA256, topology_hash, args.review_sha256)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
