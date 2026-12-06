"""Numerical and independent IPC regressions for the periocular primitives."""
import hashlib
import json

import numpy as np
import pytest

from persona_lab.periocular.contact import (ContactDomain, _certify_support, candidate_pairs,
                                            certify_upper_bound, check_closed, face_pairs, swept_contacts)
from persona_lab.periocular.geometry import (Topology, angle_uncertainty, dihedral, gram, patch,
                                             stretch_intervals, valid_triangles, wrap)
from persona_lab.periocular.reference import check_contact, covering_arc, generate, load_reference


HINGE = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., -1, 0]])
TETRA = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1]])
SHELL = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
EMPTY_POLICY = {side: {"crossings": [], "interior": []} for side in ("left", "right")}


def test_rigid_principal_stretch_and_signed_hinge():
    angle = 0.62
    r = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    transformed = HINGE @ r.T + np.array([3., 1., -2.])
    np.testing.assert_allclose(gram(HINGE[:3], transformed[:3]), np.eye(2), atol=1e-14)
    np.testing.assert_allclose(dihedral(transformed), dihedral(HINGE), atol=1e-14)


@pytest.mark.parametrize("scale", [0.2, 1., 3.])
def test_isotropic_stretch_repeated_eigenvalues_keep_directional_gradient(scale):
    triangle = HINGE[:3]
    deformed = scale * triangle
    np.testing.assert_allclose(np.linalg.eigvalsh(gram(triangle, deformed)), [scale ** 2] * 2)
    derivative = (gram(triangle, (scale + 1e-6) * triangle)
                  - gram(triangle, (scale - 1e-6) * triangle)) / 2e-6
    direction = np.array([1., 2.]) / np.sqrt(5)
    assert direction @ derivative @ direction == pytest.approx(2 * scale, rel=1e-8)


def test_anisotropy_shear_and_collapse():
    triangle = HINGE[:3]
    observed = triangle * [2., .25, 1.]
    np.testing.assert_allclose(np.sqrt(np.linalg.eigvalsh(gram(triangle, observed))), [.25, 2.])
    shear = triangle.copy()
    shear[2, 0] = 0.5
    np.testing.assert_allclose(gram(triangle, shear), [[1., .5], [.5, 1.25]])
    collapsed = triangle * [1., 0, 1.]
    assert np.linalg.eigvalsh(gram(triangle, collapsed))[0] == 0.
    assert not valid_triangles(collapsed, np.finfo(float).eps)
    with pytest.raises(ValueError, match="positive"):
        stretch_intervals((triangle, np.zeros(3)), collapsed, np.zeros(3))


def test_signed_hinge_and_wrap_continuity():
    def hinge(angle):
        x = HINGE.copy()
        x[3] = [0, -np.cos(angle), -np.sin(angle)]
        return x
    for theta in (-1.9, -.31, .49, 2.4):
        assert dihedral(hinge(theta)) == pytest.approx(theta)
    eps = 1e-5
    observed = dihedral(hinge(np.pi + eps))
    assert observed < 0
    assert wrap(observed - dihedral(hinge(np.pi - eps))) == pytest.approx(2 * eps)
    center, radius = covering_arc([np.pi - .02, -np.pi + .04], [.01, .01])
    assert abs(wrap(center - np.pi)) == pytest.approx(.01)
    assert radius == pytest.approx(.04)
    assert angle_uncertainty(HINGE, np.zeros(4)) == 0.
    with pytest.raises(ValueError, match="degenerate hinge"):
        angle_uncertainty(HINGE, np.ones(4))


def test_reject_inconsistent_hinges_open_and_flipped_shells():
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    assert patch(faces, np.arange(2)).hinge_vertices.tolist() == [[0, 1, 2, 3]]
    with pytest.raises(ValueError, match="orientation"):
        patch(np.array([[0, 1, 2], [0, 1, 3]]), np.arange(2))
    check_closed(SHELL)
    with pytest.raises(ValueError, match="Open"):
        check_closed(SHELL[:-1])
    flipped = SHELL.copy()
    flipped[0] = flipped[0, ::-1]
    with pytest.raises(ValueError, match="oriented"):
        check_closed(flipped)
    engine, vertices = collision_scene(np.array([[2., 2, 1], [2, 3, 1], [3, 2, 1]]))
    engine.globes['left'] = (np.arange(4), SHELL[:, ::-1].copy().astype(np.int32),
                             engine.globes['left'][2])
    assert "inward-oriented" in engine.evaluate(vertices).defects['left']


def collision_scene(skin):
    # The second eye stays separate. Native vertex/triangle identifiers are stable.
    vertices = np.vstack((TETRA, TETRA + [0, 4, 0], skin))
    faces = np.vstack((SHELL, SHELL + 4, np.arange(8, len(vertices)).reshape(-1, 3)))
    topology = Topology(faces, np.arange(8, len(faces)),
                        {"left": np.arange(4), "right": np.arange(4, 8)}, {})
    return ContactDomain(topology, EMPTY_POLICY), vertices


def test_tangent_and_affine_sliding_contact():
    engine, vertices = collision_scene(np.array([[.2, .2, 0], [.35, .2, 0], [.2, .35, 0]]))
    state = engine.evaluate(vertices, exhaustive=True)
    assert state.feasible
    assert any(p["contact"] == "tangency" for p in state.pairs.values())
    end = vertices.copy()
    end[8:, 0] += .1
    assert swept_contacts(engine, lambda t: (1 - t) * vertices + t * end,
                          np.linalg.norm(end - vertices, axis=1), affine=True)["feasible"]


def test_edge_edge_tangency_without_coincident_vertices():
    skin = np.array([[.5, -.4, .4], [.5, .4, -.4], [.6, -.4, -.4]])
    engine, vertices = collision_scene(skin)
    state = engine.evaluate(vertices, exhaustive=True)
    assert state.feasible and state.pairs
    assert any(witness.kind == "edge_edge" for witness in state.witnesses.values())
    assert all(pair["contact"] == "tangency" for pair in state.pairs.values())


def test_inclusion_and_locally_reviewed_depth():
    engine, vertices = collision_scene(np.array([[.2, .2, .2], [.35, .2, .2], [.2, .35, .2]]))
    state = engine.evaluate(vertices)
    assert not state.feasible
    assert not state.pairs
    assert set(state.interior) == {('left', 8), ('left', 9), ('left', 10)}
    assert all(w.margin(vertices) < 0 for w in state.witnesses.values())
    engine.interior["left"] = {8: .21, 9: .21, 10: .21}
    assert engine.evaluate(vertices).feasible


def test_crossing_without_any_skin_vertex_inside():
    engine, vertices = collision_scene(np.array([[-.1, -.1, .2], [1.5, -.11, .2], [-.13, 1.5, .2]]))
    state = engine.evaluate(vertices, exhaustive=True)
    assert not state.interior
    assert any(p["contact"] == "crossing" for p in state.pairs.values())
    assert not state.feasible
    key, witness = next((k, w) for k, w in state.witnesses.items() if w.kind == "triangle_support")
    assert witness.margin(vertices) < 0.
    assert key[0] == "left"


def test_crossing_between_clear_endpoints_and_initially_distant_candidate():
    engine, a = collision_scene(np.array([[.2, .2, -2.], [.4, .2, -2.], [.2, .4, -2.]]))
    b = a.copy()
    b[8:, 2] = 2.
    assert engine.evaluate(a).feasible and engine.evaluate(b).feasible
    assert not face_pairs(a, a, engine.topology, "left")
    assert face_pairs(np.minimum(a,b), np.maximum(a,b), engine.topology, "left", exhaustive=True)
    hit = swept_contacts(engine, lambda t: a + t * (b - a),
                         np.linalg.norm(b - a, axis=1), affine=True)
    assert not hit["feasible"] and hit["primitive"] in ("vertex_face", "edge_edge")
    assert 0 < hit["time_bound"] < 1


def test_curved_sweep_with_identical_nonintersecting_endpoints():
    engine, vertices = collision_scene(np.array([[.2, .2, -.25], [.4, .2, -.25], [.2, .4, -.25]]))
    assert engine.evaluate(vertices).feasible
    def path(t):
        result = vertices.copy()
        result[8:, 2] += 2. * t * (1. - t)
        return result
    rate = np.r_[np.zeros(8), np.full(3, 2.)]
    assert not swept_contacts(engine, path, rate)["feasible"]


def test_bvh_inclusive_and_exhaustive_on_moving_boxes():
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(61, 3)), rng.normal(size=(79, 3))
    am, bm = rng.normal(size=a.shape), rng.normal(size=b.shape)
    alo, ahi = np.minimum(a, a + am), np.maximum(a, a + am)
    blo, bhi = np.minimum(b, b + bm), np.maximum(b, b + bm)
    expect = {(i,j) for i in range(len(a)) for j in range(len(b))
              if ((alo[i] <= bhi[j]) & (blo[j] <= ahi[i])).all()}
    found = list(candidate_pairs(alo, ahi, blo, bhi))
    assert len(set(found)) == len(found)
    assert set(found) == expect
    assert list(candidate_pairs(np.zeros((1, 3)), np.ones((1, 3)), np.ones((1, 3)), np.full((1, 3), 2))) == [(0, 0)]


def _reference_material(tmp_path):
    faces = np.vstack(([[0, 1, 2], [1, 0, 3], [4, 5, 6], [5, 4, 7]], SHELL + 8, SHELL + 12))
    topology = Topology(faces, np.arange(4), {'left': np.arange(4, 8), 'right': np.arange(8, 12)},
        {side: patch(faces, np.arange(i, i + 2)) for side, i in [('left', 0), ('right', 2)]})
    template = np.vstack((HINGE, HINGE + 3, TETRA, TETRA + 3))
    evidence = tmp_path / 'review-material.txt'
    evidence.write_text('synthetic regression fixture')
    digest = hashlib.sha256(evidence.read_bytes()).hexdigest()
    items = []
    for subject, split, scale, fold in [('a', 'calibration', .8, -.2), ('b', 'calibration', 1.2, .2),
                                        ('c', 'validation', 1., 0.)]:
        for side in ('left', 'right'):
            for phase in ('neutral', 'posed'):
                xyz = template * scale
                if phase == 'neutral':
                    xyz[[3, 7], 2] += fold
                else:
                    xyz[[3, 7], 2] += 2 * fold
                    xyz *= scale
                name = f'{subject}-{side}-{phase}.npz'
                np.savez(tmp_path / name, vertices_m=xyz, uncertainty_m=np.full(len(xyz), 1e-5),
                         qualified_vertices=np.ones(len(xyz), dtype=bool),
                         qualified_faces=np.ones(len(faces), dtype=bool))
                items.append(dict(path=name, sha256=hashlib.sha256((tmp_path / name).read_bytes()).hexdigest(),
                    subject=subject, side=side, frame=phase, phase=phase, split=split, protocol='fixture',
                    neutral_frame='neutral', source_sha256=digest, mapping_sha256=digest))
    review = {"schema_version": 1, "reviewer": "test fixture", "homologation_protocol": "analytic",
        "uncertainty_protocol": "analytic", "exclusions": [], "samples": items,
        "evidence": [dict(path=evidence.name, sha256=digest, source='fixture',
                          license='fixture', kind='fixture', description='fixture')],
        "contact": dict(reviewer='test fixture', protocol='fixture', evidence_sha256=digest,
                        boundary='nonpenetration_with_tangency', by_side=EMPTY_POLICY)}
    return review, topology, template


def test_reference_compilation_and_missing_or_invalid_calibration(tmp_path):
    review, topology, template = _reference_material(tmp_path)
    sha = "a" * 64
    record = generate(review, tmp_path, template, topology, sha, sha, sha)
    ref = tmp_path / 'reference.json'
    ref.write_text(json.dumps(record))
    digest = hashlib.sha256(ref.read_bytes()).hexdigest()
    assert load_reference(ref, digest, topology, sha, sha)['kind'] == 'empirical_periocular_reference'
    with pytest.raises(FileNotFoundError):
        load_reference(tmp_path / 'missing.json', digest, topology, sha, sha)
    with pytest.raises(ValueError, match="SHA-256"):
        load_reference(ref, sha, topology, sha, sha)
    review["samples"] = [s for s in review["samples"] if s["split"] == "calibration"]
    with pytest.raises(ValueError, match="validation"):
        generate(review, tmp_path, template, topology, sha, sha, sha)


def test_calibration_rejects_an_unqualified_face_even_with_mapped_vertices(tmp_path):
    review, topology, template = _reference_material(tmp_path)
    sample = review["samples"][0]
    name = tmp_path / sample["path"]
    with np.load(name, allow_pickle=False) as data:
        arrays = dict(data.items())
    arrays["qualified_faces"][0] = False
    np.savez(name, **arrays)
    sample["sha256"] = hashlib.sha256(name.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="face lacks reviewed homologation"):
        generate(review, tmp_path, template, topology, "a"*64, "a"*64, "a"*64)


def test_continuous_depth_certificate_rejects_hidden_peak_and_exhaustion():
    # Endpoint values are identical. The peak is strictly above the limit.
    peak = lambda t: .04 + .32 * t * (1 - t)
    result = certify_upper_bound(peak, .32, .06, 1e-14)
    assert not result["feasible"] and result["reason"] == "continuous_depth_exceeded"
    assert result["time"] == .5
    assert certify_upper_bound(peak, .32, .13, 1e-14)["feasible"]
    unresolved = certify_upper_bound(lambda t: .01, 1., .02, 0., max_subdivisions=0)
    assert not unresolved["feasible"] and unresolved["reason"] == "uncertified_continuous_depth"
    assert certify_upper_bound(lambda t: .01, 0., .02, 0., max_subdivisions=0)["feasible"]
    assert not certify_upper_bound(lambda t: t, .1, 2., 0.)["feasible"]


def test_crossing_exception_requires_measured_metric_and_limit(tmp_path):
    import copy
    review, topology, _ = _reference_material(tmp_path)
    contact = copy.deepcopy(review["contact"])
    digest = contact["evidence_sha256"]
    row = dict(skin_face=0, globe_face=4, anatomical_reason="fixture", evidence_sha256=digest)
    contact["by_side"]["left"]["crossings"] = [row]
    with pytest.raises(ValueError, match="maximum_support_overlap_m"):
        check_contact(contact, topology)
    row["metric"] = "sat_support_overlap_v1"
    for invalid in (0., -1., float("nan"), True, float("inf")):
        row["maximum_support_overlap_m"] = invalid
        with pytest.raises(ValueError, match="maximum_support_overlap_m"):
            check_contact(contact, topology)
    row["maximum_support_overlap_m"] = .01
    check_contact(contact, topology)


def test_reference_rejects_unrecorded_contact_evidence(tmp_path):
    review, topology, template = _reference_material(tmp_path)
    record = generate(review, tmp_path, template, topology, "a"*64, "a"*64, "a"*64)
    record["contact"]["evidence_sha256"] = "b"*64
    from persona_lab.periocular.reference import validate_reference
    with pytest.raises(ValueError, match="recorded evidence"):
        validate_reference(record, topology, "a"*64, "a"*64)


def test_reviewed_crossings_are_bounded_in_exact_state_and_sweep():
    engine, start = collision_scene(np.array([[-.1, -.1, .02], [1.5, -.11, .02], [-.13, 1.5, .02]]))
    initial = engine.evaluate(start)
    assert not initial.interior
    crossings = {key[1:]: row["support_overlap_m"] for key, row in initial.pairs.items()
                 if key[0] == "left" and row["contact"] == "crossing"}
    assert crossings
    engine.crossings["left"] = {key: value + .005 for key, value in crossings.items()}
    assert engine.evaluate(start).feasible
    deeper = start.copy()
    deeper[8:, 2] += .18
    final = engine.evaluate(deeper)
    assert any(row["reviewed_exception"] and not row["allowed"] for row in final.pairs.values())
    def path(t):
        vertices = start.copy()
        vertices[8:, 2] += .72 * t * (1. - t)
        return vertices
    velocity = np.r_[np.zeros(8), np.full(3, .72)]
    result = swept_contacts(engine, path, velocity)
    assert not result["feasible"]
    assert result["reason"] == "uncertified_bounded_crossing"


def test_wholly_contained_vertices_cannot_deepen_during_restoration():
    engine, start = collision_scene(np.array([[.2, .2, .04], [.35, .2, .04], [.2, .35, .04]]))
    origin = engine.evaluate(start)
    assert not origin.pairs and not origin.feasible
    def path(t):
        vertices = start.copy()
        vertices[8:, 2] += .32 * t * (1. - t)
        return vertices
    velocity = np.r_[np.zeros(8), np.full(3, .32)]
    depths = {key: row["depth_m"] for key, row in origin.interior.items()}
    result = swept_contacts(engine, path, velocity, restoring_depths=depths, start_state=origin)
    assert not result["feasible"] and result["reason"] == "continuous_depth_exceeded"
    assert result["skin_vertex"] in (8, 9, 10)
    assert result["depth_m"] > result["maximum_depth_m"]
    # Reviewed inclusion is also subject to continuous certification.
    engine.interior["left"] = {vertex: .06 for _, vertex in depths}
    assert engine.evaluate(start).feasible
    result = swept_contacts(engine, path, velocity)
    assert not result["feasible"] and result["reason"] == "continuous_depth_exceeded"


def test_affine_relative_velocity_preserves_stationary_depth():
    engine, start = collision_scene(np.array([[.2, .2, .04], [.35, .2, .04], [.2, .35, .04]]))
    origin = engine.evaluate(start)
    depths = {key: row["depth_m"] for key, row in origin.interior.items()}
    end = start + np.array([1., 2., 3.])
    # Deliberately pass zero bind-space rates. In affine mode the implementation
    # must derive the actual native world-space rates from both endpoints.
    result = swept_contacts(engine, lambda t: start + t * (end - start),
                            np.zeros(len(start)), affine=True,
                            restoring_depths=depths, start_state=origin)
    assert result["feasible"] and len(result["bounded_depths"]) == 3


def test_fixed_support_bound_checks_entire_curved_segment_without_ipc():
    a = np.array([[0., 0, -.02], [1., 0, -.02], [0., 1, -.02]])
    b = np.array([[0., 0, 0.], [1., 0, 0.], [0., 1, 0.]])
    vertices = np.vstack((a, b))
    axis = np.array([0., 0., 1.])
    av, bv = np.arange(3), np.arange(3, 6)
    def path(t):
        result = vertices.copy()
        result[av, 2] -= .4 * t * (1 - t)
        return result
    rate = np.r_[np.full(3, .4), np.zeros(3)]
    assert not _certify_support(path, av, bv, axis, rate, -.03, 1e-14, False)
    assert _certify_support(path, av, bv, axis, rate, -.13, 1e-14, False)
