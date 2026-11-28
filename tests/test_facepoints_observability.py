"""Contract tests for the synthetic Facepoints observability entry point."""
from copy import deepcopy

import pytest
import torch

from persona_lab.dense_observability import study_budgets
from persona_lab.facepoints_audit import load_published_definition, published_definition, native_rows
from test_facepoints_surface import fixture_mapping


def test_facepoints_budgets_preserve_all_slots():
    assert study_budgets("facepoints620_native_oracle", 620, 68, 620) == [("natural", 620)]
    assert study_budgets("gnm_oracle", 2048, 68, 620) == [
        ("natural", 2048), ("matched", 68), ("facepoints_matched", 620)]
    assert study_budgets("gnm_oracle", 620, 68, 620) == [("natural", 620), ("matched", 68)]
    assert study_budgets("dfl68", 68, 68, 620) == [("matched", 68)]
    with pytest.raises(ValueError, match="620 slots"):
        study_budgets("facepoints620_native_oracle", 609, 68, 620)
    with pytest.raises(ValueError, match="at least 620"):
        study_budgets("gnm_oracle", 619, 68, 620)


def test_legacy_budget_unchanged():
    assert study_budgets("gnm_oracle", 2048, 68) == [("natural", 2048), ("matched", 68)]
    assert study_budgets("mediapipe_mapped_oracle", 432, 68) == [("natural", 432), ("matched", 68)]
    assert study_budgets("mediapipe_mapped_oracle", 30, 68) == [("natural", 30)]


def test_release_digest_checked_before_model_access(tmp_path):
    (tmp_path / "points_gnm.json").write_text('{}')
    with pytest.raises(ValueError, match="differs from the audited release"):
        load_published_definition(None, tmp_path)


def fixture_rows():
    model, definition = fixture_mapping()
    model.reference = torch.arange(630*3, dtype=torch.float64).reshape(630,3) / 10000
    model.head.vertex_group_names += ("left",)
    model.head.vertex_groups = torch.cat((model.head.vertex_groups, torch.ones(1,630)))
    groups = dict(zip(model.head.vertex_group_names, model.head.vertex_groups.numpy(), strict=True))
    rows = [{"index": i, "class": p.region, "region": "L_fixture",
             "vertices": list(e.location.vertex_indices), "weights": list(e.location.weights)}
            for i, (p,e) in enumerate(zip(definition.schema.points, definition.entries, strict=True))]
    return model, definition, rows, native_rows(rows, model.triangles, groups, model.head.num_vertices)


def test_shared_published_constructor_keeps_exact_coefficients():
    model, expected, rows, native = fixture_rows()
    assert all(not r["issues"] for r in native)
    actual = published_definition(model, rows, native)
    assert actual.schema == expected.schema
    assert [e.location for e in actual.entries] == [e.location for e in expected.entries]
    assert [e.duplicate_of for e in actual.entries] == [e.duplicate_of for e in expected.entries]
    assert actual.bind(model).slots == tuple(range(620))


def test_constructor_refuses_partial_invalid_or_changed_locations():
    model, _, rows, native = fixture_rows()
    with pytest.raises(ValueError, match="all 620"):
        published_definition(model, rows[:-1], native[:-1])
    bad = deepcopy(native)
    bad[0]["issues"] = ["invalid native row"]
    with pytest.raises(ValueError, match="all 620"):
        published_definition(model, rows, bad)
    # Change a non-alias location by altering the published vertex definition.
    bad = deepcopy(native)
    bad[200]["location"]["weights"] = [.25,.25,.499999]
    with pytest.raises(ValueError, match="changed published barycentric positions"):
        published_definition(model, rows, bad)


def test_expression_group_spectra_include_unobservable_coordinates(monkeypatch):
    from types import SimpleNamespace
    from persona_lab import dense_observability as study

    monkeypatch.setattr(study.gnm_utils, "identity_regions_indices", lambda head: {"head": [0, 1, 2]})
    monkeypatch.setattr(study.gnm_utils, "expression_regions_indices",
                        lambda head: {"eye": [0, 1], "mouth": [2, 3]})
    model = SimpleNamespace(reference=torch.zeros(1, dtype=torch.float64),
                            head=SimpleNamespace(identity_dim=3, expression_dim=4))
    matrix = torch.zeros((20, 14), dtype=torch.float64)
    matrix[:14] = torch.eye(14, dtype=torch.float64)
    matrix[:, 0] = matrix[:, 3]  # Identity direction absorbed by expression.
    matrix[:, 5] = 0            # Unobservable expression coordinate.
    matrix[:, 6] = matrix[:, 10] # Expression direction absorbed by camera.
    jacobians = [matrix.reshape(10, 2, 14)] * 2
    known, _ = study.analyze_jacobians(model, jacobians, ("fixture",)*10, "known", 1e-8)
    estimated, _ = study.analyze_jacobians(model, jacobians, ("fixture",)*10, "estimated", 1e-8)
    for report in (known, estimated):
        assert report["identity"]["after_all_nuisance"]["rank"] == 2
        assert report["expression_by_view"][0]["before_nuisance"]["native_groups"]["mouth"]["rank"] == 1
    groups = estimated["expression_by_view"][0]["after_pose_camera"]["native_groups"]
    assert groups["eye"]["rank"] == 2
    assert groups["mouth"]["rank"] == 0
    assert groups["mouth"]["nullity"] == 2
    assert len(groups["mouth"]["singular_values"]) == 2
