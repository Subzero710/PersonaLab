"""Explicit CUDA spatial equivalence tests; CPU IPC remains the oracle."""
import os
from time import perf_counter

import numpy as np
import pytest
import torch

from persona_lab.periocular.contact import ContactDomain, face_pairs, swept_contacts, winding
from persona_lab.periocular.cuda_spatial import (CudaSpatial, box_pairs, plane_candidates, distance_order,
                                                point_triangle_squared, winding_batch)
from persona_lab.periocular.geometry import Topology, native_topology, numerical_length

EMPTY = {s: {"crossings": [], "interior": []} for s in ("left", "right")}


def devices():
    # CPU kernel tests are explicit reference tests, not runtime fallback.
    return ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
        not torch.cuda.is_available() and os.environ.get("PERSONALAB_REQUIRE_CUDA_SPATIAL") != "1",
        reason="CUDA qualification requires a GPU"))]


@pytest.mark.parametrize("device", devices())
def test_complete_aabb_and_distance_order(device):
    rng = np.random.default_rng(42)
    v = rng.normal(size=(900, 3))
    f = np.arange(len(v)).reshape(-1, 3)
    top = Topology(f, np.arange(200), {"left": np.arange(200, 300)}, {})
    low, high = v - .01, v + .01
    tensor = lambda a: torch.as_tensor(a, device=device)
    pairs = box_pairs(tensor(low), tensor(high), tensor(f), tensor(top.skin),
                      tensor(top.globes["left"]), chunk=17)
    assert sorted(map(tuple, pairs.cpu().tolist())) == face_pairs(low, high, top, "left", exhaustive=True)
    triangles = v[f[200:]]
    points = v[:113]
    results = list(distance_order(tensor(points), tensor(triangles), chunk=17))
    actual = torch.cat([x[0] for x in results]).cpu().numpy()
    order = torch.cat([x[1] for x in results]).cpu().numpy()
    box2 = (np.maximum(np.maximum(triangles.min(1)-points[:, None],
                                  points[:, None]-triangles.max(1)), 0.)**2).sum(-1)
    np.testing.assert_array_equal(actual, box2)
    np.testing.assert_array_equal(order, np.argsort(box2, axis=-1, kind="stable"))


def test_cuda_backend_rejects_cpu():
    with pytest.raises(RuntimeError, match="requires CUDA"):
        CudaSpatial(Topology(np.array([[0,1,2]]), np.array([0]), {}, {}), "cpu")


@pytest.mark.parametrize("device", devices())
def test_sat_screen_keeps_all_reference_overlaps(device):
    rng = np.random.default_rng(60)
    v = rng.normal(size=(600, 3))
    f = np.arange(len(v)).reshape(-1, 3)
    top = Topology(f, np.arange(100), {"left": np.arange(100, 200)}, {})
    pairs = face_pairs(v, v, top, "left", exhaustive=True)
    tol = numerical_length(v)
    # _sat itself has no IPC dependency; use the exact original implementation.
    engine = object.__new__(ContactDomain)
    retained = plane_candidates(torch.as_tensor(v, device=device),
                                torch.as_tensor(f, device=device),
                                torch.as_tensor(pairs, device=device), tol, chunk=61)
    kept = set(map(tuple, retained.cpu().tolist()))
    for i, j in pairs:
        assert (i, j) in kept or engine._sat(v[f[i]], v[f[j]], f[i], f[j])[0] > tol



def assert_same_contact_state(expected, actual, vertices):
    # Discrete state, SAT overlap, candidate count and every witness stay exact.
    # A CUDA reduction need not have the same last bit as Eigen's FP64 norm.
    # The existing geometric length tolerance bounds only this comparison;
    # neither runtime contact inequalities nor their acceptance are modified.
    a, b = expected.report(), actual.report()
    assert a.keys() == b.keys()
    ai, bi = a.pop("interior"), b.pop("interior")
    assert a == b
    assert len(ai) == len(bi)
    for x, y in zip(ai, bi, strict=True):
        x, y = dict(x), dict(y)
        dx, dy = x.pop("depth_m"), y.pop("depth_m")
        assert x == y
        assert abs(dx-dy) <= numerical_length(vertices)
    assert actual.witnesses == expected.witnesses


def require_cuda():
    if not torch.cuda.is_available():
        if os.environ.get("PERSONALAB_REQUIRE_CUDA_SPATIAL") == "1":
            pytest.fail("CUDA requested but unavailable")
        pytest.skip("CUDA qualification requires a GPU")


@pytest.mark.parametrize("height", [0., .1, -.1, 2.])
def test_exact_ipc_state_and_ccd(height):
    require_cuda()
    tetra = np.array([[0.,0,0],[1.,0,0],[0.,1,0],[0.,0,1]])
    shell = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
    skin = np.array([[.2,.2,height],[.35,.2,height],[.2,.35,height]])
    v = np.vstack((tetra, tetra+[0,4,0], skin))
    f = np.vstack((shell, shell+4, [[8,9,10]]))
    top = Topology(f, np.array([8]), {"left":np.arange(4), "right":np.arange(4,8)}, {})
    cpu, cuda = ContactDomain(top, EMPTY), ContactDomain(top, EMPTY, cuda_device="cuda:0")
    expected = cpu.evaluate(v, exhaustive=True)
    actual = cuda.evaluate(v, exhaustive=True)
    assert_same_contact_state(expected, actual, v)
    if expected.feasible:
        end = v.copy()
        end[8:, 2] += .2
        velocity = np.linalg.norm(end-v, axis=1)
        path = lambda t: v+t*(end-v)
        assert swept_contacts(cpu, path, velocity, affine=True) == swept_contacts(cuda, path, velocity, affine=True)


def test_native_exact_ipc_state():
    require_cuda()
    path = os.environ.get("PERSONALAB_GNM_MODEL_FILE")
    if path is None:
        if os.environ.get("PERSONALAB_REQUIRE_CUDA_SPATIAL") == "1":
            pytest.fail("Authenticated GNM asset required")
        pytest.skip("Authenticated GNM asset required")
    from persona_lab.benchmark.model import load_benchmark_model
    model = load_benchmark_model(path, dtype="float64", device="cuda:0")
    top = native_topology(model.triangles, model.head.vertex_groups.cpu().numpy(),
                          tuple(model.head.vertex_group_names))
    cpu, cuda = ContactDomain(top, EMPTY), ContactDomain(top, EMPTY, cuda_device="cuda:0")
    mesh = model.head().detach()
    assert mesh.shape == (model.head.num_vertices, 3)
    assert mesh.dtype == torch.float64
    assert mesh.is_cuda
    v = mesh.cpu().numpy()
    start = perf_counter()
    a = cpu.evaluate(v, exhaustive=False)
    t_cpu = perf_counter()-start
    start = perf_counter()
    b = cuda.evaluate(v, exhaustive=False, gpu_mesh=mesh)
    torch.cuda.synchronize()
    t_cuda = perf_counter()-start
    assert_same_contact_state(a, b, v)
    print(f"Native neutral: reference={t_cpu:.3f}s hybrid={t_cuda:.3f}s")

@pytest.mark.parametrize("device", devices())
def test_point_triangle_squared_against_ipc(device):
    import ipctk
    rng = np.random.default_rng(411)
    points = rng.normal(size=(49, 3)) * .01
    triangles = rng.normal(size=(53, 3, 3)) * .01
    pts, tris = (torch.as_tensor(a, device=device) for a in (points, triangles))
    actual = torch.cat(list(point_triangle_squared(pts, tris, chunk=13))).cpu().numpy()
    expected = np.array([[ipctk.point_triangle_distance(p, *t) for t in triangles] for p in points])
    guard = numerical_length(np.vstack((points, triangles.reshape(-1, 3))))
    assert np.max(np.abs(np.sqrt(actual)-np.sqrt(expected))) <= guard
    # Analytic face, edge and vertex closest features, and exact planar point.
    tri = torch.tensor([[[0.,0,0],[1.,0,0],[0.,1,0]]], dtype=torch.float64, device=device)
    xyz = torch.tensor([[.2,.3,.4],[.5,-.4,0],[-.3,-.4,0],[.2,.3,0]],
                       dtype=torch.float64, device=device)
    d2 = torch.cat(list(point_triangle_squared(xyz, tri))).flatten().cpu().numpy()
    np.testing.assert_allclose(d2, [.16,.16,.25,0], rtol=0, atol=numerical_length(tri.cpu().numpy().reshape(-1,3)))


@pytest.mark.parametrize("device", devices())
def test_winding_against_reference(device):
    tetra = np.array([[0.,0,0],[1.,0,0],[0.,1,0],[0.,0,1]])
    tri = tetra[np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])]
    rng = np.random.default_rng(491)
    points = np.vstack((rng.uniform(-.3,1.3,size=(173,3)),
                        [[.2,.2,1e-12],[.2,.2,-1e-12],[.2,.2,.2]]))
    pts, tris = (torch.as_tensor(a, device=device) for a in (points,tri))
    actual = torch.cat(list(winding_batch(pts,tris,chunk=23))).cpu().numpy()
    expected = np.array([winding(p,tri) for p in points])
    np.testing.assert_array_equal(np.abs(actual)<=1e-8, np.abs(expected)<=1e-8)
    np.testing.assert_array_equal(np.abs(actual-1)<=1e-8, np.abs(expected-1)<=1e-8)

@pytest.mark.parametrize("device", devices())
def test_nearest_ties_and_degenerate_face(device):
    from persona_lab.periocular.cuda_spatial import nearest_faces
    triangles = torch.tensor([[[0.,0,0],[1.,0,0],[0.,1,0]],
                              [[0.,0,2],[1.,0,2],[0.,1,2]]],
                             dtype=torch.float64, device=device)
    points = torch.tensor([[.2,.2,1.]], dtype=torch.float64, device=device)
    ids = torch.tensor([91,12], device=device)
    result = list(nearest_faces(points, triangles, ids, 1e-13))
    assert result == [(1., (12,91))]
    bad = triangles.clone()
    bad[0, 1] = bad[0, 0]
    with pytest.raises(FloatingPointError, match="Degenerate"):
        list(point_triangle_squared(points, bad))
