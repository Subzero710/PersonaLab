"""FP64 surface measurements on the native triangulation."""
from dataclasses import dataclass

import numpy as np


SIDES = ("left", "right")
EDGES = ((0, 1), (1, 2), (2, 0))


def edges(faces):
    return np.unique(np.sort(faces[:, EDGES].reshape(-1, 2), axis=-1), axis=0)


@dataclass(frozen=True)
class Patch:
    faces: np.ndarray
    hinge_faces: np.ndarray
    hinge_vertices: np.ndarray


@dataclass(frozen=True)
class Topology:
    faces: np.ndarray
    skin: np.ndarray
    globes: dict
    patches: dict


def patch(faces, face_ids):
    """Hinges ordered by native edge, with the first face traversing low to high."""
    incidence = {}
    for face_id in face_ids:
        a, b, c = map(int, faces[face_id])
        for i, j, opposite in ((a, b, c), (b, c, a), (c, a, b)):
            incidence.setdefault((min(i, j), max(i, j)), []).append((i, j, opposite, face_id))
    hinge_faces, hinge_vertices = [], []
    for (a, b), entries in sorted(incidence.items()):
        if len(entries) == 1:
            continue
        if len(entries) != 2:
            raise ValueError(f"Nonmanifold periocular edge {(a, b)}")
        forward, reverse = sorted(entries)
        if forward[:2] != (a, b) or reverse[:2] != (b, a):
            raise ValueError(f"Incoherent orientation at periocular edge {(a, b)}")
        hinge_faces.append((forward[3], reverse[3]))
        hinge_vertices.append((a, b, forward[2], reverse[2]))
    return Patch(np.asarray(face_ids, dtype=np.int64),
                 np.asarray(hinge_faces, dtype=np.int64).reshape(-1, 2),
                 np.asarray(hinge_vertices, dtype=np.int64).reshape(-1, 4))


def native_topology(faces, groups, names):
    faces = np.asarray(faces, dtype=np.int64)
    group = dict(zip(names, np.asarray(groups), strict=True))
    required = {"skin", "eye_exteriors", *(s + "_eye" for s in SIDES),
                *(s + "_orbital_region" for s in SIDES)}
    if not required <= group.keys() or any(not np.isin(group[n], (0, 1)).all() for n in required):
        raise ValueError("Missing or nonbinary GNM periocular vertex groups")
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.min() < 0
            or faces.max() >= len(group["skin"]) or np.any(np.diff(np.sort(faces, axis=-1)) == 0)):
        raise ValueError("Invalid native triangles")
    skin = group["skin"][faces].all(axis=-1)
    globes, patches = {}, {}
    for side in SIDES:
        ids = np.flatnonzero(skin & group[side + "_orbital_region"][faces].any(axis=-1))
        globe = np.flatnonzero((group["eye_exteriors"] * group[side + "_eye"])[faces].all(axis=-1))
        if not len(ids) or not len(globe) or len(np.intersect1d(np.flatnonzero(skin), globe)):
            raise ValueError(f"Invalid native {side} periocular partition")
        patches[side] = patch(faces, ids)
        globes[side] = globe
    return Topology(faces, np.flatnonzero(skin), globes, patches)


def _norm(v, xp):
    return xp.linalg.vector_norm(v, axis=-1) if xp is np else xp.linalg.vector_norm(v, dim=-1)


def triangle_edges(triangles, xp=np):
    a, b, c = (triangles[..., i, :] for i in range(3))
    return xp.stack((b - a, c - a), -1)


def material_inverse(triangles, xp=np):
    first = triangles[..., 1, :] - triangles[..., 0, :]
    second = triangles[..., 2, :] - triangles[..., 0, :]
    length = _norm(first, xp)
    height = _norm(xp.linalg.cross(first, second), xp) / length
    projection = xp.einsum("...i,...i->...", first, second) / length
    return xp.stack((xp.stack((1 / length, -projection / (length * height)), -1),
                     xp.stack((length * 0, 1 / height), -1)), -2)


def deformation_gradient(reference, observed, xp=np):
    """The columns of F map an orthonormal 2-D material chart into 3-D."""
    return triangle_edges(observed, xp) @ material_inverse(reference, xp)


def gram(reference, observed, xp=np):
    f = deformation_gradient(reference, observed, xp)
    return xp.einsum("...ki,...kj->...ij", f, f)


def hinge_frame(hinges, xp=np):
    a, b, c, d = (hinges[..., i, :] for i in range(4))
    edge = b - a
    first = xp.linalg.cross(edge, c - a)
    second = xp.linalg.cross(d - a, edge)
    return edge, first, second


def dihedral_circle(hinges, xp=np):
    """Return cosine and sine of the signed dihedral, with the same atan2 orientation."""
    edge, first, second = hinge_frame(hinges, xp)
    normalizer = _norm(first, xp) * _norm(second, xp)
    cosine = xp.einsum("...i,...i->...", first, second) / normalizer
    sine = xp.einsum("...i,...i->...", xp.linalg.cross(first, second),
                     edge / _norm(edge, xp)[..., None]) / normalizer
    return cosine, sine


def dihedral(hinges):
    cosine, sine = dihedral_circle(hinges)
    return np.arctan2(sine, cosine)


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def areas(triangles):
    a, b = np.moveaxis(triangle_edges(triangles), -1, 0)
    return 0.5 * _norm(np.linalg.cross(a, b), np)


def mesh_scale(vertices):
    return float(_norm(np.ptp(vertices, axis=0), np))


def numerical_length(vertices):
    """Length guard for FP64 geometric predicates, in metres."""
    return 128 * np.finfo(np.float64).eps * max(mesh_scale(vertices),
                                              float(np.max(np.abs(vertices))))


def valid_triangles(triangles, length_tolerance):
    edge = triangle_edges(triangles)
    size = _norm(edge[..., 0], np) + _norm(edge[..., 1], np)
    return 2 * areas(triangles) > length_tolerance * size


def stretch_intervals(reference, observed, uncertainty):
    """Enclose the singular values for Euclidean per-vertex error bounds.

    The material chart axes may change under perturbation. Stretch singular
    values are the min and max of |E_obs u| / |E_ref u|, independently of
    that chart. For each u, use absolute norm error and sigma_min(E_ref).
    """
    ref_tri, ref_error = reference
    obs_tri, obs_error = observed, uncertainty
    ref_error = _norm(ref_error[..., :1] + ref_error[..., 1:], np)
    obs_error = _norm(obs_error[..., :1] + obs_error[..., 1:], np)
    least = np.linalg.svd(triangle_edges(ref_tri), compute_uv=False)[..., -1]
    ref_ratio, obs_ratio = ref_error / least, obs_error / least
    if np.any(~np.isfinite(ref_ratio) | (ref_ratio >= 1)):
        raise ValueError("Capture uncertainty includes a singular reference triangle")
    values = np.linalg.svd(deformation_gradient(ref_tri, obs_tri), compute_uv=False)
    low = (values[..., 1] - obs_ratio) / (1 + ref_ratio)
    high = (values[..., 0] + obs_ratio) / (1 - ref_ratio)
    if np.any(~np.isfinite(low) | ~np.isfinite(high) | (low <= 0)):
        raise ValueError("Capture uncertainty cannot establish positive principal stretch")
    return low, high


def angle_uncertainty(hinges, radii):
    """Conservative perturbation of the signed angle on the unit circle."""
    edge, first, second = hinge_frame(hinges)
    a, _, c, d = (hinges[..., i, :] for i in range(4))
    ea = radii[..., 0] + radii[..., 1]
    eb = radii[..., [2, 3]] + radii[..., :1]
    size = _norm(edge, np)
    arms = np.stack((_norm(c - a, np), _norm(d - a, np)), -1)
    lengths = np.stack((_norm(first, np), _norm(second, np)), -1)
    error = (ea[..., None] * arms + size[..., None] * eb + ea[..., None] * eb) / lengths
    tilt = ea / size
    if np.any(~np.isfinite(error) | (error >= 1)) or np.any(~np.isfinite(tilt) | (tilt >= 1)):
        raise ValueError("Capture uncertainty includes a degenerate hinge")
    # Align the observed edge to the reference edge before comparing normals
    # in the oriented 2-D normal plane. Both normals incur the aligning rotation.
    return np.arcsin(error).sum(axis=-1) + 2 * np.arcsin(tilt)
