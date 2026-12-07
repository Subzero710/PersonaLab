"""Oriented skin–globe contacts and IPC queries on whole native surfaces."""
from dataclasses import dataclass
from importlib.metadata import version
from itertools import product

import numpy as np

from .geometry import EDGES, SIDES, edges, numerical_length, valid_triangles


IPC_VERSION = "1.5.0"


def ipc_toolkit():
    if version("ipctk") != IPC_VERSION:
        raise ValueError(f"Periocular contacts require ipctk=={IPC_VERSION}")
    import ipctk
    return ipctk


@dataclass
class BoxTree:
    low: np.ndarray
    high: np.ndarray
    indices: np.ndarray | None = None
    children: tuple = ()

    @classmethod
    def build(cls, low, high, indices=None):
        if indices is None:
            indices = np.arange(len(low))
        if not len(indices):
            raise ValueError("An empty surface cannot be used for collision")
        lo, hi = low[indices].min(0), high[indices].max(0)
        if len(indices) <= 8:
            return cls(lo, hi, indices)
        centers = (low[indices] + high[indices]) * 0.5
        axis = int(np.ptp(centers, axis=0).argmax())
        ordered = indices[np.argsort(centers[:, axis], kind="stable")]
        middle = len(ordered) // 2
        return cls(lo, hi, None, (cls.build(low, high, ordered[:middle]),
                                  cls.build(low, high, ordered[middle:])))


def overlaps(a, b):
    return np.all((a.low <= b.high) & (b.low <= a.high))


def candidate_pairs(low_a, high_a, low_b, high_b):
    """Inclusive box intersection. Leaf boxes are tested individually."""
    stack = [(BoxTree.build(low_a, high_a), BoxTree.build(low_b, high_b))]
    while stack:
        a, b = stack.pop()
        if not overlaps(a, b):
            continue
        if a.children:
            stack.extend((child, b) for child in a.children)
        elif b.children:
            stack.extend((a, child) for child in b.children)
        else:
            lo_a, hi_a = low_a[a.indices], high_a[a.indices]
            lo_b, hi_b = low_b[b.indices], high_b[b.indices]
            ii, jj = np.where(((lo_a[:, None, :] <= hi_b) & (lo_b <= hi_a[:, None, :])).all(axis=-1))
            yield from zip(a.indices[ii].tolist(), b.indices[jj].tolist())


def face_pairs(vertices_low, vertices_high, topology, side, *, exhaustive=False):
    skin, globe = topology.skin, topology.globes[side]
    lo = vertices_low[topology.faces].min(axis=1)
    hi = vertices_high[topology.faces].max(axis=1)
    args = lo[skin], hi[skin], lo[globe], hi[globe]
    pairs = sorted((int(skin[a]), int(globe[b])) for a, b in candidate_pairs(*args))
    if exhaustive:
        lo_a, hi_a, lo_b, hi_b = args
        check = []
        for i in range(len(skin)):
            js = np.flatnonzero(((lo_a[i] <= hi_b) & (lo_b <= hi_a[i])).all(axis=1))
            check.extend((int(skin[i]), int(globe[j])) for j in js)
        if sorted(check) != pairs:
            raise FloatingPointError(f"Incomplete {side} periocular BVH candidates")
    return pairs


def check_closed(faces):
    """Validate edge orientation, connectivity and each vertex link."""
    edge_count = {}
    links = {}
    for a, b, c in faces.tolist():
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            edge_count[(i, j)] = edge_count.get((i, j), 0) + 1
            near = links.setdefault(i, {})
            near.setdefault(j, set()).add(k)
            near.setdefault(k, set()).add(j)
    if any(count != 1 or edge_count.get((b, a)) != 1 for (a, b), count in edge_count.items()):
        raise ValueError("Open, nonmanifold or inconsistently oriented globe edge")
    for link in links.values():
        start = next(iter(link))
        visited, pending = {start}, [start]
        while pending:
            for neighbor in link[pending.pop()] - visited:
                visited.add(neighbor)
                pending.append(neighbor)
        if len(visited) != len(link) or any(len(n) != 2 for n in link.values()):
            raise ValueError("Nonmanifold globe vertex link")
    start = next(iter(links))
    visited, pending = {start}, [start]
    while pending:
        for neighbor in links[pending.pop()].keys() - visited:
            visited.add(neighbor)
            pending.append(neighbor)
    if len(visited) != len(links):
        raise ValueError("Expected one connected closed component per globe")


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length == 0:
        raise FloatingPointError("Undefined contact normal")
    return vector / length


def face_normal(tri):
    return unit(np.cross(tri[1] - tri[0], tri[2] - tri[0]))


def winding(point, triangles):
    a, b, c = np.moveaxis(triangles - point, 1, 0)
    na, nb, nc = (np.linalg.norm(v, axis=-1) for v in (a, b, c))
    numerator = np.einsum("ni,ni->n", a, np.cross(b, c))
    denominator = (na * nb * nc + np.einsum("ni,ni->n", a, b) * nc
                   + np.einsum("ni,ni->n", b, c) * na + np.einsum("ni,ni->n", c, a) * nb)
    return float(np.sum(np.arctan2(numerator, denominator)) / (2 * np.pi))


@dataclass(frozen=True)
class Witness:
    kind: str
    native: tuple
    vertices: tuple
    weights: tuple
    direction: tuple
    offset: float = 0.
    smooth: bool = False

    def margin(self, vertices):
        return float(np.asarray(self.weights) @ vertices[list(self.vertices)] @ self.direction + self.offset)


@dataclass
class ContactState:
    pairs: dict
    interior: dict
    witnesses: dict
    candidates: dict
    defects: dict

    @property
    def feasible(self):
        return not any(self.defects.values()) and all(
            item["contact"] != "crossing" or item["allowed"] for item in self.pairs.values()
        ) and all(item["allowed"] for item in self.interior.values())

    def report(self):
        return {"feasible": self.feasible, "candidates": self.candidates,
                "pairs": list(self.pairs.values()), "interior": list(self.interior.values()),
                "defects": self.defects}


class ContactDomain:
    def __init__(self, topology, reference, *, cuda_device=None):
        # The CPU reference backend is explicit; CUDA fitting always supplies
        # its native device. There is no exception-driven backend switching.
        self.spatial = None
        if cuda_device is not None:
            from .cuda_spatial import CudaSpatial
            self.spatial = CudaSpatial(topology, cuda_device)
        self.tool = ipc_toolkit()
        self.topology = topology
        self.skin_vertices = np.unique(topology.faces[topology.skin])
        self.globes = {}
        self.crossings, self.interior = {}, {}
        self.vf = self.tool.FaceVertexCandidate(0, 0)
        self.ee = self.tool.EdgeEdgeCandidate(0, 1)
        for side in SIDES:
            faces = topology.faces[topology.globes[side]]
            check_closed(faces)
            vertices, inverse = np.unique(faces, return_inverse=True)
            local_faces = inverse.reshape(faces.shape).astype(np.int32)
            local_edges = edges(local_faces).astype(np.int32)
            self.globes[side] = (vertices, local_faces, local_edges)
            self.crossings[side] = {}
            for row in reference[side]["crossings"]:
                key = (row["skin_face"], row["globe_face"])
                bound = row.get("maximum_support_overlap_m")
                if (key in self.crossings[side] or row.get("metric") != "sat_support_overlap_v1"
                        or type(bound) not in (int, float) or not np.isfinite(bound) or bound <= 0):
                    raise ValueError(f"{side}: crossing exception requires a measured support overlap bound")
                self.crossings[side][key] = float(bound)
            self.interior[side] = {row["skin_vertex"]: row["maximum_depth_m"] for row in reference[side]["interior"]}

    def _globe(self, vertices, side, tolerance):
        vids, faces, segments = self.globes[side]
        points = vertices[vids]
        triangles = points[faces]
        relative = triangles - points.mean(axis=0)
        volume6 = np.einsum("ni,ni->", relative[:, 0], np.cross(relative[:, 1], relative[:, 2]))
        if volume6 <= 0 or not valid_triangles(triangles, tolerance).all():
            raise ValueError("Degenerate or inward-oriented globe")
        mesh = self.tool.CollisionMesh(points, segments, faces)
        if self.tool.has_intersections(mesh, points, self.tool.BVH()):
            raise ValueError("Self-intersecting globe")
        return triangles

    def _vertex_face(self, vertex, face, vertices, *, inside=False, on_surface=False):
        ids = (vertex, *self.topology.faces[face].tolist())
        coords = vertices[list(ids)]
        weights = self.vf.compute_coefficients(coords.ravel())
        diff = weights @ coords
        distance = np.linalg.norm(diff)
        direction = (face_normal(coords[1:]) if on_surface or distance == 0
                     else unit(diff) * (-1 if inside else 1))
        return Witness("vertex_face", (vertex, face), ids, tuple(weights), tuple(direction))

    def _nearest(self, vertex, globe_ids, vertices, tolerance):
        if self.spatial is not None:
            return self.spatial.nearest(vertices, [vertex], globe_ids, tolerance)[0]
        p = vertices[vertex]
        triangles = vertices[self.topology.faces[globe_ids]]
        low, high = triangles.min(axis=1), triangles.max(axis=1)
        box2 = (np.maximum(np.maximum(low - p, p - high), 0.) ** 2).sum(axis=-1)
        best, found = np.inf, []
        for i in np.argsort(box2, kind="stable"):
            if box2[i] > (np.sqrt(best) + tolerance) ** 2:
                break
            dist = self.tool.point_triangle_distance(p, *triangles[i])
            if dist < best:
                best = dist
            found.append((dist, int(globe_ids[i])))
        nearest = tuple(sorted(face for d, face in found if np.sqrt(d) <= np.sqrt(best) + tolerance))
        return float(np.sqrt(best)), nearest

    def _interior(self, side, vertices, triangles, tolerance, *, gpu_mesh=None):
        globe = self.topology.globes[side]
        rows, witnesses, ambiguous = {}, {}, []
        if self.spatial is not None:
            queries = self.spatial.interior_queries(gpu_mesh, self.skin_vertices, side, tolerance)
        else:
            lo, hi = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
            skin = self.skin_vertices
            skin = skin[((lo <= vertices[skin]) & (vertices[skin] <= hi)).all(axis=-1)]
            def cpu_queries():
                for v in skin.tolist():
                    w = winding(vertices[v], triangles)
                    if abs(w) <= 1e-8:
                        continue
                    d, f = self._nearest(v, globe, vertices, tolerance)
                    yield v, w, d, f
            queries = cpu_queries()
        for vertex, value, distance, nearest in queries:
            if distance <= tolerance:
                continue
            if abs(value - 1) > 1e-8:
                ambiguous.append(vertex)
                continue
            bound = self.interior[side].get(vertex, 0.)
            key = (side, vertex)
            rows[key] = {"side": side, "vertex": vertex, "depth_m": distance,
                         "allowed": distance <= bound, "maximum_depth_m": bound, "faces": list(nearest)}
            for face in nearest:
                raw = self._vertex_face(vertex, face, vertices, inside=True)
                witnesses[(side, raw.kind, *raw.native)] = Witness(
                    raw.kind, raw.native, raw.vertices, raw.weights, raw.direction, bound, len(nearest) == 1)
        return rows, witnesses, ambiguous

    def signed_depth(self, side, vertex, vertices, tolerance):
        """Positive inside, negative outside; zero at the globe boundary.

        The magnitude is the distance to the complete moving triangular shell.
        The winding sign is defined only for the reviewed oriented component.
        Ambiguous evaluations fail closed.
        """
        globe_ids = self.topology.globes[side]
        query_mesh = self.spatial.tensor(vertices) if self.spatial is not None else vertices
        distance, nearest = self._nearest(vertex, globe_ids, query_mesh, tolerance)
        if not np.isfinite(distance) or not nearest:
            raise FloatingPointError("Undefined signed globe depth")
        if distance <= tolerance:
            # At the numerical boundary use the unsigned distance as an
            # upper estimate, never round a possibly positive depth down.
            return distance
        if self.spatial is not None:
            value = self.spatial.winding_values(query_mesh, [vertex], side)[0]
        else:
            triangles = vertices[self.topology.faces[globe_ids]]
            value = winding(vertices[vertex], triangles)
        if abs(value) <= 1e-8:
            return -distance
        if abs(value - 1.) <= 1e-8:
            return distance
        raise FloatingPointError("Ambiguous signed globe depth")

    def _proper(self, source, target, tolerance):
        normal = face_normal(target)
        offsets = (source - target[0]) @ normal
        for i, j in EDGES:
            a, b = offsets[i], offsets[j]
            if ((a < -tolerance and b > tolerance) or (b < -tolerance and a > tolerance)):
                if self.tool.is_edge_intersecting_triangle(source[i], source[j], *target):
                    point = (a * source[j] - b * source[i]) / (a - b)
                    # Strictly inside the struck face. A boundary hit is handled
                    # with the triangle separating axes and the winding check.
                    for k, l in EDGES:
                        if np.dot(np.cross(target[l] - target[k], point - target[k]), normal) <= (
                                tolerance * np.linalg.norm(target[l] - target[k])):
                            break
                    else:
                        return True
        return False

    def _sat(self, a, b, av, bv):
        """Oriented local supporting branch with the largest signed gap."""
        ea = a[[1, 2, 0]] - a
        eb = b[[1, 2, 0]] - b
        axes = [face_normal(b), face_normal(a), *np.cross(ea[:, None, :], eb[None, :, :]).reshape(-1, 3)]
        origin = b[0]
        best = None
        for axis in axes:
            if np.linalg.norm(axis) == 0:
                continue
            axis = unit(axis)
            for n in (axis, -axis):
                ma, mb = (a - origin) @ n, (b - origin) @ n
                i, j = int(ma.argmin()), int(mb.argmax())
                margin = float(ma[i] - mb[j])
                if best is None or margin > best[0]:
                    best = (margin, int(av[i]), int(bv[j]), n)
        return best

    def _touches(self, a, b, tolerance):
        # IPC computes squared distances and handles closest-feature switches.
        limit = tolerance ** 2
        return (any(self.tool.point_triangle_distance(p, *b) <= limit for p in a)
                or any(self.tool.point_triangle_distance(p, *a) <= limit for p in b)
                or any(self.tool.edge_edge_distance(a[i], a[j], b[k], b[l]) <= limit
                       for (i, j), (k, l) in product(EDGES, repeat=2)))

    def evaluate(self, vertices, *, exhaustive=False, gpu_mesh=None):
        if vertices.dtype != np.float64 or not np.isfinite(vertices).all():
            raise ValueError("Contact evaluation requires finite FP64 native vertices")
        if self.spatial is not None:
            gpu_mesh = self.spatial.tensor(vertices if gpu_mesh is None else gpu_mesh)
        elif gpu_mesh is not None:
            raise ValueError("CUDA mesh supplied to CPU reference backend")
        tol = numerical_length(vertices)
        topology = self.topology
        state = ContactState({}, {}, {}, {}, {})
        bad = topology.skin[~valid_triangles(vertices[topology.faces[topology.skin]], tol)]
        if len(bad):
            state.defects["skin"] = {"degenerate_faces": bad.tolist()}
            return state
        for side in SIDES:
            try:
                globe = self._globe(vertices, side, tol)
            except ValueError as error:
                state.defects[side] = str(error)
                continue
            inside, witness, ambiguous = self._interior(side, vertices, globe, tol, gpu_mesh=gpu_mesh)
            state.interior.update(inside)
            state.witnesses.update(witness)
            if ambiguous:
                state.defects[side] = {"uncertain_winding_vertices": ambiguous}
            if self.spatial is None:
                pairs = face_pairs(vertices - tol, vertices + tol, topology, side, exhaustive=exhaustive)
                screened = pairs
            else:
                pairs = self.spatial.pairs(gpu_mesh - tol, gpu_mesh + tol, side)
                if exhaustive and pairs != face_pairs(vertices-tol, vertices+tol, topology, side, exhaustive=True):
                    raise FloatingPointError("CUDA AABB candidate set differs from exhaustive CPU reference")
                screened = self.spatial.screen(gpu_mesh, pairs, tol)
            state.candidates[side] = len(pairs)
            for af, bf in screened:
                av, bv = topology.faces[[af, bf]]
                a, b = vertices[av], vertices[bv]
                signed, i, j, axis = self._sat(a, b, av, bv)
                if signed > tol:
                    continue
                crossing = signed < -tol and (self._proper(a, b, tol) or self._proper(b, a, tol))
                if not crossing and signed < -tol:
                    # At a feature boundary the exact edge predicates can still
                    # establish intersection. A strict SAT overlap excludes
                    # mere tangency for noncoplanar triangles.
                    crossing = any(self.tool.is_edge_intersecting_triangle(a[k], a[l], *b)
                                   or self.tool.is_edge_intersecting_triangle(b[k], b[l], *a) for k, l in EDGES)
                if not crossing and not self._touches(a, b, tol):
                    continue
                native = (af, bf)
                bound = self.crossings[side].get(native, 0.)
                overlap = max(0., -signed)
                allowed = native in self.crossings[side] and overlap <= bound + tol
                state.pairs[(side, af, bf)] = {"side": side, "skin_face": af, "globe_face": bf,
                    "contact": "crossing" if crossing else "tangency", "allowed": allowed,
                    "support_overlap_m": overlap, "maximum_support_overlap_m": bound,
                    "reviewed_exception": native in self.crossings[side]}
                if crossing:
                    # Even a reviewed pair participates in SQP at its limit.
                    # This is a local supporting branch, not physical depth or
                    # a certificate of a unique active gradient.
                    row = Witness("triangle_support", native, (i, j), (1., -1.), tuple(axis), bound)
                    state.witnesses[(side, row.kind, *native)] = row
                elif not allowed:
                    # A zero SAT gap can have several supporting features. The
                    # chosen row can guide the step. It cannot certify smooth KKT.
                    for vertex in av:
                        if self.tool.point_triangle_distance(vertices[vertex], *b) <= tol ** 2:
                            raw = self._vertex_face(int(vertex), bf, vertices, on_surface=True)
                            interior_foot = max(raw.weights[1:]) < -64 * np.finfo(float).eps
                            row = Witness(raw.kind, raw.native, raw.vertices, raw.weights, raw.direction,
                                          smooth=interior_foot)
                            state.witnesses[(side, row.kind, *row.native)] = row
                    for vertex in bv:
                        if self.tool.point_triangle_distance(vertices[vertex], *a) <= tol ** 2:
                            ids = (int(vertex), *av.tolist())
                            coefficients = self.vf.compute_coefficients(vertices[list(ids)].ravel())
                            if not np.isfinite(coefficients).all():
                                continue
                            normal = face_normal(a)
                            direction = normal if normal @ axis >= 0 else -normal
                            smooth = (max(coefficients[1:]) < -64 * np.finfo(float).eps
                                      and abs(normal @ axis) >= 1 - 64 * np.finfo(float).eps)
                            row = Witness("globe_vertex_face", (int(vertex), af), ids, tuple(-coefficients),
                                          tuple(direction), smooth=bool(smooth))
                            state.witnesses[(side, row.kind, *row.native)] = row
                    for (k, l), (m, n) in product(EDGES, repeat=2):
                        ids = (int(av[k]), int(av[l]), int(bv[m]), int(bv[n]))
                        positions = vertices[list(ids)]
                        if self.ee.compute_distance(positions.ravel()) <= tol ** 2:
                            weights = self.ee.compute_coefficients(positions.ravel())
                            if np.isfinite(weights).all():
                                row = Witness("edge_edge", (af, bf, *ids), ids, tuple(weights), tuple(axis))
                                state.witnesses[(side, row.kind, *row.native)] = row
        return state


def _separating_axis_at_both(vertices_0, vertices_1, a_ids, b_ids, axis):
    # For affine motion, the same plane orientation with an affine offset
    # separates the convex triangles over the entire interval.
    for vertices in (vertices_0, vertices_1):
        a, b = ((vertices[ids] - vertices[b_ids[0]]) @ axis for ids in (a_ids, b_ids))
        if a.min() < b.max():
            return False
    return True


def _certify_support(position, av, bv, axis, velocity, minimum, tolerance, affine):
    def margin(t):
        vertices = position(t)
        origin = vertices[bv[0]]
        return float(((vertices[av] - origin) @ axis).min() - ((vertices[bv] - origin) @ axis).max())

    left, right = margin(0.), margin(1.)
    threshold = minimum - tolerance
    if min(left, right) < threshold:
        return False
    if affine:
        return True
    rate = float(velocity[av].max() + velocity[bv].max())
    segments = [(0., left, 1., right)]
    # For L-Lipschitz gaps, the upper envelope of the two lower cones has
    # minimum >= (left + right - L*dt)/2. Subdivision proves the complete
    # segment or returns unresolved; sampled endpoints never accept it alone.
    for _ in range(256):
        if not segments:
            return True
        a, ga, b, gb = segments.pop()
        if (ga + gb - rate * (b - a)) * .5 >= threshold:
            continue
        mid = (a + b) * .5
        if not a < mid < b:
            return False
        gm = margin(mid)
        if gm < threshold:
            return False
        segments.extend(((a, ga, mid, gm), (mid, gm, b, gb)))
    return not segments


def certify_upper_bound(value_at, rate, maximum, tolerance, *, max_subdivisions=256):
    """Certify a scalar Lipschitz upper bound on the entire unit interval.

    Sampling alone never accepts: each interval must have a proven upper
    bound from both endpoint cones. Exhaustion and invalid rate claims reject.
    """
    if not np.isfinite([rate, maximum, tolerance]).all() or rate < 0 or tolerance < 0:
        raise ValueError("Invalid continuous upper-bound inputs")
    threshold = maximum + tolerance
    left, right = float(value_at(0.)), float(value_at(1.))
    segments = [(0., left, 1., right)]
    checked = 2
    while segments:
        a, ga, b, gb = segments.pop()
        if not np.isfinite([ga, gb]).all():
            return {"feasible": False, "reason": "nonfinite_continuous_depth", "evaluations": checked}
        if max(ga, gb) > threshold:
            return {"feasible": False, "reason": "continuous_depth_exceeded",
                    "time": a if ga >= gb else b, "depth_m": max(ga, gb), "evaluations": checked}
        if abs(ga - gb) > rate * (b - a) + tolerance:
            return {"feasible": False, "reason": "inconsistent_depth_speed_bound", "evaluations": checked}
        upper = max(ga, gb, (ga + gb + rate * (b - a)) * .5)
        if upper <= threshold:
            continue
        if checked - 2 >= max_subdivisions:
            return {"feasible": False, "reason": "uncertified_continuous_depth", "evaluations": checked}
        mid = (a + b) * .5
        if not a < mid < b:
            return {"feasible": False, "reason": "uncertified_continuous_depth", "evaluations": checked}
        gm = float(value_at(mid))
        checked += 1
        if not np.isfinite(gm) or gm > threshold:
            return {"feasible": False, "reason": "continuous_depth_exceeded" if np.isfinite(gm)
                    else "nonfinite_continuous_depth", "time": mid,
                    "depth_m": gm if np.isfinite(gm) else None, "evaluations": checked}
        segments.extend(((a, ga, mid, gm), (mid, gm, b, gb)))
    return {"feasible": True, "evaluations": checked}


def _affine_depth_certificate(domain, side, vertex, start, end, maximum, tolerance):
    # For any material point of a globe triangle, the distance from an affine
    # moving vertex to that affine point is convex in path time. Its endpoint
    # maximum bounds unsigned distance to the shell, hence also signed depth.
    for vertices in (start, end):
        _, nearest = domain._nearest(vertex, domain.topology.globes[side], vertices, tolerance)
        for face in nearest:
            ids = (vertex, *domain.topology.faces[face].tolist())
            weights = np.asarray(domain.vf.compute_coefficients(vertices[list(ids)].ravel()))
            if (weights.shape != (4,) or not np.isfinite(weights).all()
                    or weights[0] != 1. or np.any(weights[1:] > 0.)):
                continue
            # Renormalize to an actual convex material point; the resulting
            # bound does not depend on closeness of the chosen feature.
            bary = -weights[1:]
            total = bary.sum()
            if total <= 0.:
                continue
            bary /= total
            distance = max(float(np.linalg.norm(v[vertex] - bary @ v[list(ids[1:])]))
                           for v in (start, end))
            if distance <= maximum + tolerance:
                return True
    return False


def swept_contacts(domain, position, velocity, affine=False, *, restoring=(),
                   restoring_depths=None, start_state=None):
    """Run IPC against the actual per-vertex path and a proven chord-deviation bound.

    position(t) evaluates native GNM at interpolated optimizer coordinates.
    velocity bounds vertex speed in m per unit path time. The chord error on
    [a,b] is at most velocity*(b-a)/2. A conservative hit blocks acceptance.
    """
    tool, topology = domain.tool, domain.topology
    start, end = position(0.), position(1.)
    velocity = np.asarray(velocity, dtype=np.float64)
    if velocity.shape != start.shape[:1] or not np.isfinite(velocity).all() or np.any(velocity < 0):
        raise ValueError("Invalid native path speed bound")
    displacement = end - start if affine else None
    if affine:
        # Fixed joint matrices make native motion affine, but bind-space
        # displacement is not necessarily the actual world-space velocity.
        velocity = np.linalg.norm(displacement, axis=1)
    tol = max(numerical_length(start), numerical_length(end))
    ccd_tolerance = max(tol * np.sqrt(1 / np.finfo(float).eps) / 128, np.finfo(float).tiny)
    pair_pad = np.zeros_like(velocity) if affine else velocity * 0.5
    low = np.minimum(start, end) - (pair_pad + tol)[:, None]
    high = np.maximum(start, end) + (pair_pad + tol)[:, None]
    existing = set(restoring)
    restoring_depths = {} if restoring_depths is None else dict(restoring_depths)
    if start_state is None:
        start_state = domain.evaluate(start)
    if start_state.defects or (not start_state.feasible and not (existing or restoring_depths)):
        return {"feasible": False, "reason": "invalid_sweep_origin", "defects": start_state.defects}
    restored_contacts = []
    bounded_depths = []

    class NativeTrajectory(tool.NonlinearTrajectory):
        def __init__(self, i):
            super().__init__()
            self.i = i

        def __call__(self, t):
            return position(float(t))[self.i]

        def max_distance_from_linear(self, a, b):
            return 0. if affine else float(velocity[self.i] * (b - a) * 0.5 + tol)

    native = {}
    queried = {}
    candidates = {}
    for side in SIDES:
        pairs = (face_pairs(low, high, topology, side) if domain.spatial is None
                 else domain.spatial.pairs(low, high, side))
        candidates[side] = len(pairs)
        # Vertices of any pair whose ordinary zero-crossing CCD is replaced
        # by a bounded-overlap certificate must also have their own continuous
        # signed-depth certificate. Include wholly enclosed vertices even when
        # there are no intersecting triangle pairs.
        tracked = set(domain.interior[side])
        tracked.update(v for s, v in start_state.interior if s == side)
        tracked.update(v for s, v in restoring_depths if s == side)
        for af, bf in pairs:
            av, bv = topology.faces[[af, bf]]
            reviewed = domain.crossings[side].get((af, bf))
            is_restoring = (side, af, bf) in existing
            if reviewed is not None or is_restoring:
                tracked.update(map(int, av))
                initial_gap, _, _, initial_axis = domain._sat(start[av], start[bv], av, bv)
                _, _, _, final_axis = domain._sat(end[av], end[bv], av, bv)
                maximum = max(0. if reviewed is None else reviewed,
                              -initial_gap if is_restoring else 0.)
                # A fixed support direction bounds the best SAT overlap from
                # above throughout the interval, without accepting samples.
                if not any(_certify_support(position, av, bv, axis, velocity, -maximum, tol, affine)
                           for axis in (initial_axis, final_axis)):
                    return {"feasible": False, "reason": "uncertified_bounded_crossing", "side": side,
                            "skin_face": af, "globe_face": bf, "maximum_support_overlap_m": maximum,
                            "initial_support_margin_m": initial_gap}
                restored_contacts.append({"side": side, "skin_face": af, "globe_face": bf,
                                          "initial_support_margin_m": initial_gap,
                                          "maximum_support_overlap_m": maximum,
                                          "restoring": is_restoring})
                continue
            if affine:
                # A supported tangent is admissible, including persistent
                # sliding along this plane. Check axes at both endpoints.
                axes = [domain._sat(v[av], v[bv], av, bv)[3] for v in (start, end)]
                if any(_separating_axis_at_both(start, end, av, bv, n) for n in axes):
                    continue
            for i in (*av.tolist(), *bv.tolist()):
                if i not in native:
                    native[i] = NativeTrajectory(i)
            features = [("vertex_face", (int(a), *map(int, bv))) for a in av]
            features += [("vertex_face", (int(b), *map(int, av))) for b in bv]
            features += [("edge_edge", (*sorted((int(av[i]), int(av[j]))),
                                      *sorted((int(bv[k]), int(bv[l])))))
                         for (i, j), (k, l) in product(EDGES, repeat=2)]
            for kind, ids in features:
                if (kind, ids) not in queried:
                    fn = tool.point_triangle_nonlinear_ccd if kind == "vertex_face" else tool.edge_edge_nonlinear_ccd
                    queried[kind, ids] = fn(*(native[i] for i in ids), tolerance=ccd_tolerance)
                hit, toi = queried[kind, ids]
                if hit:
                    gap, _, _, axis = domain._sat(start[av], start[bv], av, bv)
                    # A zero time of impact can be departure from, or sliding
                    # along, a one-sided contact rather than entering the globe.
                    if gap >= -tol and _certify_support(position, av, bv, axis, velocity, 0., tol, affine):
                        break
                    return {"feasible": False, "side": side, "skin_face": af, "globe_face": bf,
                            "primitive": kind, "vertices": list(ids),
                            "time_bound": float(toi) if np.isfinite(toi) else None,
                            "candidates_examined": candidates}
        globe_vertices = domain.globes[side][0]
        for vertex in sorted(tracked):
            maximum = max(domain.interior[side].get(vertex, 0.),
                          restoring_depths.get((side, vertex), 0.))
            # Relative affine velocity is exact for each material vertex.
            # Otherwise sum individual speed bounds to bound relative motion.
            if affine:
                rate = float(np.linalg.norm(displacement[vertex] - displacement[globe_vertices], axis=1).max())
            else:
                rate = float(velocity[vertex] + velocity[globe_vertices].max())
            try:
                # The signed distance to the moving closed oriented shell
                # is Lipschitz with this relative speed: distance is Lipschitz
                # on each side, and changes of side must pass through zero.
                if affine and _affine_depth_certificate(domain, side, vertex, start, end, maximum, tol):
                    check = {"feasible": True, "certificate": "affine_material_point"}
                else:
                    check = certify_upper_bound(
                        lambda t: domain.signed_depth(side, vertex, position(t), tol),
                        rate, maximum, tol)
            except (FloatingPointError, ValueError) as error:
                check = {"feasible": False, "reason": "undefined_continuous_depth", "error": str(error)}
            record = {"side": side, "skin_vertex": vertex, "maximum_depth_m": maximum, **check}
            if not check["feasible"]:
                return record
            bounded_depths.append(record)
    return {"feasible": True, "candidates_examined": candidates, "restoring_contacts": restored_contacts,
            "bounded_depths": bounded_depths}
