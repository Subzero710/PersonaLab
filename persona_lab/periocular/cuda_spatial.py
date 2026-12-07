"""CUDA FP64 spatial queries and distances; IPC contact predicates remain on host.

No device fallback: the production class requires a CUDA device. Tensor
functions are also tested explicitly on CPU as numerical reference tests.
"""
import numpy as np
import torch


def box_pairs(low, high, faces, skin, globe, *, chunk=256):
    """Same inclusive AABB candidate set, not a sampled or local region."""
    lo, hi = low[faces].amin(1), high[faces].amax(1)
    la, ha, lb, hb = lo[skin], hi[skin], lo[globe], hi[globe]
    ia = torch.nonzero(((la <= hb.amax(0)) & (lb.amin(0) <= ha)).all(-1)).flatten()
    ib = torch.nonzero(((lb <= ha.amax(0)) & (la.amin(0) <= hb)).all(-1)).flatten()
    result = []
    for first in range(0, ia.numel(), chunk):
        a = ia[first:first+chunk]
        hit = ((la[a, None] <= hb[ib]) & (lb[ib] <= ha[a, None])).all(-1)
        ij = torch.nonzero(hit)
        result.append(torch.stack((skin[a[ij[:, 0]]], globe[ib[ij[:, 1]]]), -1))
    return torch.cat(result) if result else faces.new_empty((0, 2))


def plane_candidates(vertices, faces, pairs, tolerance, *, chunk=4096):
    """Conservative rejection only; original SAT supplies all surviving witnesses.

    Project actual vertices onto the original face/edge SAT directions, then divide
    by an upper bound on the normal length. The extra FP64 guard is used
    only to avoid rejecting near-boundary pairs, never to accept penetration.
    """
    if not pairs.numel():
        return pairs
    retained = []
    for pair in pairs.split(chunk):
        a, b = vertices[faces[pair]].unbind(1)
        ar, br = a-a[:, :1], b-b[:, :1]
        ea = a[:, [1, 2, 0]] - a
        eb = b[:, [1, 2, 0]] - b
        face_axes = torch.stack((torch.linalg.cross(br[:, 1], br[:, 2]),
                                 torch.linalg.cross(ar[:, 1], ar[:, 2])), 1)
        edge_axes = torch.linalg.cross(ea[:, :, None].expand(-1, -1, 3, -1),
                                       eb[:, None].expand(-1, 3, -1, -1)).reshape(-1, 9, 3)
        axes = torch.cat((face_axes, edge_axes), 1)
        length = torch.linalg.vector_norm(axes, dim=-1, keepdim=True)
        if not bool(torch.isfinite(length).all() & (length[:, :2] > 0).all()):
            raise FloatingPointError("Undefined CUDA contact normal")
        # A zero cross-product is not a separating direction.
        axes = axes / torch.where(length > 0, length, torch.ones_like(length))
        norm = torch.linalg.vector_norm(axes, dim=-1).clamp_min(1.)
        pa = (a-b[:, :1]) @ axes.transpose(1, 2)
        pb = (b-b[:, :1]) @ axes.transpose(1, 2)
        gap = torch.maximum(pa.amin(1)-pb.amax(1), pb.amin(1)-pa.amax(1))/norm
        if not bool(torch.isfinite(gap).all()):
            raise FloatingPointError("Nonfinite CUDA separating projection")
        retained.append(pair[~(gap > 2*tolerance).any(-1)])
    return torch.cat(retained) if retained else pairs.new_empty((0, 2))


def distance_order(points, triangles, *, chunk=128):
    """AABB distance ordering and conservative per-face slab lower bounds.

    The exact IPC point-triangle distances and stable tie collection remain
    unchanged. One batch computes bounds for many vertices; no per-vertex
    device synchronization.
    """
    low, high = triangles.amin(1), triangles.amax(1)
    origin = triangles[:, 0]
    rel = triangles-origin[:, None]
    axis = torch.linalg.cross(rel[:, 1], rel[:, 2])
    length = torch.linalg.vector_norm(axis, dim=-1)
    if not bool(torch.isfinite(length).all() & (length > 0).all()):
        raise FloatingPointError("Undefined CUDA globe face normal")
    axis = axis/length[:, None]
    norm = torch.linalg.vector_norm(axis, dim=-1).clamp_min(1.)
    proj = (rel*axis[:, None]).sum(-1)
    lower, upper = proj.amin(1), proj.amax(1)
    if not points.numel():
        return
    for pts in points.split(chunk):
        delta = torch.maximum(low-pts[:, None], pts[:, None]-high).clamp_min(0.)
        # Match the three-term FP64 box norm; stable sort retains native order.
        sq = delta.square()
        box2 = (sq[..., 0]+sq[..., 1])+sq[..., 2]
        order = torch.argsort(box2, dim=-1, stable=True)
        projection = ((pts[:, None]-origin)*axis).sum(-1)
        plane = torch.maximum(lower-projection, projection-upper)/norm
        if not bool(torch.isfinite(box2).all() & torch.isfinite(plane).all()):
            raise FloatingPointError("Nonfinite CUDA proximity bounds")
        yield box2, order, plane



def winding_batch(points, triangles, *, chunk=128):
    """Oriented solid angle sum, same expression and thresholds as winding()."""
    for pts in points.split(chunk):
        a, b, c = (triangles[None] - pts[:, None, None]).unbind(2)
        na, nb, nc = (torch.linalg.vector_norm(x, dim=-1) for x in (a, b, c))
        numerator = (a * torch.linalg.cross(b, c)).sum(-1)
        denominator = (na * nb * nc + (a*b).sum(-1)*nc
                       + (b*c).sum(-1)*na + (c*a).sum(-1)*nb)
        result = torch.atan2(numerator, denominator).sum(-1) / (2 * np.pi)
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError("Nonfinite CUDA globe winding")
        yield result


def point_triangle_squared(points, triangles, *, chunk=128):
    """Full point-to-closed-triangle distances in FP64, without sampling.

    The minimum lies on the planar interior or on one of the three closed
    edges. Use the same squared line/plane distance identities as IPC 1.5.
    All faces participate; no nearest-face proxy or altered contact tolerance.
    """
    if points.dtype != torch.float64 or triangles.dtype != torch.float64:
        raise ValueError("Point-triangle distance requires FP64")
    if points.device != triangles.device:
        raise ValueError("Point-triangle inputs must share a device")
    a, b, c = triangles.unbind(1)
    normal = torch.linalg.cross(b-a, c-a)
    n2 = normal.square().sum(-1)
    edge = triangles[:, [1, 2, 0]] - triangles
    e2 = edge.square().sum(-1)
    if not bool((n2 > 0).all() & (e2 > 0).all() &
                torch.isfinite(n2).all() & torch.isfinite(e2).all()):
        raise FloatingPointError("Degenerate CUDA globe triangle")
    outward = torch.linalg.cross(edge, normal[:, None].expand_as(edge))
    for pts in points.split(chunk):
        delta = pts[:, None, None] - triangles[None]
        # Orthogonal projection onto the plane lies inside iff all three
        # oriented edge half-spaces contain it. Edge normals lie in the plane.
        inside = ((delta * outward).sum(-1) <= 0).all(-1)
        plane2 = (delta[:, :, 0] * normal).sum(-1).square() / n2
        # For interior segment projections, use the cross-product formula
        # rather than subtracting two nearly equal squared lengths.
        ratio = (delta * edge).sum(-1) / e2
        next_delta = delta[:, :, [1, 2, 0]]
        line2 = torch.linalg.cross(delta, next_delta).square().sum(-1) / e2
        edge2 = torch.where(ratio <= 0., delta.square().sum(-1),
                  torch.where(ratio >= 1., next_delta.square().sum(-1), line2))
        d2 = torch.minimum(edge2.amin(-1),
                           torch.where(inside, plane2, torch.inf))
        if not bool(torch.isfinite(d2).all() & (d2 >= 0).all()):
            raise FloatingPointError("Undefined CUDA point-triangle distance")
        yield d2


def nearest_faces(points, triangles, globe_ids, tolerance, *, chunk=128):
    """Complete nearest-face tie set using the unchanged length tolerance."""
    for squared in point_triangle_squared(points, triangles, chunk=chunk):
        distances = squared.sqrt()
        best = distances.amin(-1)
        indices = torch.nonzero(distances <= best[:, None] + tolerance)
        # Transfer only the minima and selected face IDs, not the distance matrix.
        native = globe_ids[indices[:, 1]]
        counts = torch.bincount(indices[:, 0], minlength=len(best)).cpu().tolist()
        values = best.cpu().tolist()
        faces = native.cpu().tolist()
        offset = 0
        for distance, count in zip(values, counts, strict=True):
            if count == 0:
                raise FloatingPointError("No nearest CUDA globe face")
            yield distance, tuple(sorted(faces[offset:offset+count]))
            offset += count


class CudaSpatial:
    """Explicit CUDA backend for spatial, winding and nearest-shell queries."""
    def __init__(self, topology, device):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("CUDA spatial backend requires CUDA; no fallback")
        self.faces = torch.as_tensor(topology.faces, dtype=torch.long, device=self.device)
        self.skin = torch.as_tensor(topology.skin, dtype=torch.long, device=self.device)
        self.globes = {k: torch.as_tensor(v, dtype=torch.long, device=self.device)
                       for k, v in topology.globes.items()}

    def tensor(self, vertices):
        if isinstance(vertices, torch.Tensor):
            if vertices.device != self.faces.device or vertices.dtype != torch.float64:
                raise ValueError("CUDA spatial input must match FP64 native device")
            return vertices
        if vertices.dtype != np.float64:
            raise ValueError("CUDA spatial input requires FP64")
        return torch.as_tensor(vertices, device=self.device)

    @torch.no_grad()
    def pairs(self, low, high, side):
        pairs = box_pairs(self.tensor(low), self.tensor(high), self.faces,
                          self.skin, self.globes[side])
        return sorted(map(tuple, pairs.cpu().tolist()))

    @torch.no_grad()
    def screen(self, vertices, pairs, tolerance):
        if not pairs:
            return []
        rows = torch.as_tensor(pairs, dtype=torch.long, device=self.device)
        keep = plane_candidates(self.tensor(vertices), self.faces, rows, tolerance)
        return list(map(tuple, keep.cpu().tolist()))

    @torch.no_grad()
    def nearest(self, vertices, skin, globe_ids, tolerance):
        mesh = self.tensor(vertices)
        ids = torch.as_tensor(skin, dtype=torch.long, device=self.device)
        faces = torch.as_tensor(globe_ids, dtype=torch.long, device=self.device)
        return list(nearest_faces(mesh[ids], mesh[self.faces[faces]], faces, tolerance))

    @torch.no_grad()
    def winding_values(self, vertices, skin, side):
        mesh = self.tensor(vertices)
        ids = torch.as_tensor(skin, dtype=torch.long, device=self.device)
        triangles = mesh[self.faces[self.globes[side]]]
        return torch.cat(list(winding_batch(mesh[ids], triangles))).cpu().tolist() if ids.numel() else []

    @torch.no_grad()
    def interior_queries(self, vertices, skin, side, tolerance):
        mesh = self.tensor(vertices)
        ids = torch.as_tensor(skin, dtype=torch.long, device=self.device)
        globe = self.globes[side]
        triangles = mesh[self.faces[globe]]
        lo, hi = triangles.amin((0, 1)), triangles.amax((0, 1))
        ids = ids[((lo <= mesh[ids]) & (mesh[ids] <= hi)).all(-1)]
        if not ids.numel():
            return []
        values = torch.cat(list(winding_batch(mesh[ids], triangles)))
        keep = values.abs() > 1e-8
        ids, values = ids[keep], values[keep]
        if not ids.numel():
            return []
        nearest = nearest_faces(mesh[ids], triangles, globe, tolerance)
        return [(v, w, d, f) for v, w, (d, f) in
                zip(ids.cpu().tolist(), values.cpu().tolist(), nearest, strict=True)]
