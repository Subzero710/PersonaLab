"""Physical visibility of homologous surface locations in a fixed view."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .camera import Camera, PerspectiveCamera, _camera_batch, _rotation_matrix
from .coordinates import _validate_tensor


@dataclass(frozen=True, slots=True)
class Visibility:
    projected: Tensor
    projectable: Tensor
    in_raster: Tensor
    occluded: Tensor

    @property
    def visible(self):
        return self.in_raster & ~self.occluded


def _pixel_coordinates(xyz, camera, projectable):
    if isinstance(camera, PerspectiveCamera):
        divisor = torch.where(projectable, xyz[:, 2], 1)
        pixels = xyz[:, :2] / divisor[:, None] * camera.focal_length + camera.principal_point
        return pixels.masked_fill(~projectable[:, None], 0)
    return xyz[:, :2] * camera.scale + camera.translation


def _intersections(points, faces, perspective, near_depth, depth_atol):
    """Two-sided Möller–Trumbore intersections with parameter t in depth units."""
    direction = points / points[:, 2:3] if perspective else points.new_tensor((0, 0, 1)).expand_as(points)
    origin = torch.zeros_like(points) if perspective else torch.cat((points[:, :2], points.new_zeros((len(points), 1))), 1)
    v0, v1, v2 = faces.unbind(1)
    edge1, edge2 = v1 - v0, v2 - v0
    p = torch.linalg.cross(direction[:, None], edge2[None])
    det = (p * edge1).sum(-1)
    eps = 64 * torch.finfo(points.dtype).eps
    scale = (torch.linalg.vector_norm(direction, dim=1)[:, None]
             * torch.linalg.vector_norm(edge1, dim=1) * torch.linalg.vector_norm(edge2, dim=1))
    unique = det.abs() > eps * scale
    divisor = torch.where(unique, det, 1)
    offset = origin[:, None] - v0
    u = (offset * p).sum(-1) / divisor
    q = torch.linalg.cross(offset, edge1[None])
    v = (direction[:, None] * q).sum(-1) / divisor
    t = (edge2 * q).sum(-1) / divisor
    depth = points[:, 2:3]
    # A hit at the query, including coplanar faces and shared edges/vertices,
    # is not an occluder. The relative term covers errors in camera-space depth.
    separation = depth_atol + eps * torch.maximum(depth.abs(), t.abs())
    hit = unique & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps) & (t < depth - separation)
    if perspective:
        hit &= t > near_depth
    return hit.any(dim=1)


@torch.no_grad()
def surface_visibility(vertices: Tensor, triangles: Tensor, points: Tensor, camera: Camera, *,
                       near_depth=0.0, depth_atol=0.0, tile_pixels=32, query_batch=64) -> Visibility:
    """Apply camera depth ordering and exact ray/triangle tests in one raster.

    Points must be verified on-surface locations in the same (camera world)
    coordinates as the mesh. Raster bounds are [-0.5, size - 0.5). Smaller
    camera-space depth is nearer for both camera types. Faces crossing a
    perspective near plane have unbounded screen bounds and are tested in
    every occupied tile. Degenerate and ray-coplanar faces have no unique hit.
    """
    _validate_tensor(vertices, "Visibility vertices", (None, 3))
    _validate_tensor(points, "Visibility surface points", (None, 3), like=vertices)
    if vertices.ndim != 2 or points.ndim != 2 or _camera_batch(camera, vertices):
        raise ValueError("Visibility requires one unbatched mesh, point set and camera")
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles)
            or triangles.dtype not in (torch.int32, torch.int64) or triangles.device != vertices.device
            or bool(((triangles < 0) | (triangles >= len(vertices))).any())):
        raise ValueError("Visibility requires indexed mesh triangles on the geometry device")
    if any(type(v) is not int or v < 1 for v in (tile_pixels, query_batch)):
        raise ValueError("Visibility tile and query batch sizes must be positive integers")
    if any(not math.isfinite(v) or v < 0 for v in (near_depth, depth_atol)):
        raise ValueError("Visibility depth tolerances must be finite and nonnegative")

    perspective = isinstance(camera, PerspectiveCamera)
    matrix = _rotation_matrix(camera.rotation)
    verts = vertices @ matrix.mT
    queries = points @ matrix.mT
    if perspective:
        verts = verts + camera.translation
        queries = queries + camera.translation
    vp = verts[:, 2] > near_depth if perspective else torch.ones_like(verts[:, 2], dtype=torch.bool)
    qp = queries[:, 2] > near_depth if perspective else torch.ones_like(queries[:, 2], dtype=torch.bool)
    projected = _pixel_coordinates(queries, camera, qp)
    vertex_pixels = _pixel_coordinates(verts, camera, vp)
    if not bool(torch.isfinite(projected).all() & torch.isfinite(vertex_pixels).all()):
        raise FloatingPointError("Nonfinite projected coordinates during visibility")
    shifted = projected + 0.5
    size = projected.new_tensor((camera.image_size.width, camera.image_size.height))
    in_raster = qp & ((shifted >= 0) & (shifted < size)).all(dim=-1)
    occluded = torch.zeros_like(in_raster)
    ids = torch.nonzero(in_raster, as_tuple=True)[0]
    if not len(ids):
        return Visibility(projected, qp, in_raster, occluded)

    face_points = verts[triangles.long()]
    face_projectable = vp[triangles.long()]
    spanning = face_projectable.any(1) & ~face_projectable.all(1)
    screen = vertex_pixels[triangles.long()] + 0.5
    lo, hi = screen.amin(1), screen.amax(1)
    # Conservative bound at floating-point tile boundaries, including shared edges.
    pad = 64 * torch.finfo(vertices.dtype).eps * torch.maximum(lo.abs(), hi.abs()).clamp_min(1)
    lo, hi = lo - pad, hi + pad
    tiles = torch.floor(shifted[ids] / tile_pixels).long()
    unique_tiles, tile_index = torch.unique(tiles, dim=0, return_inverse=True)
    for i, tile in enumerate(unique_tiles):
        lower = tile * tile_pixels
        upper = lower + tile_pixels
        overlaps = ((lo <= upper) & (hi >= lower)).all(dim=1)
        candidates = face_points[(face_projectable.all(1) & overlaps) | spanning]
        if not len(candidates):
            continue
        for batch in ids[tile_index == i].split(query_batch):
            occluded[batch] = _intersections(queries[batch], candidates, perspective, near_depth, depth_atol)
    return Visibility(projected, qp, in_raster, occluded)
