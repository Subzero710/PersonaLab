"""Controlled camera-space visibility with exact query depths."""

from dataclasses import replace

import pytest
import torch

from persona_lab.camera import PerspectiveCamera, WeakPerspectiveCamera
from persona_lab.coordinates import ImageSize
from persona_lab.geometry_visibility import surface_visibility


@pytest.mark.parametrize("kind", ["perspective", "weak"])
def test_opaque_surfaces_share_edges_and_depth_without_spurious_occlusion(kind):
    vertices = torch.tensor([[-1., -1., 2.], [1., -1., 2.], [1., 1., 2.], [-1., 1., 2.],
                             [-1., -1., 3.], [1., -1., 3.], [1., 1., 3.], [-1., 1., 3.]],
                            dtype=torch.float64)
    triangles = torch.tensor([[0, 1, 2], [3, 2, 0], [4, 5, 6], [4, 6, 7], [0, 0, 1]])
    points = vertices.new_tensor([[0., 0., 2.], [0., 0., 3.], [1., 1., 2.], [5., 0., 3.]])
    size = ImageSize(64, 64)
    centered = points.new_tensor([31.5, 31.5])
    if kind == "perspective":
        camera = PerspectiveCamera(size, points.new_zeros(3), points.new_zeros(3),
                                   points.new_tensor([40., 40.]), centered)
    else:
        camera = WeakPerspectiveCamera(size, points.new_zeros(3), centered, points.new_tensor(16.))
    for tile, batch in ((1, 1), (8, 2), (64, 8)):
        result = surface_visibility(vertices, triangles, points, camera, tile_pixels=tile, query_batch=batch)
        assert result.projectable.tolist() == [True, True, True, True]
        assert result.in_raster.tolist() == [True, True, True, False]
        assert result.occluded.tolist() == [False, True, False, False]
        assert result.visible.tolist() == [True, False, True, False]
        reverse = surface_visibility(vertices, triangles.flip(-1), points, camera, tile_pixels=tile, query_batch=batch)
        assert torch.equal(result.visible, reverse.visible)


def test_perspective_triangle_crossing_near_plane_blocks_a_projectable_point():
    mesh = torch.tensor([[-1., -1., -1.], [1., -1., 2.], [0., 1., 2.],
                         [-1., -1., 3.], [1., -1., 3.], [0., 1., 3.]], dtype=torch.float64)
    faces = torch.tensor([[0, 2, 1], [3, 4, 5]])
    size = ImageSize(48, 48)
    view = PerspectiveCamera(size, mesh.new_zeros(3), mesh.new_zeros(3),
                             mesh.new_tensor([32., 32.]), mesh.new_tensor([23.5, 23.5]))
    points = mesh.new_tensor([[0., 0., 3.], [0., 0., -3.]])
    front = surface_visibility(mesh, faces, points, view, near_depth=.25)
    assert front.projectable.tolist() == [True, False]
    assert front.occluded.tolist() == [True, False]
    # At x = y = 0 the first triangle intersects at .25*(-1)+.25*2+.5*2.
    clipped = surface_visibility(mesh, faces, points, view, near_depth=1.5)
    assert clipped.visible.tolist() == [True, False]
    shifted = replace(view, principal_point=mesh.new_tensor([-.5, -.5]))
    assert surface_visibility(mesh, faces, points[:1], shifted).in_raster.tolist() == [True]
