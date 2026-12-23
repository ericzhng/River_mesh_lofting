"""A plain strip of ground around the surveyed channel. Visual only: it is not survey data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import Delaunay, cKDTree

from .mesh import drop_upright

SLIT = 0.05  # slits narrower than twice this are closed [m]
ON_RIM = 1.0e-3  # a vertex this close to the outline lies on it; wall tops and bottoms are closer still [m]


@dataclass
class Ground:
    """Triangle mesh of the apron."""

    points: np.ndarray  # (N, 3) east, north, elevation
    tri: np.ndarray  # (M, 3)


def build(area: shapely.Geometry, vertices: np.ndarray, width: float) -> Ground:
    """Blend outward from the channel edge.

    Args:
        area: Plan area of all channel meshes.
        vertices: (N, 3) channel mesh vertices, which give the elevation along the edge.
        width: How far the apron extends [m].

    Returns:
        The apron mesh, which does not overlap ``area``.
    """
    # Where two meshes meet, their outlines can differ by rounding and leave a hairline slit into the
    # channel; the apron would follow it down to the bed. Close such slits first.
    area = shapely.buffer(shapely.buffer(area, SLIT, join_style="mitre"), -SLIT, join_style="mitre")
    step = width / 10.0
    # The union drops collinear vertices, so straight banks need points put back along them.
    edge = shapely.get_coordinates(shapely.segmentize(shapely.boundary(area), 0.5 * step))
    edge = np.unique(np.round(edge, 4), axis=0)
    edge_z = _bank_height(area, vertices, edge)

    domain = shapely.buffer(area, width)
    x0, y0, x1, y1 = domain.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    ring = shapely.get_coordinates(shapely.segmentize(shapely.boundary(domain), step))
    free = shapely.difference(domain, shapely.buffer(area, 0.4 * step))
    grid = grid[shapely.contains_xy(free, grid[:, 0], grid[:, 1])]
    outer = np.unique(np.round(np.concatenate([grid, ring]), 4), axis=0)

    tree = cKDTree(edge)
    distance, ids = tree.query(outer, k=min(24, len(edge)))
    weight = 1.0 / np.maximum(distance, 0.1) ** 3
    outer_z = (weight * edge_z[ids]).sum(axis=1) / weight.sum(axis=1)

    xy = np.concatenate([edge, outer])
    z = np.concatenate([edge_z, outer_z])
    tri = Delaunay(xy - xy.mean(axis=0)).simplices
    centres = xy[tri].mean(axis=1)
    free = shapely.difference(shapely.buffer(domain, 1e-3), area)
    shapely.prepare(free)
    tri = tri[shapely.contains_xy(free, centres[:, 0], centres[:, 1])]
    return Ground(np.column_stack([xy, z]), drop_upright(xy - xy.mean(axis=0), tri))


def _bank_height(area: shapely.Geometry, vertices: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Elevation of the channel rim at each edge point.

    Only vertices on the outline count: the nearest vertex in plan may otherwise be on the bed. The top and
    bottom of a vertical wall share a plan position, so the highest vertex there is the rim.
    """
    boundary = shapely.boundary(area)
    shapely.prepare(boundary)
    rim = vertices[shapely.dwithin(boundary, shapely.points(vertices[:, :2]), ON_RIM)]
    tree = cKDTree(rim[:, :2])
    top = np.array([rim[found, 2].max() for found in tree.query_ball_point(rim[:, :2], ON_RIM)])
    rim = rim[rim[:, 2] >= top]
    _, nearest = cKDTree(rim[:, :2]).query(edge)
    return rim[nearest, 2]
