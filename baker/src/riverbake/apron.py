"""Ground around the surveyed channel: a plain apron, or a terrain raster. Visual only.

A terrain is read on a fine grid and thinned: a point stays only where the ground would be off by more than
:data:`TOLERANCE` without it, so flat land takes few triangles and banks and dykes keep theirs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt
from scipy.spatial import Delaunay, cKDTree

from .mesh import drop_upright
from .terrain import Terrain

SLIT = 0.05  # slits narrower than twice this are closed [m]
ON_RIM = 1.0e-3  # a vertex this close to the outline lies on it; wall tops and bottoms are closer still [m]
MAX_TERRAIN_POINTS = 300_000
TERRAIN_SAMPLES = 4_000_000  # most places the terrain is read at
TOLERANCE = 0.02  # height a terrain point must add to be kept [m]
MAX_SINK = 0.08  # most the ground is lowered under 2D areas [m]


@dataclass
class Ground:
    """Triangle mesh of the apron."""

    points: np.ndarray  # (N, 3) east, north, elevation
    tri: np.ndarray  # (M, 3)
    bank: np.ndarray  # (N, 2) Manning's n of the nearest bank and how much of its look the ground takes, 0..1


def build(
    area: shapely.Geometry,
    vertices: np.ndarray,
    width: float,
    terrain: Terrain | None = None,
    covered: shapely.Geometry | None = None,
    roughness: np.ndarray | None = None,
    cut: shapely.Geometry | None = None,
) -> Ground:
    """Blend outward from the channel edge.

    Args:
        area: Plan area of the meshes that draw their own bed, which the ground leaves out.
        vertices: (N, 3) their vertices, which give the elevation along the edge.
        width: How far the apron extends [m].
        terrain: Elevations for the ground; eased into the bank heights next to the channel.
        covered: Plan area of the 2D areas that lie on the terrain. The ground runs under them as the
            terrain has it, sunk by as much as it may be off, so that it does not show through the water.
        roughness: (N,) Manning's n at ``vertices``, for the look of the ground next to them.
        cut: Plan area the ground leaves out as well, such as beyond the ends of a river.

    Returns:
        The apron mesh, which does not overlap ``area``.
    """
    # Where two meshes meet, their outlines can differ by rounding and leave a hairline slit into the
    # channel; the apron would follow it down to the bed. Close such slits first.
    area = shapely.buffer(shapely.buffer(area, SLIT, join_style="mitre"), -SLIT, join_style="mitre")
    covered = shapely.Polygon() if covered is None else covered
    domain = shapely.buffer(shapely.union(area, covered), width)
    if cut is not None:
        domain = shapely.difference(domain, cut)
    if terrain is None:
        xy, z = _plain(area, domain, vertices, width / 10.0)
    else:
        xy, z = _draped(area, domain, covered, vertices, width, terrain)
    tri = Delaunay(xy - xy.mean(axis=0)).simplices
    centres = xy[tri].mean(axis=1)
    free = shapely.difference(shapely.buffer(domain, 1e-3), area)
    shapely.prepare(free)
    tri = tri[shapely.contains_xy(free, centres[:, 0], centres[:, 1])]
    bank = np.zeros((len(xy), 2))
    if roughness is not None and not area.is_empty:
        bank = _bank_look(area, vertices, roughness, xy, min(width / 4.0, 25.0))
    return Ground(np.column_stack([xy, z]), drop_upright(xy - xy.mean(axis=0), tri, 1.0e-3), bank)


def _bank_look(
    area: shapely.Geometry, vertices: np.ndarray, roughness: np.ndarray, points: np.ndarray, blend: float
) -> np.ndarray:
    """(N, 2) roughness of the bank nearest each point, and a weight falling from 1 there to 0 at ``blend``."""
    rim = _rim_vertices(area, vertices)
    edge = shapely.get_coordinates(shapely.segmentize(shapely.boundary(area), max(blend / 10.0, 0.5)))
    _, nearest = cKDTree(vertices[rim, :2]).query(edge)
    edge_n = roughness[rim][nearest]
    distance, at = cKDTree(edge).query(points, distance_upper_bound=blend)
    near = np.isfinite(distance)
    t = distance[near] / blend
    look = np.zeros((len(points), 2))
    look[near] = np.column_stack([edge_n[at[near]], 1.0 - t * t * (3.0 - 2.0 * t)])
    return look


def _rim(area: shapely.Geometry, vertices: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Points along the outline at most ``spacing`` apart, with the elevation of the channel rim there."""
    if area.is_empty:
        return np.zeros((0, 2)), np.zeros(0)
    # The union drops collinear vertices, so straight banks need points put back along them.
    edge = shapely.get_coordinates(shapely.segmentize(shapely.boundary(area), spacing))
    edge = np.unique(np.round(edge, 4), axis=0)
    return edge, _bank_height(area, vertices, edge)


def _spread(tree: cKDTree, values: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Values at the points of ``tree``, averaged with inverse-distance weights."""
    distance, ids = tree.query(points, k=min(24, tree.n))
    weight = 1.0 / np.maximum(distance, 0.1) ** 3
    return np.asarray((weight * values[ids]).sum(axis=1) / weight.sum(axis=1))


def _plain(
    area: shapely.Geometry, domain: shapely.Geometry, vertices: np.ndarray, step: float
) -> tuple[np.ndarray, np.ndarray]:
    """Plan positions and elevations of an apron that only continues the bank heights."""
    edge, edge_z = _rim(area, vertices, 0.5 * step)
    x0, y0, x1, y1 = domain.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    ring = shapely.get_coordinates(shapely.segmentize(shapely.boundary(domain), step))
    free = shapely.difference(domain, shapely.buffer(area, 0.4 * step))
    grid = grid[shapely.contains_xy(free, grid[:, 0], grid[:, 1])]
    ring = ring[~shapely.dwithin(area, shapely.points(ring), 0.4 * step)]
    outer = np.unique(np.round(np.concatenate([grid, ring]), 4), axis=0)
    outer_z = _spread(cKDTree(edge), edge_z, outer)
    return np.concatenate([edge, outer]), np.concatenate([edge_z, outer_z])


def _draped(
    area: shapely.Geometry,
    domain: shapely.Geometry,
    covered: shapely.Geometry,
    vertices: np.ndarray,
    width: float,
    terrain: Terrain,
) -> tuple[np.ndarray, np.ndarray]:
    """Plan positions and elevations of ground that follows the terrain, with points where it bends."""
    x0, y0, x1, y1 = domain.bounds
    spacing = max(terrain.resolution, float(np.sqrt((x1 - x0) * (y1 - y0) / TERRAIN_SAMPLES)), 1.0)
    coarse = float(np.clip(width / 10.0, 10.0, 40.0))  # flat land still has a point this often
    # But on much land those points alone would use up the mesh, and it would be cut down with holes in it.
    coarse = max(coarse, float(np.sqrt(domain.area / (MAX_TERRAIN_POINTS / 8))))
    stride = 2 ** max(int(np.log2(coarse / spacing)), 0)
    columns, rows = (np.ceil(np.array([x1 - x0, y1 - y0]) / (spacing * stride)).astype(int)) * stride + 1
    gx, gy = np.meshgrid(x0 + spacing * np.arange(columns), y0 + spacing * np.arange(rows))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    edge, edge_z = _rim(area, vertices, spacing)
    shapely.prepare(covered)

    def heights(points: np.ndarray) -> np.ndarray:
        return _follow(terrain, spacing, points, edge, edge_z, min(width / 4.0, 25.0), covered)

    height = heights(grid).reshape(rows, columns)
    missing = ~np.isfinite(height)
    if missing.any():  # no bank to continue: the nearest known ground
        nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
        height = height[tuple(nearest)]
    ring = shapely.get_coordinates(shapely.segmentize(shapely.boundary(domain), coarse))
    # Where the land is cut, its outline runs across the channel, which has its own points there.
    ring = ring[~shapely.dwithin(area, shapely.points(ring), 0.6 * spacing)]
    ring_z = heights(ring)
    column, row = np.rint((ring - [x0, y0]) / spacing).astype(int).T
    ring_z = np.where(np.isfinite(ring_z), ring_z, height[row.clip(0, rows - 1), column.clip(0, columns - 1)])

    surplus = _surplus(height, stride).ravel()
    free = shapely.difference(domain, shapely.buffer(area, 0.6 * spacing))
    shapely.prepare(free)
    keep = np.flatnonzero(surplus > TOLERANCE)
    keep = keep[shapely.contains_xy(free, grid[keep, 0], grid[keep, 1])]
    budget = max(MAX_TERRAIN_POINTS - len(edge) - len(ring), 0)
    tolerance = TOLERANCE
    if len(keep) > budget:  # rough ground: the points that matter most
        order = np.argsort(surplus[keep])[::-1]
        tolerance = float(surplus[keep][order[budget]])
        keep = np.sort(keep[order[:budget]])
    xy = np.concatenate([ring, grid[keep]])
    z = np.concatenate([ring_z, height.ravel()[keep]])
    z[shapely.contains_xy(covered, xy[:, 0], xy[:, 1])] -= min(tolerance, MAX_SINK)
    return np.concatenate([edge, xy]), np.concatenate([edge_z, z])


def _surplus(z: np.ndarray, stride: int) -> np.ndarray:
    """How far each grid value lies from a straight line between its neighbours, in the worst direction.

    A value is compared over the widest spacing at which it is not yet part of the coarser grid; the values
    of the coarsest grid get infinity. Looking in every direction keeps the points along a dyke, which the
    triangles would otherwise cut across. Both sides of ``z`` must be a multiple of ``stride`` (a power of
    two) plus one.
    """
    out = np.zeros_like(z)
    out[::stride, ::stride] = np.inf
    step = stride // 2
    while step >= 1:
        s = z[::step, ::step]
        bend = np.zeros_like(s)
        lines = (
            ((slice(None), slice(1, -1)), (slice(None), slice(None, -2)), (slice(None), slice(2, None))),
            ((slice(1, -1), slice(None)), (slice(None, -2), slice(None)), (slice(2, None), slice(None))),
            ((slice(1, -1), slice(1, -1)), (slice(None, -2), slice(None, -2)), (slice(2, None), slice(2, None))),
            ((slice(1, -1), slice(1, -1)), (slice(None, -2), slice(2, None)), (slice(2, None), slice(None, -2))),
        )
        for middle, one, other in lines:
            bend[middle] = np.maximum(bend[middle], np.abs(s[middle] - 0.5 * (s[one] + s[other])))
        new = np.ones(s.shape, dtype=bool)
        new[::2, ::2] = False
        out[::step, ::step][new] = bend[new]
        step //= 2
    return out


def _rim_vertices(area: shapely.Geometry, vertices: np.ndarray) -> np.ndarray:
    """Indices of the vertices that make the rim of the channel.

    Only vertices on the outline count: the nearest vertex in plan may otherwise be on the bed. The top and
    bottom of a vertical wall share a plan position, so the highest vertex there is the rim.
    """
    boundary = shapely.boundary(area)
    shapely.prepare(boundary)
    on = np.flatnonzero(shapely.dwithin(boundary, shapely.points(vertices[:, :2]), ON_RIM))
    rim = vertices[on]
    tree = cKDTree(rim[:, :2])
    top = np.array([rim[found, 2].max() for found in tree.query_ball_point(rim[:, :2], ON_RIM)])
    return np.asarray(on[rim[:, 2] >= top])


def _bank_height(area: shapely.Geometry, vertices: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Elevation of the channel rim at each edge point."""
    rim = vertices[_rim_vertices(area, vertices)]
    _, nearest = cKDTree(rim[:, :2]).query(edge)
    return np.asarray(rim[nearest, 2])


def _follow(
    terrain: Terrain,
    spacing: float,
    points: np.ndarray,
    edge: np.ndarray,
    edge_z: np.ndarray,
    blend: float,
    covered: shapely.Geometry,
) -> np.ndarray:
    """Terrain elevations, eased into the surveyed bank within ``blend`` of it, but not in ``covered``.

    Places the terrain has no value for continue the bank heights instead; without a bank they stay NaN.
    """
    z = terrain.sample(points, spacing)
    if not len(edge):
        return z
    tree = cKDTree(edge)
    at_edge = terrain.sample(edge, spacing)
    offset = np.where(np.isfinite(at_edge), edge_z - at_edge, 0.0)
    distance, nearest = tree.query(points, distance_upper_bound=blend)
    near = np.flatnonzero(np.isfinite(distance))
    near = near[~shapely.contains_xy(covered, points[near, 0], points[near, 1])]
    t = distance[near] / blend
    z[near] += offset[nearest[near]] * (1.0 - t * t * (3.0 - 2.0 * t))
    missing = ~np.isfinite(z)
    if missing.any():
        z[missing] = _spread(tree, edge_z, points[missing])
    return z
