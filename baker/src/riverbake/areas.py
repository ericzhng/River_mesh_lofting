r"""Module: riverbake.areas

Description: Triangle meshes of 2D flow areas.

Every HEC-RAS cell is drawn as a fan of triangles around its centre, sharing the corner points with its
neighbours. A vertex stores up to four cells and their weights, from which the shader takes the water level
and velocity. The first corner of every triangle is its cell centre, which decides whether it may be wet.
With a terrain raster the water depth is taken per pixel from a height texture, so that the shoreline is as
detailed as the raster; the ground itself is then drawn by :mod:`riverbake.apron`.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .model import Area
from .terrain import Terrain

STENCIL = 4  # cells a vertex can take values from
MAX_AREA_VERTICES = 2_000_000
LOOKUP_SIZE = 2048  # largest side of the raster that finds the cell at a point
HEIGHT_SIZE = 4096  # largest side of the height texture
EDGE_PIECES = 4  # parts a cell side is cut into to follow a terrain
DRAPED_SIDES = 50_000  # beyond this many sides they stay straight


@dataclass
class AreaMesh:
    """An indexed triangle mesh of one 2D flow area."""

    points: np.ndarray  # (N, 3) east, north, elevation
    cell: np.ndarray  # (N, 4) cell indices, counted over all areas
    weight: np.ndarray  # (N, 4)
    own: np.ndarray  # (N,) cell of a centre vertex, or one of the cells around a corner
    n: np.ndarray  # (N,) Manning's n
    tri: np.ndarray  # (M, 3), each starting at its cell's centre
    edges: np.ndarray  # (E, 2, 3) cell sides, for the overlay
    bed: bool = True  # whether this mesh is also the ground; otherwise a terrain lies under it

    def normals(self) -> np.ndarray:
        """Vertex normals in (east, north, up), smooth across the cells that meet at a point."""
        p = self.points
        face = np.cross(p[self.tri[:, 1]] - p[self.tri[:, 0]], p[self.tri[:, 2]] - p[self.tri[:, 0]])
        face[face[:, 2] < 0] *= -1.0
        _, same = np.unique(np.round(p[:, :2], 3), axis=0, return_inverse=True)
        same = same.ravel()
        total = np.zeros((int(np.max(same)) + 1, 3))
        for corner in range(3):
            np.add.at(total, same[self.tri[:, corner]], face)
        length = np.linalg.norm(total, axis=1, keepdims=True)
        return np.asarray(np.where(length > 1e-12, total / np.maximum(length, 1e-12), [0.0, 0.0, 1.0])[same])


@dataclass
class Lookup:
    """A raster that tells which cell covers a point; cell (row, column) is centred on ``origin + step * ...``."""

    origin: np.ndarray  # (2,) map coordinates of the south-west corner
    step: float
    cell: np.ndarray  # (rows, columns) cell index over all areas, -1 outside; row 0 is the southern one


def build(area: Area, first: int, terrain: Terrain | None = None, budget: int = MAX_AREA_VERTICES) -> AreaMesh:
    """Mesh one area.

    Args:
        area: The area.
        first: Index of its first cell among the cells of all areas.
        terrain: Ground elevations; where it covers the whole area, this mesh is not the ground.
        budget: Most vertices allowed.

    Returns:
        The mesh: one vertex per cell centre, then one per corner point.

    Raises:
        ValueError: If the area needs more vertices than the budget.
    """
    count = len(area.cells)
    used = len(area.facepoints)
    if count + used > budget:
        raise ValueError(f"2D flow area {area.name}: {count + used} vertices; the limit is {budget}.")
    sides = (area.cells >= 0).sum(axis=1)
    cell = np.repeat(np.arange(count), sides)
    column = np.arange(sides.sum()) - np.repeat(np.cumsum(sides) - sides, sides)
    a = area.cells[cell, column]
    b = area.cells[cell, (column + 1) % sides[cell]]

    xy = np.concatenate([area.centres, area.facepoints])
    z = np.concatenate([_centre_height(area, sides), area.facepoint_z])
    bed = True
    if terrain is not None:
        ground = terrain.sample(xy, float(np.sqrt(np.median(sides))))
        bed = not np.isfinite(ground).all()
        z = np.where(np.isfinite(ground), ground, z)

    ids, weights = _stencils(area, cell, a, count, used)
    return AreaMesh(
        points=np.column_stack([xy, z]),
        cell=ids + first,
        weight=weights,
        own=ids[:, 0] + first,
        n=(area.manning_n[ids] * weights).sum(axis=1),
        tri=np.column_stack([cell, count + a, count + b]),
        edges=_edges(area, a, b, terrain),
        bed=bed,
    )


@dataclass
class Heights:
    """Ground elevations under the draped areas, on a regular raster whose first row is the northern one."""

    west: float
    north: float
    step: float
    values: np.ndarray  # (rows, columns) elevations [m]


def heights(areas: list[Area], terrain: Terrain, size: int = HEIGHT_SIZE) -> Heights:
    """Sample the terrain over the areas, as fine as the raster within ``size`` points a side.

    Args:
        areas: Areas the raster covers completely.
        terrain: Ground elevations.
        size: Largest number of rows and of columns.

    Returns:
        The raster; places the terrain has no value for take the nearest one.
    """
    corners = np.concatenate([a.facepoints for a in areas])
    low, high = corners.min(axis=0), corners.max(axis=0)
    step = max(terrain.resolution, float((high - low).max()) / (size - 3))
    low = low - step
    columns, rows = np.ceil((high + step - low) / step).astype(int)
    north = float(low[1] + step * rows)
    x = low[0] + step * (np.arange(columns) + 0.5)
    y = north - step * (np.arange(rows) + 0.5)
    gx, gy = np.meshgrid(x, y)
    values = terrain.sample(np.column_stack([gx.ravel(), gy.ravel()]), step).reshape(rows, columns)
    missing = ~np.isfinite(values)
    if missing.any():
        nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
        values = values[tuple(nearest)]
    return Heights(float(low[0]), north, step, values)


def radius(area: Area) -> np.ndarray:
    """(c,) distance from each cell centre to its farthest corner [m]."""
    span = np.linalg.norm(area.facepoints[area.cells] - area.centres[:, None], axis=2)
    return np.asarray(np.where(area.cells >= 0, span, 0.0).max(axis=1))


def lookup(areas: list[Area]) -> Lookup:
    """Raster of the cell covering each point, taken as the nearest cell centre within the cell's size."""
    centres = np.concatenate([a.centres for a in areas])
    reach = np.concatenate([radius(a) for a in areas])
    corners = np.concatenate([a.facepoints for a in areas])
    low, high = corners.min(axis=0), corners.max(axis=0)
    step = max(float((high - low).max()) / LOOKUP_SIZE, float(np.median(reach)) / 4.0)
    columns, rows = np.maximum(np.ceil((high - low) / step).astype(int), 1)
    gx, gy = np.meshgrid(low[0] + step * (np.arange(columns) + 0.5), low[1] + step * (np.arange(rows) + 0.5))
    query = np.column_stack([gx.ravel(), gy.ravel()])
    distance, nearest = cKDTree(centres).query(query)
    inside = distance <= reach[nearest]
    return Lookup(low, step, np.where(inside, nearest, -1).reshape(rows, columns))


def _centre_height(area: Area, sides: np.ndarray) -> np.ndarray:
    """Ground at each cell centre, which HEC-RAS does not store: halfway from its corners to its lowest."""
    corner = np.where(area.cells >= 0, area.facepoint_z[np.maximum(area.cells, 0)], 0.0)
    mean = corner.sum(axis=1) / sides
    return np.asarray(0.5 * (mean + np.minimum(mean, area.min_z)))


def _stencils(area: Area, cell: np.ndarray, point: np.ndarray, count: int, used: int) -> tuple[np.ndarray, np.ndarray]:
    """Cells and weights of every centre (itself) and face point (the cells around it)."""
    ids = np.zeros((count + used, STENCIL), dtype=int)
    weights = np.zeros((count + used, STENCIL))
    ids[:count, 0] = np.arange(count)
    weights[:count, 0] = 1.0
    order = np.lexsort((cell, point))
    point, cell = point[order], cell[order]
    start = np.r_[True, point[1:] != point[:-1]]
    rank = np.arange(len(point)) - np.flatnonzero(start)[np.cumsum(start) - 1]
    keep = rank < STENCIL
    ids[count + point[keep], rank[keep]] = cell[keep]
    weights[count + point[keep], rank[keep]] = 1.0
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0)
    return ids, weights


def _edges(area: Area, a: np.ndarray, b: np.ndarray, terrain: Terrain | None) -> np.ndarray:
    """(E, 2, 3) line pieces along the cell sides, each side once."""
    pair = np.unique(np.sort(np.column_stack([a, b]), axis=1), axis=0)
    pieces = EDGE_PIECES if terrain is not None and len(pair) <= DRAPED_SIDES else 1
    t = np.linspace(0.0, 1.0, pieces + 1)
    ends = np.column_stack([area.facepoints, area.facepoint_z])[pair]
    points = ends[:, :1] * (1.0 - t)[None, :, None] + ends[:, 1:] * t[None, :, None]
    if terrain is not None:
        ground = terrain.sample(points[..., :2].reshape(-1, 2), 1.0).reshape(points.shape[:2])
        points[..., 2] = np.where(np.isfinite(ground), ground, points[..., 2])
    return np.stack([points[:, :-1], points[:, 1:]], axis=2).reshape(-1, 2, 3)
