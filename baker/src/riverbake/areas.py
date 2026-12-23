r"""Module: riverbake.areas

Description: Triangle meshes of 2D flow areas.

Every HEC-RAS cell is drawn as a fan of triangles around its centre. A vertex stores up to four cells and
their weights, from which the shader takes the water level and velocity, and the cell it belongs to, which
decides whether it may be wet. With a terrain raster the triangles are subdivided, so that the ground
inside a cell (and with it the shoreline) is as detailed as the raster.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .model import Area
from .terrain import Terrain

STENCIL = 4  # cells a vertex can take values from
MAX_AREA_VERTICES = 1_500_000
LOOKUP_SIZE = 2048  # largest side of the raster that finds the cell at a point


@dataclass
class AreaMesh:
    """An indexed triangle mesh of one 2D flow area."""

    points: np.ndarray  # (N, 3) east, north, elevation
    cell: np.ndarray  # (N, 4) cell indices, counted over all areas
    weight: np.ndarray  # (N, 4)
    own: np.ndarray  # (N,) cell the vertex belongs to
    n: np.ndarray  # (N,) Manning's n
    tri: np.ndarray  # (M, 3)
    edges: np.ndarray  # (E, 2, 3) cell sides, for the overlay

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
        terrain: Ground elevations; without it the ground is linear between cell corners and centres.
        budget: Most vertices wanted; a terrain is sampled coarser to stay within it.

    Returns:
        The mesh.

    Raises:
        ValueError: If even the plain cells exceed the budget.
    """
    count = len(area.cells)
    sides = (area.cells >= 0).sum(axis=1)
    cell = np.repeat(np.arange(count), sides)
    column = np.arange(sides.sum()) - np.repeat(np.cumsum(sides) - sides, sides)
    a = area.cells[cell, column]
    b = area.cells[cell, (column + 1) % sides[cell]]
    used = len(area.facepoints)
    corners = np.column_stack([cell, count + a, count + b])  # centres come first, then face points

    xy = np.concatenate([area.centres, area.facepoints])
    z = np.concatenate([_centre_height(area, sides), area.facepoint_z])
    ids, weights = _stencils(area, cell, a, count, used)

    step = 1
    if terrain is not None:
        side = float(np.median(np.linalg.norm(area.facepoints[a] - area.facepoints[b], axis=1)))
        wanted = max(1, int(round(side / max(terrain.resolution, 0.5))))
        step = max(1, min(wanted, int((np.sqrt(8.0 * budget / len(cell) + 1.0) - 3.0) / 2.0)))
    bary, local = _lattice(step)
    if len(cell) * len(bary) > budget:
        raise ValueError(f"2D flow area {area.name}: {len(cell) * len(bary)} vertices; the limit is {budget}.")

    plan = np.einsum("mk,tkj->tmj", bary, xy[corners]).reshape(-1, 2)
    height = np.einsum("mk,tk->tm", bary, z[corners]).ravel()
    if terrain is not None:
        ground = terrain.sample(plan, float(np.sqrt(np.median(sides))))
        height = np.where(np.isfinite(ground), ground, height)

    # Each vertex blends the stencils of its triangle's corners and keeps the four strongest cells.
    pair_ids = np.repeat(ids[corners][:, None], len(bary), axis=1).reshape(len(plan), -1)
    pair_weights = (weights[corners][:, None] * bary[None, :, :, None]).reshape(len(plan), -1)
    cells, share = _strongest(pair_ids, pair_weights)

    own = np.repeat(cell, len(bary))
    offsets = np.arange(len(cell))[:, None, None] * len(bary)
    points = np.column_stack([plan, height])
    outline = np.stack([np.column_stack([area.facepoints[i], area.facepoint_z[i]]) for i in (a, b)], axis=1)
    return AreaMesh(
        points=points,
        cell=cells + first,
        weight=share,
        own=own + first,
        n=area.manning_n[own],
        tri=(local[None] + offsets).reshape(-1, 3),
        edges=outline,
    )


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


def _strongest(ids: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Add the weights of repeated ids in each row and keep the ``STENCIL`` largest, summing to one."""
    order = np.argsort(ids, axis=1, kind="stable")
    ids = np.take_along_axis(ids, order, axis=1)
    weights = np.take_along_axis(weights, order, axis=1)
    fresh = np.ones_like(ids, dtype=bool)
    fresh[:, 1:] = ids[:, 1:] != ids[:, :-1]
    group = np.cumsum(fresh, axis=1) - 1
    row = np.arange(len(ids))[:, None]
    total = np.zeros_like(weights)
    np.add.at(total, (row, group), weights)
    which = np.zeros_like(ids)
    which[row, group] = ids
    top = np.argsort(-total, axis=1, kind="stable")[:, :STENCIL]
    total = np.take_along_axis(total, top, axis=1)
    which = np.take_along_axis(which, top, axis=1)
    return np.where(total > 0, which, 0), total / total.sum(axis=1, keepdims=True)


def _lattice(step: int) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric points of a triangle cut ``step`` times along each side, and the small triangles."""
    index: dict[tuple[int, int], int] = {}
    bary: list[tuple[int, int, int]] = []
    for i in range(step + 1):
        for j in range(step + 1 - i):
            index[i, j] = len(bary)
            bary.append((step - i - j, i, j))
    local: list[tuple[int, int, int]] = []
    for i in range(step):
        for j in range(step - i):
            local.append((index[i, j], index[i + 1, j], index[i, j + 1]))
            if i + j < step - 1:
                local.append((index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]))
    return np.array(bary) / step, np.array(local)
