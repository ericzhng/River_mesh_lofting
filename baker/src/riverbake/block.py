r"""Module: riverbake.block

Description: Makes a block of the land: cut straight at the ends of the river, with sides down to a flat base
and a face of water where a river meets the cut. The sides and base are decoration.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

from .junction import footprint
from .loft import Strip
from .mesh import Mesh
from .model import Model

ON_EDGE = 0.05  # a side of the ground this close to the channel borders it [m]


@dataclass
class End:
    """An end of the river where the land is cut: the first or last row of a reach."""

    reach: int
    row: int  # 0 or -1
    cap: shapely.Geometry  # plan area beyond the end, which the land leaves out


def free_ends(model: Model, reaches: list[Strip], width: float, areas: shapely.Geometry) -> list[End]:
    """The ends of reaches that no junction continues, and what to cut off beyond each.

    A cut reaches as far as the land does, but stops short of other channels and 2D areas, halfway from the
    end to the nearest of them.

    Args:
        model: The model.
        reaches: The full strip of every reach.
        width: How far the land extends from the channel [m].
        areas: Plan area of the 2D areas.

    Returns:
        The ends to cut. An end whose cut would still remove some channel or area stays round.
    """
    footprints = [footprint([strip]) for strip in reaches]
    land = shapely.buffer(shapely.union_all([areas, *footprints]), width)
    ends = []
    for k, (reach, strip) in enumerate(zip(model.reaches, reaches, strict=True)):
        others = shapely.union_all([areas, *footprints[:k], *footprints[k + 1 :]])
        for row, junction in ((0, reach.us_junction), (-1, reach.ds_junction)):
            if junction or len(strip.z) < 2:
                continue
            line = strip.xy[row]
            inner = strip.xy[1 if row == 0 else -2]
            cap = _cap(line, line.mean(axis=0) - inner.mean(axis=0), 1.5 * width, land)
            if shapely.intersects(cap, others):
                across = shapely.LineString(line)
                cap = shapely.difference(cap, shapely.buffer(others, min(width, 0.5 * across.distance(others))))
                # Only what the end itself borders, not what lies beyond another channel.
                parts = [part for part in shapely.get_parts(cap) if part.distance(across) < ON_EDGE]
                cap = shapely.union_all(parts)
            taken = shapely.union(others, footprints[k])
            if not cap.is_empty and shapely.intersection(cap, taken).area <= 1.0:
                ends.append(End(k, row, cap))
    return ends


def _cap(line: np.ndarray, outward: np.ndarray, reach: float, land: shapely.Geometry) -> shapely.Geometry:
    """The area beyond a section line (K, 2), which is carried on straight at both ends.

    It is carried on for ``reach``, or farther where the land goes on: a cut that stopped inside the land
    would leave a hook of it standing beyond its corner.
    """
    chord = line[-1] - line[0]
    chord = chord / max(float(np.linalg.norm(chord)), 1e-9)
    normal = np.array([-chord[1], chord[0]])
    if normal @ outward < 0:
        normal = -normal
    before = max(reach, _run(line[0], -chord, land) + 1.0)
    after = max(reach, _run(line[-1], chord, land) + 1.0)
    ends = np.array([line[0] - before * chord, line[-1] + after * chord])
    along = np.concatenate([ends[:1], line, ends[1:]])
    # Far enough to take all that bulges beyond a bent section.
    far = max(before, after) + float(np.ptp(along @ normal))
    return shapely.make_valid(shapely.Polygon(np.concatenate([along, ends[::-1] + far * normal])))


def _run(start: np.ndarray, heading: np.ndarray, land: shapely.Geometry) -> float:
    """How far a straight line from ``start`` along the unit vector ``heading`` stays on the land."""
    x0, y0, x1, y1 = land.bounds
    ray = shapely.LineString([start, start + float(np.hypot(x1 - x0, y1 - y0)) * heading])
    for part in shapely.get_parts(shapely.intersection(ray, land)):
        if part.distance(shapely.Point(start)) < ON_EDGE:
            return float(part.length)
    return 0.0


def rim(points: np.ndarray, tri: np.ndarray, channel: shapely.Geometry) -> np.ndarray:
    """(E, 2, 3) the outer edges of the ground: its triangle sides without a neighbour, away from the channel."""
    sides = np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    sides, count = np.unique(sides, axis=0, return_counts=True)
    edges = points[sides[count == 1]]
    shapely.prepare(channel)
    outer = ~shapely.dwithin(channel, shapely.points(edges[..., :2].mean(axis=1)), ON_EDGE)
    return np.asarray(edges[outer])


def walls(edges: np.ndarray, base: float) -> np.ndarray:
    """(2 E, 3, 3) triangles of upright walls from the edges (E, 2, 3) down to the elevation ``base``."""
    a, b = edges[:, 0], edges[:, 1]
    low_a, low_b = a.copy(), b.copy()
    low_a[:, 2], low_b[:, 2] = base, base
    return np.concatenate([np.stack([a, b, low_b], axis=1), np.stack([a, low_b, low_a], axis=1)])


def sides(
    points: np.ndarray, tri: np.ndarray, channel: shapely.Geometry, reaches: list[Strip], ends: list[End]
) -> np.ndarray:
    """(T, 3, 3) triangles of the block's sides: around the ground, and under the channel where it is cut.

    Args:
        points: (N, 3) vertices of the ground.
        tri: (M, 3) its triangles.
        channel: Plan area that the ground leaves to the channels.
        reaches: The full strip of every reach.
        ends: Where the land is cut.

    Returns:
        The walls, down to a base a little below the lowest ground.
    """
    edges = [rim(points, tri, channel)]
    lowest = float(points[:, 2].min())
    for end in ends:  # across the channel the side follows the surveyed bed
        strip = reaches[end.reach]
        row = np.column_stack([strip.xy[end.row], strip.z[end.row]])
        edges.append(np.stack([row[:-1], row[1:]], axis=1))
        lowest = min(lowest, float(row[:, 2].min()))
    spread = float(np.ptp(points[:, :2], axis=0).max())
    return walls(np.concatenate(edges), lowest - float(np.clip(0.006 * spread, 4.0, 30.0)))


def water_face(strip: Strip, row: int) -> Mesh:
    """The face of water at one end of a reach, standing on the bed of its end row.

    The mesh has the row's points twice. The viewer lifts the second set, marked 1 in ``flow[:, 0]``, to the
    water level.

    Args:
        strip: The reach.
        row: 0 or -1.

    Returns:
        The mesh; ``flow[:, 1]`` is zero.
    """
    count = strip.z.shape[1]
    first = np.arange(count - 1)
    tri = np.concatenate(
        [
            np.column_stack([first, first + 1, first + count + 1]),
            np.column_stack([first, first + count + 1, first + count]),
        ]
    )

    def twice(values: np.ndarray) -> np.ndarray:
        return np.concatenate([values[row], values[row]])

    top = np.repeat([0.0, 1.0], count)
    return Mesh(
        xy=twice(strip.xy),
        z=twice(strip.z),
        sec=twice(strip.sec),
        weight=twice(strip.weight),
        d=twice(strip.d),
        n=twice(strip.n),
        flow=np.column_stack([top, np.zeros_like(top)]),
        tri=tri,
    )
