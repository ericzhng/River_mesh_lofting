"""Surfaces around junctions, where HEC-RAS 1D has no geometry.

Each incoming reach is extended along a smooth curve to the first section downstream. Where the
channels overlap the bed takes the lowest of them, so all stay open. This patch is an estimate.
"""

from __future__ import annotations

from itertools import chain

import numpy as np
import shapely
from scipy.spatial import Delaunay, cKDTree

from .geom import Path2D
from .layout import Layout
from .loft import Columns, Strip, folded, interval
from .mesh import Mesh, drop_upright, strip_triangles
from .model import Junction, Model

KEY = 5.0e-5  # points closer than this in plan are the same point [m]


def footprint(strips: list[Strip]) -> shapely.Geometry:
    """Plan area covered by strips."""
    cells = []
    for strip in strips:
        for r in range(len(strip.z) - 1):
            cells.append(shapely.Polygon(np.concatenate([strip.xy[r], strip.xy[r + 1][::-1]])))
    return shapely.union_all(shapely.make_valid(cells))


def bezier(start: np.ndarray, d0: np.ndarray, end: np.ndarray, d1: np.ndarray) -> Path2D:
    """Smooth path between two points with given directions."""
    reach = np.linalg.norm(end - start) / 3.0
    p = np.stack([start, start + reach * d0, end - reach * d1, end])
    t = np.linspace(0.0, 1.0, 64)[:, None]
    return Path2D((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3])


def connectors(
    model: Model, placement: Layout, cols: list[Columns], junction: Junction, ds: float, window: float
) -> dict[tuple[int, int], Strip]:
    """Lofted links from each upstream reach to each downstream reach of a junction."""
    found = {}
    for u in junction.upstream:
        i = model.reaches[u].sections[-1]
        for v in junction.downstream:
            j = model.reaches[v].sections[0]
            path_u, path_v = placement.paths[u], placement.paths[v]
            c_u, c_v = placement.placed[i].chainage, placement.placed[j].chainage
            start, end = path_u.at(c_u), path_v.at(c_v)
            if np.linalg.norm(end - start) < 1.0:
                continue
            path = bezier(start, path_u.tangent(c_u, window), end, path_v.tangent(c_v, window))
            args = (path, (0.0, path.length), (cols[i], cols[j]), (i, j), ds, window)
            strip = interval(*args)
            if folded(strip):
                strip = interval(*args, straight=True)
            found[u, v] = strip
    return found


def split(
    model: Model,
    placement: Layout,
    cols: list[Columns],
    junction: Junction,
    strips: list[Strip],
) -> tuple[list[Strip], list[Strip]]:
    """Cut the rows near a junction off each adjoining reach.

    Args:
        model: The model.
        placement: Where the sections are.
        cols: Resampled sections.
        junction: The junction.
        strips: Reach strips; the adjoining ones are shortened in place.

    Returns:
        The removed pieces, and for each the single row it shares with its reach.
    """
    ends = [(u, -1) for u in junction.upstream] + [(v, 0) for v in junction.downstream]
    sections = [model.reaches[k].sections[end] for k, end in ends]
    centre = np.mean(
        [placement.paths[k].at(placement.placed[i].chainage) for (k, _), i in zip(ends, sections, strict=True)], axis=0
    )
    radius = max(float(np.linalg.norm(cols[i].xy[-1] - cols[i].xy[0])) for i in sections)
    removed, shared = [], []
    for k, end in ends:
        strip = strips[k]
        near = np.linalg.norm(placement.paths[k].at(strip.chainage) - centre, axis=1) < radius
        order = near[::-1] if end == -1 else near
        count = int(np.argmin(order)) if not order.all() else len(order)
        count = min(max(count, 1), len(order) // 2)
        if end == -1:
            cut = len(near) - 1 - count
            removed.append(strip.rows(slice(cut, None)))
            shared.append(strip.rows(slice(cut, cut + 1)))
            strips[k] = strip.rows(slice(None, cut + 1))
        else:
            removed.append(strip.rows(slice(None, count + 1)))
            shared.append(strip.rows(slice(count, count + 1)))
            strips[k] = strip.rows(slice(count, None))
    return removed, shared


def _covering(strip: Strip, points: np.ndarray, tree: cKDTree) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Interpolate a strip at plan points; where its cells overlap, the lowest bed wins."""
    rows, k = strip.z.shape
    tri = strip_triangles(rows, k)
    data = {
        "z": strip.z.ravel(),
        "d": strip.d.ravel(),
        "n": strip.n.ravel(),
        "flow": strip.flow.reshape(-1, 2),
        "sec": strip.sec.reshape(-1, 4),
        "weight": strip.weight.reshape(-1, 4),
    }
    xy = strip.xy.reshape(-1, 2)
    a, b, c = (xy[tri[:, k]] for k in range(3))
    centres = (a + b + c) / 3.0
    radii = np.linalg.norm(np.stack([a, b, c], axis=1) - centres[:, None], axis=2).max(axis=1)

    # Every (triangle, nearby point) pair, then the barycentric coordinates of all pairs at once.
    near = tree.query_ball_point(centres, radii + 1e-6)
    counts = np.array([len(found) for found in near])
    t = np.repeat(np.arange(len(tri)), counts)
    p = np.fromiter(chain.from_iterable(near), dtype=np.int64, count=int(counts.sum()))
    u, v, q = (b - a)[t], (c - a)[t], points[p] - a[t]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    solid = np.abs(det) >= 1e-12
    t, p, u, v, q, det = t[solid], p[solid], u[solid], v[solid], q[solid], det[solid]
    s = (q[:, 0] * v[:, 1] - q[:, 1] * v[:, 0]) / det
    w = (u[:, 0] * q[:, 1] - u[:, 1] * q[:, 0]) / det
    bary = np.column_stack([1.0 - s - w, s, w])
    inside = (bary >= -1e-6).all(axis=1)
    t, p, bary = t[inside], p[inside], bary[inside]
    level = (bary * data["z"][tri[t]]).sum(axis=1)

    # One triangle per point: the lowest bed, and the first such triangle where several are level.
    order = np.lexsort((t, level, p))
    first = order[np.r_[True, p[order][1:] != p[order][:-1]]] if len(order) else order
    ids, weights, corners = p[first], bary[first], tri[t[first]]

    out = {name: np.zeros((len(points),) + value.shape[1:], value.dtype) for name, value in data.items()}
    out["z"] = np.full(len(points), np.inf)
    out["z"][ids] = level[first]
    for name in ("d", "n", "flow"):
        out[name][ids] = np.einsum("ij,ij...->i...", weights, data[name][corners])
    # Section indices cannot be interpolated: take them, with their weights, from the nearest corner.
    corner = corners[np.arange(len(ids)), np.argmax(weights, axis=1)]
    out["sec"][ids] = data["sec"][corner]
    out["weight"][ids] = data["weight"][corner]
    return np.isfinite(out["z"]), out


def _keys(points: np.ndarray) -> list[tuple[int, int]]:
    return [tuple(p) for p in np.round(points / KEY).astype(np.int64).tolist()]  # type: ignore[misc]


def patch(model: Model, strips: list[Strip], shared: list[Strip], row_step: float) -> Mesh:
    """Merge overlapping strips into one surface.

    Args:
        model: The model; a note is added if the patch does not meet a reach exactly.
        strips: Removed reach pieces and connectors.
        shared: Single rows shared with the reach meshes, which the patch reproduces exactly.
        row_step: Largest row spacing to triangulate [m]. Rows much farther apart than the columns let
            triangles cut across the banks and leave steps along them.

    Returns:
        The junction surface.
    """
    strips = [s.subdivided(row_step) for s in strips]
    area = footprint(strips)
    outline = shapely.get_coordinates(shapely.boundary(area))
    candidates = np.concatenate([s.xy.reshape(-1, 2) for s in strips] + [outline])
    unique: dict[tuple[int, int], int] = {}
    for i, key in enumerate(_keys(candidates)):
        unique.setdefault(key, i)
    points = candidates[list(unique.values())]
    origin = points.mean(axis=0)
    tri = Delaunay(points - origin).simplices
    centres = points[tri].mean(axis=1)
    grown = area.buffer(1e-6)
    shapely.prepare(grown)
    tri = drop_upright(points - origin, tri[shapely.contains_xy(grown, centres[:, 0], centres[:, 1])])

    tree = cKDTree(points)
    covered, values, distance = [], [], []
    for strip in strips:
        hit, out = _covering(strip, points, tree)
        covered.append(hit)
        values.append(out)
        edge = shapely.boundary(footprint([strip]))
        distance.append(np.where(hit, shapely.distance(shapely.points(points), edge), 0.0))
    hits = np.array(covered)
    level = np.array([v["z"] for v in values])
    best = np.argmin(level, axis=0)
    column = np.arange(len(points))
    pick = {name: np.array([v[name] for v in values])[best, column] for name in ("z", "d", "n", "sec", "weight")}

    blend = np.array(distance)
    lonely = blend.sum(axis=0) < 1e-9
    blend[best[lonely], column[lonely]] = 1.0
    top = np.argsort(-blend, axis=0)[:2]
    if len(top) == 1:
        top = np.concatenate([top, top])
    share = blend[top, column] * hits[top, column].clip(0, 1)
    share[0, share.sum(axis=0) < 1e-12] = 1.0
    share /= share.sum(axis=0)
    sections = np.array([v["sec"] for v in values])
    weights = np.array([v["weight"] for v in values])
    sec = np.concatenate([sections[top[0], column, :2], sections[top[1], column, :2]], axis=1)
    weight = np.concatenate(
        [weights[top[0], column, :2] * share[0][:, None], weights[top[1], column, :2] * share[1][:, None]], axis=1
    )
    flows = np.array([v["flow"] for v in values])
    flow = flows[top[0], column] * share[0][:, None] + flows[top[1], column] * share[1][:, None]

    # Points that rounding left outside every strip take the nearest strip vertex.
    missing = ~hits.any(axis=0)
    if missing.any():
        source = {
            name: np.concatenate([getattr(s, name).reshape((-1,) + getattr(s, name).shape[2:]) for s in strips])
            for name in ("xy", "z", "d", "n", "sec", "weight", "flow")
        }
        _, near = cKDTree(source["xy"]).query(points[missing])
        for name in ("z", "d", "n"):
            pick[name][missing] = source[name][near]
        sec[missing], weight[missing], flow[missing] = source["sec"][near], source["weight"][near], source["flow"][near]

    index = {key: i for i, key in enumerate(_keys(points))}
    edges = {frozenset(e) for t in tri.tolist() for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    open_edges = 0
    for row in shared:
        ids = [index[key] for key in _keys(row.xy[0])]
        for j, i in enumerate(ids):
            pick["z"][i], pick["d"][i], pick["n"][i] = row.z[0, j], row.d[0, j], row.n[0, j]
            sec[i], weight[i], flow[i] = row.sec[0, j], row.weight[0, j], row.flow[0, j]
        open_edges += sum(a != b and frozenset((a, b)) not in edges for a, b in zip(ids[:-1], ids[1:], strict=True))
    if open_edges:
        model.notes.append(f"Junction patch: {open_edges} edges do not meet the reach mesh exactly.")
    flow /= np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-9)
    weight /= weight.sum(axis=1, keepdims=True)
    return Mesh(
        xy=points,
        z=pick["z"],
        sec=sec,
        weight=weight,
        d=pick["d"],
        n=pick["n"],
        flow=flow,
        tri=tri,
    )
