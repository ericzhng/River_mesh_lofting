"""Triangle meshes built from strips."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .loft import Strip


@dataclass
class Mesh:
    """An indexed triangle mesh with the attributes the water shader needs."""

    xy: np.ndarray  # (N, 2)
    z: np.ndarray  # (N,)
    sec: np.ndarray  # (N, 4)
    weight: np.ndarray  # (N, 4)
    d: np.ndarray  # (N,)
    n: np.ndarray  # (N,)
    flow: np.ndarray  # (N, 2)
    tri: np.ndarray  # (M, 3)

    @property
    def points(self) -> np.ndarray:
        """(N, 3) east, north, elevation."""
        return np.column_stack([self.xy, self.z])

    def normals(self) -> np.ndarray:
        """Area-weighted vertex normals in (east, north, up), always pointing up."""
        p = self.points
        face = np.cross(p[self.tri[:, 1]] - p[self.tri[:, 0]], p[self.tri[:, 2]] - p[self.tri[:, 0]])
        face[face[:, 2] < 0] *= -1.0
        normal = np.zeros_like(p)
        for corner in range(3):
            np.add.at(normal, self.tri[:, corner], face)
        length = np.linalg.norm(normal, axis=1, keepdims=True)
        normal = np.where(length > 1e-12, normal / np.maximum(length, 1e-12), [0.0, 0.0, 1.0])
        return np.asarray(normal)


def drop_degenerate(points: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Triangles with non-zero area."""
    a, b, c = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
    return np.asarray(tri[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-8])


def drop_upright(xy: np.ndarray, tri: np.ndarray, thinnest: float = 0.0) -> np.ndarray:
    """Triangles that cover some plan area.

    A triangulation of plan points can join three points of one straight row; at different elevations
    that stands up as a curtain across the channel. Triangles narrower than ``thinnest`` [m] in plan go too,
    for points that lie on a straight line only to within rounding.
    """
    a, b, c = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]
    u, v = b - a, c - a
    twice = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    longest = np.max([np.linalg.norm(side, axis=1) for side in (u, v, c - b)], axis=0)
    return np.asarray(tri[(twice > 1e-6) & (twice > thinnest * longest)])


def strip_triangles(rows: int, cols: int) -> np.ndarray:
    """Two triangles per cell of an ``rows`` x ``cols`` vertex grid."""
    i = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    return np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])


def from_strip(strip: Strip) -> Mesh:
    """Triangulate one strip."""
    rows, cols = strip.z.shape
    xy, z = strip.xy.reshape(-1, 2), strip.z.ravel()
    return Mesh(
        xy=xy,
        z=z,
        sec=strip.sec.reshape(-1, 4),
        weight=strip.weight.reshape(-1, 4),
        d=strip.d.ravel(),
        n=strip.n.ravel(),
        flow=strip.flow.reshape(-1, 2),
        tri=drop_degenerate(np.column_stack([xy, z]), strip_triangles(rows, cols)),
    )


def merge(meshes: list[Mesh]) -> Mesh:
    """Concatenate meshes into one."""
    offsets = np.cumsum([0] + [len(m.z) for m in meshes[:-1]])
    return Mesh(
        **{
            name: np.concatenate([getattr(m, name) for m in meshes])
            for name in ("xy", "z", "sec", "weight", "d", "n", "flow")
        },
        tri=np.concatenate([m.tri + o for m, o in zip(meshes, offsets, strict=True)]),
    )
