"""Small plan-view geometry helpers."""

from __future__ import annotations

import numpy as np


class Path2D:
    """A polyline addressed by arclength; extends straight beyond both ends."""

    def __init__(self, points: np.ndarray) -> None:
        points = np.asarray(points, dtype=float)
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]
        self.points = points[keep]
        if len(self.points) < 2:
            raise ValueError("A path needs at least two distinct points.")
        steps = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.s = np.r_[0.0, np.cumsum(steps)]
        self.length = float(self.s[-1])

    def at(self, s: np.ndarray | float) -> np.ndarray:
        """Positions at arclength ``s``; shape ``s.shape + (2,)``."""
        s = np.asarray(s, dtype=float)
        k = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.s) - 2)
        t = (s - self.s[k]) / (self.s[k + 1] - self.s[k])
        return np.asarray(self.points[k] + t[..., None] * (self.points[k + 1] - self.points[k]))

    def tangent(self, s: np.ndarray | float, window: float = 0.0) -> np.ndarray:
        """Unit downstream direction at ``s``, averaged over ``2 * window`` to smooth polyline corners."""
        s = np.asarray(s, dtype=float)
        h = max(window, 1e-6 * self.length)
        d = self.at(s + h) - self.at(s - h)
        return np.asarray(d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12))

    def project(self, point: np.ndarray) -> float:
        """Arclength of the point on the path closest to ``point``."""
        a = self.points[:-1]
        d = np.diff(self.points, axis=0)
        t = np.clip(((point - a) * d).sum(1) / (d * d).sum(1), 0.0, 1.0)
        k = int(np.argmin(np.linalg.norm(a + t[:, None] * d - point, axis=1)))
        return float(self.s[k] + t[k] * (self.s[k + 1] - self.s[k]))

    def crossings(self, other: Path2D) -> list[tuple[float, float]]:
        """(arclength on self, arclength on other) of every intersection of the two polylines."""
        found = []
        for i in range(len(self.points) - 1):
            p, r = self.points[i], self.points[i + 1] - self.points[i]
            q = other.points[:-1]
            s = np.diff(other.points, axis=0)
            denom = r[0] * s[:, 1] - r[1] * s[:, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((q - p)[:, 0] * s[:, 1] - (q - p)[:, 1] * s[:, 0]) / denom
                u = ((q - p)[:, 0] * r[1] - (q - p)[:, 1] * r[0]) / denom
            eps = 1e-9
            hit = (np.abs(denom) > 1e-12) & (t >= -eps) & (t <= 1 + eps) & (u >= -eps) & (u <= 1 + eps)
            for k in np.flatnonzero(hit):
                found.append(
                    (
                        float(self.s[i] + t[k] * (self.s[i + 1] - self.s[i])),
                        float(other.s[k] + u[k] * (other.s[k + 1] - other.s[k])),
                    )
                )
        return found


def right_of(tangent: np.ndarray) -> np.ndarray:
    """Unit vector to the right of a downstream direction (east, north coordinates)."""
    return np.stack([tangent[..., 1], -tangent[..., 0]], axis=-1)
