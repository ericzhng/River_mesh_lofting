"""Refine the channel between cross-sections into structured strips.

Every section is resampled to the same columns, matched zone by zone (left overbank, left half of the
channel, right half, right overbank), so that every surveyed point is a mesh vertex.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy.interpolate import PchipInterpolator

from .geom import Path2D, right_of
from .layout import Layout, Placed
from .model import Model, Section

MIN_GAP = 2.0e-4  # smallest plan spacing of adjacent columns [m]; keeps vertical walls triangulable
MAX_COLUMNS = 400
ZONES = 4


@dataclass
class Strip:
    """A structured piece of channel: rows run downstream, columns from left to right."""

    xy: np.ndarray  # (R, K, 2) map position
    z: np.ndarray  # (R, K) bed elevation
    sec: np.ndarray  # (R, K, 4) section indices feeding the water surface
    weight: np.ndarray  # (R, K, 4) their weights, summing to 1
    d: np.ndarray  # (R, K) lateral offset from the centerline [m]
    n: np.ndarray  # (R, K) Manning's n
    flow: np.ndarray  # (R, K, 2) unit downstream direction
    chainage: np.ndarray  # (R,)

    def rows(self, part: slice) -> Strip:
        """The strip restricted to some rows."""
        return Strip(**{f.name: getattr(self, f.name)[part] for f in fields(self)})

    def subdivided(self, max_step: float) -> Strip:
        """The same surface with rows added so that no row spacing exceeds ``max_step``."""
        gaps = np.linalg.norm(np.diff(self.xy, axis=0), axis=2).max(axis=1)
        counts = np.maximum(np.ceil(gaps / max_step).astype(int), 1)
        low = np.r_[np.repeat(np.arange(len(counts)), counts), len(counts)]
        t = np.r_[np.concatenate([np.arange(c) / c for c in counts]), 0.0]
        high = np.minimum(low + 1, len(counts))

        def blend(value: np.ndarray) -> np.ndarray:
            f = t.reshape((-1,) + (1,) * (value.ndim - 1))
            return np.asarray((1.0 - f) * value[low] + f * value[high])

        # Neighbouring rows may name different sections, so keep both pairs with their shares.
        f = t[:, None, None]
        sec = np.concatenate([self.sec[low][..., :2], self.sec[high][..., :2]], axis=2)
        weight = np.concatenate([(1.0 - f) * self.weight[low][..., :2], f * self.weight[high][..., :2]], axis=2)
        return Strip(
            blend(self.xy),
            blend(self.z),
            sec,
            weight,
            blend(self.d),
            blend(self.n),
            blend(self.flow),
            blend(self.chainage),
        )


def join(strips: list[Strip]) -> Strip:
    """Concatenate strips along the flow; a repeated row between neighbours is dropped."""
    parts = [strips[0]] + [s.rows(slice(1, None)) for s in strips[1:]]
    return Strip(**{f.name: np.concatenate([getattr(s, f.name) for s in parts]) for f in fields(Strip)})


@dataclass
class Columns:
    """One section resampled to the common columns."""

    station: np.ndarray
    z: np.ndarray
    xy: np.ndarray
    n: np.ndarray
    d: np.ndarray


def zones(section: Section) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a section at left bank, thalweg and right bank into four (station, elevation) polylines."""
    s, z = section.station.copy(), section.elevation.copy()

    def insert(at: float) -> None:
        nonlocal s, z
        if not np.any(np.abs(s - at) < 1e-9):
            k = int(np.searchsorted(s, at))
            z = np.insert(z, k, np.interp(at, section.station, section.elevation))
            s = np.insert(s, k, at)

    left = float(np.clip(section.left_bank, s[0], s[-1]))
    right = float(np.clip(section.right_bank, left, s[-1]))
    insert(left)
    insert(right)
    # At a vertical wall the bank is the foot of the wall.
    a = int(np.flatnonzero(s <= left + 1e-9)[-1])
    b = max(a, int(np.flatnonzero(s >= right - 1e-9)[0]))
    low = z[a : b + 1].min()
    lowest = np.flatnonzero(z[a : b + 1] <= low + 1e-6) + a
    middle = 0.5 * (s[lowest[0]] + s[lowest[-1]])
    if not np.any(np.abs(s - middle) < 1e-9):
        k = int(np.searchsorted(s, middle))
        z, s = np.insert(z, k, low), np.insert(s, k, middle)
        b += 1
    inside = np.flatnonzero(np.abs(s[a : b + 1] - middle) < 1e-9) + a
    m = int(inside[np.argmin(z[inside])]) if len(inside) else a
    cuts = [0, a, m, b, len(s) - 1]
    return [(s[i : j + 1], z[i : j + 1]) for i, j in zip(cuts[:-1], cuts[1:], strict=True)]


def column_counts(sections: list[Section], dn: float, coarsen: bool = False) -> tuple[list[int], float]:
    """Column intervals per zone, common to every section.

    Every surveyed point needs a column of its own. Where the points alone come close to ``MAX_COLUMNS`` or
    pass it, the limit rises to a quarter of it above what they need.

    Args:
        sections: All sections.
        dn: Target column spacing in the channel [m]; overbanks use twice this.
        coarsen: Whether to widen the spacing until the columns fit, instead of raising.

    Returns:
        Four interval counts (0 for a zone that is empty everywhere) and the spacing they were made with [m].

    Raises:
        ValueError: If the sections need more columns than the limit at ``dn`` and ``coarsen`` is off.
    """
    pieces = [[s for s, _ in zones(section)] for section in sections]

    def counts(spacing: float) -> list[int]:
        most = [0] * ZONES
        for section in pieces:
            for k, s in enumerate(section):
                if len(s) < 2:
                    continue
                step = spacing * (2.0 if k in (0, ZONES - 1) else 1.0)
                most[k] = max(most[k], len(s) - 1, int(np.ceil((s[-1] - s[0]) / step)), 1)
        return most

    limit = max(MAX_COLUMNS, sum(counts(np.inf)) + MAX_COLUMNS // 4)
    found = counts(dn)
    while coarsen and sum(found) > limit:
        dn *= 1.1
        found = counts(dn)
    if sum(found) > limit:
        raise ValueError(f"{sum(found)} columns needed; raise --dn (now {dn:g} m).")
    return found, dn


def _resample(s: np.ndarray, z: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """``count + 1`` points along the polyline that include every vertex of it."""
    if len(s) == 1:
        return np.full(count + 1, s[0]), np.full(count + 1, z[0])
    u = np.r_[0.0, np.cumsum(np.hypot(np.diff(s), np.diff(z)))]
    u /= max(u[-1], 1e-12)
    column = np.zeros(len(s), dtype=int)
    for i in range(1, len(s) - 1):
        column[i] = np.clip(round(u[i] * count), column[i - 1] + 1, count - (len(s) - 1 - i))
    column[-1] = count
    j = np.arange(count + 1)
    return np.interp(j, column, s), np.interp(j, column, z)


def columns(section: Section, placed: Placed, counts: list[int]) -> Columns:
    """Resample one section to the common columns."""
    stations, levels = [], []
    for (s, z), count in zip(zones(section), counts, strict=True):
        if count == 0:
            continue
        rs, rz = _resample(s, z, count)
        stations.append(rs[:-1])
        levels.append(rz[:-1])
        last = (rs[-1:], rz[-1:])
    station = np.concatenate([*stations, last[0]])
    z = np.concatenate([*levels, last[1]])
    spread = station.copy()
    for j in range(1, len(spread)):
        spread[j] = max(spread[j], spread[j - 1] + MIN_GAP)
    xy = placed.at_station(spread)
    mid = 0.5 * (station + np.r_[station[1:], station[-1]])
    return Columns(station, z, xy, section.roughness(mid), station - placed.centre_station)


def _rows(chainage: tuple[float, float], pair: tuple[Columns, Columns], ds: float) -> int:
    """Rows from one section to the next so that they are at most ``ds`` apart [m]."""
    a, b = pair
    distance = max(chainage[1] - chainage[0], float(np.linalg.norm(b.xy.mean(0) - a.xy.mean(0))))
    return max(1, int(np.ceil(distance / ds))) + 1


def vertex_count(model: Model, placement: Layout, cols: list[Columns], ds: float) -> int:
    """Vertices that ``loft_reaches`` would make from these columns, without making them."""
    total = 0
    for reach in model.reaches:
        rows = 1
        for i, j in zip(reach.sections[:-1], reach.sections[1:], strict=True):
            chainage = (placement.placed[i].chainage, placement.placed[j].chainage)
            rows += _rows(chainage, (cols[i], cols[j]), ds) - 1
        total += rows * len(cols[reach.sections[0]].station)
    return total


def interval(
    path: Path2D,
    chainage: tuple[float, float],
    pair: tuple[Columns, Columns],
    indices: tuple[int, int],
    ds: float,
    window: float,
    z_rows: np.ndarray | None = None,
    straight: bool = False,
    step: float | None = None,
) -> Strip:
    """Loft between two resampled sections.

    Args:
        path: Centerline the interval follows.
        chainage: Arclength of the two sections on ``path``.
        pair: The two sections.
        indices: Their section indices.
        ds: Target row spacing [m].
        window: Tangent smoothing half-length [m].
        z_rows: Bed elevations for every row, replacing linear interpolation.
        straight: Join the two sections by straight lines instead of following the centerline.
        step: Fraction of the interval at which the water level jumps from the first section to the second
            (at an inline structure); by default it varies linearly.

    Returns:
        Rows from the first section to the second inclusive.
    """
    a, b = pair
    c0, c1 = chainage
    rows = _rows(chainage, pair, ds)
    tau = np.linspace(0.0, 1.0, rows)[:, None]
    c = c0 + tau[:, 0] * (c1 - c0)
    tangent = path.tangent(c, window)
    if straight:
        xy = (1 - tau[..., None]) * a.xy + tau[..., None] * b.xy
    else:
        local = []
        for cols, at in ((a, c0), (b, c1)):
            t = path.tangent(at, window)
            r = cols.xy - path.at(at)
            local.append(np.stack([r @ t, r @ right_of(t)], axis=1))
        offset = (1 - tau[..., None]) * local[0] + tau[..., None] * local[1]
        xy = (
            path.at(c)[:, None, :]
            + offset[..., :1] * tangent[:, None, :]
            + offset[..., 1:] * right_of(tangent)[:, None, :]
        )
    k = len(a.station)
    sec = np.broadcast_to(np.array([indices[0], indices[1], indices[0], indices[1]]), (rows, k, 4)).copy()
    zero = np.zeros_like(tau)
    share = tau if step is None else (tau >= step).astype(float)
    weight = np.broadcast_to(np.stack([1 - share, share, zero, zero], axis=-1), (rows, k, 4)).copy()
    return Strip(
        xy=xy,
        z=z_rows if z_rows is not None else (1 - tau) * a.z + tau * b.z,
        sec=sec,
        weight=weight,
        d=(1 - tau) * a.d + tau * b.d,
        n=np.where(tau < 0.5, a.n, b.n),
        flow=np.broadcast_to(tangent[:, None, :], (rows, k, 2)).copy(),
        chainage=c,
    )


def folded(strip: Strip) -> bool:
    """Whether any cell of the strip turns inside out in plan view."""
    p = strip.xy
    a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]

    def area(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.asarray(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])

    # Rows run downstream and columns run to the right, so both triangles of a sound cell have negative area.
    return bool(np.any(area(c - a, b - a) > 1e-3) or np.any(area(b - d, c - d) > 1e-3))


def loft_reaches(
    model: Model, placement: Layout, cols: list[Columns], ds: float, window: float, interp: str
) -> list[Strip]:
    """One strip per reach, from its first section to its last.

    Args:
        model: The model; notes are appended to it.
        placement: Where the sections are.
        cols: Every section resampled to the common columns.
        ds: Target row spacing [m].
        window: Tangent smoothing half-length [m].
        interp: ``"linear"`` or ``"pchip"`` for the bed elevation along the reach.

    Returns:
        Strips in ``model.reaches`` order.
    """
    strips = []
    for reach, path in zip(model.reaches, placement.paths, strict=True):
        chain = np.array([placement.placed[i].chainage for i in reach.sections])
        curve = None
        if interp == "pchip" and len(chain) > 2 and np.all(np.diff(chain) > 0):
            curve = PchipInterpolator(chain, np.stack([cols[i].z for i in reach.sections]), axis=0)
        parts = []
        straightened = still_folded = 0
        for k, (i, j) in enumerate(zip(reach.sections[:-1], reach.sections[1:], strict=True)):
            ends = (chain[k], chain[k + 1])
            args = (path, ends, (cols[i], cols[j]), (i, j), ds, window)
            spacing = max(ends[1] - ends[0], 1e-9)
            step = next(
                (float(np.clip(t.distance / spacing, 0, 1)) for t in model.structures if t.after_section == i), None
            )
            part = interval(*args, step=step)
            if curve is not None:
                part.z = curve(part.chainage)
            if folded(part):
                part = interval(*args, z_rows=part.z, straight=True, step=step)
                straightened += 1
                still_folded += folded(part)
            parts.append(part)
        if straightened:
            model.notes.append(f"Reach {reach.name}: {straightened} intervals on tight bends use straight lines.")
        if still_folded:
            model.notes.append(f"Reach {reach.name}: {still_folded} intervals still fold; cut lines may cross.")
        if not parts:
            raise ValueError(f"Reach {reach.name} needs at least two cross-sections.")
        strips.append(join(parts))
    return strips
