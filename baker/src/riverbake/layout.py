"""Place every cross-section on the map at its true width.

Map coordinates in a HEC-RAS project can be placeholders, so they are checked against the river
stations and reach lengths; when they disagree badly the network is laid out from those instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geom import Path2D, right_of
from .model import Model, Reach

WIDTH_RATIO = (0.5, 2.0)  # accepted cut-line length / station extent
LENGTH_RATIO = (0.67, 1.5)  # accepted centerline distance / reach length


@dataclass
class Placed:
    """A cross-section located on the map."""

    chainage: float  # along the reach centerline [m]
    centre_station: float  # station at the centerline crossing [m]
    line: Path2D  # cut line, left to right
    crossing: float  # arclength of the centerline crossing on the cut line [m]

    def at_station(self, station: np.ndarray) -> np.ndarray:
        """Map positions of lateral stations; distances along the section are true."""
        return self.line.at(self.crossing + np.asarray(station) - self.centre_station)


@dataclass
class Layout:
    """Centerline path per reach and placement per section."""

    paths: list[Path2D]
    placed: list[Placed]
    synthetic: bool


def layout(model: Model) -> Layout:
    """Lay out the network from map coordinates, or from distances if those are unusable.

    Args:
        model: The model; notes are appended to it.

    Returns:
        The layout.
    """
    problem = _map_problem(model)
    if problem:
        model.notes.append(f"Map coordinates ignored ({problem}); reaches are drawn straight from reach lengths.")
        return _from_distances(model)
    return _from_map(model)


def _extent(station: np.ndarray) -> float:
    return float(station[-1] - station[0])


def _from_map(model: Model) -> Layout:
    placed: list[Placed | None] = [None] * len(model.sections)
    paths = []
    reversed_lines = 0
    for reach in model.reaches:
        path = Path2D(reach.centerline)
        paths.append(path)
        for i in reach.sections:
            section = model.sections[i]
            line = Path2D(section.cut_line)
            middle = line.length / 2
            hits = line.crossings(path)
            if hits:
                crossing, chainage = min(hits, key=lambda h: abs(h[0] - middle))
            else:
                crossing, chainage = middle, path.project(line.at(middle))
            fraction = crossing / line.length
            station = float(section.station[0] + fraction * _extent(section.station))
            downstream = path.tangent(chainage, window=line.length / 2)
            if float(line.tangent(crossing) @ right_of(downstream)) < 0.0:
                line = Path2D(line.points[::-1])
                crossing = line.length - crossing
                reversed_lines += 1
            placed[i] = Placed(chainage, station, line, crossing)
        chainages = [placed[i].chainage for i in reach.sections]  # type: ignore[union-attr]
        if np.any(np.diff(chainages) <= 0):
            model.notes.append(f"Reach {reach.name}: cross-sections are out of order along the centerline.")
    if reversed_lines:
        model.notes.append(f"{reversed_lines} cut lines run right to left and were flipped.")
    return Layout(paths, placed, synthetic=False)  # type: ignore[arg-type]


def _map_problem(model: Model) -> str:
    for reach in model.reaches:
        if len(np.unique(reach.centerline, axis=0)) < 2 or any(
            len(np.unique(model.sections[i].cut_line, axis=0)) < 2 for i in reach.sections
        ):
            return "a centerline or cut line has no length"
        path = Path2D(reach.centerline)
        widths = [
            Path2D(model.sections[i].cut_line).length / max(_extent(model.sections[i].station), 1e-9)
            for i in reach.sections
        ]
        ratio = float(np.median(widths))
        if not WIDTH_RATIO[0] <= ratio <= WIDTH_RATIO[1]:
            return f"cut lines are {ratio:.3g} times the section widths"
        stated = sum(model.sections[i].length_channel for i in reach.sections[:-1])
        if stated > 0:
            ends = [path.project(np.median(model.sections[i].cut_line, axis=0)) for i in reach.sections]
            ratio = (ends[-1] - ends[0]) / stated
            if not LENGTH_RATIO[0] <= ratio <= LENGTH_RATIO[1]:
                return f"centerline spacing is {ratio:.3g} times the reach lengths"
    return ""


def _from_distances(model: Model) -> Layout:
    sections = model.sections

    def length(reach: Reach) -> float:
        return sum(sections[i].length_channel for i in reach.sections[:-1])

    gap = 2.0 * float(np.median([_extent(s.station) for s in sections]))
    ends: dict[int, tuple[np.ndarray, float]] = {}  # reach -> (downstream end point, heading)
    pending = []
    for k, reach in enumerate(model.reaches):
        if not reach.ds_junction:
            offset = np.array([0.0, -4.0 * gap * len(ends)])
            ends[k] = (offset + np.array([length(reach), 0.0]), 0.0)
            pending.append(k)
    by_name = {j.name: j for j in model.junctions}
    while pending:
        k = pending.pop()
        reach = model.reaches[k]
        if not reach.us_junction:
            continue
        end, heading = ends[k]
        start = end - length(reach) * np.array([np.cos(heading), np.sin(heading)])
        upstream = [u for u in by_name[reach.us_junction].upstream if u not in ends]
        angles = np.linspace(0.6, -0.6, len(upstream)) if len(upstream) > 1 else [0.0]
        for u, angle in zip(upstream, angles, strict=False):
            bearing = heading - float(angle)
            ends[u] = (start - gap * np.array([np.cos(bearing), np.sin(bearing)]), bearing)
            pending.append(u)
    if len(ends) != len(model.reaches):
        raise ValueError("Cannot lay out the network: some reaches do not drain to an outlet.")

    placed: list[Placed | None] = [None] * len(sections)
    paths = []
    for k, reach in enumerate(model.reaches):
        end, heading = ends[k]
        direction = np.array([np.cos(heading), np.sin(heading)])
        total = max(length(reach), 1.0)
        start = end - total * direction
        path = Path2D(np.array([start, end]))
        paths.append(path)
        chainage = 0.0
        for i in reach.sections:
            section = sections[i]
            centre = 0.5 * (section.left_bank + section.right_bank)
            left = section.station[0] - centre
            right = section.station[-1] - centre
            origin = path.at(chainage)
            line = Path2D(np.array([origin + left * right_of(direction), origin + right * right_of(direction)]))
            placed[i] = Placed(chainage, centre, line, -left)
            chainage += section.length_channel
    return Layout(paths, placed, synthetic=True)  # type: ignore[arg-type]
