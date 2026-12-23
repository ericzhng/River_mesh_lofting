"""Solid shapes of inline structures and bridges: embankment, decks, piers, culvert barrels and gate leaves.

Shapes are drawn in the face of the structure, as (station, elevation) polygons, and extruded along the flow.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from .layout import Placed
from .model import Culvert, Gate, Section, Structure

FOOTING = 0.3  # solids reach this far below the bed, so no gap shows under them [m]
WALL = 0.15  # culvert wall thickness [m]
LEAF = 0.25  # gate leaf thickness [m]
STEP = 5.0  # longest straight edge across the channel, so that it follows a bent cut line [m]
RADIAL, OVERFLOW = 1, 3  # HEC-RAS gate types; others are drawn as lifting leaves


@dataclass
class Leaf:
    """A moving gate leaf, drawn closed."""

    triangles: np.ndarray  # (N, 3, 3) east, north, elevation
    sign: int  # it moves up (+1) or down (-1) as the gate opens
    opening: np.ndarray  # (n_times,) [m]


@dataclass
class Solids:
    """Everything of one structure."""

    triangles: np.ndarray  # (N, 3, 3) the fixed parts
    leaves: list[Leaf]


@dataclass
class Face:
    """The vertical plane of a structure between its two neighbouring sections."""

    sections: tuple[Section, Section]
    placed: tuple[Placed, Placed]

    @property
    def spacing(self) -> float:
        return max(self.placed[1].chainage - self.placed[0].chainage, 1e-9)

    def _other(self, station: np.ndarray) -> np.ndarray:
        """The same places as stations of the downstream section."""
        return np.asarray(station - self.placed[0].centre_station + self.placed[1].centre_station)

    def bed(self, station: np.ndarray, distance: float) -> np.ndarray:
        """Bed elevation at stations of the upstream section, a distance downstream of it."""
        t = float(np.clip(distance / self.spacing, 0.0, 1.0))
        a, b = self.sections
        here = _inside(station, a)
        there = _inside(self._other(station), b)
        return np.asarray((1.0 - t) * here + t * there)

    def world(self, points: np.ndarray) -> np.ndarray:
        """(station, elevation, distance) to (east, north, elevation)."""
        station, z, distance = points[..., 0], points[..., 1], points[..., 2]
        t = (distance / self.spacing)[..., None]
        a, b = self.placed
        plan = (1.0 - t) * a.at_station(station) + t * b.at_station(self._other(station))
        return np.concatenate([plan, z[..., None]], axis=-1)

    def extrude(self, shape: BaseGeometry, d0: float, d1: float, shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        """Solid between two planes; the downstream end may be shifted in (station, elevation)."""
        found: list[np.ndarray] = []
        offset = np.array([shift[0], shift[1], 0.0])
        for part in shapely.get_parts(shape):
            if part.geom_type != "Polygon" or part.area < 1e-6:
                continue
            part = shapely.segmentize(part, STEP)
            for triangle in shapely.get_parts(shapely.constrained_delaunay_triangles(part)):
                corners = shapely.get_coordinates(triangle)[:3]
                for d, move in ((d0, 0.0), (d1, 1.0)):
                    found.append(np.column_stack([corners, np.full(3, d)]) + move * offset)
            for ring in [part.exterior, *part.interiors]:
                xy = shapely.get_coordinates(ring)
                for p, q in zip(xy[:-1], xy[1:], strict=True):
                    near = np.array([[*p, d0], [*q, d0]])
                    far = np.array([[*p, d1], [*q, d1]]) + offset
                    found.append(np.array([near[0], near[1], far[1]]))
                    found.append(np.array([near[0], far[1], far[0]]))
        if not found:
            return np.zeros((0, 3, 3))
        return self.world(np.array(found))


def _inside(station: np.ndarray, section: Section) -> np.ndarray:
    """Bed elevation of a section; at a vertical end wall, its foot rather than its top."""
    nudged = np.clip(station, section.station[0] + 1e-3, section.station[-1] - 1e-3)
    return np.asarray(np.interp(nudged, section.station, section.elevation))


def _between(station: np.ndarray, low: np.ndarray, high: np.ndarray) -> BaseGeometry:
    """Area between two elevation profiles; where they cross, nothing."""
    high = np.maximum(high, low)
    ring = np.concatenate([np.column_stack([station, low]), np.column_stack([station, high])[::-1]])
    return shapely.make_valid(shapely.Polygon(ring))


def _stations(structure_station: np.ndarray, section: Section) -> np.ndarray:
    """Every place where a profile or the bed below it bends, between the ends of the section.

    HEC-RAS profiles may run far past the section, to stations that only mean "on to the end".
    """
    low = max(float(structure_station.min()), float(section.station[0]))
    high = max(low, min(float(structure_station.max()), float(section.station[-1])))
    inside = section.station[(section.station > low) & (section.station < high)]
    # Vertical walls in a section share a station; keep both sides of them.
    edges = np.concatenate([inside - 1e-3, inside + 1e-3])
    return np.unique(np.clip(np.concatenate([structure_station, edges]), low, high))


def downstream_face(
    structure: Structure, sections: tuple[Section, Section], placed: tuple[Placed, Placed]
) -> tuple[np.ndarray, np.ndarray]:
    """Where water leaves a structure: its downstream face, or the barrel outlets if it only has culverts.

    Returns:
        (2, 2) east and north of the ends of that line, and (2,) the unit direction of flow there.
    """
    face = Face(sections, placed)
    first = sections[0]
    low = max(float(structure.station.min()), float(first.station[0]))
    high = min(float(structure.station.max()), float(first.station[-1]))
    if structure.culverts and not structure.gates:
        outlets = [(ds, culvert.span) for culvert in structure.culverts for _, ds in culvert.stations]
        low = min(station - 0.5 * span for station, span in outlets)
        high = max(station + 0.5 * span for station, span in outlets)
    end = structure.distance + structure.width
    stations = np.array([low, high, 0.5 * (low + high), 0.5 * (low + high)])
    points = face.world(np.column_stack([stations, np.zeros(4), [end, end, end, end + 1.0]]))[:, :2]
    onward = points[3] - points[2]
    return points[:2], onward / max(float(np.linalg.norm(onward)), 1e-9)


def opening_shape(culvert: Culvert, station: float, invert: float) -> BaseGeometry:
    """Cross-section of one barrel. Arches are drawn as half an ellipse on upright sides."""
    half, rise = 0.5 * culvert.span, culvert.rise

    def ellipse(centre: float, height: float) -> BaseGeometry:
        angle = np.linspace(0.0, 2.0 * np.pi, 49)[:-1]
        return shapely.Polygon(np.column_stack([station + half * np.cos(angle), centre + height * np.sin(angle)]))

    if culvert.shape == 1:  # circle
        half = 0.5 * rise
        return ellipse(invert + half, half)
    if culvert.shape in (3, 4):  # pipe arch, ellipse
        return ellipse(invert + 0.5 * rise, 0.5 * rise)
    if culvert.shape == 2:  # box
        return shapely.box(station - half, invert, station + half, invert + rise)
    if culvert.shape == 8:  # semi-circle
        return ellipse(invert, rise).intersection(shapely.box(station - half, invert, station + half, invert + rise))
    springing = invert + 0.5 * rise
    crown = ellipse(springing, 0.5 * rise).intersection(
        shapely.box(station - half, springing, station + half, invert + rise)
    )
    return shapely.union(shapely.box(station - half, invert, station + half, springing), crown)


def _gate_slot(gate: Gate, station: float, top: float) -> BaseGeometry:
    return shapely.box(station - 0.5 * gate.width, gate.invert, station + 0.5 * gate.width, top)


def _leaf(face: Face, gate: Gate, station: float, distance: float) -> np.ndarray:
    plate = shapely.box(station - 0.5 * gate.width, gate.invert, station + 0.5 * gate.width, gate.invert + gate.height)
    if gate.method != RADIAL:
        return face.extrude(plate, distance - 0.5 * LEAF, distance + 0.5 * LEAF)
    # A radial gate bulges upstream: thin strips set along an arc.
    edges = np.linspace(0.0, 1.0, 11)
    bulge = 0.25 * gate.height * np.sin(np.pi * edges)
    pieces = []
    for k in range(len(edges) - 1):
        strip = shapely.box(
            station - 0.5 * gate.width,
            gate.invert + edges[k] * gate.height,
            station + 0.5 * gate.width,
            gate.invert + edges[k + 1] * gate.height,
        )
        d = distance - 0.5 * (bulge[k] + bulge[k + 1])
        pieces.append(face.extrude(strip, d - 0.5 * LEAF, d + 0.5 * LEAF))
    return np.concatenate(pieces)


def _inline(face: Face, structure: Structure) -> Solids:
    d0 = structure.distance
    d1 = d0 + max(structure.width, 0.5)
    station = _stations(structure.station, face.sections[0])
    bed = np.minimum(face.bed(station, d0), face.bed(station, d1))
    top = np.maximum(np.interp(station, structure.station, structure.elevation), bed)
    wall = _between(station, bed - FOOTING, top)

    barrels = []
    leaves = []
    openings = []
    for culvert in structure.culverts:
        start, length = culvert.us_distance, max(culvert.length, d1 - d0)
        if start > d0 or start + length < d1:  # the barrel has to pass through the embankment
            start = 0.5 * (d0 + d1 - length)
        for us_station, ds_station in culvert.stations:
            hole = opening_shape(culvert, us_station, culvert.us_invert)
            openings.append(hole)
            tube = hole.buffer(WALL, join_style="mitre").difference(hole)
            shift = (ds_station - us_station, culvert.ds_invert - culvert.us_invert)
            barrels.append(face.extrude(tube, start, start + length, shift))
    for gate in structure.gates:
        for at in gate.stations:
            openings.append(_gate_slot(gate, at, float(top.max()) + 1.0))
            leaf = _leaf(face, gate, at, 0.5 * (d0 + d1))
            leaves.append(Leaf(leaf, -1 if gate.method == OVERFLOW else 1, gate.opening))
    if openings:
        wall = wall.difference(shapely.union_all(openings))
    return Solids(np.concatenate([face.extrude(wall, d0, d1), *barrels]), leaves)


def _bridge(face: Face, structure: Structure) -> Solids:
    d0 = structure.distance
    d1 = d0 + max(structure.width, 0.5)
    ends = face.sections[0].station[[0, -1]]
    station = np.unique(np.clip(np.concatenate([structure.station, structure.low_station]), *ends))
    top = np.interp(station, structure.station, structure.elevation)
    low = np.interp(station, structure.low_station, structure.low_elevation)
    solids = [face.extrude(_between(station, low, np.maximum(top, low + 0.1)), d0, d1)]
    for pier in structure.piers:
        width, elevation = pier.profile[:, 0], pier.profile[:, 1]
        bed = float(min(face.bed(np.array(pier.station), d0), face.bed(np.array(pier.station), d1)))
        under = float(np.interp(pier.station, structure.low_station, structure.low_elevation))
        # Carry the lowest width down to the bed, then keep what is between bed and deck.
        z = np.r_[min(bed - FOOTING, elevation[0]), elevation]
        half = 0.5 * np.r_[width[0], width]
        ring = np.concatenate(
            [np.column_stack([pier.station - half, z]), np.column_stack([pier.station + half, z])[::-1]]
        )
        span = shapely.box(pier.station - half.max(), bed - FOOTING, pier.station + half.max(), under)
        solids.append(face.extrude(shapely.make_valid(shapely.Polygon(ring)).intersection(span), d0, d1))
    return Solids(np.concatenate(solids), [])


def build(structure: Structure, sections: tuple[Section, Section], placed: tuple[Placed, Placed]) -> Solids:
    """The solids of a structure between two sections.

    Args:
        structure: The structure.
        sections: Sections just upstream and just downstream of it.
        placed: Where those sections are.

    Returns:
        Its triangles.
    """
    face = Face(sections, placed)
    return _bridge(face, structure) if structure.kind == "bridge" else _inline(face, structure)
