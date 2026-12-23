"""Plain data describing a river model (1D and 2D) and its results. All lengths are metres, all flows m³/s."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Section:
    """One cross-section, ordered from left bank to right bank looking downstream."""

    river: str
    reach: str
    rs: str
    station: np.ndarray  # (k,) lateral station, non-decreasing [m]
    elevation: np.ndarray  # (k,) bed elevation [m]
    manning_station: np.ndarray  # (j,) station where each roughness value starts [m]
    manning_n: np.ndarray  # (j,)
    left_bank: float
    right_bank: float
    length_channel: float  # channel distance to the next section downstream [m]
    cut_line: np.ndarray  # (p, 2) map coordinates, left to right
    wet_table: np.ndarray | None = None  # (m, 3): water surface, leftmost wet station, rightmost wet station
    property_table: np.ndarray | None = None  # (m, 3): elevation, flow area, top width

    @property
    def interpolated(self) -> bool:
        """Whether HEC-RAS created the section by interpolation (river station ends with ``*``)."""
        return self.rs.endswith("*")

    @property
    def key(self) -> tuple[str, str, str]:
        """(river, reach, river station) identifying the section."""
        return self.river, self.reach, self.rs

    def roughness(self, station: np.ndarray | float) -> np.ndarray:
        """Manning's n at the given lateral stations.

        Args:
            station: Lateral stations [m].

        Returns:
            Roughness, same shape as ``station``.
        """
        index = np.searchsorted(self.manning_station, np.asarray(station) + 1e-6, side="right") - 1
        return np.asarray(self.manning_n[np.clip(index, 0, len(self.manning_n) - 1)])


@dataclass
class Reach:
    """A reach between two ends of the network. ``sections`` run from upstream to downstream."""

    river: str
    name: str
    sections: list[int]
    centerline: np.ndarray  # (p, 2) map coordinates, upstream to downstream
    us_junction: str = ""
    ds_junction: str = ""


@dataclass
class Junction:
    """A junction, as indices into ``Model.reaches``."""

    name: str
    upstream: list[int] = field(default_factory=list)
    downstream: list[int] = field(default_factory=list)


@dataclass
class Culvert:
    """A group of equal barrels."""

    shape: int  # HEC-RAS shape number: 1 circle, 2 box, 3 pipe arch, 4 ellipse, 5 to 9 arches
    rise: float
    span: float
    length: float
    us_distance: float  # from the upstream section to the inlet [m]
    us_invert: float
    ds_invert: float
    stations: list[tuple[float, float]]  # (upstream, downstream) centre station of each barrel


@dataclass
class Gate:
    """A group of equal gates."""

    name: str
    width: float
    height: float
    invert: float
    method: int  # HEC-RAS gate type: 0 sluice, 1 radial, 3 overflow
    stations: list[float]  # centre station of each opening
    opening: np.ndarray  # (n_times,) how far the gates are open [m]


@dataclass
class Pier:
    """One bridge pier."""

    station: float
    profile: np.ndarray  # (k, 2) width and elevation, rising


@dataclass
class Structure:
    """An inline structure or a bridge between two sections of a reach."""

    kind: str  # "inline" or "bridge"
    reach: int
    rs: str
    after_section: int  # index of the section just upstream
    distance: float  # from that section [m]
    width: float  # along the flow [m]
    station: np.ndarray  # crest or deck profile stations [m]
    elevation: np.ndarray  # crest or deck profile elevations [m]
    low_station: np.ndarray = field(default_factory=lambda: np.zeros(0))  # bridges: underside of the deck
    low_elevation: np.ndarray = field(default_factory=lambda: np.zeros(0))
    piers: list[Pier] = field(default_factory=list)
    culverts: list[Culvert] = field(default_factory=list)
    gates: list[Gate] = field(default_factory=list)


@dataclass
class Results:
    """Results, shaped (n_times, n_sections) in ``Model.sections`` order.

    For a steady plan each row is a profile: ``profiles`` names them and ``time_s`` just counts them.
    """

    time_s: np.ndarray
    start: str
    stage: np.ndarray
    flow: np.ndarray
    profiles: list[str] = field(default_factory=list)
    max_stage: np.ndarray | None = None  # (n_sections,) highest water surface as HEC-RAS stored it

    @property
    def peak_stage(self) -> np.ndarray:
        """(n_sections,) highest water surface of the run, also between output times where HEC-RAS says [m]."""
        highest = self.stage.max(axis=0)
        return np.asarray(highest if self.max_stage is None else np.fmax(highest, self.max_stage))


@dataclass
class Area:
    """A 2D flow area with its results. ``c`` computational cells, ``f`` face points, ``t`` output times."""

    name: str
    perimeter: np.ndarray  # (p, 2) map coordinates
    facepoints: np.ndarray  # (f, 2) map coordinates of the cell corners
    facepoint_z: np.ndarray  # (f,) ground elevation there [m]
    cells: np.ndarray  # (c, k) face point indices around each cell, padded with -1
    centres: np.ndarray  # (c, 2)
    min_z: np.ndarray  # (c,) lowest ground in each cell [m]
    manning_n: np.ndarray  # (c,)
    stage: np.ndarray  # (t, c) water surface [m]; a dry cell has its lowest ground
    velocity: np.ndarray  # (t, c, 2) east and north [m/s]
    max_stage: np.ndarray | None = None  # (c,) highest water surface as HEC-RAS stored it

    @property
    def peak_stage(self) -> np.ndarray:
        """(c,) highest water surface of the run, also between output times where HEC-RAS says [m]."""
        highest = self.stage.max(axis=0)
        return np.asarray(highest if self.max_stage is None else np.fmax(highest, self.max_stage))

    @property
    def depth(self) -> np.ndarray:
        """(t, c) water depth above the lowest ground of each cell [m]."""
        return np.asarray(np.maximum(self.stage - self.min_z.astype(self.stage.dtype), 0.0))


@dataclass
class Model:
    """A whole HEC-RAS model with its results."""

    name: str
    units: str  # "SI" or "US": units of the source files; values here are always metric
    projection: str
    sections: list[Section]
    reaches: list[Reach]
    junctions: list[Junction]
    structures: list[Structure]
    results: Results
    notes: list[str] = field(default_factory=list)  # things the user should know about
    areas: list[Area] = field(default_factory=list)
    plan: str = ""  # HEC-RAS's short name of the plan, which tells plans of one project apart
