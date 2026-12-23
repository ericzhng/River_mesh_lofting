"""Plain data describing a 1D river network and its results. All lengths are metres, all flows m³/s."""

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
class Structure:
    """An inline structure between two sections of a reach."""

    kind: str
    reach: int
    rs: str
    after_section: int  # index of the section just upstream
    distance: float  # from that section [m]
    width: float  # along the flow [m]
    station: np.ndarray  # crest profile stations [m]
    elevation: np.ndarray  # crest profile elevations [m]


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


@dataclass
class Model:
    """A whole HEC-RAS 1D model with its results."""

    name: str
    units: str  # "SI" or "US": units of the source files; values here are always metric
    projection: str
    sections: list[Section]
    reaches: list[Reach]
    junctions: list[Junction]
    structures: list[Structure]
    results: Results
    notes: list[str] = field(default_factory=list)  # things the user should know about
