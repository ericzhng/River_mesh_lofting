"""Per-section hydraulic factors that drive the water animation.

The velocity across a section is taken as ``v = phi * h**(2/3) / n``, with ``phi`` chosen so that the
section carries exactly the HEC-RAS discharge. HEC-RAS velocities are not used: it writes zero at the
first output time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Model, Section

GRAVITY = 9.80665
SAMPLES = 600


@dataclass
class SectionFlow:
    """Time series of one section, each shaped (n_times,)."""

    phi: np.ndarray
    velocity: np.ndarray  # mean velocity [m/s]
    froude: np.ndarray
    area: np.ndarray  # flow area [m²]
    width: np.ndarray  # top width [m]
    wet_left: np.ndarray  # leftmost wet station [m]
    wet_right: np.ndarray


def sample(section: Section) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Midpoints, widths and bed elevations of fine slices across a section."""
    lo, hi = section.station[0], section.station[-1]
    edges = np.unique(np.r_[np.linspace(lo, hi, SAMPLES + 1), section.station])
    middle = 0.5 * (edges[:-1] + edges[1:])
    return middle, np.diff(edges), np.interp(middle, section.station, section.elevation)


def wet_limits(section: Section, stage: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lateral extent HEC-RAS allows to be wet at each stage (levees keep low ground behind them dry)."""
    table = section.wet_table
    lo, hi = float(section.station[0]), float(section.station[-1])
    if table is None or len(table) < 2:
        return np.full(stage.shape, lo), np.full(stage.shape, hi)
    left = np.interp(stage, table[:, 0], table[:, 1])
    right = np.interp(stage, table[:, 0], table[:, 2])
    above = stage > table[-1, 0]
    return np.where(above, lo, left), np.where(above, hi, right)


def section_flow(section: Section, stage: np.ndarray, flow: np.ndarray) -> SectionFlow:
    """Factors for one section at every output time."""
    s, width, bed = sample(section)
    left, right = wet_limits(section, stage)
    wet = (s[None, :] >= left[:, None] - 1e-3) & (s[None, :] <= right[:, None] + 1e-3)
    depth = np.where(wet, np.maximum(stage[:, None] - bed[None, :], 0.0), 0.0)
    area = depth @ width
    top = (depth > 0) @ width
    conveyance = depth ** (5.0 / 3.0) @ (width / section.roughness(s))
    phi = np.where(conveyance > 1e-9, flow / np.maximum(conveyance, 1e-9), 0.0)
    velocity = np.where(area > 1e-6, flow / np.maximum(area, 1e-6), 0.0)
    celerity = np.sqrt(GRAVITY * area / np.maximum(top, 1e-6))
    froude = np.where(celerity > 1e-6, np.abs(velocity) / np.maximum(celerity, 1e-6), 0.0)
    return SectionFlow(phi, velocity, froude, area, top, left, right)


def all_sections(model: Model) -> list[SectionFlow]:
    """Factors for every section."""
    return [section_flow(s, model.results.stage[:, i], model.results.flow[:, i]) for i, s in enumerate(model.sections)]
