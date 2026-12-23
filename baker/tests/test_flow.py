"""Lateral velocity against the HEC-RAS flow distribution, and water level handling."""

from __future__ import annotations

import h5py
import numpy as np
from conftest import DATA, load

from riverbake import flow

FOOT = 0.3048


def test_velocity_across_a_compound_section_is_close_to_hec_ras() -> None:
    """Measured on this case: mean difference 0.064 m/s, largest 0.154 m/s, largest slice share 2.2 % of Q."""
    model, _ = load("ex1_us")
    with h5py.File(DATA / "ex1_us.p01.hdf") as hdf:
        group = hdf["Geometry/Cross Sections/Flow Distribution"]
        info, stations = group["Info"][()], group["Stations"][()] * FOOT
        levels = group["Water Surface"][()][:, 0] * FOOT
        areas = group["Area"][()] * FOOT**2
        factors = group["Flow Normalized Velocity Factor"][()] / FOOT**2
    differences, shares = [], []
    for i, section in enumerate(model.sections):
        start, count = info[i][:2]
        middle, width, bed = flow.sample(section)
        for t in range(1, len(model.results.time_s), 20):
            wse, q = model.results.stage[t, i], model.results.flow[t, i]
            row = start + int(np.argmin(np.abs(levels[start : start + count] - wse)))
            phi = flow.section_flow(section, np.array([wse]), np.array([q])).phi[0]
            depth = np.maximum(wse - bed, 0.0)
            unit = phi * depth ** (5.0 / 3.0) / section.roughness(middle) * width
            for j in np.flatnonzero(areas[row] > 0.5):
                inside = (middle >= stations[i][j]) & (middle < stations[i][j + 1])
                area = float((depth * width)[inside].sum())
                if area <= 0:
                    continue
                reference = q * factors[row][j]
                differences.append(unit[inside].sum() / area - reference)
                shares.append(abs(unit[inside].sum() - reference * areas[row][j]) / q)
    assert len(differences) > 100
    assert np.mean(np.abs(differences)) < 0.07
    assert np.max(np.abs(differences)) < 0.17
    assert max(shares) < 0.025


def test_water_level_steps_at_an_inline_structure() -> None:
    model, scene = load("u07_weir")
    [weir] = model.structures
    upstream = weir.after_section
    mesh = scene.meshes["reach:0"]
    between = (mesh.sec[:, 0] == upstream) & (mesh.sec[:, 1] == upstream + 1)
    assert between.any()
    assert set(np.unique(np.round(mesh.weight[between, 1], 6))) <= {0.0, 1.0}


def test_levee_limits_keep_ground_behind_dry() -> None:
    model, _ = load("u06_junction")
    section = model.sections[0]
    section.wet_table = np.array([[0.0, 2.0, 8.0], [50.0, 2.0, 8.0]])
    try:
        limited = flow.section_flow(section, model.results.stage[:1, 0], model.results.flow[:1, 0])
        assert limited.width[0] <= 6.0 + 1e-6
    finally:
        section.wet_table = None
