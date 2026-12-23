"""Bridges, culverts and gates."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from conftest import load

from riverbake import package, structures
from riverbake.model import Model
from riverbake.package import Scene


def solids(model: Model, scene: Scene) -> structures.Solids:
    [structure] = model.structures
    reach = model.reaches[structure.reach]
    i = structure.after_section
    j = reach.sections[reach.sections.index(i) + 1]
    return structures.build(
        structure, (model.sections[i], model.sections[j]), (scene.placement.placed[i], scene.placement.placed[j])
    )


def along(model: Model, scene: Scene, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance downstream of the upstream section, and offset across, of points near a straight reach."""
    [structure] = model.structures
    a = scene.placement.placed[structure.after_section]
    origin = a.at_station(np.array(a.centre_station))
    path = scene.placement.paths[structure.reach]
    direction = path.tangent(a.chainage)
    relative = points[..., :2] - origin
    return relative @ direction, relative @ np.array([direction[1], -direction[0]])


def blocked(triangles: np.ndarray, distance: np.ndarray, across: np.ndarray, level: float, offset: float) -> bool:
    """Whether a triangle of an end face covers the point (offset, level) of the structure's face."""
    end = np.ptp(distance, axis=1) < 1e-6
    for tri, a in zip(triangles[end], across[end], strict=True):
        corners = np.column_stack([a, tri[:, 2]])
        edges = np.roll(corners, -1, axis=0) - corners
        to = np.array([offset, level]) - corners
        side = edges[:, 0] * to[:, 1] - edges[:, 1] * to[:, 0]
        if (side > 1e-9).all() or (side < -1e-9).all():
            return True
    return False


def test_bridge_deck_and_pier_are_where_hec_ras_has_them() -> None:
    model, scene = load("u12_bridge")
    [bridge] = model.structures
    assert bridge.kind == "bridge" and len(bridge.piers) == 1
    triangles = solids(model, scene).triangles
    distance, across = along(model, scene, triangles)
    assert distance.min() == pytest.approx(40.0, abs=1e-6)
    assert distance.max() == pytest.approx(60.0, abs=1e-6)
    assert triangles[..., 2].max() == pytest.approx(4.2, abs=1e-5)
    middle = 0.5 * (model.sections[bridge.after_section].station[0] + model.sections[bridge.after_section].station[-1])
    centre = scene.placement.placed[bridge.after_section].centre_station
    assert blocked(triangles, distance, across, 2.0, middle - centre)  # the pier
    assert not blocked(triangles, distance, across, 2.0, middle - centre + 3.0)  # open water beside it
    assert blocked(triangles, distance, across, 4.1, middle - centre + 3.0)  # the deck


def test_culvert_opening_passes_through_the_embankment() -> None:
    model, scene = load("u11_culvert")
    [structure] = model.structures
    [culvert] = structure.culverts
    assert (culvert.shape, culvert.rise, culvert.span) == (2, 1.5, 3.0)
    triangles = solids(model, scene).triangles
    distance, across = along(model, scene, triangles)
    centre = scene.placement.placed[structure.after_section].centre_station
    middle = culvert.stations[0][0] - centre
    level = culvert.us_invert + 0.7
    assert not blocked(triangles, distance, across, level, middle)
    assert blocked(triangles, distance, across, level, middle + 3.0)
    assert blocked(triangles, distance, across, 3.5, middle)  # embankment above the barrel
    assert distance.min() < structure.distance and distance.max() > structure.distance + structure.width


def test_gate_leaf_fills_its_opening_and_follows_the_computed_opening(tmp_path: Path) -> None:
    model, scene = load("u08_sluice_gate")
    [structure] = model.structures
    [gate] = structure.gates
    assert (gate.width, gate.height, gate.invert) == (8.0, 3.0, 1.0)
    assert len(gate.opening) == len(model.results.time_s)
    built = solids(model, scene)
    [leaf] = built.leaves
    assert leaf.sign == 1
    assert leaf.triangles[..., 2].min() == pytest.approx(1.0)
    assert leaf.triangles[..., 2].max() == pytest.approx(4.0)
    distance, across = along(model, scene, built.triangles)
    centre = scene.placement.placed[structure.after_section].centre_station
    assert not blocked(built.triangles, distance, across, 2.0, gate.stations[0] - centre)

    out = package.write(model, scene, tmp_path / "gate.river")
    with zipfile.ZipFile(out) as archive:
        [entry] = json.loads(archive.read("manifest.json"))["structures"]
        assert archive.getinfo(f"{entry['mesh']}/position.bin").file_size % 36 == 0
        assert archive.getinfo(f"{entry['gates'][0]['mesh']}/position.bin").file_size > 0
    np.testing.assert_allclose(entry["gates"][0]["opening"], gate.opening, atol=1e-4)
