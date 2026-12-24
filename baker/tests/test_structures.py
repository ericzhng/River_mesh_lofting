"""Bridges, culverts and gates."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest
from conftest import DATA, load
from test_package import GODOT, VIEWER

from riverbake import hecras, package, structures
from riverbake.hecras import read_plan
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


def test_culvert_crossing_is_an_embankment_under_its_road(tmp_path: Path) -> None:
    """HEC-RAS stores the road of a culvert crossing as a bridge's weir profile, not as a centreline one."""
    path = Path(shutil.copy(DATA / "u11_culvert.p01.hdf", tmp_path))
    with h5py.File(path, "r+") as hdf:
        attributes = hdf["Geometry/Structures/Attributes"][()]
        attributes["Type"][0] = b"Culvert"
        hdf["Geometry/Structures/Attributes"][()] = attributes
        table = hdf["Geometry/Structures/Table Info"][()]
        for field in ("(Index)", "(Count)"):
            table[f"US BR Weir Profile {field}"] = table[f"Centerline Profile {field}"]
        table["Centerline Profile (Count)"] = 0
        hdf["Geometry/Structures/Table Info"][()] = table
    [crossing] = read_plan(path).structures
    [embankment] = load("u11_culvert")[0].structures
    assert crossing.kind == "inline" and len(crossing.culverts) == 1
    np.testing.assert_array_equal(crossing.elevation, embankment.elevation)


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


@pytest.mark.parametrize("name", ["u07_weir", "u12_bridge"])
def test_a_profile_that_runs_past_the_section_is_cut_at_its_end(name: str) -> None:
    model, scene = load(name)
    [structure] = model.structures
    section = model.sections[structure.after_section]
    endless = copy.copy(structure)
    endless.station = np.r_[structure.station[:-1], 137160.0]
    model = copy.copy(model)
    model.structures = [endless]
    _, across = along(model, scene, solids(model, scene).triangles)
    centre = scene.placement.placed[structure.after_section].centre_station
    assert np.abs(across).max() <= np.abs(section.station[[0, -1]] - centre).max() + 1.0


def test_openings_and_barrels_of_a_later_structure_are_found(tmp_path: Path) -> None:
    """HEC-RAS numbers gate and culvert groups across all structures, not within each one."""
    with h5py.File(tmp_path / "two.hdf", "w") as hdf:
        group = hdf.create_group("Geometry/Structures")
        gate = [("Structure ID", "i4"), ("Name", "S16"), ("Width", "f4"), ("Height", "f4"), ("Invert", "f4")]
        gates = [(0, "Gate #1", 8, 3, 1, 0), (1, "Gate #1", 9, 3, 1, 0)]
        group["Gate Groups/Attributes"] = np.array(gates, dtype=[*gate, ("Method", "i4")])
        opening = [("Structure ID", "i4"), ("Gate Group ID", "i4"), ("Station", "f4")]
        group["Gate Groups/Openings/Attributes"] = np.array([(0, 0, 10), (1, 1, 20), (1, 1, 30)], dtype=opening)
        found = hecras._gates(hdf, 1, "River Reach 1", 1.0)
    assert [(g.width, g.stations) for g in found] == [(9.0, [20.0, 30.0])]


@pytest.mark.parametrize("name", ["u07_weir", "u08_sluice_gate", "u11_culvert"])
def test_foam_starts_where_water_leaves_the_structure(name: str, tmp_path: Path) -> None:
    model, scene = load(name)
    [structure] = model.structures
    out = package.write(model, scene, tmp_path / "foam.river")
    with zipfile.ZipFile(out) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    foam = manifest["structures"][0]["foam"]
    x0, y0, _ = manifest["origin"]
    ends = np.array(foam["line"]).reshape(2, 2)  # viewer x and z
    distance, across = along(model, scene, np.column_stack([ends[:, 0] + x0, y0 - ends[:, 1]]))
    np.testing.assert_allclose(distance, structure.distance + structure.width, atol=1e-2)
    direction = scene.placement.paths[structure.reach].tangent(scene.placement.placed[structure.after_section].chainage)
    assert foam["flow"][0] * direction[0] - foam["flow"][1] * direction[1] > 0.999  # downstream

    i = structure.after_section
    j = i + 1
    drop = np.maximum(model.results.stage[:, i] - model.results.stage[:, j], 0.0)
    np.testing.assert_allclose(foam["drop"], drop, atol=1e-3)
    length = float(np.ptp(across))
    np.testing.assert_allclose(foam["per_width"], np.maximum(model.results.flow[:, j], 0.0) / length, atol=1e-3)
    assert max(foam["drop"]) > 0.5 and max(foam["per_width"]) > 0.5
    if structure.culverts:  # one box barrel, 3 m wide: the foam is as wide as that, not as the embankment
        assert length == pytest.approx(3.0, abs=1e-2)


def test_bridges_make_no_foam(tmp_path: Path) -> None:
    model, scene = load("u12_bridge")
    with zipfile.ZipFile(package.write(model, scene, tmp_path / "bridge.river")) as archive:
        [entry] = json.loads(archive.read("manifest.json"))["structures"]
    assert "foam" not in entry


@pytest.mark.parametrize("name,levels", [("u07_weir", [None, 3.0]), ("u12_bridge", [None, 4.2])])
def test_package_places_structures_on_a_long_profile(name: str, levels: list[float | None], tmp_path: Path) -> None:
    model, scene = load(name)
    [structure] = model.structures
    with zipfile.ZipFile(package.write(model, scene, tmp_path / "s.river")) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    [entry] = manifest["structures"]
    above = manifest["sections"][structure.after_section]["chainage"]
    assert entry["chainage"] == pytest.approx(above + structure.distance + 0.5 * structure.width)
    assert entry["width"] == structure.width
    low = structure.low_elevation.max() if structure.kind == "bridge" else structure.elevation.min()
    assert entry["levels"] == pytest.approx([low, levels[1]], abs=1e-5)


@pytest.mark.skipif(not GODOT.is_file(), reason="Godot not installed")
def test_viewer_long_profile_follows_the_river(tmp_path: Path) -> None:
    model, scene = load("demo_confluence")
    baked = package.write(copy.deepcopy(model), scene, tmp_path / "demo.river")
    command = [str(GODOT), "--headless", "--path", str(VIEWER), "--script", "res://tests/profile_test.gd"]
    run = subprocess.run([*command, "--", str(baked)], capture_output=True, text=True, timeout=90, check=False)
    assert run.returncode == 0 and "PROFILE ok" in run.stdout, run.stdout + run.stderr
