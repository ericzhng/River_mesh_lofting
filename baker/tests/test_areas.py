"""2D flow areas: reading, meshing, packaging and the viewer's answers about cells."""

from __future__ import annotations

import copy
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from conftest import DATA, load
from test_package import GODOT, VIEWER

from riverbake import areas, package
from riverbake.hecras import _cell_velocity, read_plan
from riverbake.model import Area


def _plan_areas(mesh: areas.AreaMesh, count: int, first: int = 0) -> np.ndarray:
    a, b, c = (mesh.points[mesh.tri[:, k], :2] for k in range(3))
    size = 0.5 * np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    total = np.zeros(count)
    np.add.at(total, mesh.own[mesh.tri[:, 0]] - first, size)
    return total


def test_reads_a_model_that_has_only_a_2d_area() -> None:
    model, scene = load("r11_island")
    (area,) = model.areas
    assert not model.sections and not model.reaches and not scene.meshes
    assert len(area.cells) == 4000 and area.stage.shape == (7, 4000) and area.velocity.shape == (7, 4000, 2)
    wet = area.depth[-1] > 0.05
    assert 0 < (~wet).sum() < 1000  # the island
    assert area.velocity[-1, wet, 0].mean() > 0.3  # flows east
    assert abs(area.velocity[-1, wet, 1].mean()) < 0.05  # and as much round one side as the other


def test_cell_velocity_recovers_a_uniform_flow() -> None:
    angle = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False) + 0.3
    faces = np.column_stack([np.cos(angle), np.sin(angle), np.linspace(1.0, 3.0, 6)])
    cells = np.column_stack([np.zeros(6, dtype=int), np.full(6, 7)])  # neighbour 7 is a perimeter placeholder
    wanted = np.array([[1.2, -0.4], [0.0, 2.0]])
    found = _cell_velocity(cells, faces, wanted @ faces[:, :2].T, 1)
    np.testing.assert_allclose(found[:, 0], wanted, atol=1e-12)


def test_cell_velocity_of_a_long_run_stays_in_single_precision() -> None:
    angle = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False) + 0.3
    faces = np.column_stack([np.cos(angle), np.sin(angle), np.ones(6)])
    cells = np.column_stack([np.zeros(6, dtype=int), np.full(6, 7)])
    wanted = np.random.default_rng(1).uniform(-2.0, 2.0, (100, 2))  # more times than are fitted at once
    found = _cell_velocity(cells, faces, (wanted @ faces[:, :2].T).astype(np.float32), 1)
    assert found.dtype == np.float32 and found.shape == (100, 1, 2)
    np.testing.assert_allclose(found[:, 0], wanted, atol=1e-6)


@pytest.mark.parametrize("name", ["r11_island", "c06_network"])
def test_mesh_covers_every_cell(name: str) -> None:
    model, scene = load(name)
    (area,), (mesh,) = model.areas, scene.areas
    with h5py.File(DATA / f"{name}.p01.hdf") as hdf:
        wanted = hdf[f"Geometry/2D Flow Areas/{area.name}/Cells Surface Area"][: len(area.cells)]
    np.testing.assert_allclose(
        _plan_areas(mesh, len(area.cells)), wanted, rtol=5e-3
    )  # sides along the perimeter may be bent
    assert np.isfinite(mesh.points).all() and np.isfinite(mesh.normals()).all()
    np.testing.assert_allclose(mesh.weight.sum(axis=1), 1.0)
    assert ((mesh.cell == mesh.own[:, None]) & (mesh.weight > 0)).any(axis=1).mean() > 0.999


def test_lookup_finds_the_cell_at_its_centre() -> None:
    model, scene = load("r11_island")
    found, centres = scene.lookup, model.areas[0].centres
    assert found is not None
    column, row = np.floor((centres - found.origin) / found.step).astype(int).T
    assert (found.cell[row, column] == np.arange(len(centres))).mean() > 0.99


def _write_plane(path: Path, area: Area, covered: float = 1.0) -> Path:
    """A 1 m raster of z = 0.01 x over an area, or over its western part only."""
    rasterio = pytest.importorskip("rasterio")
    low = area.facepoints.min(axis=0) - 10.0
    width, height = np.ceil(area.facepoints.max(axis=0) + 10.0 - low).astype(int)
    width = int(width * covered)
    x = low[0] + np.arange(width) + 0.5
    transform = rasterio.transform.from_origin(low[0], low[1] + height, 1.0, 1.0)
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=1, dtype="float64",
                       transform=transform) as data:  # fmt: skip
        data.write(np.tile(0.01 * x, (height, 1)), 1)
    return path


def test_vertices_are_shared_and_each_triangle_starts_at_its_centre() -> None:
    model, scene = load("r11_island")
    (area,), (mesh,) = model.areas, scene.areas
    count, used = len(area.cells), len(area.facepoints)
    assert len(mesh.points) == count + used and mesh.bed and scene.heights is None
    np.testing.assert_array_equal(mesh.points[:count, :2], area.centres)
    assert (mesh.tri[:, 0] < count).all() and (mesh.tri[:, 1:] >= count).all()
    np.testing.assert_array_equal(mesh.own[:count], np.arange(count))
    with pytest.raises(ValueError, match="limit"):
        areas.build(area, 0, None, 100)


def test_terrain_under_an_area_becomes_its_ground(tmp_path: Path) -> None:
    model = read_plan(DATA / "r11_island.p01.hdf")
    (area,) = model.areas
    terrain = _write_plane(tmp_path / "plane.tif", area)
    scene = package.build_scene(model, package.Options(terrain=terrain))
    (mesh,), found, ground = scene.areas, scene.heights, scene.ground
    assert not mesh.bed and found is not None and ground is not None
    np.testing.assert_allclose(mesh.points[:, 2], 0.01 * mesh.points[:, 0], atol=1e-6)
    np.testing.assert_allclose(mesh.edges[..., 2], 0.01 * mesh.edges[..., 0], atol=1e-6)
    assert found.step == 1.0 and found.values.shape[0] >= 100 and found.values.shape[1] >= 1000
    x = found.west + found.step * (np.arange(found.values.shape[1]) + 0.5)
    inside = (x > area.facepoints[:, 0].min()) & (x < area.facepoints[:, 0].max())
    np.testing.assert_allclose(found.values[:, inside], np.tile(0.01 * x[inside], (len(found.values), 1)), atol=1e-6)
    # The ground runs under the area, a little lower, so that it stays below the water.
    low, high = area.facepoints.min(axis=0) + 1.0, area.facepoints.max(axis=0) - 1.0
    under = np.all((ground.points[:, :2] > low) & (ground.points[:, :2] < high), axis=1)
    assert under.sum() > 10
    np.testing.assert_allclose(ground.points[under, 2], 0.01 * ground.points[under, 0] - 0.02, atol=1e-6)

    manifest, files = _read(package.write(model, scene, tmp_path / "r11.river"))
    described, table = manifest["areas"][0], manifest["heights"]
    assert described["draped"] is True
    stored = np.frombuffer(files["heights.bin"], "<u2").reshape(table["rows"], table["columns"])
    values = table["low"] + table["span"] * stored / 65535.0 + manifest["origin"][2]
    np.testing.assert_allclose(values, found.values, atol=table["span"] / 65535.0)


def test_area_keeps_its_own_bed_where_the_terrain_ends(tmp_path: Path) -> None:
    model = read_plan(DATA / "r11_island.p01.hdf")
    (area,) = model.areas
    partial = _write_plane(tmp_path / "half.tif", area, covered=0.5)
    scene = package.build_scene(model, package.Options(terrain=partial))
    assert scene.areas[0].bed and scene.heights is None and scene.ground is not None
    assert np.isfinite(scene.areas[0].points).all()
    whole = _write_plane(tmp_path / "all.tif", area)
    bare = package.build_scene(model, package.Options(terrain=whole, apron=0.0))
    assert bare.areas[0].bed and bare.heights is None and bare.ground is None


def test_lookup_of_cells_with_different_numbers_of_corners() -> None:
    model, scene = load("c06_network")
    found, centres = scene.lookup, model.areas[0].centres
    assert found is not None
    column, row = np.floor((centres - found.origin) / found.step).astype(int).T
    assert (found.cell[row, column] == np.arange(len(centres))).mean() > 0.99


def _read(path: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read("manifest.json")), {n: archive.read(n) for n in archive.namelist()}


def _cells(manifest: dict[str, Any], files: dict[str, bytes], table: str) -> np.ndarray:
    """(times, texels, 4) values of a 16-bit cell table."""
    found = manifest["cells"][table]
    raw = np.frombuffer(files[f"cells_{table}.bin"], "<u2").reshape(len(manifest["time_s"]), -1, 4)
    return np.asarray(np.array(found["low"]) + raw / 65535.0 * np.array(found["span"]))


@pytest.fixture(scope="module")
def baked(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The island, compared with a copy whose water is half a metre higher."""
    model, scene = load("r11_island")
    other = copy.deepcopy(model)
    other.name = "higher"
    other.areas[0].stage += 0.5
    return package.write(copy.deepcopy(model), scene, tmp_path_factory.mktemp("bake") / "r11.river", other)


def test_package_holds_the_cell_results(baked: Path) -> None:
    model, _ = load("r11_island")
    area = model.areas[0]
    manifest, files = _read(baked)
    assert manifest["n_sections"] == 0 and manifest["lanes"]["count"] == 0 and manifest["meshes"] == []
    assert [manifest["cells"][key] for key in ("width", "rows", "count")] == [4000, 1, 4000]
    values = _cells(manifest, files, "a")
    z0 = manifest["origin"][2]
    np.testing.assert_allclose(values[..., 0] + z0, area.stage, atol=1e-3)
    np.testing.assert_allclose(values[..., 3], np.where(area.depth > package.FILM, area.depth, 0.0), atol=1e-3)
    wet = area.depth > package.FILM
    np.testing.assert_allclose(values[..., 1][wet], area.velocity[..., 0][wet], atol=1e-3)
    np.testing.assert_allclose(values[..., 2][wet], -area.velocity[..., 1][wet], atol=1e-3)
    np.testing.assert_allclose(values[..., 1][~wet], 0.0, atol=1e-9)
    change = _cells(manifest, files, "c")
    np.testing.assert_allclose(change[..., 0], 0.5, atol=1e-3)
    np.testing.assert_allclose(change[..., 1], 1.0, atol=1e-9)
    assert manifest["compare"]["max_change"] == pytest.approx(0.5)


def test_many_cells_wrap_onto_several_texture_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, scene = load("r11_island")
    monkeypatch.setattr(package, "CELL_WIDTH", 1500)
    manifest, files = _read(package.write(copy.deepcopy(model), scene, tmp_path / "wrapped.river"))
    assert [manifest["cells"][key] for key in ("width", "rows", "count")] == [1500, 3, 4000]
    values = _cells(manifest, files, "a")
    assert values.shape == (7, 4500, 4)
    np.testing.assert_allclose(values[:, :4000, 0] + manifest["origin"][2], model.areas[0].stage, atol=1e-3)


def test_sixteen_bit_results_keep_levels_within_a_millimetre() -> None:
    rng = np.random.default_rng(1)
    values = rng.uniform([0.0, -3.0, -3.0, 0.0], [100.0, 3.0, 3.0, 40.0], (3, 500, 4))
    values[0, 0] = [0.0, 0.0, 0.0, 0.0]
    values[0, 1] = [100.0, 0.0, 0.0, 40.0]
    raw, ranges = package._packed(np.moveaxis(values, -1, 0), 512, around_zero=(1, 2))
    assert raw.dtype == np.uint16 and raw.shape == (3, 512, 4) and not raw[:, 500:].any()
    back = np.array(ranges["low"]) + raw[:, :500] / 65535.0 * np.array(ranges["span"])
    np.testing.assert_allclose(back, values, atol=1e-3)
    np.testing.assert_allclose(back[0, 0], 0.0, atol=1e-9)


def _godot(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    command = [str(GODOT), "--headless", "--path", str(VIEWER), "--script", f"res://tests/{script}", "--", *args]
    return subprocess.run(command, capture_output=True, text=True, timeout=90, check=False)


@pytest.mark.skipif(not GODOT.is_file(), reason="Godot not installed")
def test_viewer_cell_values_equal_hec_ras(baked: Path) -> None:
    model, _ = load("r11_island")
    area = model.areas[0]
    picks = [(0, 0), (1234, 3), (3999, 6)]
    wanted = ";".join(f"c{cell},{model.results.time_s[t]:.3f}" for cell, t in picks)
    run = _godot("probe_dump.gd", str(baked), wanted)
    lines = [line for line in run.stdout.splitlines() if line.startswith("PROBE ")]
    assert len(lines) == len(picks), run.stdout + run.stderr
    for line, (cell, t) in zip(lines, picks, strict=True):
        probe = json.loads(line[6:])
        assert probe["stage"] == pytest.approx(area.stage[t, cell], abs=1e-3)
        assert probe["velocity"] == pytest.approx(np.linalg.norm(area.velocity[t, cell]), abs=1e-3)
        assert probe["change"] == pytest.approx(0.5, abs=1e-3)


@pytest.mark.skipif(not GODOT.is_file(), reason="Godot not installed")
def test_viewer_opens_the_cell_that_is_clicked(baked: Path, tmp_path: Path) -> None:
    run = _godot("area_test.gd", str(baked))
    assert run.returncode == 0 and "AREA ok" in run.stdout, run.stdout + run.stderr
    coupled_model, scene = load("c06_network")
    coupled = package.write(copy.deepcopy(coupled_model), scene, tmp_path / "c06.river")
    run = _godot("area_test.gd", str(coupled))
    assert run.returncode == 0 and "AREA ok" in run.stdout, run.stdout + run.stderr
