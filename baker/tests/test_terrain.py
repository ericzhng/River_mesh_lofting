"""Ground taken from a terrain raster."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import shapely
from conftest import DATA, load
from scipy.spatial import cKDTree

from riverbake import package
from riverbake.hecras import read_plan
from riverbake.junction import footprint
from riverbake.terrain import Terrain

rasterio = pytest.importorskip("rasterio")

CELL = 5.0
NODATA = -9999.0


def plane(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 20.0 + 0.002 * x + 0.01 * y


def write_raster(path: Path, west: float, north: float, width: int, height: int, hole: bool = False) -> Path:
    x = west + CELL * (np.arange(width) + 0.5)
    y = north - CELL * (np.arange(height) + 0.5)
    values = plane(*np.meshgrid(x, y)).astype("float32")
    if hole:
        values[:, : width // 2] = NODATA
    transform = rasterio.transform.from_origin(west, north, CELL, CELL)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="float32",
        transform=transform,
        nodata=NODATA,
    ) as data:
        data.write(values, 1)
    return path


@pytest.fixture(scope="module")
def extent() -> tuple[float, float, float, float]:
    """Bounds of u06 with room around it."""
    model, _ = load("u06_junction")
    xy = np.concatenate([s.cut_line for s in model.sections])
    return (*(xy.min(axis=0) - 700.0), *(xy.max(axis=0) + 700.0))


def raster_over(tmp_path: Path, extent: tuple[float, float, float, float], hole: bool = False) -> Path:
    west, south, east, north = extent
    size = int((east - west) / CELL), int((north - south) / CELL)
    return write_raster(tmp_path / "ground.tif", west, north, *size, hole=hole)


def test_raster_is_sampled_between_cells(tmp_path: Path, extent: tuple) -> None:
    terrain = Terrain(raster_over(tmp_path, extent))
    points = np.array([[extent[0] + 123.4, extent[1] + 56.7], [extent[0] - 1000.0, extent[1]]])
    got = terrain.sample(points, CELL)
    assert got[0] == pytest.approx(plane(*points[0]), abs=1e-3)
    assert np.isnan(got[1])


def test_ground_follows_the_terrain_and_meets_the_bank(tmp_path: Path, extent: tuple) -> None:
    model = read_plan(DATA / "u06_junction.p01.hdf")
    scene = package.build_scene(model, package.Options(terrain=raster_over(tmp_path, extent)))
    assert scene.ground is not None
    points = scene.ground.points
    patches = [shapely.polygons(m.xy[m.tri]) for name, m in scene.meshes.items() if name.startswith("junction")]
    channel = shapely.union_all(np.concatenate([[footprint(scene.reaches)], *patches]))
    distance = shapely.distance(shapely.points(points[:, :2]), channel)
    far = distance > 40.0
    np.testing.assert_allclose(points[far, 2], plane(points[far, 0], points[far, 1]), atol=0.01)
    # At the channel edge the ground meets the surveyed channel, not the terrain raster.
    rim = np.flatnonzero(distance < 1e-3)
    vertices = np.concatenate([m.points for m in scene.meshes.values()])
    near = cKDTree(vertices[:, :2]).query_ball_point(points[rim, :2], 3.0)
    gap = [np.abs(vertices[found, 2] - z).min() for found, z in zip(near, points[rim, 2], strict=True) if found]
    assert len(gap) > 0.9 * len(rim) and max(gap) < 0.1


def test_missing_cells_fall_back_to_the_apron(tmp_path: Path, extent: tuple) -> None:
    model = read_plan(DATA / "u06_junction.p01.hdf")
    scene = package.build_scene(model, package.Options(terrain=raster_over(tmp_path, extent, hole=True)))
    assert scene.ground is not None
    assert np.isfinite(scene.ground.points).all()


def test_terrain_elsewhere_or_without_map_coordinates_is_ignored(tmp_path: Path) -> None:
    far = write_raster(tmp_path / "far.tif", 9.0e5, 9.0e5, 20, 20)
    for fixture, reason in (("u06_junction", "does not overlap"), ("ex1_us", "no usable map coordinates")):
        model = read_plan(DATA / f"{fixture}.p01.hdf")
        package.build_scene(model, package.Options(terrain=far))
        assert any(reason in note for note in model.notes), model.notes
