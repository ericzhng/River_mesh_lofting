"""Ground taken from a terrain raster."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest
import shapely
from conftest import DATA, load
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

from riverbake import apron, package
from riverbake.hecras import read_plan
from riverbake.junction import footprint
from riverbake.terrain import Terrain, same_projection

rasterio = pytest.importorskip("rasterio")

CELL = 5.0
NODATA = -9999.0


def plane(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.asarray(20.0 + 0.002 * x + 0.01 * y)


def write_raster(
    path: Path,
    west: float,
    north: float,
    width: int,
    height: int,
    hole: bool = False,
    surface: Callable[[np.ndarray, np.ndarray], np.ndarray] = plane,
) -> Path:
    x = west + CELL * (np.arange(width) + 0.5)
    y = north - CELL * (np.arange(height) + 0.5)
    values = surface(*np.meshgrid(x, y)).astype("float32")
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


def raster_over(
    tmp_path: Path,
    extent: tuple[float, float, float, float],
    hole: bool = False,
    surface: Callable[[np.ndarray, np.ndarray], np.ndarray] = plane,
) -> Path:
    west, south, east, north = extent
    size = int((east - west) / CELL), int((north - south) / CELL)
    return write_raster(tmp_path / "ground.tif", west, north, *size, hole=hole, surface=surface)


def channel_of(scene: package.Scene) -> shapely.Geometry:
    """Plan area of the reaches and junction patches."""
    patches = [shapely.polygons(m.xy[m.tri]) for name, m in scene.meshes.items() if name.startswith("junction")]
    return shapely.union_all(np.concatenate([[footprint(scene.reaches)], *patches]))


def test_raster_is_sampled_between_cells(tmp_path: Path, extent: tuple[float, float, float, float]) -> None:
    terrain = Terrain(raster_over(tmp_path, extent))
    points = np.array([[extent[0] + 123.4, extent[1] + 56.7], [extent[0] - 1000.0, extent[1]]])
    got = terrain.sample(points, CELL)
    assert got[0] == pytest.approx(plane(*points[0]), abs=1e-3)
    assert np.isnan(got[1])


def test_ground_follows_the_terrain_and_meets_the_bank(
    tmp_path: Path, extent: tuple[float, float, float, float]
) -> None:
    model = read_plan(DATA / "u06_junction.p01.hdf")
    scene = package.build_scene(model, package.Options(terrain=raster_over(tmp_path, extent)))
    assert scene.ground is not None
    points = scene.ground.points
    channel = channel_of(scene)
    distance = shapely.distance(shapely.points(points[:, :2]), channel)
    far = distance > 40.0
    np.testing.assert_allclose(points[far, 2], plane(points[far, 0], points[far, 1]), atol=0.01)
    # At the channel edge the ground meets the surveyed channel, not the terrain raster.
    rim = np.flatnonzero(distance < 1e-3)
    vertices = np.concatenate([m.points for m in scene.meshes.values()])
    near = cKDTree(vertices[:, :2]).query_ball_point(points[rim, :2], 3.0)
    gap = [np.abs(vertices[found, 2] - z).min() for found, z in zip(near, points[rim, 2], strict=True) if found]
    assert len(gap) > 0.9 * len(rim) and max(gap) < 0.1


def test_ground_is_thinned_where_flat_and_keeps_a_dyke(
    tmp_path: Path, extent: tuple[float, float, float, float]
) -> None:
    model = read_plan(DATA / "u06_junction.p01.hdf")
    crest = float(np.median([s.cut_line[:, 0].mean() for s in model.sections]))  # across the valley

    def dyke(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.asarray(plane(x, y) + 3.0 * np.clip(1.0 - np.abs(x - crest) / 20.0, 0.0, 1.0))

    path = raster_over(tmp_path, extent, surface=dyke)
    scene = package.build_scene(model, package.Options(terrain=path))
    assert scene.ground is not None
    points = scene.ground.points
    channel = channel_of(scene)
    rng = np.random.default_rng(1)
    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    places = rng.uniform(low, high, (20_000, 2))
    distance = shapely.distance(shapely.points(places), channel)
    places = places[(distance > 40.0) & (distance < 400.0)]
    beyond = shapely.union_all([end.cap for end in scene.ends])  # the land is cut there
    places = places[~shapely.contains_xy(beyond, places[:, 0], places[:, 1])]
    ground = LinearNDInterpolator(points[:, :2], points[:, 2])(places)
    error = np.abs(ground - Terrain(path).sample(places, CELL))
    assert np.quantile(error, 0.99) < 0.1 and error.max() < 1.0
    near_crest = np.abs(places[:, 0] - crest) < 20.0
    assert near_crest.sum() > 100 and np.quantile(error[near_crest], 0.99) < 0.2
    # Far fewer points than the raster has cells under the ground.
    assert len(points) < 0.25 * shapely.area(shapely.buffer(channel, 500.0)) / CELL**2


def test_ground_of_much_land_has_no_holes_when_the_points_run_short(
    tmp_path: Path, extent: tuple[float, float, float, float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(apron, "MAX_TERRAIN_POINTS", 8000)  # fewer than the base grid at its usual spacing
    model = read_plan(DATA / "u06_junction.p01.hdf")
    terrain = raster_over(tmp_path, extent)
    scene = package.build_scene(model, package.Options(terrain=terrain, apron=2000.0))
    assert scene.ground is not None
    corners = scene.ground.points[scene.ground.tri, :2]
    sides = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
    land = shapely.union_all(shapely.polygons(corners)).area
    assert sides.max() < 3.0 * np.sqrt(land / (8000 / 8))  # a few base spacings, not from hill to hill


def test_missing_cells_fall_back_to_the_apron(tmp_path: Path, extent: tuple[float, float, float, float]) -> None:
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


# Indiana East in US feet, as HEC-RAS writes it (ESRI names, no EPSG code, exact thirds of a metre).
ESRI_WKT = (
    'PROJCS["NAD_1983_StatePlane_Indiana_East_FIPS_1301_Feet",GEOGCS["GCS_North_American_1983",'
    'DATUM["D_North_American_1983",SPHEROID["GRS_1980",6378137.0,298.257222101]],PRIMEM["Greenwich",0.0],'
    'UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["False_Easting",328083.3333333333],PARAMETER["False_Northing",820208.3333333333],'
    'PARAMETER["Central_Meridian",-85.66666666666667],PARAMETER["Scale_Factor",0.9999666666666667],'
    'PARAMETER["Latitude_Of_Origin",37.5],UNIT["Foot_US",0.3048006096012192]]'
)


def test_the_same_projection_written_by_hecras_and_by_gdal() -> None:
    gdal = rasterio.crs.CRS.from_epsg(2965).to_wkt()  # the same, with rounded constants
    assert same_projection(ESRI_WKT, gdal)
    assert same_projection(gdal, ESRI_WKT)
    for other in (2966, 26916, 32616):  # Indiana West, and UTM zone 16 on two datums
        assert not same_projection(ESRI_WKT, rasterio.crs.CRS.from_epsg(other).to_wkt())


def level(height: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    return lambda x, _: np.full(x.shape, height)


def write_hecras_terrain(folder: Path, priorities: bool) -> Path:
    """A terrain as HEC-RAS writes it: a survey over part of a coarser model, listed first in the VRT."""
    write_raster(folder / "survey.tif", 0.0, 100.0, 10, 20, surface=level(1.0))  # the west half
    write_raster(folder / "model.tif", 0.0, 100.0, 20, 20, surface=level(9.0))
    sources = "".join(
        f'<SimpleSource><SourceFilename relativeToVRT="1">{name}</SourceFilename><SourceBand>1</SourceBand>'
        f'<SrcRect xOff="0" yOff="0" xSize="{width}" ySize="20"/>'
        f'<DstRect xOff="0" yOff="0" xSize="{width}" ySize="20"/></SimpleSource>'
        for name, width in (("survey.tif", 10), ("model.tif", 20))
    )
    (folder / "ground.vrt").write_text(
        '<VRTDataset rasterXSize="20" rasterYSize="20"><GeoTransform>0, 5, 0, 100, 0, -5</GeoTransform>'
        f'<VRTRasterBand dataType="Float32" band="1"><NoDataValue>{NODATA}</NoDataValue>{sources}'
        "</VRTRasterBand></VRTDataset>"
    )
    with h5py.File(folder / "ground.hdf", "w") as hdf:
        for k, name in enumerate(("survey", "model")):
            layer = hdf.create_group(f"Terrain/ground.{name}")
            layer.attrs["File"] = np.bytes_(f"{name}.tif")
            if priorities:
                layer.attrs["Priority"] = np.int32(k)
    return folder / "ground.vrt"


@pytest.mark.parametrize("priorities", [True, False])
def test_hecras_terrain_is_read_in_its_order_of_priority(tmp_path: Path, priorities: bool) -> None:
    found = Terrain(write_hecras_terrain(tmp_path, priorities))
    points = np.array([[22.0, 50.0], [77.0, 50.0]])
    np.testing.assert_allclose(found.sample(points, 5.0), [1.0, 9.0])  # the survey, and the model beyond it
    assert found.bounds == pytest.approx((0.0, 0.0, 100.0, 100.0))


def test_other_vrt_is_read_as_written(tmp_path: Path) -> None:
    path = write_hecras_terrain(tmp_path, True)
    path.with_suffix(".hdf").unlink()
    found = Terrain(path)
    np.testing.assert_allclose(found.sample(np.array([[22.0, 50.0]]), 5.0), [9.0])  # the later source is on top


def test_a_terrain_that_is_not_the_meshs_ground_is_noted(tmp_path: Path) -> None:
    model, _ = load("r11_island")
    area = model.areas[0]
    west, south = area.perimeter.min(axis=0) - 50.0
    east, north = area.perimeter.max(axis=0) + 50.0
    size = int((east - west) / CELL) + 1, int((north - south) / CELL) + 1
    path = write_raster(tmp_path / "high.tif", west, north, *size, surface=level(float(area.facepoint_z.max()) + 3.0))
    noted = read_plan(DATA / "r11_island.p01.hdf")
    package.build_scene(noted, package.Options(terrain=str(path)))
    assert any("differs from the ground" in note for note in noted.notes)
