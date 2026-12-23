"""The land as a block: cut straight at the ends of the river, with sides and faces of water."""

from __future__ import annotations

import copy
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import shapely
from conftest import load

from riverbake import block, package
from riverbake.junction import footprint
from riverbake.mesh import drop_upright


@pytest.mark.parametrize(
    ("name", "count"), [("u06_junction", 3), ("demo_confluence", 3), ("c06_network", 3), ("u07_weir", 2)]
)
def test_land_is_cut_at_every_end_of_the_river(name: str, count: int) -> None:
    model, scene = load(name)
    assert len(scene.ends) == count and scene.ground is not None
    for end in scene.ends:
        strip = scene.reaches[end.reach]
        line, inner = strip.xy[end.row], strip.xy[1 if end.row == 0 else -2]
        # Nothing of the ground lies beyond the section, next to it.
        middle = line.mean(axis=0)
        onward = middle - inner.mean(axis=0)
        onward /= np.linalg.norm(onward)
        beyond = middle + 5.0 * onward
        ground = shapely.MultiPolygon([shapely.Polygon(p) for p in scene.ground.points[scene.ground.tri, :2]])
        assert not shapely.intersects_xy(ground, *beyond)
        assert shapely.intersects_xy(end.cap, *beyond)


def test_cut_leaves_no_hook_where_a_2d_area_widens_the_land() -> None:
    _, scene = load("u07_weir")
    strip = scene.reaches[0]
    width = 30.0
    line = strip.xy[0]
    along = (line[-1] - line[0]) / np.linalg.norm(line[-1] - line[0])
    onward = line.mean(axis=0) - strip.xy[1].mean(axis=0)
    onward /= np.linalg.norm(onward)
    # A 2D area beside the river whose land joins the river's and reaches just past the line of the first section.
    corner = line[-1] + 40.0 * along - 25.0 * onward
    steps = [(0.0, 0.0), (200.0, 0.0), (200.0, 80.0), (0.0, 80.0)]
    area = shapely.Polygon([corner + a * along - b * onward for a, b in steps])
    model, _ = load("u07_weir")
    end = next(e for e in block.free_ends(model, scene.reaches, width, area) if e.row == 0)
    land = shapely.difference(shapely.buffer(shapely.union(area, footprint([strip])), width), end.cap)
    # Nothing is left beyond the line of the section on the area's side.
    out = line[-1] + 0.5 * onward
    beyond = shapely.Polygon([out, out + 1000.0 * along, out + 1000.0 * along + 200.0 * onward, out + 200.0 * onward])
    assert shapely.intersection(land, beyond).area < 1.0


def test_sides_reach_one_base_and_follow_the_bed_across_the_river() -> None:
    _, scene = load("u06_junction")
    assert scene.sides is not None and scene.ground is not None
    base = scene.sides[..., 2].min()
    # Every wall is two triangles: two corners on top and one at the base, then one on top and two below.
    low = np.sum(np.isclose(scene.sides[..., 2], base), axis=1)
    assert set(low) == {1, 2} and np.sum(low == 1) == np.sum(low == 2)
    assert base <= scene.ground.points[:, 2].min() - 4.0
    corners = {tuple(p) for p in np.round(scene.sides.reshape(-1, 3), 3)}
    for end in scene.ends:
        strip = scene.reaches[end.reach]
        row = np.round(np.column_stack([strip.xy[end.row], strip.z[end.row]]), 3)
        assert all(tuple(p) in corners for p in row)


def test_no_side_stands_along_the_channel() -> None:
    _, scene = load("demo_confluence")
    assert scene.sides is not None
    inner = scene.reaches[0].xy[len(scene.reaches[0].xy) // 2]  # a row in the middle of a reach
    walls = scene.sides[..., :2].reshape(-1, 2)
    nearest = np.linalg.norm(walls[:, None, :] - inner[None], axis=2).min()
    assert nearest > 5.0


def test_water_face_stands_on_the_bed_of_the_end_row() -> None:
    _, scene = load("u06_junction")
    strip = scene.reaches[0]
    face = block.water_face(strip, 0)
    count = strip.z.shape[1]
    np.testing.assert_array_equal(face.z[:count], strip.z[0])
    np.testing.assert_array_equal(face.points[:count], face.points[count:])
    np.testing.assert_array_equal(face.flow[:, 0], np.repeat([0.0, 1.0], count))
    assert len(face.tri) == 2 * (count - 1) and face.tri.max() == 2 * count - 1


def test_package_holds_the_sides_and_faces_only_where_there_is_ground(tmp_path: Path) -> None:
    model, scene = load("u06_junction")
    assert scene.sides is not None
    with zipfile.ZipFile(package.write(copy.deepcopy(model), scene, tmp_path / "u06.river")) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["has_sides"] and manifest["water_faces"] == ["face_0", "face_1", "face_2"]
        assert archive.getinfo("sides/position.bin").file_size == 9 * 4 * len(scene.sides)
    bare = copy.deepcopy(model)
    without = package.build_scene(bare, package.Options(apron=0.0))
    with zipfile.ZipFile(package.write(bare, without, tmp_path / "bare.river")) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert not manifest["has_sides"] and manifest["water_faces"] == []
        assert "sides/position.bin" not in archive.namelist()


def test_land_around_a_2d_area_alone_has_sides_and_no_faces() -> None:
    _, scene = load("r11_island")
    assert scene.sides is not None and len(scene.sides) and scene.ends == []


def test_thin_triangles_go_only_when_asked() -> None:
    xy = np.array([[0.0, 0.0], [100.0, 0.0], [50.0, 1.0e-4], [50.0, 10.0]])
    tri = np.array([[0, 1, 2], [0, 1, 3]])
    assert len(drop_upright(xy, tri)) == 2
    np.testing.assert_array_equal(drop_upright(xy, tri, 1.0e-3), tri[1:])
