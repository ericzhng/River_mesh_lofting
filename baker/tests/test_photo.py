"""An aerial photo over the land, kept out of the water."""

from __future__ import annotations

import copy
import json
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import DATA, load

from riverbake import package, photo
from riverbake.hecras import read_plan

rasterio = pytest.importorskip("rasterio")


def write_photo(
    path: Path,
    west: float,
    south: float,
    east: float,
    north: float,
    colour: tuple[int, int, int] = (200, 120, 40),
    cell: float = 2.0,
    placed: bool = True,
    dtype: str = "uint8",
) -> Path:
    """A GeoTIFF of one colour."""
    width, height = int((east - west) / cell), int((north - south) / cell)
    transform = rasterio.transform.from_origin(west, north, cell, cell) if placed else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # writing without map coordinates, on purpose
        with rasterio.open(
            path, "w", driver="GTiff", width=width, height=height, count=3, dtype=dtype, transform=transform
        ) as data:
            data.write(np.broadcast_to(np.array(colour, dtype=dtype)[:, None, None], (3, height, width)))
    return path


def around(points: np.ndarray, margin: float) -> tuple[float, float, float, float]:
    return (*(points.min(axis=0) - margin), *(points.max(axis=0) + margin))


def stored(baked: Path) -> tuple[dict[str, Any], np.ndarray, bytes]:
    """The manifest entry of the photo, its mask and its pixels."""
    with zipfile.ZipFile(baked) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        entry = manifest["photo"]
        entry["west"] = entry["origin"][0] + manifest["origin"][0]
        entry["north"] = manifest["origin"][1] - entry["origin"][1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with rasterio.MemoryFile(archive.read("photo_mask.png")) as memory, memory.open() as data:
                mask = data.read(1)
        return entry, mask, archive.read("photo.dxt1")


def shown(entry: dict[str, Any], mask: np.ndarray, x: float, y: float) -> int:
    """The mask's value at a map point."""
    column = int((x - entry["west"]) / entry["size"][0] * mask.shape[1])
    row = int((entry["north"] - y) / entry["size"][1] * mask.shape[0])
    return int(mask[row, column])


def decode(data: bytes, rows: int, columns: int) -> np.ndarray:
    """The top level of DXT1 blocks as (rows, columns, 3)."""
    count = (rows // 4) * (columns // 4)
    block = np.frombuffer(data[: 8 * count], dtype=[("colour", "<u2", 2), ("index", "<u4")])
    c = block["colour"].astype(float)
    ends = np.stack([(c // 2048) / 31, (c // 32 % 64) / 63, (c % 32) / 31], axis=-1) * 255.0
    first, second = ends[:, 0], ends[:, 1]
    palette = np.stack([first, second, (2 * first + second) / 3, (first + 2 * second) / 3], axis=1)
    index = (block["index"][:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    pixels = np.take_along_axis(palette, index[..., None].astype(int), axis=1)
    return pixels.reshape(rows // 4, columns // 4, 4, 4, 3).swapaxes(1, 2).reshape(rows, columns, 3)


def test_compression_keeps_colours_and_stores_every_mipmap() -> None:
    y, x = np.mgrid[0:64, 0:128]
    rgb = np.stack([2 * x, 3 * y, 255 - x], axis=-1).astype(np.uint8)
    blocks, _ = photo.Photo(0.0, 0.0, 128.0, 64.0, rgb, np.ones((32, 64), np.float32), "").encode()
    # 128 x 64, 64 x 32, ... 2 x 1, 1 x 1, each filled up to whole blocks of 4 x 4.
    levels = [(max(64 >> k, 1), max(128 >> k, 1)) for k in range(8)]
    assert len(blocks) == sum(8 * -(-h // 4) * -(-w // 4) for h, w in levels)
    error = decode(blocks, 64, 128) - rgb
    assert np.abs(error).max() <= 12 and np.sqrt((error**2).mean()) <= 4


@pytest.mark.parametrize(
    ("depths", "area"),
    [((1, -1, -1), 0.125), ((-1, 1, -1), 0.125), ((-1, -1, 1), 0.125), ((1, 1, -1), 0.375), ((1, -1, 1), 0.375),
     ((-1, 1, 1), 0.375), ((1, 1, 1), 0.5), ((-1, -1, -1), 0.0)],
)  # fmt: skip
def test_only_the_wet_part_of_a_triangle_counts(depths: tuple[int, int, int], area: float) -> None:
    corners = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
    total = 0.0
    for part in photo._wet_parts(corners, np.array([depths], dtype=float)):
        for p in part:
            next_x, next_y = np.roll(p[:, 0], -1), np.roll(p[:, 1], -1)
            total += abs(float((p[:, 0] * next_y - next_x * p[:, 1]).sum())) / 2.0
    assert total == pytest.approx(area)


def test_photo_is_hidden_over_the_channel_and_shown_on_the_land(tmp_path: Path) -> None:
    model = copy.deepcopy(load("u06_junction")[0])
    cuts = np.concatenate([s.cut_line for s in model.sections])
    picture = write_photo(tmp_path / "photo.tif", *around(cuts, 100.0))
    scene = package.build_scene(model, package.Options(image=picture))
    entry, mask, blocks = stored(package.write(model, scene, tmp_path / "u06.river"))
    assert entry["pixels"][0] % 4 == 0 and entry["pixels"][1] % 4 == 0
    np.testing.assert_allclose(decode(blocks, entry["pixels"][1], entry["pixels"][0])[0, 0], (200, 120, 40), atol=5)
    lowest = model.results.stage.min(axis=0)
    midstream, banks = [], []
    # Not the first and last section of a reach: where the river ends, the edge of the mask is soft.
    for i in [i for reach in model.reaches for i in reach.sections[1:-1]]:
        section, placed = model.sections[i], scene.placement.placed[i]
        middle = 0.5 * (section.station[0] + section.station[-1])
        centre, bank = placed.at_station(np.array([middle, section.station[0]]))
        assert lowest[i] > section.elevation.min() and lowest[i] < section.elevation[0]
        midstream.append(shown(entry, mask, *centre))
        banks.append(shown(entry, mask, *(bank + 6.0 * (bank - centre) / np.linalg.norm(bank - centre))))
    assert max(midstream) == 0
    assert np.median(banks) == 255


@pytest.mark.parametrize("on_terrain", [False, True])
def test_photo_in_a_2d_area_hides_only_what_stays_under_water(tmp_path: Path, on_terrain: bool) -> None:
    model = read_plan(DATA / "r11_island.p01.hdf")
    (area,) = model.areas
    level = float(area.min_z.max()) + 1.0
    dry = area.centres[:, 1] > 0.0  # the northern half
    area.stage[:] = np.where(dry, area.min_z, level)
    options = package.Options(image=write_photo(tmp_path / "photo.tif", *around(area.facepoints, 20.0), cell=1.0))
    low, high = area.facepoints.min(axis=0), area.facepoints.max(axis=0)
    if on_terrain:  # ground rising to the east meets the water at x = 502
        options.terrain = tmp_path / "slope.tif"
        width, height = np.ceil(high - low + 40.0).astype(int)
        x = low[0] - 20.0 + np.arange(width) + 0.5
        transform = rasterio.transform.from_origin(low[0] - 20.0, low[1] - 20.0 + height, 1.0, 1.0)
        with rasterio.open(options.terrain, "w", driver="GTiff", width=width, height=height, count=1,
                           dtype="float64", transform=transform) as data:  # fmt: skip
            data.write(np.tile(level + 0.05 * (x - 502.0), (height, 1)), 1)
    scene = package.build_scene(model, options)
    assert scene.areas[0].bed is not on_terrain
    entry, mask, _ = stored(package.write(model, scene, tmp_path / "r11.river"))
    south, north = 0.5 * low[1], 0.5 * high[1]
    assert shown(entry, mask, 450.0, north) == 255
    assert shown(entry, mask, 450.0, south) == 0
    if on_terrain:
        assert shown(entry, mask, 497.0, south) == 0
        assert shown(entry, mask, 507.0, south) == 255


def test_photo_that_cannot_be_placed_is_refused_or_noted(tmp_path: Path) -> None:
    model = copy.deepcopy(load("u06_junction")[0])
    far = write_photo(tmp_path / "far.tif", 9e6, 9e6, 9e6 + 100.0, 9e6 + 100.0)
    scene = package.build_scene(model, package.Options(image=far))
    assert scene.photo is None and "Photo ignored: it does not overlap the model." in model.notes
    with zipfile.ZipFile(package.write(model, scene, tmp_path / "u06.river")) as archive:
        assert json.loads(archive.read("manifest.json"))["photo"] is None and "photo.dxt1" not in archive.namelist()
    box = around(np.concatenate([s.cut_line for s in model.sections]), 10.0)
    unplaced = write_photo(tmp_path / "unplaced.tif", *box, placed=False)
    with pytest.raises(ValueError, match="no map coordinates"):
        package.build_scene(model, package.Options(image=unplaced))
    deep = write_photo(tmp_path / "deep.tif", *box, dtype="uint16")
    with pytest.raises(ValueError, match="8-bit"):
        package.build_scene(model, package.Options(image=deep))
    with pytest.raises(FileNotFoundError):
        package.build_scene(model, package.Options(image=tmp_path / "missing.tif"))
