r"""Module: test_render

Description: The viewer in a real window. A shader error fails no headless test, so draw two packages for a
few frames and look for error lines. Needs Godot (set ``GODOT``) and a graphics card.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest
from conftest import load
from test_package import GODOT, VIEWER

from riverbake import package

NO_DISPLAY = sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
needs_window = pytest.mark.skipif(
    not GODOT.is_file() or bool(os.environ.get("CI")) or NO_DISPLAY, reason="needs Godot and a graphics card"
)
# The stops of viewer/scripts/legend.gd, as shown on screen.
LEGEND = [(0.10, 0.13, 0.55), (0.05, 0.50, 0.80), (0.15, 0.75, 0.35), (0.97, 0.85, 0.10), (0.85, 0.12, 0.08)]


def _run(*args: str) -> str:
    command = [str(GODOT), "--path", str(VIEWER), "--", *args, "--quality", "medium"]
    run = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
    return run.stdout + run.stderr


@needs_window
# Between them: reaches, a junction, a 2D area, both kinds of tracers, a weir and a gate.
@pytest.mark.parametrize("name", ["c06_network", "u08_sluice_gate"])
def test_viewer_draws_without_errors(name: str, tmp_path: Path) -> None:
    model, scene = load(name)
    baked = package.write(copy.deepcopy(model), scene, tmp_path / f"{name}.river")
    shot = tmp_path / "shot.png"
    output = _run(str(baked), "--shot", str(shot), "--frames", "20", "--size", "640x360", "--overlay", "--probe", "3")
    assert shot.is_file(), output
    assert not [line for line in output.splitlines() if "ERROR" in line], output


def _picture(shot: Path) -> np.ndarray:
    """(rows, columns, 3) colours of a saved picture."""
    rasterio = pytest.importorskip("rasterio")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a picture has no map coordinates
        with rasterio.open(shot) as data:
            return np.moveaxis(data.read()[:3], 0, -1).astype(float)


def _coloured(pixels: np.ndarray) -> np.ndarray:
    """Which pixels carry a data colour, not the grey of the ground or the pale sky."""
    return np.asarray(pixels.max(axis=-1) - pixels.min(axis=-1) > 80)


@needs_window
def test_nothing_is_drawn_while_paused_and_still(tmp_path: Path) -> None:
    model, scene = load("u08_sluice_gate")
    baked = package.write(copy.deepcopy(model), scene, tmp_path / "u08.river")
    command = [str(GODOT), "--path", str(VIEWER), "--script", "res://tests/rest_test.gd", "--", str(baked)]
    run = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
    assert run.returncode == 0 and "REST ok" in run.stdout, run.stdout + run.stderr


@needs_window
def test_depth_colours_on_screen_are_those_of_the_legend(tmp_path: Path) -> None:
    model, scene = load("u06_junction")
    baked = package.write(copy.deepcopy(model), scene, tmp_path / "u06.river")
    shot = tmp_path / "shot.png"
    middle = str(model.results.time_s[len(model.results.time_s) // 2])
    output = _run(str(baked), "--shot", str(shot), "--frames", "20", "--size", "640x360", "--color", "1",
                  "--time", middle, "--hud", "0", "--tracers", "0", "--look", "0,0,120,0,-89")  # fmt: skip
    assert shot.is_file(), output
    pixels = _picture(shot).reshape(-1, 3)
    water = pixels[_coloured(pixels)]
    assert len(water) > 2000, f"only {len(water)} water pixels"
    stops = np.array(LEGEND) * 255.0
    ramp = np.concatenate([np.linspace(a, b, 200) for a, b in zip(stops[:-1], stops[1:], strict=True)])
    away = np.sqrt(((water[:, None, :] - ramp[None]) ** 2).sum(axis=2)).min(axis=1)
    # Pixels along the shore are blended with the ground; all others sit on the colour bar.
    assert np.percentile(away, 95) <= 3.0, np.percentile(away, [50, 90, 95, 99])


@needs_window
def test_shoreline_runs_through_cells_and_dry_cells_stay_dry(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    model = copy.deepcopy(load("r11_island")[0])
    (area,) = model.areas
    level = float(area.min_z.max()) + 1.0
    dry = area.centres[:, 1] > 0.0  # the northern half; the cells meet along y = 0
    area.stage[:] = np.where(dry, area.min_z, level)  # a dry cell has its lowest ground as level
    area.velocity[:] = 0.0
    # Ground rising to the east meets the water at x = 502, inside a column of 5 m cells.
    raster = tmp_path / "slope.tif"
    low = area.facepoints.min(axis=0) - 20.0
    width, height = np.ceil(area.facepoints.max(axis=0) + 20.0 - low).astype(int)
    x = low[0] + np.arange(width) + 0.5
    transform = rasterio.transform.from_origin(low[0], low[1] + height, 1.0, 1.0)
    with rasterio.open(raster, "w", driver="GTiff", width=width, height=height, count=1, dtype="float64",
                       transform=transform) as data:  # fmt: skip
        data.write(np.tile(level + 0.05 * (x - 502.0), (height, 1)), 1)
    baked = package.write(model, package.build_scene(model, package.Options(terrain=raster)), tmp_path / "s.river")
    with zipfile.ZipFile(baked) as archive:
        x0, y0, _ = json.loads(archive.read("manifest.json"))["origin"]

    def view(east: float, north: float) -> np.ndarray:
        """Which pixels are water, looking straight down on a map point from 100 m (0.32 m a pixel)."""
        shot = tmp_path / "shot.png"
        output = _run(str(baked), "--shot", str(shot), "--frames", "20", "--size", "640x360", "--color", "1",
                      "--hud", "0", "--tracers", "0", "--look", f"{east - x0},{y0 - north},100,0,-89")  # fmt: skip
        assert shot.is_file() and "ERROR" not in output, output
        return _coloured(_picture(shot))

    shore = view(502.0, -27.5)  # the shoreline runs north-south through the middle of the picture
    assert shore[180, 300:314].all() and not shore[180, 327:340].any()
    split = view(470.0, 0.0)  # wet cells below the middle of the picture, dry ones above
    assert split[190:200, 320].all() and not split[160:170, 320].any()


@needs_window
def test_photo_shows_on_the_land_but_not_in_a_map_view(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    model = copy.deepcopy(load("u06_junction")[0])
    cuts = np.concatenate([s.cut_line for s in model.sections])
    west, south = cuts.min(axis=0) - 100.0
    east, north = cuts.max(axis=0) + 100.0
    picture = tmp_path / "photo.tif"  # magenta: in no texture and on no colour bar
    width, height = int(east - west), int(north - south)
    transform = rasterio.transform.from_origin(west, north, 1.0, 1.0)
    with rasterio.open(picture, "w", driver="GTiff", width=width, height=height, count=3, dtype="uint8",
                       transform=transform) as data:  # fmt: skip
        data.write(np.broadcast_to(np.array([220, 20, 220], "uint8")[:, None, None], (3, height, width)))
    scene = package.build_scene(model, package.Options(image=picture))
    baked = package.write(model, scene, tmp_path / "u06.river")
    shares = []
    for colour in ("0", "1"):
        shot = tmp_path / f"shot{colour}.png"
        output = _run(str(baked), "--shot", str(shot), "--frames", "20", "--size", "640x360", "--hud", "0",
                      "--color", colour, "--look", "0,0,400,0,-89")  # fmt: skip
        assert shot.is_file(), output
        assert not [line for line in output.splitlines() if "ERROR" in line], output
        red, green, blue = np.moveaxis(_picture(shot), -1, 0)
        shares.append(float(((red - green > 40) & (blue - green > 40)).mean()))
    assert shares[0] > 0.1 and shares[1] < 0.001, shares
