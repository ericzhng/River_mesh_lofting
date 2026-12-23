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
from test_package import GODOT, VIEWER, check_avi

from riverbake import package

NO_DISPLAY = sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
needs_window = pytest.mark.skipif(
    not GODOT.is_file() or bool(os.environ.get("CI")) or NO_DISPLAY, reason="needs Godot and a graphics card"
)


def _run(*args: str) -> str:
    # Settings the user saved earlier must not change what a test sees; an option given again wins.
    settings = ["--quality", "medium", "--water", "natural", "--sun", "145,42"]
    command = [str(GODOT), "--path", str(VIEWER), "--", *settings, *args]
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
            return np.asarray(np.moveaxis(data.read()[:3], 0, -1), dtype=float)


def _coloured(pixels: np.ndarray) -> np.ndarray:
    """Which pixels carry a data colour, not the grey of the ground or the pale sky."""
    return np.asarray(pixels.max(axis=-1) - pixels.min(axis=-1) > 30)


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
    output = _run(str(baked), "--shot", str(shot), "--frames", "20", "--size", "1280x720", "--color", "1",
                  "--time", middle, "--tracers", "0", "--look", "0,0,120,0,-89")  # fmt: skip
    assert shot.is_file(), output
    picture = _picture(shot)
    # The legend's bar stands left of the map: read the colours of its bands from the picture itself.
    bar = picture[60:240, 842]
    bands = [c for c, n in zip(*np.unique(bar, axis=0, return_counts=True), strict=True) if n >= 15]
    assert len([c for c in bands if _coloured(c)]) >= 4, bands
    water = picture[250:540].reshape(-1, 3)
    water = water[_coloured(water)]
    assert len(water) > 2000, f"only {len(water)} water pixels"
    away = np.sqrt(((water[:, None, :] - np.array(bands)[None]) ** 2).sum(axis=2))
    # Pixels along the shore are blended with the ground; all others have the colour of a band.
    assert np.percentile(away.min(axis=1), 95) <= 3.0, np.percentile(away.min(axis=1), [50, 90, 95, 99])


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


def _weir_picture(tmp_path: Path, look: str, *args: str) -> np.ndarray:
    """A picture of the flume with the weir while water pours over it, without tracers."""
    model, scene = load("u07_weir")
    baked = package.write(copy.deepcopy(model), scene, tmp_path / "u07.river")
    shot = tmp_path / "shot.png"
    output = _run(str(baked), "--shot", str(shot), "--frames", "20", "--size", "640x360", "--hud", "0",
                  "--tracers", "0", "--time", str(model.results.time_s[13]), "--look", look, *args)  # fmt: skip
    assert shot.is_file(), output
    assert not [line for line in output.splitlines() if "ERROR" in line], output
    return _picture(shot)


@needs_window
def test_water_foams_below_a_weir(tmp_path: Path) -> None:
    pixels = _weir_picture(tmp_path, "60,0,60,0,-89")  # the weir's downstream face is at column 293
    below = pixels[158:202, 296:308].mean()
    above = pixels[158:202, 240:260].mean()
    assert below > above + 60.0, (below, above)


@needs_window
def test_water_goes_from_clear_to_muddy(tmp_path: Path) -> None:
    def colour(water: str) -> np.ndarray:
        pixels = _weir_picture(tmp_path, "20,0,60,0,-89", "--water", water)
        return np.asarray(pixels[158:202, 40:200].mean(axis=(0, 1)))

    clear, muddy = colour("clear"), colour("muddy")
    assert clear[2] > clear[0] + 30.0, clear  # blue over red
    assert muddy[0] > muddy[2] + 20.0, muddy  # red over blue


@needs_window
def test_water_mirrors_a_bridge_above_low_quality(tmp_path: Path) -> None:
    model, scene = load("u12_bridge")
    baked = package.write(copy.deepcopy(model), scene, tmp_path / "u12.river")

    def view(quality: str) -> np.ndarray:
        shot = tmp_path / f"{quality}.png"
        output = _run(str(baked), "--shot", str(shot), "--frames", "20", "--size", "640x360", "--hud", "0",
                      "--tracers", "0", "--time", str(model.results.time_s[34]), "--look", "55,0,35,-90,-14",
                      "--quality", quality)  # fmt: skip
        assert shot.is_file() and "ERROR" not in output, output
        return _picture(shot)

    sky, scenery = view("low"), view("medium")
    # Below the deck the water shows the concrete, not the blue of the sky.
    below_deck = (slice(240, 290), slice(180, 240))
    assert sky[below_deck][..., 2].mean() > scenery[below_deck][..., 2].mean() + 10.0
    # Open water mirrors the sky at both levels.
    ahead = (slice(300, 340), slice(290, 350))
    np.testing.assert_allclose(sky[ahead].mean(axis=(0, 1)), scenery[ahead].mean(axis=(0, 1)), atol=5.0)


@needs_window
# Arrows along the tracer lanes of a channel, and on a lattice over 2D cells: two shaders.
@pytest.mark.parametrize("name,look", [("u06_junction", "0,0,120,0,-89"), ("r11_island", "0,0,300,0,-89")])
def test_flow_arrows_are_drawn_on_the_water(name: str, look: str, tmp_path: Path) -> None:
    model, scene = load(name)
    baked = package.write(copy.deepcopy(model), scene, tmp_path / f"{name}.river")
    white = {}
    for kind in ("arrows", "0"):
        shot = tmp_path / f"{kind}.png"
        output = _run(str(baked), "--shot", str(shot), "--frames", "20", "--size", "640x360", "--hud", "0",
                      "--color", "1", "--tracers", kind, "--look", look,
                      "--time", str(model.results.time_s[len(model.results.time_s) // 2]))  # fmt: skip
        assert shot.is_file(), output
        assert not [line for line in output.splitlines() if "ERROR" in line], output
        white[kind] = int((_picture(shot).min(axis=-1) > 235).sum())
    assert white["arrows"] > 100 and white["0"] < 10, white


@needs_window
def test_ray_traced_reflections_draw_without_errors(tmp_path: Path) -> None:
    model, scene = load("u08_sluice_gate")  # with gates, which move
    baked = package.write(copy.deepcopy(model), scene, tmp_path / "u08.river")
    output = _run(str(baked), "--rays", "1", "--bench", "30", "--size", "640x360")
    if "cannot trace rays" in output:
        pytest.skip("this graphics card cannot trace rays")
    bench = json.loads(output.split("BENCH ")[1].splitlines()[0])
    assert bench["rays_ms"] > 0.0, output  # rays were traced
    assert not [line for line in output.splitlines() if "ERROR" in line], output


@needs_window
def test_ray_tracing_leaves_the_arrows_whole(tmp_path: Path) -> None:
    model, scene = load("u06_junction")
    baked = package.write(copy.deepcopy(model), scene, tmp_path / "u06.river")
    white = []
    for rays in ("0", "1"):
        shot = tmp_path / f"rays{rays}.png"
        output = _run(str(baked), "--shot", str(shot), "--frames", "20", "--size", "640x360", "--hud", "0",
                      "--color", "1", "--tracers", "arrows", "--look", "0,0,120,0,-60", "--rays", rays,
                      "--time", str(model.results.time_s[len(model.results.time_s) // 2]))  # fmt: skip
        if "cannot trace rays" in output:
            pytest.skip("this graphics card cannot trace rays")
        assert shot.is_file(), output
        white.append(int((_picture(shot).min(axis=-1) > 235).sum()))
    assert white[0] > 100 and white[1] >= 0.95 * white[0], white


@needs_window
def test_pictures_and_video_from_the_running_app(tmp_path: Path) -> None:
    model, scene = load("demo_confluence")
    baked = package.write(copy.deepcopy(model), scene, tmp_path / "demo.river")
    command = [str(GODOT), "--path", str(VIEWER), "--script", "res://tests/export_test.gd", "--"]
    outputs = [str(tmp_path / name) for name in ("picture.png", "video.avi", "window.png")]
    run = subprocess.run([*command, *outputs, str(baked)], capture_output=True, text=True, timeout=120, check=False)
    assert run.returncode == 0 and "EXPORT ok" in run.stdout, run.stdout + run.stderr
    assert not [line for line in (run.stdout + run.stderr).splitlines() if "ERROR" in line], run.stdout + run.stderr


@needs_window
def test_map_picture_and_tour_from_the_command_line(tmp_path: Path) -> None:
    model, scene = load("demo_confluence")
    baked = package.write(copy.deepcopy(model), scene, tmp_path / "demo.river")
    width, height = 3000, 1688  # more than the window, and no multiple of it
    figure = tmp_path / "map.png"
    output = _run(str(baked), "--mode", "map", "--color", "1", "--figure", str(figure), "--size", f"{width}x{height}")
    assert figure.is_file(), output
    picture = _picture(figure)
    assert picture.shape[:2] == (height, width)

    # The scale bar, bottom left: as long as its label says. It is light and black quarters on a dark panel.
    per_pixel = float(output.split("(map: ")[1].split(" m per pixel")[0])
    factor = height / 1080
    row = picture[round((1080 - 24 - 40 + 27.5) * factor)]
    bar = (row.min(axis=-1) > 200) | (row.max(axis=-1) < 20)
    start = round((24 + 12) * factor) + 1
    assert bar[start]
    end = start + int(np.argmin(bar[start:]))
    metres = (end - start + 1) * per_pixel
    nice = [f * 10**k for k in range(5) for f in (1, 2, 5)]
    assert min(abs(metres - n) for n in nice) <= 2 * per_pixel, metres

    camera = {"mode": "bird", "target": [0, 10, 0], "distance": 900, "yaw": 0, "pitch": -0.8, "exaggeration": 1}
    views = [
        {"name": "far", "camera": camera, "time": 0},
        {"name": "near", "camera": {**camera, "distance": 200}, "time": 3600},
    ]
    (tmp_path / "demo.views.json").write_text(json.dumps({"views": views}), encoding="utf-8")
    video = tmp_path / "tour.avi"
    output = _run(str(baked), "--tour", str(video), "--size", "320x180", "--seconds", "1")
    assert video.is_file(), output
    check_avi(video, 320, 180, 120)  # 1.5 s at each of two views and 1 s between, at 30 a second
    assert not [line for line in output.splitlines() if "ERROR" in line], output
