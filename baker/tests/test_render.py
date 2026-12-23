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
import os
import subprocess
import sys
import warnings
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


@needs_window
def test_depth_colours_on_screen_are_those_of_the_legend(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    model, scene = load("u06_junction")
    baked = package.write(copy.deepcopy(model), scene, tmp_path / "u06.river")
    shot = tmp_path / "shot.png"
    middle = str(model.results.time_s[len(model.results.time_s) // 2])
    output = _run(str(baked), "--shot", str(shot), "--frames", "20", "--size", "640x360", "--color", "1",
                  "--time", middle, "--hud", "0", "--tracers", "0", "--look", "0,0,120,0,-89")  # fmt: skip
    assert shot.is_file(), output
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a picture has no map coordinates
        with rasterio.open(shot) as data:
            pixels = data.read()[:3].reshape(3, -1).T.astype(float)
    water = pixels[pixels.max(axis=1) - pixels.min(axis=1) > 80]  # strongly coloured: not ground or sky
    assert len(water) > 2000, f"only {len(water)} water pixels"
    stops = np.array(LEGEND) * 255.0
    ramp = np.concatenate([np.linspace(a, b, 200) for a, b in zip(stops[:-1], stops[1:], strict=True)])
    away = np.sqrt(((water[:, None, :] - ramp[None]) ** 2).sum(axis=2)).min(axis=1)
    # Pixels along the shore are blended with the ground; all others sit on the colour bar.
    assert np.percentile(away, 95) <= 3.0, np.percentile(away, [50, 90, 95, 99])
