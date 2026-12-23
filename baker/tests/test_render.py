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
from pathlib import Path

import pytest
from conftest import load
from test_package import GODOT, VIEWER

from riverbake import package

NO_DISPLAY = sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


@pytest.mark.skipif(
    not GODOT.is_file() or bool(os.environ.get("CI")) or NO_DISPLAY, reason="needs Godot and a graphics card"
)
# Between them: reaches, a junction, a 2D area, both kinds of tracers, a weir and a gate.
@pytest.mark.parametrize("name", ["c06_network", "u08_sluice_gate"])
def test_viewer_draws_without_errors(name: str, tmp_path: Path) -> None:
    model, scene = load(name)
    baked = package.write(copy.deepcopy(model), scene, tmp_path / f"{name}.river")
    shot = tmp_path / "shot.png"
    command = [str(GODOT), "--path", str(VIEWER), "--", str(baked), "--shot", str(shot), "--frames", "20",
               "--size", "640x360", "--overlay", "--probe", "3"]  # fmt: skip
    run = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
    output = run.stdout + run.stderr
    assert shot.is_file(), output
    assert not [line for line in output.splitlines() if "ERROR" in line], output
