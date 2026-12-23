"""The written package, and the viewer's reading of it (needs Godot; set GODOT to its console executable)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest
from conftest import load

from riverbake import cli, package

VIEWER = Path(__file__).resolve().parents[2] / "viewer"
GODOT = Path(os.environ.get("GODOT", "C:/Software/Godot/editor/Godot_v4.8-stable_win64_console.exe"))


@pytest.fixture(scope="module")
def baked(tmp_path_factory: pytest.TempPathFactory) -> Path:
    model, scene = load("u06_junction")
    return package.write(model, scene, tmp_path_factory.mktemp("bake") / "u06.river")


def test_arrays_have_the_sizes_the_viewer_expects(baked: Path) -> None:
    with zipfile.ZipFile(baked) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        size = {name: archive.getinfo(name).file_size for name in archive.namelist()}
    cells = len(manifest["time_s"]) * manifest["n_sections"] * 16
    assert size["results_a.bin"] == size["results_b.bin"] == cells
    for mesh in manifest["meshes"]:
        name = mesh["name"]
        count = size[f"{name}/position.bin"] // 12
        assert size[f"{name}/normal.bin"] == count * 12
        for extra in ("sections", "weights", "data"):
            assert size[f"{name}/{extra}.bin"] == count * 16
    lanes = manifest["lanes"]
    assert size["lanes_position.bin"] == lanes["count"] * lanes["samples"] * 16
    assert lanes["across"] > 0 and lanes["count"] % lanes["across"] == 0  # the same lanes in every route


def test_viewer_coordinates_and_results(baked: Path) -> None:
    model, scene = load("u06_junction")
    with zipfile.ZipFile(baked) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        results = np.frombuffer(archive.read("results_a.bin"), "<f4").reshape(len(model.results.time_s), -1, 4)
    x0, y0, z0 = manifest["origin"]
    section, placed = model.sections[5], scene.placement.placed[5]
    expected = placed.at_station(section.station)
    got = np.array(manifest["sections"][5]["points"])
    np.testing.assert_allclose(got[:, 0] + x0, expected[:, 0], atol=2e-3)
    np.testing.assert_allclose(y0 - got[:, 2], expected[:, 1], atol=2e-3)
    np.testing.assert_allclose(got[:, 1] + z0, section.elevation, atol=2e-3)
    np.testing.assert_allclose(results[..., 0] + z0, model.results.stage, atol=1e-5)
    np.testing.assert_allclose(results[..., 1], model.results.flow, rtol=1e-6)


def test_command_line_reports_errors(tmp_path: Path) -> None:
    assert cli.main(["inspect", str(tmp_path / "missing.p01.hdf")]) == 1


@pytest.mark.skipif(not GODOT.is_file(), reason="Godot not installed")
def test_viewer_mouse_controls(baked: Path) -> None:
    command = [str(GODOT), "--headless", "--path", str(VIEWER), "--script", "res://tests/mouse_test.gd"]
    run = subprocess.run([*command, "--", str(baked)], capture_output=True, text=True, timeout=90, check=False)
    assert run.returncode == 0 and "MOUSE ok" in run.stdout, run.stdout + run.stderr


@pytest.mark.skipif(not GODOT.is_file(), reason="Godot not installed")
def test_viewer_reading_aids_are_in_the_model_units(tmp_path: Path) -> None:
    model, scene = load("ex1_us")
    us = package.write(copy.deepcopy(model), scene, tmp_path / "us.river")
    command = [str(GODOT), "--headless", "--path", str(VIEWER), "--script", "res://tests/reading_test.gd"]
    run = subprocess.run([*command, "--", str(us)], capture_output=True, text=True, timeout=90, check=False)
    assert run.returncode == 0 and "READING ok" in run.stdout, run.stdout + run.stderr


@pytest.mark.skipif(not GODOT.is_file(), reason="Godot not installed")
def test_viewer_toolbar_menus_do_what_they_say(tmp_path: Path) -> None:
    model, scene = load("demo_confluence")
    demo = package.write(copy.deepcopy(model), scene, tmp_path / "demo.river")
    command = [str(GODOT), "--headless", "--path", str(VIEWER), "--script", "res://tests/toolbar_test.gd"]
    run = subprocess.run([*command, "--", str(demo)], capture_output=True, text=True, timeout=90, check=False)
    assert run.returncode == 0 and "TOOLBAR ok" in run.stdout, run.stdout + run.stderr


@pytest.mark.skipif(not GODOT.is_file(), reason="Godot not installed")
def test_viewer_saved_views_flight_and_video_writer(tmp_path: Path) -> None:
    model, scene = load("demo_confluence")
    demo = package.write(copy.deepcopy(model), scene, tmp_path / "demo.river")
    video = tmp_path / "written.avi"
    command = [str(GODOT), "--headless", "--path", str(VIEWER), "--script", "res://tests/views_test.gd"]
    run = subprocess.run(
        [*command, "--", str(video), str(demo)], capture_output=True, text=True, timeout=90, check=False
    )
    assert run.returncode == 0 and "VIEWS ok" in run.stdout, run.stdout + run.stderr
    check_avi(video, 64, 48, 5)


def check_avi(path: Path, width: int, height: int, frames: int) -> None:
    """The headers and the index of a motion JPEG file agree with its contents."""
    data = path.read_bytes()

    def word(at: int) -> int:
        return int.from_bytes(data[at : at + 4], "little")

    assert data[:4] == b"RIFF" and data[8:12] == b"AVI " and word(4) == len(data) - 8
    assert (word(48), word(64), word(68), word(140)) == (frames, width, height, frames)
    index = data.rindex(b"idx1")
    assert word(index + 4) == 16 * frames
    movi = data.index(b"movi")
    for i in range(frames):
        entry = index + 8 + 16 * i
        start, length = movi + word(entry + 8), word(entry + 12)
        assert data[start : start + 4] == b"00dc" and word(start + 4) == length
        assert data[start + 8 : start + 10] == b"\xff\xd8"  # a JPEG picture


@pytest.mark.skipif(not GODOT.is_file(), reason="Godot not installed")
def test_viewer_probe_values_equal_hec_ras(baked: Path) -> None:
    model, _ = load("u06_junction")
    picks = [(0, 0), (12, 24), (30, 57), (42, 144)]
    wanted = ";".join(f"{section},{model.results.time_s[t]:.3f}" for section, t in picks)
    run = subprocess.run(
        [
            str(GODOT),
            "--headless",
            "--path",
            str(VIEWER),
            "--script",
            "res://tests/probe_dump.gd",
            "--",
            str(baked),
            wanted,
        ],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    lines = [line for line in run.stdout.splitlines() if line.startswith("PROBE ")]
    assert len(lines) == len(picks), run.stdout + run.stderr
    for line, (section, t) in zip(lines, picks, strict=True):
        probe = json.loads(line[6:])
        assert probe["stage"] == pytest.approx(model.results.stage[t, section], abs=1e-4)
        assert probe["flow"] == pytest.approx(model.results.flow[t, section], abs=1e-3)
