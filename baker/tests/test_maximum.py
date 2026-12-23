r"""Module: test_maximum

Description: The maximum flood: HEC-RAS's own maxima, stored in a package as a row beside the output times.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest
from conftest import DATA, load
from test_package import GODOT, VIEWER

from riverbake import cli, package
from riverbake.hecras import read_plan

OUTPUT = "Results/Unsteady/Output/Output Blocks/Base Output"
SUMMARY = f"{OUTPUT}/Summary Output/Cross Sections/Maximum Water Surface"
SERIES = f"{OUTPUT}/Unsteady Time Series/Cross Sections/Water Surface"


def altered(tmp_path: Path, name: str = "other.p02.hdf") -> Path:
    """A copy of the u06 plan to change."""
    return Path(shutil.copy(DATA / "u06_junction.p01.hdf", tmp_path / name))


def rows(archive: zipfile.ZipFile, entry: str, columns: int) -> np.ndarray:
    return np.frombuffer(archive.read(entry), "<f4").reshape(-1, columns, 4)


@pytest.mark.parametrize("name", ["demo_confluence", "u06_junction", "c06_network"])
def test_maxima_are_at_or_just_above_the_output_times(name: str) -> None:
    res = load(name)[0].results
    assert res.max_stage is not None
    # A maximum read in another order than the time series would be metres off.
    above = res.max_stage - res.stage.max(axis=0)
    assert above.min() > -1e-4 and above.max() < 0.3, (above.min(), above.max())


def test_maxima_of_cells_are_at_or_above_the_output_times() -> None:
    (area,) = load("r11_island")[0].areas
    assert area.max_stage is not None and area.max_stage.shape == (len(area.centres),)
    assert (area.max_stage >= area.stage.max(axis=0) - 1e-4).all()


def test_a_peak_between_output_times_is_kept(tmp_path: Path) -> None:
    path = altered(tmp_path, "peak.p01.hdf")
    with h5py.File(path, "r+") as hdf:
        values = hdf[SUMMARY][()]
        values[0] = hdf[SERIES][()].max(axis=0) + 0.5
        hdf[SUMMARY][...] = values
    model = read_plan(path)
    out = package.write(model, package.build_scene(model, package.Options()), tmp_path / "peak.river")
    with zipfile.ZipFile(out) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        n = manifest["n_sections"]
        series, peak, shape = (rows(archive, f"{name}.bin", n) for name in ("results_a", "max_a", "max_b"))
    assert manifest["maximum"] and len(series) == len(manifest["time_s"]) and len(peak) == 1
    z0 = manifest["origin"][2]
    np.testing.assert_allclose(peak[0, :, 0] + z0, model.results.stage.max(axis=0) + 0.5, atol=1e-4)
    assert not peak[0, :, 1:].any()  # at rest
    assert (shape[0, :, 3] > 0.0).all() and (shape[0, :, 0] < shape[0, :, 1]).all()  # width and wet limits
    assert manifest["max"]["stage_high"] >= peak[0, :, 0].max()


def test_without_stored_maxima_the_output_times_serve(tmp_path: Path) -> None:
    path = altered(tmp_path, "bare.p01.hdf")
    with h5py.File(path, "r+") as hdf:
        del hdf[SUMMARY]
    model = read_plan(path)
    assert model.results.max_stage is None
    np.testing.assert_array_equal(model.results.peak_stage, model.results.stage.max(axis=0))
    assert any("no maxima" in note for note in model.notes)


def test_maximum_of_cells_goes_into_the_package(tmp_path: Path) -> None:
    model, scene = load("r11_island")
    (area,) = model.areas
    with zipfile.ZipFile(package.write(model, scene, tmp_path / "r11.river")) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        raw = np.frombuffer(archive.read("cells_max_a.bin"), "<u2").reshape(-1, 4)[: len(area.centres)]
        kept = len(archive.read("cells_a.bin")) // len(archive.read("cells_max_a.bin"))
    assert kept == len(manifest["time_s"])
    stored = manifest["cells"]["a"]
    values = np.array(stored["low"]) + raw / 65535.0 * np.array(stored["span"])
    depth = np.maximum(area.peak_stage - area.min_z, 0.0)
    np.testing.assert_allclose(values[:, 3], np.where(depth > package.FILM, depth, 0.0), atol=1e-3)
    np.testing.assert_allclose(values[:, 0] + manifest["origin"][2], area.peak_stage, atol=1e-3)
    np.testing.assert_allclose(values[:, 1:3], 0.0, atol=1e-6)
    assert manifest["max"]["depth"] >= depth.max() - 1e-9


def test_maxima_of_two_plans_are_compared(tmp_path: Path) -> None:
    other = altered(tmp_path)
    with h5py.File(other, "r+") as hdf:
        hdf[SERIES][...] = hdf[SERIES][()] + 0.25
        values = hdf[SUMMARY][()]
        values[0] += 0.4  # its peaks rise more than its outputs
        hdf[SUMMARY][...] = values
    out = tmp_path / "both.river"
    assert cli.main(["bake", str(DATA / "u06_junction.p01.hdf"), "--compare", str(other), "-o", str(out)]) == 0
    with zipfile.ZipFile(out) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        change = rows(archive, "max_c.bin", manifest["n_sections"])[0]
    ours = load("u06_junction")[0].results
    assert ours.max_stage is not None
    expected = np.fmax(ours.stage.max(axis=0) + 0.25, ours.max_stage + 0.4) - ours.peak_stage
    np.testing.assert_allclose(change[:, 0], expected, atol=1e-4)
    assert (change[:, 1] == 1.0).all()
    assert manifest["compare"]["max_change"] == pytest.approx(expected.max(), abs=1e-4)


@pytest.mark.skipif(not GODOT.is_file(), reason="Godot not installed")
def test_viewer_shows_the_maximum_and_leaves_it_again(tmp_path: Path) -> None:
    model, scene = load("u08_sluice_gate")
    baked = package.write(copy.deepcopy(model), scene, tmp_path / "u08.river")
    command = [str(GODOT), "--headless", "--path", str(VIEWER), "--script", "res://tests/maximum_test.gd"]
    run = subprocess.run(
        [*command, "--", str(model.results.peak_stage[5]), str(baked)],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert run.returncode == 0 and "MAXIMUM ok" in run.stdout, run.stdout + run.stderr
