"""Steady-flow plans: profiles in place of output times."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import h5py
import numpy as np
from conftest import DATA, load

from riverbake import package
from riverbake.hecras import read_plan

BLOCK = "Results/Steady/Output/Output Blocks/Base Output/Steady Profiles"


def three_profiles(tmp_path: Path) -> Path:
    """The one-profile fixture with two more profiles, each 0.5 m higher and with more flow."""
    path = Path(shutil.copy(DATA / "s06_steady.p01.hdf", tmp_path))
    with h5py.File(path, "r+") as hdf:
        block = hdf[BLOCK]
        for name, values in (
            ("Cross Sections/Water Surface", block["Cross Sections/Water Surface"][()] + [[0.0], [0.5], [1.0]]),
            ("Cross Sections/Flow", block["Cross Sections/Flow"][()] * [[1.0], [2.0], [3.0]]),
            ("Profile Names", np.array([b"low", b"mid", b"high"])),
        ):
            del block[name]
            block.create_dataset(name, data=values)
    return path


def test_profiles_are_read_in_section_order() -> None:
    model, _ = load("s06_steady")
    assert model.results.profiles == ["PF 1"]
    assert model.results.stage.shape == (1, len(model.sections))
    with h5py.File(DATA / "s06_steady.p01.hdf") as hdf:
        np.testing.assert_allclose(
            np.sort(model.results.stage[0]), np.sort(hdf[BLOCK]["Cross Sections/Water Surface"][0])
        )


def test_each_profile_is_packaged_by_name(tmp_path: Path) -> None:
    model = read_plan(three_profiles(tmp_path))
    out = package.write(model, package.build_scene(model, package.Options()), tmp_path / "steady.river")
    with zipfile.ZipFile(out) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        results = np.frombuffer(archive.read("results_a.bin"), "<f4").reshape(3, -1, 4)
    assert manifest["profiles"] == ["low", "mid", "high"]
    assert manifest["time_s"] == [0.0, 1.0, 2.0]
    np.testing.assert_allclose(results[2, :, 0] - results[0, :, 0], 1.0, atol=1e-4)
    np.testing.assert_allclose(results[2, :, 1], 3.0 * results[0, :, 1], rtol=1e-6)
