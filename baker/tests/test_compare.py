"""Comparing two plans of one river."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest
from conftest import DATA, load

from riverbake import cli, package
from riverbake.compare import other_stage
from riverbake.hecras import read_plan
from riverbake.model import Model

SERIES = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series"


def raised(tmp_path: Path, rename: int | None = None) -> Path:
    """The u06 plan with water 0.25 m higher everywhere, optionally with one section renamed away."""
    path = Path(shutil.copy(DATA / "u06_junction.p01.hdf", tmp_path / "raised.p02.hdf"))
    with h5py.File(path, "r+") as hdf:
        stage = hdf[f"{SERIES}/Cross Sections/Water Surface"]
        stage[...] = stage[()] + 0.25
        if rename is not None:
            for name, field in (
                ("Geometry/Cross Sections/Attributes", "RS"),
                (f"{SERIES}/Cross Sections/Cross Section Attributes", "Station"),
            ):
                records = hdf[name][()]
                records[field][rename] = b"777.5"
                hdf[name][()] = records
    return path


def chainage(name: str) -> np.ndarray:
    return np.array([p.chainage for p in load(name)[1].placement.placed])


def compared(other: Path) -> tuple[Model, np.ndarray]:
    base = read_plan(DATA / "u06_junction.p01.hdf")
    return base, other_stage(base, read_plan(other), chainage("u06_junction")) - base.results.stage


def test_change_is_other_minus_base(tmp_path: Path) -> None:
    base, change = compared(raised(tmp_path))
    np.testing.assert_allclose(change, 0.25, atol=1e-5)
    assert not base.notes


def test_a_missing_section_is_interpolated_and_reported(tmp_path: Path) -> None:
    base, change = compared(raised(tmp_path, rename=30))
    np.testing.assert_allclose(change, 0.25, atol=1e-5)
    assert any("change is interpolated" in note for note in base.notes)


def test_package_holds_the_comparison(tmp_path: Path) -> None:
    out = tmp_path / "both.river"
    assert (
        cli.main(["bake", str(DATA / "u06_junction.p01.hdf"), "--compare", str(raised(tmp_path)), "-o", str(out)]) == 0
    )
    with zipfile.ZipFile(out) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        values = np.frombuffer(archive.read("results_c.bin"), "<f4").reshape(len(manifest["time_s"]), -1, 4)
        stage = np.frombuffer(archive.read("results_a.bin"), "<f4").reshape(values.shape)[..., 0]
    assert manifest["compare"]["name"] == "raised"
    assert manifest["compare"]["max_change"] == pytest.approx(0.25, abs=1e-4)
    np.testing.assert_allclose(values[..., 0], 0.25, atol=1e-4)
    assert (values[..., 1] == 1.0).all()
    np.testing.assert_allclose(values[..., 2], stage + 0.25, atol=1e-4)


def test_plans_that_cannot_be_compared_are_refused() -> None:
    base = read_plan(DATA / "u06_junction.p01.hdf")
    with pytest.raises(ValueError, match="steady"):
        other_stage(base, read_plan(DATA / "s06_steady.p01.hdf"), chainage("u06_junction"))
    with pytest.raises(ValueError, match="in common"):
        other_stage(base, read_plan(DATA / "ex1_us.p01.hdf"), chainage("u06_junction"))


@pytest.mark.parametrize("short_id,shown", [("levee raised", "levee raised"), (None, "p02")])
def test_a_plan_of_the_same_project_is_told_apart(short_id: str | None, shown: str, tmp_path: Path) -> None:
    other = Path(shutil.copy(DATA / "u06_junction.p01.hdf", tmp_path / "u06_junction.p02.hdf"))
    if short_id:
        with h5py.File(other, "r+") as hdf:
            hdf.require_group("Plan Data/Plan Information").attrs["Plan ShortID"] = np.bytes_(short_id)
    out = tmp_path / "both.river"
    assert cli.main(["bake", str(DATA / "u06_junction.p01.hdf"), "--compare", str(other), "-o", str(out)]) == 0
    with zipfile.ZipFile(out) as archive:
        assert json.loads(archive.read("manifest.json"))["compare"]["name"] == shown


def test_package_without_a_comparison_says_so(tmp_path: Path) -> None:
    model, scene = load("u06_junction")
    out = package.write(model, scene, tmp_path / "one.river")
    with zipfile.ZipFile(out) as archive:
        assert json.loads(archive.read("manifest.json"))["compare"] is None
        assert "results_c.bin" not in archive.namelist()
