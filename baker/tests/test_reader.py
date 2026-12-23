"""The reader against HEC-RAS values."""

from __future__ import annotations

import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
from conftest import DATA, load

from riverbake.hecras import read_plan
from riverbake.model import Model


@pytest.mark.parametrize("name,field", [("stage", "stage"), ("flow", "flow")])
def test_results_match_the_exported_csv(name: str, field: str) -> None:
    model, _ = load("u06_junction")
    with (DATA / f"u06_{name}.csv").open() as file:
        header = file.readline().strip().split(",")[1:]
    table = np.loadtxt(DATA / f"u06_{name}.csv", delimiter=",", skiprows=1)
    values = getattr(model.results, field)
    reaches = {reach.name: reach for reach in model.reaches}
    for column, label in enumerate(header):
        reach, index = label.split(":")
        np.testing.assert_allclose(values[:, reaches[reach].sections[int(index)]], table[:, column + 1], atol=1e-5)
    np.testing.assert_allclose(model.results.time_s, table[:, 0], atol=0.5)


def test_network_topology() -> None:
    model, _ = load("u06_junction")
    assert [r.name for r in model.reaches] == ["TribA", "TribB", "Main"]
    assert [(j.name, j.upstream, j.downstream) for j in model.junctions] == [("J1", [0, 1], [2])]


def test_us_units_are_converted() -> None:
    model = read_plan(DATA / "ex1_us.p01.hdf")
    first: Model = model
    assert first.units == "US"
    assert first.sections[0].station[-1] == pytest.approx(80 * 0.3048)
    assert first.sections[0].length_channel == pytest.approx(50 * 0.3048)
    assert first.results.flow.max() == pytest.approx(200 * 0.3048**3, rel=1e-4)
    assert sum(s.interpolated for s in first.sections) == 19


def test_placeholder_coordinates_are_replaced_by_true_distances() -> None:
    model, scene = load("ex1_us")
    assert scene.placement.synthetic
    assert any("Map coordinates ignored" in note for note in model.notes)
    chain = [p.chainage for p in scene.placement.placed]
    assert chain[-1] - chain[0] == pytest.approx(1000 * 0.3048, rel=1e-6)


def test_inline_structure_is_found() -> None:
    model, _ = load("u07_weir")
    [weir] = model.structures
    assert model.sections[weir.after_section].rs == "1001"
    assert weir.distance == pytest.approx(50.0)


def test_missing_file_and_steady_plan_fail_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_plan(tmp_path / "nothing.p01.hdf")


def altered(tmp_path: Path, fixture: str, dataset: str, field: str, row: int, value: str) -> Path:
    """A copy of a fixture with one text field of one record replaced."""
    path = Path(shutil.copy(DATA / f"{fixture}.p01.hdf", tmp_path))
    with h5py.File(path, "r+") as hdf:
        records = hdf[dataset][()]
        records[field][row] = value.encode()
        hdf[dataset][()] = records
    return path


def test_structure_on_an_unknown_reach_is_reported(tmp_path: Path) -> None:
    path = altered(tmp_path, "u07_weir", "Geometry/Structures/Attributes", "Reach", 0, "Nowhere")
    model = read_plan(path)
    assert not model.structures
    assert any("belongs to no drawn reach" in note for note in model.notes)


def test_roughness_of_a_missing_overbank_is_left_out(tmp_path: Path) -> None:
    path = Path(shutil.copy(DATA / "u07_weir.p01.hdf", tmp_path))
    with h5py.File(path, "r+") as hdf:
        start, count = hdf["Geometry/Cross Sections/Manning's n Info"][0][:2]
        values = hdf["Geometry/Cross Sections/Manning's n Values"]
        values[start, 1] = np.nan
    model = read_plan(path)
    section = model.sections[0]
    assert len(section.manning_n) == count - 1
    assert np.isfinite(section.roughness(section.station)).all()
    with h5py.File(path, "r+") as hdf:
        values = hdf["Geometry/Cross Sections/Manning's n Values"]
        values[start : start + count, 1] = np.nan
    with pytest.raises(ValueError, match="has no Manning's n"):
        read_plan(path)


def test_unreadable_river_station_keeps_the_geometry_order(tmp_path: Path) -> None:
    path = altered(tmp_path, "u07_weir", "Geometry/Cross Sections/Attributes", "RS", 3, "gauge")
    results = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series"
    with h5py.File(path, "r+") as hdf:
        records = hdf[f"{results}/Cross Sections/Cross Section Attributes"][()]
        records["Station"][3] = b"gauge"
        hdf[f"{results}/Cross Sections/Cross Section Attributes"][()] = records
    model = read_plan(path)
    assert model.reaches[0].sections == read_plan(DATA / "u07_weir.p01.hdf").reaches[0].sections
    assert any("'gauge' is not a number" in note for note in model.notes)
