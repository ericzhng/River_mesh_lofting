"""Trim HEC-RAS 7.0.2 results from HECRAS-1D2D into small test fixtures.

Run:  python tests/make_fixtures.py E:/2026-water/HECRAS-1D2D
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import h5py

DATA = Path(__file__).parent / "data"
TRUTH = "validation/hecras_truth"
CASES = {
    "u06_junction": f"{TRUTH}/fd1d_preissmann/u06_junction/model/u06_junction.p01.hdf",
    "c06_network": f"{TRUTH}/coupled_1d2d/c06_realistic_network/model/fd1d_preissmann/c06_realistic_network.p01.hdf",
    "u07_weir": f"{TRUTH}/fd1d_preissmann/u07_inline_weir/model/u07_inline_weir.p01.hdf",
    "ex1_us": "trunk/ex1_hecras_1d_unsteady/reach1.p01.hdf",
    "u08_sluice_gate": f"{TRUTH}/fd1d_preissmann/u08_sluice_gate/model/u08_sluice_gate.p01.hdf",
    "u11_culvert": f"{TRUTH}/fd1d_preissmann/u11_culvert/model/u11_culvert.p01.hdf",
    "u12_bridge": f"{TRUTH}/fd1d_preissmann/u12_bridge/model/u12_bridge.p01.hdf",
    "s06_steady": f"{TRUTH}/steady1d_standard_step/s06_junction/model/s06_junction.p01.hdf",
}
# Written by demo/confluence/make_demo.py in this repository: a meandering confluence with floodplains.
DEMO = Path(__file__).resolve().parents[2] / "demo/confluence/model/confluence.p01.hdf"
XS = "Geometry/Cross Sections"
SERIES = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series"
STEADY = "Results/Steady/Output/Output Blocks/Base Output/Steady Profiles"
KEEP = (
    [
        f"{XS}/{name}"
        for name in (
            "Attributes",
            "Polyline Info",
            "Polyline Points",
            "Station Elevation Info",
            "Station Elevation Values",
            "Manning's n Info",
            "Manning's n Values",
            "Flow Distribution/Water Surface",
            "Flow Distribution/Info",
            "Flow Distribution/Stations",
            "Flow Distribution/Area",
            "Flow Distribution/Flow Normalized Velocity Factor",
            "Property Tables/XSEC Info",
            "Property Tables/XSEC Value",
        )
    ]
    + [f"Geometry/River Centerlines/{name}" for name in ("Attributes", "Polyline Info", "Polyline Points")]
    + [
        f"Geometry/Structures/{name}"
        for name in (
            "Attributes",
            "Profile Data",
            "Table Info",
            "Pier Attributes",
            "Pier Data",
            "Culvert Groups/Attributes",
            "Culvert Groups/Barrels/Attributes",
            "Gate Groups/Attributes",
            "Gate Groups/Openings/Attributes",
        )
    ]
    + [f"{SERIES}/Inline Structures/River Main 951/Gate Groups/Gate #1"]
    + [
        f"{SERIES}/{name}"
        for name in (
            "Cross Sections/Water Surface",
            "Cross Sections/Flow",
            "Cross Sections/Cross Section Attributes",
            "Time",
            "Time Date Stamp",
        )
    ]
    + [f"{STEADY}/{name}" for name in ("Cross Sections/Water Surface", "Cross Sections/Flow", "Profile Names")]
    + ["Results/Steady/Output/Geometry Info/Cross Section Attributes"]
)


def trim(source: Path, target: Path) -> None:
    """Copy the datasets the reader and the tests use."""
    with h5py.File(source, "r") as src, h5py.File(target, "w") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        for path in KEEP:
            if path not in src:
                continue
            data = src[path]
            copy = dst.create_dataset(path, data=data[()], compression="gzip", compression_opts=9)
            for key, value in data.attrs.items():
                copy.attrs[key] = value


def main() -> None:
    """Write all fixtures."""
    root = Path(sys.argv[1])
    DATA.mkdir(exist_ok=True)
    for name, path in CASES.items():
        trim(root / path, DATA / f"{name}.p01.hdf")
    trim(DEMO, DATA / "demo_confluence.p01.hdf")
    for name in ("stage.csv", "flow.csv"):
        shutil.copy(root / TRUTH / "fd1d_preissmann/u06_junction/hecras/unsteady" / name, DATA / f"u06_{name}")


if __name__ == "__main__":
    main()
