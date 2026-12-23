"""Read the geometry and results, unsteady or steady, of a computed HEC-RAS 1D plan file (``*.pNN.hdf``)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from .hdf import pieces, read, text
from .model import Junction, Model, Reach, Results, Section, Structure

FOOT = 0.3048
_SERIES = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series"
_STEADY = "Results/Steady/Output/Output Blocks/Base Output/Steady Profiles"


def read_plan(path: str | Path) -> Model:
    """Read a computed plan.

    Args:
        path: HEC-RAS plan result file.

    Returns:
        The model in metric units.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file holds no 1D results.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Plan file not found: {path}")
    with h5py.File(path, "r") as hdf:
        if "Geometry/Cross Sections/Attributes" not in hdf:
            raise ValueError(f"{path.name}: no 1D cross-sections.")
        steady = f"{_SERIES}/Cross Sections/Water Surface" not in hdf
        if steady and f"{_STEADY}/Cross Sections/Water Surface" not in hdf:
            raise ValueError(f"{path.name}: no results; compute the plan in HEC-RAS first.")
        units = "US" if "US" in text(hdf.attrs.get("Units System", b"SI")).upper() else "SI"
        scale = FOOT if units == "US" else 1.0
        sections = _sections(hdf, scale)
        notes: list[str] = []
        reaches, junctions = _network(hdf, sections, scale, notes)
        structures = _structures(hdf, sections, reaches, scale, notes)
        if "Geometry/2D Flow Areas" in hdf:
            notes.append("2D flow areas are not shown.")
        return Model(
            name=path.name.split(".")[0],
            units=units,
            projection=text(hdf.attrs.get("Projection", b"")),
            sections=sections,
            reaches=reaches,
            junctions=junctions,
            structures=structures,
            results=_profiles(hdf, sections, scale) if steady else _results(hdf, sections, scale),
            notes=notes,
        )


def _sections(hdf: h5py.File, scale: float) -> list[Section]:
    group = hdf["Geometry/Cross Sections"]
    attributes = read(group, "Attributes")
    profiles = pieces(group, "Station Elevation Info", "Station Elevation Values")
    roughness = pieces(group, "Manning's n Info", "Manning's n Values")
    cut_lines = pieces(group, "Polyline Info", "Polyline Points")
    wet = _wet_tables(group, scale)
    properties = _property_tables(group, scale)
    sections = []
    for i, row in enumerate(attributes):
        profile = profiles[i].astype(float) * scale
        manning = roughness[i].astype(float)
        sections.append(
            Section(
                river=text(row["River"]),
                reach=text(row["Reach"]),
                rs=text(row["RS"]),
                station=profile[:, 0],
                elevation=profile[:, 1],
                manning_station=manning[:, 0] * scale,
                manning_n=manning[:, 1],
                left_bank=float(row["Left Bank"]) * scale,
                right_bank=float(row["Right Bank"]) * scale,
                length_channel=float(np.nan_to_num(row["Len Channel"])) * scale,
                cut_line=cut_lines[i].astype(float) * scale,
                wet_table=wet[i] if wet else None,
                property_table=properties[i] if properties else None,
            )
        )
    return sections


def _wet_tables(group: h5py.Group, scale: float) -> list[np.ndarray]:
    if "Flow Distribution/Water Surface" not in group:
        return []
    table = read(group, "Flow Distribution/Water Surface").astype(float) * scale
    return [table[start : start + count] for start, count, *_ in read(group, "Flow Distribution/Info")]


def _property_tables(group: h5py.Group, scale: float) -> list[np.ndarray]:
    if "Property Tables/XSEC Value" not in group:
        return []
    values = read(group, "Property Tables/XSEC Value").astype(float)
    names = [text(row[0]) for row in group["Property Tables/XSEC Value"].attrs["Variables"]]
    area = sum(values[:, names.index(f"Area {part}")] for part in ("LOB", "Chan", "ROB"))
    table = np.column_stack(
        [values[:, names.index("Elevation")] * scale, area * scale**2, values[:, names.index("Top Width")] * scale]
    )
    info = read(group, "Property Tables/XSEC Info")
    return [table[start : start + count] for start, count, *_ in info]


def _river_station(rs: str) -> float | None:
    try:
        return float(rs.rstrip("*"))
    except ValueError:
        return None


def _downstream_order(members: list[int], sections: list[Section], notes: list[str]) -> list[int]:
    """Upstream to downstream: river stations decrease, or else the order stored in the geometry."""
    stations = {k: _river_station(sections[k].rs) for k in members}
    unreadable = [sections[k].rs for k in members if stations[k] is None]
    if not unreadable:
        return sorted(members, key=lambda k: -stations[k])  # type: ignore[operator]
    notes.append(
        f"Reach {sections[members[0]].reach}: river station '{unreadable[0]}' is not a number; "
        "cross-sections are taken in the order stored in the geometry."
    )
    return members


def _network(
    hdf: h5py.File, sections: list[Section], scale: float, notes: list[str]
) -> tuple[list[Reach], list[Junction]]:
    group = hdf["Geometry/River Centerlines"]
    lines = pieces(group, "Polyline Info", "Polyline Points")
    reaches: list[Reach] = []
    junctions: dict[str, Junction] = {}
    for i, row in enumerate(read(group, "Attributes")):
        river, name = text(row["River Name"]), text(row["Reach Name"])
        members = [k for k, s in enumerate(sections) if (s.river, s.reach) == (river, name)]
        if not members:
            continue
        members = _downstream_order(members, sections, notes)
        reach = Reach(river, name, members, lines[i].astype(float) * scale)
        if text(row["US Type"]) == "Junction":
            reach.us_junction = text(row["US Name"])
            junctions.setdefault(reach.us_junction, Junction(reach.us_junction)).downstream.append(len(reaches))
        if text(row["DS Type"]) == "Junction":
            reach.ds_junction = text(row["DS Name"])
            junctions.setdefault(reach.ds_junction, Junction(reach.ds_junction)).upstream.append(len(reaches))
        reaches.append(reach)
    if sum(len(r.sections) for r in reaches) != len(sections):
        raise ValueError("Some cross-sections belong to no river centerline.")
    return reaches, list(junctions.values())


def _structures(
    hdf: h5py.File, sections: list[Section], reaches: list[Reach], scale: float, notes: list[str]
) -> list[Structure]:
    if "Geometry/Structures/Attributes" not in hdf:
        return []
    group = hdf["Geometry/Structures"]
    attributes = read(group, "Attributes")
    profile = read(group, "Profile Data").astype(float) * scale if "Profile Data" in group else np.zeros((0, 2))
    table = read(group, "Table Info") if "Table Info" in group else None
    found: list[Structure] = []
    skipped: set[str] = set()
    for i, row in enumerate(attributes):
        kind = text(row["Type"])
        if kind != "Inline" or table is None:
            skipped.add(kind)
            continue
        river, name, rs = text(row["River"]), text(row["Reach"]), text(row["RS"])
        index = next((k for k, r in enumerate(reaches) if (r.river, r.name) == (river, name)), None)
        if index is None:
            notes.append(f"{kind} structure at {river} {name} {rs} belongs to no drawn reach.")
            continue
        at = _river_station(rs)
        members = {k: _river_station(sections[k].rs) for k in reaches[index].sections}
        upstream = [k for k, station in members.items() if at is not None and station is not None and station > at]
        start, count = table[i]["Centerline Profile (Index)"], table[i]["Centerline Profile (Count)"]
        crest = profile[start : start + count]
        if not upstream or len(crest) < 2:
            skipped.add(kind)
            continue
        found.append(
            Structure(
                kind=kind,
                reach=index,
                rs=rs,
                after_section=upstream[-1],
                distance=float(np.nan_to_num(row["Upstream Distance"])) * scale,
                width=float(np.nan_to_num(row["Weir Width"])) * scale,
                station=crest[:, 0],
                elevation=crest[:, 1],
            )
        )
    if skipped:
        notes.append(f"Structures not drawn: {', '.join(sorted(skipped))}.")
    return found


def _results(hdf: h5py.File, sections: list[Section], scale: float) -> Results:
    series = hdf[_SERIES]
    stage, flow = _values(hdf, series, "Cross Sections/Cross Section Attributes", sections, scale)
    stamps = read(series, "Time Date Stamp")
    return Results(
        time_s=read(series, "Time").astype(float) * 86400.0,  # HEC-RAS stores days
        start=text(stamps[0]),
        stage=stage,
        flow=flow,
    )


def _profiles(hdf: h5py.File, sections: list[Section], scale: float) -> Results:
    """Steady results: one row per profile, numbered in place of a time."""
    block = hdf[_STEADY]
    stage, flow = _values(hdf, block, "/Results/Steady/Output/Geometry Info/Cross Section Attributes", sections, scale)
    names = [text(name) for name in read(block, "Profile Names")]
    return Results(time_s=np.arange(len(names), dtype=float), start="", stage=stage, flow=flow, profiles=names)


def _values(
    hdf: h5py.File, block: h5py.Group, attributes: str, sections: list[Section], scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Water surface and flow of a result block, with columns in the order of ``sections``."""
    names = read(block, attributes) if attributes in block else read(hdf, "Geometry/Cross Sections/Attributes")
    station = "Station" if "Station" in (names.dtype.names or ()) else "RS"
    column = {(text(r["River"]), text(r["Reach"]), text(r[station])): i for i, r in enumerate(names)}
    try:
        order = [column[s.key] for s in sections]
    except KeyError as error:
        raise ValueError(f"No results for cross-section {error.args[0]}.") from error
    stage = read(block, "Cross Sections/Water Surface")[:, order].astype(float) * scale
    flow = read(block, "Cross Sections/Flow")[:, order].astype(float) * scale**3
    if not (np.isfinite(stage).all() and np.isfinite(flow).all()):
        raise ValueError("Results contain NaN or infinite values; the run probably failed.")
    return stage, flow
