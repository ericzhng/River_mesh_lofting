"""Read the geometry and results of a computed HEC-RAS plan file (``*.pNN.hdf``): 1D and 2D."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from .hdf import pieces, read, text
from .model import Area, Culvert, Gate, Junction, Model, Pier, Reach, Results, Section, Structure

FOOT = 0.3048
TIME_BLOCK = 32  # output times whose cell velocities are fitted at once, to spare memory
_SERIES = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series"
_STEADY = "Results/Steady/Output/Output Blocks/Base Output/Steady Profiles"
_SUMMARY = "Results/Unsteady/Output/Output Blocks/Base Output/Summary Output"


def read_plan(path: str | Path) -> Model:
    """Read a computed plan.

    Args:
        path: HEC-RAS plan result file.

    Returns:
        The model in metric units.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file holds no results.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Plan file not found: {path}")
    with h5py.File(path, "r") as hdf:
        one_d = "Geometry/Cross Sections/Attributes" in hdf and len(hdf["Geometry/Cross Sections/Attributes"]) > 0
        units = "US" if "US" in text(hdf.attrs.get("Units System", b"SI")).upper() else "SI"
        scale = FOOT if units == "US" else 1.0
        notes: list[str] = []
        areas = _areas(hdf, scale, notes)
        if not one_d and not areas:
            raise ValueError(f"{path.name}: no cross-sections and no 2D results; compute the plan in HEC-RAS first.")
        sections: list[Section] = []
        reaches: list[Reach] = []
        junctions: list[Junction] = []
        structures: list[Structure] = []
        if one_d:
            steady = f"{_SERIES}/Cross Sections/Water Surface" not in hdf
            if steady and f"{_STEADY}/Cross Sections/Water Surface" not in hdf:
                raise ValueError(f"{path.name}: no results; compute the plan in HEC-RAS first.")
            sections = _sections(hdf, scale)
            reaches, junctions = _network(hdf, sections, scale, notes)
            structures = _structures(hdf, sections, reaches, scale, notes)
            results = _profiles(hdf, sections, scale) if steady else _results(hdf, sections, scale, notes)
        else:
            results = _clock(hdf[_SERIES])
        information = hdf.get("Plan Data/Plan Information")
        plan = "" if information is None else text(information.attrs.get("Plan ShortID", b""))
        return Model(
            name=path.name.split(".")[0],
            units=units,
            projection=text(hdf.attrs.get("Projection", b"")),
            sections=sections,
            reaches=reaches,
            junctions=junctions,
            structures=structures,
            results=results,
            notes=notes,
            areas=areas,
            plan=plan,
        )


def _clock(series: h5py.Group) -> Results:
    """Output times of a model with no cross-sections."""
    time_s = read(series, "Time").astype(float) * 86400.0  # HEC-RAS stores days
    empty = np.zeros((len(time_s), 0))
    return Results(time_s=time_s, start=text(read(series, "Time Date Stamp")[0]), stage=empty, flow=empty)


def _areas(hdf: h5py.File, scale: float, notes: list[str]) -> list[Area]:
    if "Geometry/2D Flow Areas/Attributes" not in hdf:
        return []
    areas = []
    for row in read(hdf, "Geometry/2D Flow Areas/Attributes"):
        name, count = text(row["Name"]), int(row["Cell Count"])
        group = hdf[f"Geometry/2D Flow Areas/{name}"]
        results = f"{_SERIES}/2D Flow Areas/{name}"
        if f"{results}/Water Surface" not in hdf or f"{results}/Face Velocity" not in hdf:
            notes.append(f"2D flow area {name} is not shown: the plan has no water levels and face velocities for it.")
            continue
        # Cells beyond the count are placeholders along the perimeter.
        # A value for every cell and time: kept in the single precision HEC-RAS stores, to spare memory.
        stage = read(hdf, f"{results}/Water Surface")[:, :count].astype(np.float32)
        stage *= scale
        face_velocity = read(hdf, f"{results}/Face Velocity").astype(np.float32, copy=False)
        face_velocity *= scale
        if not (np.isfinite(stage).all() and np.isfinite(face_velocity).all()):
            raise ValueError("Results contain NaN or infinite values; the run probably failed.")
        min_z = read(group, "Cells Minimum Elevation")[:count].astype(float) * scale
        peaks = f"{_SUMMARY}/2D Flow Areas/{name}/Maximum Water Surface"  # rows: water surface, time
        max_stage = read(hdf, peaks)[0, :count].astype(float) * scale if peaks in hdf else None
        if max_stage is None:
            notes.append(
                f"2D flow area {name}: HEC-RAS stored no maxima; the maximum flood is that of the output times."
            )
        areas.append(
            Area(
                name=name,
                perimeter=read(group, "Perimeter").astype(float) * scale,
                facepoints=read(group, "FacePoints Coordinate").astype(float) * scale,
                facepoint_z=read(group, "FacePoints Elevation").astype(float) * scale,
                cells=read(group, "Cells FacePoint Indexes")[:count].astype(int),
                centres=read(group, "Cells Center Coordinate")[:count].astype(float) * scale,
                min_z=np.where(np.isfinite(min_z), min_z, np.nanmin(min_z)),
                manning_n=read(group, "Cells Center Manning's n")[:count].astype(float),
                stage=stage,
                velocity=_cell_velocity(
                    read(group, "Faces Cell Indexes").astype(int),
                    read(group, "Faces NormalUnitVector and Length").astype(float),
                    face_velocity,
                    count,
                ),
                max_stage=max_stage,
            )
        )
    return areas


def _cell_velocity(cells: np.ndarray, faces: np.ndarray, normal_velocity: np.ndarray, count: int) -> np.ndarray:
    """One velocity vector per cell from the velocity normal to each of its faces.

    The vector is the least squares fit, weighted by face length.

    Args:
        cells: (f, 2) the cells on both sides of each face.
        faces: (f, 3) unit normal and length of each face.
        normal_velocity: (t, f) velocity along the normal.
        count: Number of computational cells.

    Returns:
        (t, count, 2) velocity, in the precision of ``normal_velocity``.
    """
    normal, length = faces[:, :2], faces[:, 2]
    matrix = np.zeros((count, 2, 2))
    sides = []
    for side in (0, 1):
        inside = (cells[:, side] >= 0) & (cells[:, side] < count)
        cell, n, weight = cells[inside, side], normal[inside], length[inside]
        np.add.at(matrix, cell, weight[:, None, None] * n[:, :, None] * n[:, None, :])
        sides.append((inside, cell, weight[:, None] * n))
    inverse = np.linalg.pinv(matrix)
    velocity = np.zeros((len(normal_velocity), count, 2), np.result_type(normal_velocity.dtype, np.float32))
    # A few times at once: the sums for all of a long run would take several gigabytes.
    for start in range(0, len(normal_velocity), TIME_BLOCK):
        block = normal_velocity[start : start + TIME_BLOCK].astype(float)
        total = np.zeros((count, len(block), 2))
        for inside, cell, weighted in sides:
            np.add.at(total, cell, block[:, inside].T[:, :, None] * weighted[:, None, :])
        velocity[start : start + TIME_BLOCK] = np.einsum("cij,ctj->tci", inverse, total)
    return velocity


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
        # HEC-RAS writes NaN for the roughness of an overbank that a section does not have.
        manning = manning[np.isfinite(manning).all(axis=1)]
        if not len(manning):
            place = f"{text(row['River'])} {text(row['Reach'])} {text(row['RS'])}"
            raise ValueError(f"Cross-section {place} has no Manning's n.")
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

    def outline(i: int, name: str) -> np.ndarray:
        assert table is not None
        start, count = table[i][f"{name} (Index)"], table[i][f"{name} (Count)"]
        return profile[start : start + count]

    found: list[Structure] = []
    skipped: set[str] = set()
    for i, row in enumerate(attributes):
        kind = text(row["Type"])
        if kind not in ("Inline", "Bridge", "Culvert") or table is None:
            skipped.add(kind)
            continue
        river, name, rs = text(row["River"]), text(row["Reach"]), text(row["RS"])
        index = next((k for k, r in enumerate(reaches) if (r.river, r.name) == (river, name)), None)
        if index is None:
            notes.append(f"{kind} structure at {river} {name} {rs} belongs to no drawn reach.")
            continue
        members = {k: _river_station(sections[k].rs) for k in reaches[index].sections}
        at = _river_station(rs)
        upstream = [k for k, station in members.items() if at is not None and station is not None and station > at]
        crest = outline(i, "Centerline Profile" if kind == "Inline" else "US BR Weir Profile")
        low = outline(i, "US BR Lid Profile") if kind == "Bridge" else np.zeros((0, 2))
        if not upstream or len(crest) < 2 or (kind == "Bridge" and len(low) < 2):
            skipped.add(kind)
            continue
        found.append(
            Structure(
                # A culvert crossing is a road embankment with barrels through it, drawn as an inline one is.
                kind="bridge" if kind == "Bridge" else "inline",
                reach=index,
                rs=rs,
                after_section=upstream[-1],
                distance=float(np.nan_to_num(row["Upstream Distance"])) * scale,
                width=float(np.nan_to_num(row["Weir Width"])) * scale,
                station=crest[:, 0],
                elevation=crest[:, 1],
                low_station=low[:, 0],
                low_elevation=low[:, 1],
                piers=_piers(group, i, scale),
                culverts=_culverts(group, i, scale),
                gates=_gates(hdf, i, f"{river} {name} {rs}", scale),
            )
        )
    if skipped:
        notes.append(f"Structures not drawn: {', '.join(sorted(skipped))}.")
    return found


def _records(group: h5py.Group, path: str, structure: int) -> list[np.void]:
    """Rows of a structure table that belong to one structure."""
    if path not in group:
        return []
    return [row for row in read(group, path) if row["Structure ID"] == structure]


def _groups(group: h5py.Group, path: str, structure: int) -> list[tuple[int, np.void]]:
    """Gate or culvert groups of one structure, each with its row number.

    Openings and barrels name their group by that number, which counts across all structures.
    """
    if path not in group:
        return []
    return [(i, row) for i, row in enumerate(read(group, path)) if row["Structure ID"] == structure]


def _piers(group: h5py.Group, structure: int, scale: float) -> list[Pier]:
    rows = _records(group, "Pier Attributes", structure)
    if not rows:
        return []
    data = read(group, "Pier Data").astype(float) * scale  # width, elevation
    return [
        Pier(float(row["US Station"]) * scale, data[row["US Profile (Index)"] :][: row["US Profile (Count)"]])
        for row in rows
        if row["US Profile (Count)"] >= 2
    ]


def _culverts(group: h5py.Group, structure: int, scale: float) -> list[Culvert]:
    barrels = _records(group, "Culvert Groups/Barrels/Attributes", structure)
    culverts = []
    for k, row in _groups(group, "Culvert Groups/Attributes", structure):
        stations = [
            (float(b["US Station"]) * scale, float(b["DS Station"]) * scale)
            for b in barrels
            if b["Culvert Group ID"] == k
        ]
        sizes = {name: float(np.nan_to_num(row[name])) * scale for name in ("Rise", "Span", "Length", "US Distance")}
        culverts.append(
            Culvert(
                shape=int(row["Shape"]),
                rise=sizes["Rise"],
                span=sizes["Span"] or sizes["Rise"],
                length=sizes["Length"],
                us_distance=sizes["US Distance"],
                us_invert=float(row["US Invert"]) * scale,
                ds_invert=float(row["DS Invert"]) * scale,
                stations=stations,
            )
        )
    return culverts


def _gates(hdf: h5py.File, structure: int, label: str, scale: float) -> list[Gate]:
    group = hdf["Geometry/Structures"]
    openings = _records(group, "Gate Groups/Openings/Attributes", structure)
    gates = []
    for k, row in _groups(group, "Gate Groups/Attributes", structure):
        name = text(row["Name"])
        series = f"{_SERIES}/Inline Structures/{label}/Gate Groups/{name}"
        opening = np.zeros(1)
        if series in hdf:
            variables = [text(v[0]) for v in hdf[series].attrs["Variable_Unit"]]
            opening = read(hdf, series)[:, variables.index("Gate Opening")].astype(float) * scale
        gates.append(
            Gate(
                name=name,
                width=float(row["Width"]) * scale,
                height=float(row["Height"]) * scale,
                invert=float(row["Invert"]) * scale,
                method=int(row["Method"]),
                stations=[float(o["Station"]) * scale for o in openings if o["Gate Group ID"] == k],
                opening=np.nan_to_num(opening),
            )
        )
    return gates


def _results(hdf: h5py.File, sections: list[Section], scale: float, notes: list[str]) -> Results:
    series = hdf[_SERIES]
    attributes = "Cross Sections/Cross Section Attributes"
    stage, flow = _values(hdf, series, attributes, sections, scale)
    stamps = read(series, "Time Date Stamp")
    peaks = f"{_SUMMARY}/Cross Sections/Maximum Water Surface"  # rows: water surface, flow and time then
    max_stage = None
    if peaks in hdf:  # in the order of the time series
        max_stage = read(hdf, peaks)[0, _columns(hdf, series, attributes, sections)].astype(float) * scale
    else:
        notes.append("HEC-RAS stored no maxima; the maximum flood is that of the output times.")
    return Results(
        time_s=read(series, "Time").astype(float) * 86400.0,  # HEC-RAS stores days
        start=text(stamps[0]),
        stage=stage,
        flow=flow,
        max_stage=max_stage,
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
    order = _columns(hdf, block, attributes, sections)
    stage = read(block, "Cross Sections/Water Surface")[:, order].astype(float) * scale
    flow = read(block, "Cross Sections/Flow")[:, order].astype(float) * scale**3
    if not (np.isfinite(stage).all() and np.isfinite(flow).all()):
        raise ValueError("Results contain NaN or infinite values; the run probably failed.")
    return stage, flow


def _columns(hdf: h5py.File, block: h5py.Group, attributes: str, sections: list[Section]) -> list[int]:
    """The column of each of ``sections`` in the datasets of a result block."""
    names = read(block, attributes) if attributes in block else read(hdf, "Geometry/Cross Sections/Attributes")
    station = "Station" if "Station" in (names.dtype.names or ()) else "RS"
    column = {(text(r["River"]), text(r["Reach"]), text(r[station])): i for i, r in enumerate(names)}
    try:
        return [column[s.key] for s in sections]
    except KeyError as error:
        raise ValueError(f"No results for cross-section {error.args[0]}.") from error
