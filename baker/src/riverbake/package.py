"""Bake a model into a ``.river`` package (a zip of one JSON manifest and raw arrays).

Viewer coordinates: X east, Y up, Z south, relative to ``manifest["origin"]``.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import shapely

from . import apron, block, compare, flow, junction, photo, structures
from . import areas as cell_meshes
from .hecras import FOOT
from .layout import Layout, layout
from .loft import Columns, Strip, column_counts, columns, join, loft_reaches, vertex_count
from .mesh import Mesh, from_strip
from .model import Area, Model, Structure
from .terrain import Terrain

FORMAT = 3
MAX_TEXTURE = 16384
MAX_VERTICES = 2_000_000
CELL_WIDTH = 4096
FILM = 0.001  # cells shallower than this are dry [m]
TIME_BLOCK = 32  # output times of the cells packed at once, to spare memory
GROUND_OFF = 0.5  # a terrain farther than this from the mesh's own ground is not the one it was made on [m]


@dataclass
class Options:
    """Baking options; ``None`` picks a value from the channel width."""

    ds: float | None = None  # row spacing along the river [m]
    dn: float | None = None  # column spacing across the channel [m]
    interp: str = "linear"
    apron: float | None = None  # apron width [m]; 0 switches it off
    terrain: str | Path | None = None  # elevation raster for the ground beside the channel
    image: str | Path | None = None  # aerial photo to lay over the land


@dataclass
class Scene:
    """Everything that goes into a package."""

    placement: Layout
    cols: list[Columns]
    counts: list[int]
    reaches: list[Strip]  # full reach strips
    meshes: dict[str, Mesh]  # "reach:<k>" and "junction:<name>"
    routes: list[Strip]  # continuous strips from each source to the outlet, for tracers
    ground: apron.Ground | None
    flows: list[flow.SectionFlow]
    ds: float
    dn: float
    areas: list[cell_meshes.AreaMesh]
    lookup: cell_meshes.Lookup | None
    heights: cell_meshes.Heights | None  # ground under the 2D areas that lie on the terrain
    ends: list[block.End]  # where the land is cut at an end of the river
    sides: np.ndarray | None  # (T, 3, 3) walls of the block of land, east, north, elevation
    photo: photo.Photo | None = None  # aerial photo, hidden where the lowest water stands


def _resampled(
    model: Model, placement: Layout, options: Options, ds: float, dn: float
) -> tuple[float, float, list[int], list[Columns]]:
    """Resample the sections, with spacings that keep the river within ``MAX_VERTICES``.

    A spacing given in ``options`` is kept; one chosen from the channel width is widened as far as needed.

    Args:
        model: The model.
        placement: Where the sections are.
        options: Baking options.
        ds: Row spacing to start from [m].
        dn: Column spacing to start from [m].

    Returns:
        The row and column spacing used [m], the columns per zone and every section resampled to them.

    Raises:
        ValueError: If the river needs too many columns or vertices for the spacings that were given.
    """
    for _ in range(100):
        counts, dn = column_counts(model.sections, dn, coarsen=options.dn is None)
        cols = [columns(s, p, counts) for s, p in zip(model.sections, placement.placed, strict=True)]
        vertices = vertex_count(model, placement, cols, ds)
        if vertices <= MAX_VERTICES:
            return ds, dn, counts, cols
        if options.ds and options.dn:
            break
        ds = options.ds or 1.1 * ds
        dn = options.dn or 1.1 * dn
    raise ValueError(f"{vertices} vertices; use a larger --ds or --dn (now {ds:g} m, {dn:g} m).")


def build_scene(model: Model, options: Options) -> Scene:
    """Run all geometry steps.

    Args:
        model: The model; notes are appended to it.
        options: Baking options.

    Returns:
        The scene in map coordinates.

    Raises:
        ValueError: If the options would produce an unreasonably large mesh.
    """
    if options.interp not in ("linear", "pchip"):
        raise ValueError(f"Unknown interpolation: {options.interp}")
    placement = layout(model)
    widths = [s.right_bank - s.left_bank for s in model.sections]
    width = max(float(np.median(widths)), 1.0) if widths else 0.0
    ds = options.ds or float(np.clip(width / 4.0, 1.0, 20.0))
    dn = options.dn or float(np.clip(width / 24.0, 0.25, 5.0))
    counts: list[int] = []
    cols: list[Columns] = []
    full: list[Strip] = []
    if model.sections:
        ds, dn, counts, cols = _resampled(model, placement, options, ds, dn)
        full = loft_reaches(model, placement, cols, ds, width, options.interp)

    trimmed = list(full)
    links: dict[tuple[int, int], Strip] = {}
    meshes: dict[str, Mesh] = {}
    patched: list[Strip] = []
    for node in model.junctions:
        found = junction.connectors(model, placement, cols, node, ds, width)
        links.update(found)
        removed, shared = junction.split(model, placement, cols, node, trimmed)
        pieces = removed + list(found.values())
        meshes[f"junction:{node.name}"] = junction.patch(model, pieces, shared, 1.5 * dn)
        patched += pieces
    for k, strip in enumerate(trimmed):
        meshes[f"reach:{k}"] = from_strip(strip)

    terrain = _terrain(model, placement, options)
    cells = []
    first = 0
    for area in model.areas:
        cells.append(cell_meshes.build(area, first, terrain))
        first += len(area.cells)

    ground = None
    ends: list[block.End] = []
    sides = None
    draped: list[Area] = []
    outlines = [shapely.make_valid(shapely.Polygon(a.perimeter)) for a in model.areas]
    reach_of_land = (3.0, 30.0, 300.0) if terrain is None else (15.0, 500.0, 2000.0)
    factor, least, most = reach_of_land
    if not model.sections:  # no channel width to go by: a tenth of the flooded area's size
        factor, width = 0.1, float(np.sqrt(sum(o.area for o in outlines)))
        least = min(least, 10.0) if terrain is None else least
    apron_width = options.apron if options.apron is not None else float(np.clip(factor * width, least, most))
    if apron_width <= 0:
        for mesh in cells:
            mesh.bed = True  # there is no ground to lie on
    else:
        rim = [m.points for m in meshes.values()] + [m.points for m in cells if m.bed]
        rough = [m.n for m in meshes.values()] + [m.n for m in cells if m.bed]
        footprint = [junction.footprint(trimmed + patched)] if full else []
        own = [o for o, m in zip(outlines, cells, strict=True) if m.bed]
        under = [o for o, m in zip(outlines, cells, strict=True) if not m.bed]
        draped = [a for a, m in zip(model.areas, cells, strict=True) if not m.bed]
        ends = block.free_ends(model, full, apron_width, shapely.union_all(outlines))
        channel = shapely.union_all(footprint + own)
        ground = apron.build(
            channel,
            np.concatenate(rim) if rim else np.zeros((0, 3)),
            apron_width,
            terrain,
            shapely.union_all(under),
            np.concatenate(rough) if rough else None,
            shapely.union_all([end.cap for end in ends]) if ends else None,
        )
        sides = block.sides(ground.points, ground.tri, channel, full, ends)

    scene = Scene(
        placement,
        cols,
        counts,
        full,
        meshes,
        _routes(model, full, links),
        ground,
        flow.all_sections(model),
        ds,
        dn,
        cells,
        cell_meshes.lookup(model.areas) if model.areas else None,
        cell_meshes.heights(draped, terrain) if draped and terrain is not None else None,
        ends,
        sides,
    )
    scene.photo = _photo(model, scene, options, terrain)
    return scene


def _terrain(model: Model, placement: Layout, options: Options) -> Terrain | None:
    if options.terrain is None:
        return None
    if placement.synthetic:
        model.notes.append("Terrain ignored: the model has no usable map coordinates.")
        return None
    terrain = Terrain(options.terrain, FOOT if model.units == "US" else 1.0)
    if not terrain.same_projection(model.projection):
        model.notes.append("The terrain's projection differs from the model's; it may be misplaced.")
    west, south, east, north = terrain.bounds
    outlines = [s.cut_line for s in model.sections] + [a.perimeter for a in model.areas]
    x, y = np.concatenate(outlines).T
    if x.max() < west or x.min() > east or y.max() < south or y.min() > north:
        model.notes.append("Terrain ignored: it does not overlap the model.")
        return None
    for area in model.areas:
        # HEC-RAS took the corner elevations from its terrain, so another ground shows the water in other places.
        off = np.abs(terrain.sample(area.facepoints, terrain.resolution) - area.facepoint_z)
        off = off[np.isfinite(off)]
        share = float(np.mean(off > GROUND_OFF)) if len(off) else 0.0
        if share > 0.01:
            model.notes.append(
                f"The terrain differs from the ground of 2D flow area {area.name} by more than {GROUND_OFF} m at "
                f"{share:.0%} of its cell corners: water may not show where HEC-RAS has it."
            )
    return terrain


def _photo(model: Model, scene: Scene, options: Options, terrain: Terrain | None) -> photo.Photo | None:
    """The aerial photo, hidden where water stands at the lowest level of the run."""
    if options.image is None:
        return None
    if scene.placement.synthetic:
        model.notes.append("Photo ignored: the model has no usable map coordinates.")
        return None
    surfaces = [m.points for m in scene.meshes.values()] + [m.points for m in scene.areas]
    if scene.ground is not None:
        surfaces.append(scene.ground.points)
    xy = np.concatenate(surfaces)[:, :2]
    unit = FOOT if model.units == "US" else 1.0
    found = photo.read(options.image, unit, (*xy.min(axis=0), *xy.max(axis=0)))
    if found is None:
        model.notes.append("Photo ignored: it does not overlap the model.")
        return None
    if not photo.fits(found, model.projection):
        model.notes.append("The photo's projection differs from the model's; it may be misplaced.")
    if model.sections:
        _hide_channel(found, model, scene)
    for area, mesh in zip(model.areas, scene.areas, strict=True):
        # A cell that is dry at any time shows land at the lowest water.
        always = area.depth.min(axis=0) > FILM
        level = np.where(always, area.stage.min(axis=0), 0.0)
        first = int(mesh.own[0])  # the first vertex is the centre of the area's first cell
        if mesh.bed:
            cell = mesh.cell - first
            weight = mesh.weight * always[cell]
            total = weight.sum(axis=1)
            surface = (level[cell] * weight).sum(axis=1) / np.maximum(total, 1e-12)
            depth = np.where(total > 0, surface - mesh.points[:, 2], -1.0)[mesh.tri]
            depth[~always[mesh.own[mesh.tri[:, 0]] - first]] = -1.0
            found.hide_wet(mesh.points[mesh.tri, :2], depth)
        elif terrain is not None and scene.lookup is not None:
            _hide_draped(found, scene.lookup, terrain, first, level, always)
    return found


def _hide_channel(found: photo.Photo, model: Model, scene: Scene) -> None:
    """Hide the photo over the channel bed that is under water at every section's lowest level."""
    res = model.results
    every = np.arange(len(model.sections))
    lowest = res.stage.argmin(axis=0)
    centre = np.array([p.centre_station for p in scene.placement.placed])
    level = res.stage[lowest, every]
    left = np.array([f.wet_left[t] for f, t in zip(scene.flows, lowest, strict=True)]) - centre
    right = np.array([f.wet_right[t] for f, t in zip(scene.flows, lowest, strict=True)]) - centre
    for mesh in scene.meshes.values():
        sec = mesh.sec.astype(int)

        def blend(values: np.ndarray, sec: np.ndarray = sec, weight: np.ndarray = mesh.weight) -> np.ndarray:
            return np.asarray((values[sec] * weight).sum(axis=1))

        inside = (mesh.d >= blend(left) - 0.02) & (mesh.d <= blend(right) + 0.02)
        depth = np.where(inside, blend(level) - mesh.z, -1.0)
        found.hide_wet(mesh.xy[mesh.tri], depth[mesh.tri])


def _hide_draped(
    found: photo.Photo,
    lookup: cell_meshes.Lookup,
    terrain: Terrain,
    first: int,
    level: np.ndarray,
    always: np.ndarray,
) -> None:
    """Hide the photo over one draped area's terrain that lies under the lowest water."""
    centres = found.mask_centres()
    column, row = np.floor((centres - lookup.origin) / lookup.step).astype(int).T
    rows, columns = lookup.cell.shape
    inside = (column >= 0) & (column < columns) & (row >= 0) & (row < rows)
    cell = np.full(len(centres), -1)
    cell[inside] = lookup.cell[row[inside], column[inside]] - first
    at = np.flatnonzero((cell >= 0) & (cell < len(always)))
    at = at[always[cell[at]]]
    if not at.size:
        return
    ground = terrain.sample(centres[at], found.width / found.mask.shape[1])
    found.mask.ravel()[at[level[cell[at]] - ground > 0]] = 0.0


def _routes(model: Model, full: list[Strip], links: dict[tuple[int, int], Strip]) -> list[Strip]:
    nodes = {j.name: j for j in model.junctions}

    def follow(k: int, seen: tuple[int, ...]) -> list[list[Strip]]:
        node = nodes.get(model.reaches[k].ds_junction)
        if node is None:
            return [[full[k]]]
        found = []
        for v in node.downstream:
            if v in seen:
                continue
            link = [links[k, v]] if (k, v) in links else []
            found += [[full[k], *link, *rest] for rest in follow(v, (*seen, k))]
        return found or [[full[k]]]

    sources = [k for k, r in enumerate(model.reaches) if not r.us_junction]
    return [join(chain) for k in sources for chain in follow(k, ())]


def _across(scene: Scene) -> np.ndarray:
    """Which columns of a route carry a tracer lane: twelve in the channel and two on each floodplain."""
    c = scene.counts
    last = sum(c)
    channel = np.linspace(c[0], c[0] + c[1] + c[2], 14)[1:-1]
    banks = np.r_[np.linspace(0, c[0], 4)[1:-1], np.linspace(last - c[3], last, 4)[1:-1]]
    return np.unique(np.round(np.r_[channel, banks]).astype(int))


def lanes(scene: Scene) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tracer paths resampled at equal distances.

    Returns:
        Position (lanes, samples, 4: east, north, bed, n), section data (lanes, samples, 4: i0, i1,
        fraction, offset) and the length of every lane.
    """
    if not scene.routes:
        return np.zeros((0, 0, 4)), np.zeros((0, 0, 4)), np.zeros(0)
    chosen = _across(scene)
    longest = max(float(np.linalg.norm(np.diff(r.xy.mean(axis=1), axis=0), axis=1).sum()) for r in scene.routes)
    samples = int(np.clip(np.ceil(longest / scene.ds), 256, 4096))
    position, data, lengths = [], [], []
    for route in scene.routes:
        for k in chosen:
            xy = route.xy[:, k]
            along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            s = np.linspace(0.0, along[-1], samples)
            row = np.clip(np.searchsorted(along, s), 0, len(along) - 1)
            position.append(
                np.column_stack(
                    [
                        np.interp(s, along, xy[:, 0]),
                        np.interp(s, along, xy[:, 1]),
                        np.interp(s, along, route.z[:, k]),
                        route.n[row, k],
                    ]
                )
            )
            data.append(
                np.column_stack([route.sec[row, k, 0], route.sec[row, k, 1], route.weight[row, k, 1], route.d[row, k]])
            )
            lengths.append(along[-1])
    return np.array(position), np.array(data), np.array(lengths)


def _stride(model: Model) -> int:
    """Keep every how many output times, so that they and a row of maxima fit a texture."""
    rows = _cell_layout(model)[1] if model.areas else 1
    return max(1, int(np.ceil(len(model.results.time_s) * rows / max(MAX_TEXTURE - rows, 1))))


def _cell_layout(model: Model) -> tuple[int, int]:
    """Width of the cell textures and the number of their rows that one output time takes."""
    count = sum(len(a.cells) for a in model.areas)
    width = min(count, CELL_WIDTH)
    return width, int(np.ceil(count / width))


def results_arrays(model: Model, scene: Scene, z0: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The two result textures, shaped (times + 1, sections, 4), and the times kept.

    The last row is no time: it holds the highest water surface of the run, at rest.
    """
    res = model.results
    stride = _stride(model)
    if stride > 1:
        model.notes.append(f"Output times are thinned: only one in {stride} is kept.")
    centre = np.array([p.centre_station for p in scene.placement.placed])

    if not model.sections:
        kept = res.time_s[::stride]
        empty = np.zeros((len(kept) + 1, 0, 4))
        return empty, empty, kept

    def stack(name: str) -> np.ndarray:
        return np.stack([getattr(f, name) for f in scene.flows], axis=1)

    a = np.stack([res.stage - z0, res.flow, stack("velocity"), stack("phi")], axis=-1)[::stride]
    b = np.stack([stack("wet_left") - centre, stack("wet_right") - centre, stack("froude"), stack("width")], axis=-1)
    b = b[::stride]
    peak = res.peak_stage
    still = [flow.section_flow(s, peak[i : i + 1], np.zeros(1)) for i, s in enumerate(model.sections)]
    rest = np.zeros(len(still))
    a_peak = np.column_stack([peak - z0, rest, rest, rest])
    b_peak = np.column_stack(
        [
            np.array([f.wet_left[0] for f in still]) - centre,
            np.array([f.wet_right[0] for f in still]) - centre,
            rest,
            [f.width[0] for f in still],
        ]
    )
    return np.concatenate([a, a_peak[None]]), np.concatenate([b, b_peak[None]]), res.time_s[::stride]


def _split(arrays: dict[str, np.ndarray], series: str, peak: str, texture: np.ndarray) -> None:
    """Store the rows of the output times and the row of maxima after them as two entries."""
    arrays[series], arrays[peak] = texture[:-1], texture[-1:]


def write(model: Model, scene: Scene, path: str | Path, other: Model | None = None) -> Path:
    """Write the package.

    Args:
        model: The model.
        scene: Its geometry.
        path: Output file.
        other: A second plan of the same river whose water levels are stored for comparison.

    Returns:
        The output path.

    Raises:
        ValueError: If there are more sections than a texture can hold.
    """
    if len(model.sections) > MAX_TEXTURE:
        raise ValueError(f"{len(model.sections)} sections; the limit is {MAX_TEXTURE}.")
    path = Path(path)
    outlines = [m.xy for m in scene.meshes.values()] + [m.points[:, :2] for m in scene.areas]
    xy = np.concatenate(outlines)
    x0, y0 = np.round((xy.min(axis=0) + xy.max(axis=0)) / 2.0)
    lowest = [s.elevation.min() for s in model.sections] + [a.min_z.min() for a in model.areas]
    z0 = float(np.floor(min(lowest)))

    def local(points: np.ndarray) -> np.ndarray:
        return np.stack([points[..., 0] - x0, points[..., 2] - z0, y0 - points[..., 1]], axis=-1)

    def turn(vectors: np.ndarray) -> np.ndarray:
        return np.stack([vectors[..., 0], vectors[..., 2], -vectors[..., 1]], axis=-1)

    arrays: dict[str, np.ndarray] = {}
    mesh_names = []
    for name, mesh in scene.meshes.items():
        key = name.replace(":", "_")
        mesh_names.append({"name": key, "kind": name.split(":")[0]})
        arrays[f"{key}/position"] = local(mesh.points)
        arrays[f"{key}/normal"] = turn(mesh.normals())
        arrays[f"{key}/sections"] = mesh.sec
        arrays[f"{key}/weights"] = mesh.weight
        arrays[f"{key}/data"] = np.column_stack([mesh.d, mesh.n, mesh.flow[:, 0], -mesh.flow[:, 1]])
        arrays[f"{key}/index"] = mesh.tri
    if scene.ground is not None:
        empty = np.zeros(0)
        ground = Mesh(
            scene.ground.points[:, :2], scene.ground.points[:, 2], empty, empty, empty, empty, empty, scene.ground.tri
        )
        arrays["ground/position"] = local(scene.ground.points)
        arrays["ground/normal"] = turn(ground.normals())
        arrays["ground/index"] = scene.ground.tri
        arrays["ground/bank"] = scene.ground.bank
    faces = []
    if scene.sides is not None:
        arrays["sides/position"] = local(scene.sides.reshape(-1, 3))
        for i, end in enumerate(scene.ends):
            faces.append(_water_face(block.water_face(scene.reaches[end.reach], end.row), f"face_{i}", local, arrays))
    a, b, times = results_arrays(model, scene, z0)
    _split(arrays, "results_a", "max_a", a)
    _split(arrays, "results_b", "max_b", b)
    position, lane_data, lengths = lanes(scene)
    arrays["lanes_position"] = np.stack(
        [position[..., 0] - x0, position[..., 2] - z0, y0 - position[..., 1], position[..., 3]], axis=-1
    )
    arrays["lanes_data"] = lane_data

    comparison = None
    if other is not None:
        largest = 0.01
        if model.sections:
            chainage = np.array([placed.chainage for placed in scene.placement.placed])
            theirs = compare.other_stage(model, other, chainage)[:: _stride(model)]
            theirs = np.concatenate([theirs, compare.other_peak(model, other, chainage)[None]])
            channels, found = _changes(theirs - z0, a[..., 0])
            _split(arrays, "results_c", "max_c", np.stack(channels, axis=-1))
            largest = max(largest, found)
        if model.areas:
            theirs = compare.other_cells(model, other)[:: _stride(model)]
            theirs = np.concatenate([theirs, compare.other_cell_peak(model, other)[None]])
            ours = np.concatenate([area.stage for area in model.areas], axis=1)[:: _stride(model)]
            ours = np.concatenate([ours, np.concatenate([area.peak_stage for area in model.areas])[None]])
            width, rows = _cell_layout(model)
            channels, found = _changes(theirs - z0, ours - z0)
            texture, change_range = _packed(channels, width * rows, around_zero=(0,))
            _split(arrays, "cells_c", "cells_max_c", texture)
            largest = max(largest, found)
        comparison = {"name": other.name, "max_change": largest}

    sections = []
    for i, (section, placed) in enumerate(zip(model.sections, scene.placement.placed, strict=True)):
        reach_index = next(k for k, r in enumerate(model.reaches) if i in r.sections)
        plan = placed.at_station(section.station)
        surveyed = local(np.column_stack([plan, section.elevation]))
        sections.append(
            {
                "river": section.river,
                "reach": section.reach,
                "reach_index": reach_index,
                "rs": section.rs,
                "interpolated": section.interpolated,
                "chainage": placed.chainage,
                "centre_station": placed.centre_station,
                "station": section.station.tolist(),
                "elevation": section.elevation.tolist(),
                "left_bank": section.left_bank,
                "right_bank": section.right_bank,
                "n_station": section.manning_station.tolist(),
                "n": section.manning_n.tolist(),
                "points": np.round(surveyed, 3).tolist(),
            }
        )
    reaches = []
    for reach, line in zip(model.reaches, scene.placement.paths, strict=True):
        chain = [scene.placement.placed[i].chainage for i in reach.sections]
        s = np.linspace(min(chain), max(chain), 200)
        points = line.at(s)
        reaches.append(
            {
                "river": reach.river,
                "name": reach.name,
                "sections": reach.sections,
                "centerline": np.round(np.column_stack([points[:, 0] - x0, y0 - points[:, 1]]), 3).tolist(),
            }
        )
    built = _structures(model, scene, len(times), local, arrays)
    flooded, cell_layout, lookup = _areas(model, scene, (x0, y0, z0), local, turn, arrays)
    heights = _heights(scene.heights, (x0, y0, z0), arrays)
    if cell_layout is not None and other is not None:
        cell_layout["c"] = change_range

    peaks = model.results.peak_stage if model.sections else np.zeros(0)
    depths = [float(peak - s.elevation.min()) for peak, s in zip(peaks, model.sections, strict=True)]
    speeds = [float(np.abs(a[..., 2]).max())] if model.sections else []
    stages = [a[..., 0].ravel()] if model.sections else []
    for area in model.areas:
        wet = area.depth > FILM
        if wet.any():
            peak = area.peak_stage
            depths.append(float((peak - area.min_z).max()))
            speeds.append(float(np.linalg.norm(area.velocity[wet], axis=1).max()))
            levels = area.stage[wet]
            stages.append(np.array([levels.min(), levels.max()], float) - z0)
            stages.append(peak[peak - area.min_z > FILM] - z0)
    stage = np.concatenate(stages) if stages else np.zeros(1)
    surfaces = [m.points for m in scene.meshes.values()] + [m.points for m in scene.areas]
    everything = local(np.concatenate(surfaces))
    manifest = {
        "format": FORMAT,
        "name": model.name,
        "units": model.units,
        "start": model.results.start,
        "notes": model.notes,
        "synthetic_layout": scene.placement.synthetic,
        "origin": [float(x0), float(y0), z0],
        "time_s": times.tolist(),
        "profiles": model.results.profiles,
        "compare": comparison,
        "maximum": True,  # max_a and the like: a row of the highest water surface of the run
        "n_sections": len(model.sections),
        "meshes": mesh_names,
        "has_ground": scene.ground is not None,
        "has_sides": scene.sides is not None,
        "water_faces": faces,
        "lanes": {
            "count": len(lengths),
            "samples": position.shape[1],
            "lengths": lengths.tolist(),
            "across": len(lengths) // max(len(scene.routes), 1),
        },
        "bounds": {"min": everything.min(axis=0).tolist(), "max": everything.max(axis=0).tolist()},
        "max": {
            "depth": max([*depths, 0.1]),
            "velocity": max([*speeds, 0.1]),
            "stage_low": float(np.min(stage)),
            "stage_high": float(np.max(stage)),
        },
        "sections": sections,
        "reaches": reaches,
        "junctions": [{"upstream": j.upstream, "downstream": j.downstream} for j in model.junctions],
        "structures": built,
        "areas": flooded,
        "cells": cell_layout,
        "lookup": lookup,
        "heights": heights,
    }
    picture, pictures = None, {}
    if scene.photo is not None:
        aerial = scene.photo
        picture = {
            "origin": [float(aerial.west - x0), float(y0 - aerial.north)],
            "size": [float(aerial.width), float(aerial.height)],
            "pixels": [aerial.rgb.shape[1], aerial.rgb.shape[0]],
        }
        pictures["photo.dxt1"], pictures["photo_mask.png"] = aerial.encode()
    manifest["photo"] = picture
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, allow_nan=False))
        for name, array in arrays.items():
            kind = "<u2" if array.dtype == np.uint16 else "<i4" if name.endswith("index") else "<f4"
            archive.writestr(f"{name}.bin", np.ascontiguousarray(array, dtype=kind).tobytes())
        for name, data in pictures.items():
            archive.writestr(name, data)
    return path


def _water_face(mesh: Mesh, name: str, local: Callable[[np.ndarray], np.ndarray], arrays: dict[str, np.ndarray]) -> str:
    """Add one face of water to ``arrays``; returns its name."""
    arrays[f"{name}/position"] = local(mesh.points)
    arrays[f"{name}/normal"] = np.zeros_like(mesh.points)  # the water shader needs none
    arrays[f"{name}/sections"] = mesh.sec
    arrays[f"{name}/weights"] = mesh.weight
    arrays[f"{name}/data"] = np.column_stack([mesh.d, mesh.n, mesh.flow[:, 0], mesh.flow[:, 1]])
    arrays[f"{name}/index"] = mesh.tri
    return name


def _structures(
    model: Model,
    scene: Scene,
    n_times: int,
    local: Callable[[np.ndarray], np.ndarray],
    arrays: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Add the meshes of every structure to ``arrays`` and describe them."""
    described = []
    for k, structure in enumerate(model.structures):
        reach = model.reaches[structure.reach]
        i = structure.after_section
        j = reach.sections[min(reach.sections.index(i) + 1, len(reach.sections) - 1)]
        solids = structures.build(
            structure,
            (model.sections[i], model.sections[j]),
            (scene.placement.placed[i], scene.placement.placed[j]),
        )
        name = f"structure_{k}"
        arrays[f"{name}/position"] = local(solids.triangles.reshape(-1, 3))
        gates = []
        for g, leaf in enumerate(solids.leaves):
            arrays[f"{name}_gate_{g}/position"] = local(leaf.triangles.reshape(-1, 3))
            opening = leaf.opening[:: _stride(model)] if len(leaf.opening) > 1 else np.repeat(leaf.opening, n_times)
            gates.append({"mesh": f"{name}_gate_{g}", "sign": leaf.sign, "opening": np.round(opening, 4).tolist()})
        entry = {
            "kind": structure.kind,
            "rs": structure.rs,
            "reach_index": structure.reach,
            "mesh": name,
            "gates": gates,
            "chainage": scene.placement.placed[i].chainage + structure.distance + 0.5 * structure.width,
            "width": structure.width,
            "levels": _levels(structure),
        }
        if structure.kind == "inline" and i != j:
            entry["foam"] = _foam(model, scene, structure, (i, j), local)
        described.append(entry)
    return described


def _levels(structure: Structure) -> list[float]:
    """For a long profile: a bridge's deck, or an inline structure's crest and the top of its ends [m]."""
    top = float(structure.elevation.max())
    if structure.kind == "bridge" and len(structure.low_elevation):
        return [float(structure.low_elevation.max()), top]
    return [float(structure.elevation.min()), top]


def _foam(
    model: Model,
    scene: Scene,
    structure: Structure,
    pair: tuple[int, int],
    local: Callable[[np.ndarray], np.ndarray],
) -> dict[str, Any]:
    """What sizes the foam below a weir or gate: its downstream face and, over time, the drop and the flow.

    Args:
        model: The model.
        scene: Its geometry.
        structure: The structure.
        pair: Indices of the sections just upstream and downstream of it.
        local: From map to viewer coordinates.

    Returns:
        ``line`` [x, z, x, z], ``flow`` direction [x, z], ``drop`` of the water level [m] and ``per_width``,
        the flow over each metre of the face [m2/s].
    """
    i, j = pair
    ends, onward = structures.downstream_face(
        structure,
        (model.sections[i], model.sections[j]),
        (scene.placement.placed[i], scene.placement.placed[j]),
    )
    corners = local(np.column_stack([ends, np.zeros(2)]))
    res = model.results
    keep = slice(None, None, _stride(model))
    length = max(float(np.linalg.norm(ends[1] - ends[0])), 0.1)
    return {
        "line": np.round(corners[:, [0, 2]].ravel(), 3).tolist(),
        "flow": np.round([onward[0], -onward[1]], 4).tolist(),
        "drop": np.round(np.maximum(res.stage[keep, i] - res.stage[keep, j], 0.0), 3).tolist(),
        "per_width": np.round(np.maximum(res.flow[keep, j], 0.0) / length, 4).tolist(),
    }


def _heights(
    heights: cell_meshes.Heights | None, origin: tuple[float, float, float], arrays: dict[str, np.ndarray]
) -> dict[str, Any] | None:
    """Add the height texture to ``arrays``; returns its manifest entry."""
    if heights is None:
        return None
    x0, y0, z0 = origin
    low = float(heights.values.min())
    span = max(float(heights.values.max()) - low, 1e-3)
    arrays["heights"] = np.round((heights.values - low) / span * 65535.0).astype(np.uint16)
    return {
        "origin": [float(heights.west - x0), float(y0 - heights.north)],
        "step": heights.step,
        "columns": heights.values.shape[1],
        "rows": heights.values.shape[0],
        "low": low - z0,
        "span": span,
    }


def _changes(theirs: np.ndarray, ours: np.ndarray) -> tuple[tuple[np.ndarray, ...], float]:
    """Texture channels of the change from ``ours`` to ``theirs`` (NaN where unknown), and the largest change."""
    change = theirs - ours
    valid = np.isfinite(change)
    change = np.where(valid, change, 0.0)
    return (change, valid, ours + change, np.zeros_like(change)), float(np.abs(change).max())


def _packed(
    channels: Iterable[np.ndarray], width: int, around_zero: tuple[int, ...] = ()
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """A 16-bit texture of (times, cells, 4) values, filled up with zeros to whole rows, and their ranges.

    A value reads back as ``low + raw / 65535 * span``, within ``span / 131070``; each of the four channels
    has its own range.

    Args:
        channels: The four channels, each (times, cells) finite values. They are taken one at a time, so a
            generator holds only one of them in memory.
        width: Texels one output time takes.
        around_zero: Channels whose range is centred so that zero reads back exactly.

    Returns:
        (times, width, 4) uint16 values, and ``{"low": [...], "span": [...]}``.
    """
    raw = np.zeros((0, width, 4), np.uint16)
    low, span = [0.0] * 4, [1.0] * 4
    for channel, values in enumerate(channels):
        if channel == 0:
            raw = np.zeros((len(values), width, 4), np.uint16)
        if channel in around_zero:
            step = max(float(np.abs(values).max()), 1e-3) / 32767.0
            low[channel], span[channel] = -32767.0 * step, 65535.0 * step
        else:
            low[channel] = float(values.min())
            span[channel] = max(float(values.max()) - low[channel], 1e-3)
        for start in range(0, len(values), TIME_BLOCK):
            block = (values[start : start + TIME_BLOCK].astype(float) - low[channel]) / span[channel]
            raw[start : start + TIME_BLOCK, : values.shape[1], channel] = np.clip(np.round(block * 65535.0), 0, 65535)
    return raw, {"low": low, "span": span}


def _areas(
    model: Model,
    scene: Scene,
    origin: tuple[float, float, float],
    local: Callable[[np.ndarray], np.ndarray],
    turn: Callable[[np.ndarray], np.ndarray],
    arrays: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]:
    """Add the meshes and results of the 2D areas to ``arrays``; returns their three manifest entries."""
    if scene.lookup is None:
        return [], None, None
    x0, y0, z0 = origin
    width, rows = _cell_layout(model)
    described = []
    first = 0
    for k, (area, mesh) in enumerate(zip(model.areas, scene.areas, strict=True)):
        name = f"area_{k}"
        arrays[f"{name}/position"] = local(mesh.points)
        arrays[f"{name}/normal"] = turn(mesh.normals())
        arrays[f"{name}/sections"] = mesh.cell
        arrays[f"{name}/weights"] = mesh.weight
        unused = np.zeros_like(mesh.n)
        arrays[f"{name}/data"] = np.column_stack([mesh.own, mesh.n, unused + (not mesh.bed), unused])
        arrays[f"{name}/index"] = mesh.tri
        arrays[f"{name}/edges"] = local(mesh.edges.reshape(-1, 3))
        perimeter = np.column_stack([area.perimeter[:, 0] - x0, y0 - area.perimeter[:, 1]])
        described.append(
            {
                "name": area.name,
                "mesh": name,
                "first": first,
                "count": len(area.cells),
                "draped": not mesh.bed,
                "perimeter": np.round(perimeter, 3).tolist(),
            }
        )
        first += len(area.cells)

    keep = slice(None, None, _stride(model))
    stage = np.concatenate([a.stage[keep] for a in model.areas], axis=1)
    peak = np.concatenate([a.peak_stage for a in model.areas])  # one more row: the maxima, at rest
    stage = np.concatenate([stage, peak[None].astype(stage.dtype)])
    bed = np.concatenate([a.min_z for a in model.areas])
    depth = np.maximum(stage - bed.astype(stage.dtype), 0.0)
    wet = depth > FILM

    def speed(component: int) -> np.ndarray:
        kept = np.concatenate([a.velocity[keep, :, component] for a in model.areas], axis=1)
        return np.concatenate([kept, np.zeros_like(kept[:1])])

    def channels() -> Iterator[np.ndarray]:
        yield stage - z0
        yield speed(0) * wet
        yield -speed(1) * wet
        yield depth * wet

    texture, result_range = _packed(channels(), width * rows, around_zero=(1, 2))
    _split(arrays, "cells_a", "cells_max_a", texture)
    centres = np.concatenate([a.centres for a in model.areas])
    size = np.concatenate([cell_meshes.radius(a) for a in model.areas])
    table = np.column_stack([centres[:, 0] - x0, bed - z0, y0 - centres[:, 1], size])
    arrays["cells_centre"] = np.pad(table, ((0, width * rows - len(table)), (0, 0)))

    found = scene.lookup
    arrays["lookup_index"] = found.cell[::-1]  # rows from north to south, as viewer z grows
    north = found.origin[1] + found.step * found.cell.shape[0]
    lookup = {
        "origin": [float(found.origin[0] - x0), float(y0 - north)],
        "step": found.step,
        "columns": found.cell.shape[1],
        "rows": found.cell.shape[0],
    }
    return described, {"width": width, "rows": rows, "count": first, "a": result_range}, lookup
