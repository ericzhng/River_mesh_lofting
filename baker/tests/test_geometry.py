"""The meshes against the survey data."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from conftest import CASES, DATA, load
from scipy.spatial import cKDTree

from riverbake import junction, loft, package
from riverbake.hecras import read_plan
from riverbake.junction import footprint
from riverbake.loft import MAX_COLUMNS, column_counts, folded
from riverbake.model import Model, Section

Case = tuple[Model, package.Scene]


def test_every_survey_point_is_a_mesh_vertex(case: Case) -> None:
    model, scene = case
    vertices = np.concatenate([np.column_stack([s.xy.reshape(-1, 2), s.z.ravel()]) for s in scene.reaches])
    tree = cKDTree(vertices)
    for section, placed in zip(model.sections, scene.placement.placed, strict=True):
        points = np.column_stack([placed.at_station(section.station), section.elevation])
        distance, _ = tree.query(points)
        assert distance.max() <= 1.0e-3 + 1e-9, f"{section.key}: {distance.max():.4f} m"


def test_area_and_width_match_hec_ras_tables(case: Case) -> None:
    model, scene = case
    if model.sections[0].property_table is None:
        pytest.skip("HEC-RAS writes no property tables into steady plan files")
    for section, cols in zip(model.sections, scene.cols, strict=True):
        assert section.property_table is not None
        levels, areas, widths = section.property_table.T
        for target in section.elevation.min() + np.array([0.5, 1.0, 2.0]):
            # Compare at a table level: width jumps between levels where a floodplain goes under.
            wse = levels[np.argmin(np.abs(levels - target))]
            if target > levels[-1] or wse > min(section.elevation[0], section.elevation[-1]):
                continue
            fine = np.unique(np.r_[np.linspace(cols.station[0], cols.station[-1], 4001), cols.station])
            depth = np.maximum(wse - np.interp(fine, cols.station, cols.z), 0.0)
            assert np.trapezoid(depth, fine) == pytest.approx(np.interp(wse, levels, areas), rel=0.01)
            wet = np.diff(fine)[(depth[:-1] + depth[1:]) > 0].sum()
            assert wet == pytest.approx(np.interp(wse, levels, widths), rel=0.01)


def test_drawn_velocity_carries_the_hec_ras_flow(case: Case) -> None:
    """Integrate ``v * depth`` over the mesh profile, exactly as the water shader evaluates it."""
    model, scene = case
    for i, (section, cols, flows) in enumerate(zip(model.sections, scene.cols, scene.flows, strict=True)):
        for t in range(1, len(model.results.time_s), 17):
            wse, q = model.results.stage[t, i], model.results.flow[t, i]
            fine = np.unique(np.r_[np.linspace(cols.station[0], cols.station[-1], 4001), cols.station])
            middle = 0.5 * (fine[:-1] + fine[1:])
            depth = np.maximum(wse - np.interp(middle, cols.station, cols.z), 0.0)
            unit = flows.phi[t] * depth ** (5.0 / 3.0) / section.roughness(middle)
            assert float(unit @ np.diff(fine)) == pytest.approx(q, rel=0.01, abs=1e-3), section.key


@pytest.mark.parametrize("name", CASES)
def test_meshes_are_sound(name: str) -> None:
    model, scene = load(name)
    assert not any("fold" in note or "do not meet" in note for note in model.notes), model.notes
    for strip in scene.reaches:
        assert not folded(strip)
    for label, mesh in scene.meshes.items():
        assert np.isfinite(mesh.points).all(), label
        np.testing.assert_allclose(mesh.weight.sum(axis=1), 1.0, atol=1e-6)
        assert mesh.sec.min() >= 0 and mesh.sec.max() < len(model.sections)
        a, b, c = (mesh.xy[mesh.tri[:, k]] for k in range(3))
        u, v = b - a, c - a
        area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        if label.startswith("junction"):
            assert area.min() > 1e-6, "upright triangle across the channel"


@pytest.mark.parametrize("name", ["u06_junction", "c06_network"])
def test_reach_and_junction_meshes_share_their_edges(name: str) -> None:
    model, scene = load(name)
    for node in model.junctions:
        patch = scene.meshes[f"junction:{node.name}"]
        tree = cKDTree(patch.points)
        for k in node.upstream + node.downstream:
            mesh = scene.meshes[f"reach:{k}"]
            columns = scene.reaches[k].z.shape[1]
            row = mesh.points[-columns:] if k in node.upstream else mesh.points[:columns]
            distance, _ = tree.query(row)
            assert distance.max() < 1e-3


def test_ground_stays_out_of_the_channel_and_does_not_dip_into_it() -> None:
    model, scene = load("u06_junction")
    ground = scene.ground
    assert ground is not None
    channel = footprint(scene.reaches)
    centres = ground.points[ground.tri, :2].mean(axis=1)
    assert not shapely.contains_xy(channel.buffer(-0.5), centres[:, 0], centres[:, 1]).any()
    # Away from the open ends of the reaches the ground stays at bank height (the walls are 10 m high).
    ends = np.array(
        [
            scene.placement.placed[r.sections[e]].at_station(model.sections[r.sections[e]].station).mean(0)
            for r in model.reaches
            for e, outer in ((0, not r.us_junction), (-1, not r.ds_junction))
            if outer
        ]
    )
    far = np.linalg.norm(ground.points[:, None, :2] - ends[None], axis=2).min(axis=1) > 60.0
    low_bank = min(s.elevation[0] for s in model.sections)
    assert ground.points[far, 2].min() > low_bank - 0.1


def test_junction_surface_follows_the_lowest_channel() -> None:
    """Halfway between the rows of the pieces, where triangles cutting across a bank would leave steps.

    Triangulating the demo junction with its 8 m row spacing gives errors up to 0.4 m.
    """
    model, scene = load("demo_confluence")
    [node] = model.junctions
    width = float(np.median([x.right_bank - x.left_bank for x in model.sections]))  # as the baker does
    links = junction.connectors(model, scene.placement, scene.cols, node, scene.ds, width)
    removed, _ = junction.split(model, scene.placement, scene.cols, node, list(scene.reaches))
    mids = np.concatenate([(0.5 * (s.xy[1:] + s.xy[:-1])).reshape(-1, 2) for s in removed + list(links.values())])
    lowest = np.full(len(mids), np.inf)
    for strip in removed + list(links.values()):
        hit, out = junction._covering(strip, mids, cKDTree(mids))
        lowest = np.where(hit, np.minimum(lowest, out["z"]), lowest)
    patch = scene.meshes[f"junction:{node.name}"]
    a, b, c = (patch.xy[patch.tri[:, k]] for k in range(3))
    det = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    worst = 0.0
    for point, level in zip(mids[::7], lowest[::7], strict=True):
        u = ((point - a)[:, 0] * (c - a)[:, 1] - (point - a)[:, 1] * (c - a)[:, 0]) / det
        v = ((b - a)[:, 0] * (point - a)[:, 1] - (b - a)[:, 1] * (point - a)[:, 0]) / det
        # Slivers along straight edges have no area to interpolate in.
        inside = np.flatnonzero((np.abs(det) > 1e-3) & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6))
        if len(inside) == 0:
            continue
        t = inside[0]
        z = patch.z[patch.tri[t]]
        worst = max(worst, abs(z[0] + u[t] * (z[1] - z[0]) + v[t] * (z[2] - z[0]) - level))
    assert worst < 0.05


def test_ground_takes_the_look_of_the_bank_next_to_it() -> None:
    model, scene = load("demo_confluence")
    ground = scene.ground
    assert ground is not None
    n, weight = ground.bank.T
    assert ((weight >= 0.0) & (weight <= 1.0)).all()
    patches = [shapely.polygons(m.xy[m.tri]) for name, m in scene.meshes.items() if name.startswith("junction")]
    channel = shapely.union_all(np.concatenate([[footprint(scene.reaches)], *patches]))
    distance = shapely.distance(shapely.points(ground.points[:, :2]), channel)
    # All bank at the channel, none of it far away, and there the roughness of the model's banks.
    assert (weight[distance < 1e-3] > 0.98).all()  # the bank is sampled every few metres
    assert (weight[distance > 30.0] == 0.0).all()
    values = np.concatenate([s.manning_n for s in model.sections])
    near = weight > 0.0
    assert values.min() - 1e-9 <= n[near].min() and n[near].max() <= values.max() + 1e-9


def flat_section(station: np.ndarray) -> Section:
    """A level section with a 20 m channel in its middle."""
    middle = 0.5 * (station[0] + station[-1])
    return Section(
        "river",
        "reach",
        "1",
        station,
        np.zeros_like(station),
        np.array([station[0]]),
        np.array([0.03]),
        middle - 10.0,
        middle + 10.0,
        100.0,
        np.array([[0.0, 0.0], [station[-1], 0.0]]),
    )


def test_column_spacing_widens_until_wide_floodplains_fit() -> None:
    sections = [flat_section(np.linspace(0.0, 4000.0, 9))]
    with pytest.raises(ValueError, match="raise --dn"):
        column_counts(sections, 0.5)
    counts, dn = column_counts(sections, 0.5, coarsen=True)
    assert MAX_COLUMNS / 2 < sum(counts) <= MAX_COLUMNS
    assert dn > 0.5


def test_every_surveyed_point_gets_a_column_however_many_there_are() -> None:
    sections = [flat_section(np.linspace(0.0, 600.0, 601))]
    counts, _ = column_counts(sections, 5.0, coarsen=True)
    assert 600 <= sum(counts) <= 600 + MAX_COLUMNS // 4


def test_bake_widens_the_spacings_until_the_river_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    _, scene = load("u06_junction")
    limit = sum(s.z.size for s in scene.reaches) // 3
    monkeypatch.setattr(package, "MAX_VERTICES", limit)
    coarse = package.build_scene(read_plan(DATA / "u06_junction.p01.hdf"), package.Options())
    assert limit / 2 < sum(s.z.size for s in coarse.reaches) <= limit
    assert coarse.ds > scene.ds and coarse.dn > scene.dn
    with pytest.raises(ValueError, match="use a larger --ds"):
        package.build_scene(read_plan(DATA / "u06_junction.p01.hdf"), package.Options(ds=scene.ds, dn=scene.dn))


def test_bake_widens_only_a_spacing_it_chose(monkeypatch: pytest.MonkeyPatch) -> None:
    model, scene = load("u06_junction")
    monkeypatch.setattr(loft, "MAX_COLUMNS", sum(scene.counts) - 4)
    narrow = read_plan(DATA / "u06_junction.p01.hdf")
    assert package.build_scene(narrow, package.Options()).dn > scene.dn
    with pytest.raises(ValueError, match="raise --dn"):
        package.build_scene(read_plan(DATA / "u06_junction.p01.hdf"), package.Options(dn=scene.dn))
