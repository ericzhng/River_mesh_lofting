"""Command line: ``riverbake inspect plan.p01.hdf`` and ``riverbake bake plan.p01.hdf -o model.river``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from . import package
from .hecras import read_plan
from .layout import layout
from .model import Model

logger = logging.getLogger("riverbake")


def summary(model: Model) -> str:
    """Human-readable description of a model."""
    res = model.results
    if res.profiles:
        when = f"{len(res.profiles)} steady profiles ({', '.join(res.profiles)})"
    else:
        when = f"{len(res.time_s)} output times from {res.start}, {res.time_s[-1] / 3600:.1f} h"
    lines = [
        f"{model.name}: {len(model.sections)} cross-sections, {len(model.reaches)} reaches, "
        f"{len(model.junctions)} junctions, {len(model.areas)} 2D flow areas "
        f"({model.units} source units, shown in metric)",
        f"  {when}",
    ]
    if model.sections:
        lines[-1] += f"; stage {res.stage.min():.2f} to {res.stage.max():.2f} m, peak flow {res.flow.max():.1f} m3/s"
    for area in model.areas:
        speed = np.linalg.norm(area.velocity, axis=2)[area.depth > package.FILM]
        lines.append(
            f"  2D area {area.name}: {len(area.cells)} cells, deepest {area.depth.max():.2f} m, "
            f"fastest {speed.max() if speed.size else 0.0:.2f} m/s"
        )
    for reach in model.reaches:
        members = [model.sections[i] for i in reach.sections]
        length = sum(s.length_channel for s in members[:-1])
        widths = np.array([s.station[-1] - s.station[0] for s in members])
        lines.append(
            f"  reach {reach.name}: {len(members)} sections "
            f"({sum(s.interpolated for s in members)} interpolated by HEC-RAS), {length:.0f} m, "
            f"section width {widths.min():.1f} to {widths.max():.1f} m"
        )
    lines += [f"  note: {note}" for note in model.notes]
    return "\n".join(lines)


def _compared_name(base: Path, other: Path, base_plan: str, other_plan: str) -> str:
    """What to call the compared plan when its files have the model's name, as plans of one project do."""
    if other_plan and other_plan != base_plan:
        return other_plan
    if len(other.suffixes) > 1 and other.suffixes[:1] != base.suffixes[:1]:
        return other.suffixes[0].lstrip(".")  # p02
    return other.parent.name or other.name


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(prog="riverbake", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="describe a computed plan")
    inspect.add_argument("plan", type=Path)
    bake = commands.add_parser("bake", help="write a .river package")
    bake.add_argument("plan", type=Path)
    bake.add_argument("-o", "--output", type=Path)
    bake.add_argument("--ds", type=float, help="row spacing along the river [m]")
    bake.add_argument("--dn", type=float, help="column spacing across the channel [m]")
    bake.add_argument("--interp", choices=["linear", "pchip"], default="linear")
    bake.add_argument("--apron", type=float, help="width of the ground beside the channel [m], 0 for none")
    bake.add_argument("--compare", type=Path, help="a second computed plan whose water levels to compare with")
    bake.add_argument("--terrain", type=Path, help="terrain raster (.tif or .vrt) for that ground")
    bake.add_argument("--image", type=Path, help="aerial photo (.tif, .vrt or with a world file) to lay over the land")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        model = read_plan(args.plan)
        if args.command == "inspect":
            layout(model)
            logger.info(summary(model))
            return 0
        options = package.Options(args.ds, args.dn, args.interp, args.apron, args.terrain, args.image)
        scene = package.build_scene(model, options)
        other = read_plan(args.compare) if args.compare else None
        if other is not None and other.name == model.name:
            other.name = _compared_name(args.plan, args.compare, model.plan, other.plan)
        out = package.write(model, scene, args.output or Path(f"{model.name}.river"), other)
    except (FileNotFoundError, ValueError, KeyError, OSError) as error:
        logger.error("error: %s", error)
        return 1
    logger.info(summary(model))
    vertices = sum(len(m.z) for m in scene.meshes.values())
    for note in model.notes:
        logger.debug(note)
    logger.info("wrote %s: %d channel vertices, ds %.2f m, dn %.2f m", out, vertices, scene.ds, scene.dn)
    return 0


if __name__ == "__main__":
    sys.exit(main())
