"""Write a made-up valley terrain around a computed plan, to try ``riverbake bake --terrain``.

The raster follows the river's bank heights and rises into hills away from it. It is not survey data.

Run with the baker's environment:
    python make_terrain.py model/confluence.p01.hdf -o model/terrain.tif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
from scipy.spatial import cKDTree

from riverbake.hecras import FOOT, read_plan
from riverbake.layout import layout
from riverbake.model import Model

CELL = 4.0  # [m]
MARGIN = 900.0  # beyond the outermost cross-section [m]


def valley(model: Model, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Terrain elevation at map points [m]."""
    placed = layout(model).placed
    plan = [p.at_station(s.station) for p, s in zip(placed, model.sections, strict=True)]
    centre = np.array([line.mean(axis=0) for line in plan])
    bank = np.array([min(s.elevation[0], s.elevation[-1]) for s in model.sections])
    half = np.array([0.5 * (s.station[-1] - s.station[0]) for s in model.sections])
    distance, ids = cKDTree(centre).query(np.column_stack([x.ravel(), y.ravel()]), k=6)
    weight = 1.0 / np.maximum(distance, 1.0) ** 2
    level = (weight * bank[ids]).sum(axis=1) / weight.sum(axis=1)
    beyond = np.maximum(distance[:, 0] - half[ids[:, 0]] - 40.0, 0.0)
    rise = np.clip(beyond / 450.0, 0.0, 1.0)
    hills = (
        np.sin(x / 173.0) * np.cos(y / 131.0) + 0.5 * np.sin((x + 2.0 * y) / 67.0) + 0.25 * np.cos((3.0 * x - y) / 41.0)
    ).ravel()
    z = level + 45.0 * rise * rise * (3.0 - 2.0 * rise) + hills * (0.3 + 7.0 * rise)
    return np.asarray(z.reshape(x.shape))


def main(argv: list[str] | None = None) -> None:
    """Write the raster for one plan file, in the units of its project."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("terrain.tif"))
    args = parser.parse_args(argv)
    model = read_plan(args.plan)
    unit = FOOT if model.units == "US" else 1.0
    xy = np.concatenate([s.cut_line for s in model.sections])
    west, south = xy.min(axis=0) - MARGIN
    east, north = xy.max(axis=0) + MARGIN
    columns, rows = int((east - west) / CELL) + 1, int((north - south) / CELL) + 1
    x, y = np.meshgrid(west + CELL * (np.arange(columns) + 0.5), north - CELL * (np.arange(rows) + 0.5))
    transform = rasterio.transform.from_origin(west / unit, north / unit, CELL / unit, CELL / unit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        args.output,
        "w",
        driver="GTiff",
        width=columns,
        height=rows,
        count=1,
        dtype="float32",
        nodata=-9999.0,
        transform=transform,
        crs=model.projection or None,
        compress="deflate",
        tiled=True,
    ) as data:
        data.write((valley(model, x, y) / unit).astype("float32"), 1)
    print(f"wrote {args.output}: {columns} x {rows} cells of {CELL:g} m")


if __name__ == "__main__":
    main()
