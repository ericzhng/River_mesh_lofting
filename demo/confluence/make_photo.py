"""Paint a made-up aerial photo over a terrain raster, to try ``riverbake bake --image``.

Fields, hedges, woods on the slopes and a lane are drawn at random; it is not a picture of anywhere.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.

Run with the baker's environment, after ``make_terrain.py``:
    python make_photo.py model/terrain.tif -o model/photo.tif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

CELL = 1.0  # [project units, as the terrain]
FIELD = 140.0  # typical size of a field
SEED = 7

# sRGB colours of pasture, young crop, ripe crop, stubble, ploughed earth and meadow.
CROPS = np.array(
    [[96, 118, 62], [122, 140, 70], [176, 158, 96], [160, 140, 104], [128, 100, 76], [108, 126, 68]], dtype=float
)
HEDGE = np.array([52, 66, 38], dtype=float)
WOOD = np.array([48, 68, 40], dtype=float)
LANE = np.array([182, 172, 152], dtype=float)


def noise(rng: np.random.Generator, shape: tuple[int, int], size: float) -> np.ndarray:
    """Smooth random values from about -1 to 1 that change over ``size`` pixels."""
    rows, columns = int(shape[0] / size) + 3, int(shape[1] / size) + 3
    coarse = rng.standard_normal((rows, columns)).astype(np.float32)
    i, j = np.meshgrid(np.arange(shape[0]) / size, np.arange(shape[1]) / size, indexing="ij")
    return np.asarray(map_coordinates(coarse, np.stack([i, j]), order=3, output=np.float32))


def paint(height: np.ndarray, cell: float, rng: np.random.Generator) -> np.ndarray:
    """(rows, columns, 3) uint8 picture of ground with the elevations ``height``."""
    shape = height.shape
    y, x = np.indices(shape, dtype=np.float32) * cell
    # Fields are the regions nearest to scattered points, with slightly wandering borders.
    x_wander = x + 6.0 * noise(rng, shape, 40.0 / cell)
    y_wander = y + 6.0 * noise(rng, shape, 40.0 / cell)
    count = max(4, int(shape[0] * shape[1] * cell * cell / FIELD**2))
    seeds = rng.uniform((0.0, 0.0), (shape[1] * cell, shape[0] * cell), (count, 2))
    distance, field = cKDTree(seeds).query(np.stack([x_wander, y_wander], axis=-1), k=2, workers=-1)
    crop = rng.integers(len(CROPS), size=count)[field[..., 0]]
    picture = CROPS[crop] * rng.uniform(0.9, 1.1, count)[field[..., 0], None]
    # Furrows along a direction of each field's own.
    angle = rng.uniform(0.0, np.pi, count)[field[..., 0]]
    furrow = np.sin((x * np.cos(angle) + y * np.sin(angle)) * 2.0 * np.pi / 6.0)
    picture *= (1.0 + np.where((crop == 0) | (crop == 5), 0.02, 0.08) * furrow)[..., None]
    picture *= (1.0 + 0.09 * noise(rng, shape, 25.0 / cell) + 0.05 * noise(rng, shape, 4.0 / cell))[..., None]
    picture[(distance[..., 1] - distance[..., 0] < 4.0) & (noise(rng, shape, 60.0 / cell) > -0.6)] = HEDGE
    # Woods grow on the slopes and here and there elsewhere.
    slope = np.hypot(*np.gradient(gaussian_filter(height, 8.0 / cell), cell))
    wooded = gaussian_filter((slope > 0.17).astype(np.float32), 20.0 / cell) + 0.3 * noise(rng, shape, 110.0 / cell)
    crowns = noise(rng, shape, 5.0 / cell)
    woods = wooded > 0.66
    picture[woods] = WOOD * (1.0 + 0.28 * crowns[woods])[:, None]
    # A lane across the valley.
    lane = np.abs(y - (0.3 * shape[0] * cell + 0.22 * x + 90.0 * np.sin(x / 310.0))) < 3.5
    picture[lane] = LANE
    return np.asarray(np.clip(picture, 0.0, 255.0).astype(np.uint8))


def main(argv: list[str] | None = None) -> None:
    """Write the photo covering one terrain raster."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terrain", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("photo.tif"))
    args = parser.parse_args(argv)
    with rasterio.open(args.terrain) as data:
        bounds, crs = data.bounds, data.crs
        columns = int((bounds.right - bounds.left) / CELL)
        rows = int((bounds.top - bounds.bottom) / CELL)
        height = data.read(1, out_shape=(rows, columns), resampling=Resampling.bilinear).astype(np.float32)
    picture = paint(height, CELL, np.random.default_rng(SEED))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        args.output,
        "w",
        driver="GTiff",
        width=columns,
        height=rows,
        count=3,
        dtype="uint8",
        transform=rasterio.transform.from_origin(bounds.left, bounds.top, CELL, CELL),
        crs=crs,
        compress="deflate",
        tiled=True,
    ) as data:
        data.write(np.moveaxis(picture, 2, 0))
    print(f"wrote {args.output}: {columns} x {rows} pixels of {CELL:g}")


if __name__ == "__main__":
    main()
