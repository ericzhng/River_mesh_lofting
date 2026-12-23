"""Ground elevations from a terrain raster (GeoTIFF or VRT), for the land beside the surveyed channel."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates


def same_projection(ours: str, theirs: str) -> bool:
    """Whether two projections given as WKT are the same; True when either side does not say."""
    if not ours or not theirs:
        return True
    from rasterio.crs import CRS

    a, b = CRS.from_wkt(ours), CRS.from_wkt(theirs)
    if a == b or (a.to_epsg() is not None and a.to_epsg() == b.to_epsg()):
        return True
    # HEC-RAS writes ESRI-style WKT, with other names, no EPSG code and other rounding: compare what they define.
    first, second = a.to_dict(), b.to_dict()
    if not first or first.keys() != second.keys():
        return False
    return all(
        math.isclose(value, second[key], rel_tol=1e-8) if isinstance(value, int | float) else value == second[key]
        for key, value in first.items()
    )


class Terrain:
    """A north-up elevation raster, sampled in the metric map coordinates of the model."""

    def __init__(self, path: str | Path, unit: float = 1.0) -> None:
        """Open a raster.

        Args:
            path: Raster file, in the coordinates and elevation units of the HEC-RAS project.
            unit: Metres per project unit.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If rasterio is not installed or the raster is rotated.
        """
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Terrain file not found: {self.path}")
        try:
            import rasterio
        except ImportError as error:
            raise ValueError("Reading terrain needs rasterio: pip install rasterio") from error
        self.unit = unit
        with rasterio.open(self.path) as data:
            if data.transform.b or data.transform.d or data.transform.e >= 0:
                raise ValueError(f"{self.path.name}: only north-up rasters are supported.")
            self.wkt = data.crs.to_wkt() if data.crs else ""
            self.resolution = float(min(data.transform.a, -data.transform.e)) * unit
            self.bounds = tuple(v * unit for v in data.bounds)  # west, south, east, north

    def same_projection(self, wkt: str) -> bool:
        """Whether the raster is in the projection given as WKT; True when either side does not say."""
        return same_projection(self.wkt, wkt)

    def sample(self, xy: np.ndarray, spacing: float) -> np.ndarray:
        """Bilinear elevations at map points.

        Args:
            xy: (N, 2) points [m].
            spacing: Distance between the points [m]; a much finer raster is read at reduced resolution.

        Returns:
            (N,) elevations [m], NaN outside the raster or next to missing cells.
        """
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.windows import Window

        out = np.full(len(xy), np.nan)
        with rasterio.open(self.path) as data:
            x, y = xy[:, 0] / self.unit, xy[:, 1] / self.unit
            back = ~data.transform
            col, row = back.a * x + back.b * y + back.c, back.d * x + back.e * y + back.f
            inside = (col >= 0) & (col <= data.width) & (row >= 0) & (row <= data.height)
            if not inside.any():
                return out
            c0, c1 = max(int(col[inside].min()) - 2, 0), min(int(col[inside].max()) + 3, data.width)
            r0, r1 = max(int(row[inside].min()) - 2, 0), min(int(row[inside].max()) + 3, data.height)
            shrink = max(1.0, 0.5 * spacing / self.resolution)
            shape = (max(2, round((r1 - r0) / shrink)), max(2, round((c1 - c0) / shrink)))
            band = data.read(
                1,
                window=Window(c0, r0, c1 - c0, r1 - r0),
                out_shape=shape,
                resampling=Resampling.average if shrink > 1 else Resampling.nearest,
                masked=True,
            )
        grid = band.astype(float).filled(np.nan)
        # Cell centres of the (possibly reduced) window are at half-integer pixel positions.
        i = (row[inside] - r0) * shape[0] / (r1 - r0) - 0.5
        j = (col[inside] - c0) * shape[1] / (c1 - c0) - 0.5
        out[inside] = map_coordinates(grid, np.stack([i, j]), order=1, mode="nearest") * self.unit
        return out
