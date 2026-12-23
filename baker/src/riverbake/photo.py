r"""Module: riverbake.photo

Description: An aerial photo laid over the land, and the mask that keeps it out of the water.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from .terrain import same_projection

MAX_PIXELS = 8192  # longer side of the stored photo
MASK_PIXELS = 4096  # longer side of its mask
BLOCK_ROWS = 128  # rows of 4 x 4 pixel blocks compressed at a time


@dataclass
class Photo:
    """A north-up picture of the ground and how much of it to show where.

    The photo and its mask cover the same rectangle; their first rows are the northern ones.
    """

    west: float  # map x of the west edge [m]
    north: float  # map y of the north edge [m]
    width: float  # [m]
    height: float  # [m]
    rgb: np.ndarray  # (rows, columns, 3) uint8
    mask: np.ndarray  # (mask rows, mask columns) float32 from 0 (hidden) to 1 (shown)
    wkt: str  # projection of the source; empty when it does not say

    def mask_centres(self) -> np.ndarray:
        """(N, 2) map coordinates of the mask's pixel centres, row by row from the north."""
        rows, columns = self.mask.shape
        x = self.west + self.width / columns * (np.arange(columns) + 0.5)
        y = self.north - self.height / rows * (np.arange(rows) + 0.5)
        gx, gy = np.meshgrid(x, y)
        return np.column_stack([gx.ravel(), gy.ravel()])

    def hide_wet(self, corners: np.ndarray, depth: np.ndarray) -> None:
        """Hide the photo where triangles lie under water.

        Args:
            corners: (M, 3, 2) map coordinates of the triangles' corners [m].
            depth: (M, 3) water depth at the corners; zero or less is dry. It is linear over each triangle.
        """
        from rasterio.features import rasterize
        from rasterio.transform import from_origin

        rings = [ring for part in _wet_parts(corners, depth) for ring in np.concatenate([part, part[:, :1]], axis=1)]
        if not rings:
            return
        rows, columns = self.mask.shape
        wet = rasterize(
            [{"type": "Polygon", "coordinates": [ring]} for ring in (r.tolist() for r in rings)],
            out_shape=(rows, columns),
            transform=from_origin(self.west, self.north, self.width / columns, self.height / rows),
            dtype="uint8",
        )
        self.mask[wet > 0] = 0.0

    def encode(self) -> tuple[bytes, bytes]:
        """What the viewer loads.

        Returns:
            The photo as DXT1 blocks, largest mipmap first, as the graphics card takes it, and the mask,
            softened by a pixel, as a PNG file.
        """
        levels = [self.rgb]
        while max(levels[-1].shape[:2]) > 1:
            levels.append(_halved(levels[-1]))
        soft = uniform_filter(self.mask, size=3, mode="nearest")
        grey = np.round(np.clip(soft, 0.0, 1.0) * 255.0).astype(np.uint8)
        return b"".join(_dxt1(level) for level in levels), _png(grey)


def _wet_parts(corners: np.ndarray, depth: np.ndarray) -> list[np.ndarray]:
    """The parts of triangles with positive depth: (A, 3, 2) triangles and (B, 4, 2) quadrilaterals."""
    wet = depth > 0
    count = wet.sum(axis=1)
    parts = [corners[count == 3]]
    for inside, lone_is_wet in ((1, True), (2, False)):
        chosen = count == inside
        # Turn each triangle so that the corner unlike the other two comes first.
        first = np.argmax(wet[chosen] == lone_is_wet, axis=1)
        order = (first[:, None] + np.arange(3)) % 3
        p = np.take_along_axis(corners[chosen], order[..., None], axis=1)
        d = np.take_along_axis(depth[chosen], order, axis=1)
        ab = p[:, 0] + (p[:, 1] - p[:, 0]) * (d[:, 0] / (d[:, 0] - d[:, 1]))[:, None]
        ac = p[:, 0] + (p[:, 2] - p[:, 0]) * (d[:, 0] / (d[:, 0] - d[:, 2]))[:, None]
        if lone_is_wet:
            parts.append(np.stack([p[:, 0], ab, ac], axis=1))
        else:
            parts.append(np.stack([ab, p[:, 1], p[:, 2], ac], axis=1))
    return [part for part in parts if len(part)]


def _halved(rgb: np.ndarray) -> np.ndarray:
    """The next mipmap: half as many pixels each way, rounded down but at least one."""
    for axis in (0, 1):
        size = rgb.shape[axis]
        if size > 1:
            even = np.take(rgb, range(size // 2 * 2), axis=axis).astype(np.uint16)
            pairs = even.reshape(*even.shape[:axis], size // 2, 2, *even.shape[axis + 1 :])
            rgb = ((pairs.sum(axis=axis + 1) + 1) // 2).astype(np.uint8)
    return rgb


def _dxt1(rgb: np.ndarray) -> bytes:
    """Compress (rows, columns, 3) uint8 to DXT1 (BC1): 8 bytes for every 4 x 4 pixels.

    Each block keeps two 16-bit colours, the ends of its pixels along the direction in which they differ
    most, and picks for every pixel one of those or one of the two colours a third and two thirds between.
    """
    rows, columns = rgb.shape[:2]
    rgb = np.pad(rgb, ((0, -rows % 4), (0, -columns % 4), (0, 0)), mode="edge")
    across = rgb.shape[1] // 4
    packed = []
    for first in range(0, rgb.shape[0] // 4, BLOCK_ROWS):
        band = rgb[4 * first : 4 * (first + BLOCK_ROWS)]
        down = band.shape[0] // 4
        pixels = band.reshape(down, 4, across, 4, 3).swapaxes(1, 2).reshape(-1, 16, 3).astype(np.float32)
        packed.append(_blocks(pixels))
    return b"".join(packed)


def _blocks(pixels: np.ndarray) -> bytes:
    """DXT1 blocks of (B, 16, 3) float32 pixels."""
    mean = pixels.mean(axis=1, keepdims=True)
    offset = pixels - mean
    covariance = offset.swapaxes(1, 2) @ offset
    axis = np.ones((len(pixels), 3, 1), dtype=np.float32)
    for _ in range(4):  # power iteration towards the principal axis
        axis = covariance @ axis
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-6)
    along = (offset @ axis)[..., 0]
    low, high = along.min(axis=1), along.max(axis=1)
    inset = (high - low) / 16.0
    ends = mean + np.stack([high - inset, low + inset], axis=1)[..., None] * axis.swapaxes(1, 2)
    scale = np.array([31.0, 63.0, 31.0], dtype=np.float32) / 255.0
    five_six = np.round(np.clip(ends, 0.0, 255.0) * scale).astype(np.uint16)
    colour = (five_six[..., 0] << 11) | (five_six[..., 1] << 5) | five_six[..., 2]
    # The first colour must be the larger number, which selects the four-colour mode.
    swap = colour[:, 0] < colour[:, 1]
    colour[swap] = colour[swap][:, ::-1]
    five_six[swap] = five_six[swap][:, ::-1]
    stored = five_six.astype(np.float32) / scale
    span = stored[:, 0] - stored[:, 1]
    length = np.maximum((span * span).sum(axis=1), 1e-6)
    share = ((pixels - stored[:, 1:]) * span[:, None]).sum(axis=2) / length[:, None]
    # Index 0 is the first colour, 1 the second, 2 and 3 those between.
    index = np.array([1, 3, 2, 0], dtype=np.uint32)[np.clip(np.round(share * 3.0), 0, 3).astype(int)]
    index[colour[:, 0] == colour[:, 1]] = 0
    bits = (index << (2 * np.arange(16, dtype=np.uint32))).sum(axis=1, dtype=np.uint32)  # the bits do not overlap
    block = np.empty(len(pixels), dtype=[("colour", "<u2", 2), ("index", "<u4")])
    block["colour"] = colour
    block["index"] = bits
    return block.tobytes()


def _png(grey: np.ndarray) -> bytes:
    """A PNG file of (rows, columns) uint8 values."""
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.io import MemoryFile

    rows, columns = grey.shape
    with warnings.catch_warnings(), MemoryFile() as memory:
        warnings.simplefilter("ignore", NotGeoreferencedWarning)  # the manifest places the picture
        with memory.open(driver="PNG", width=columns, height=rows, count=1, dtype="uint8") as data:
            data.write(grey, 1)
        return bytes(memory.read())


def read(
    path: str | Path,
    unit: float,
    bounds: tuple[float, float, float, float],
    max_pixels: int = MAX_PIXELS,
    mask_pixels: int = MASK_PIXELS,
) -> Photo | None:
    """Read the part of a photo that covers the model.

    Args:
        path: North-up raster (GeoTIFF, VRT, or an image with a world file) with 8-bit colour or grey values,
            in the coordinates of the HEC-RAS project.
        unit: Metres per project unit.
        bounds: West, south, east and north of the model [m].
        max_pixels: Most pixels along the longer side of the photo.
        mask_pixels: Most pixels along the longer side of the mask.

    Returns:
        The photo, shown wherever it has data, or ``None`` if it does not overlap the model.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If rasterio is not installed, or the raster is rotated, unplaced or not 8-bit.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Photo not found: {path}")
    try:
        import rasterio
    except ImportError as error:
        raise ValueError("Reading a photo needs rasterio: pip install rasterio") from error
    from rasterio.enums import ColorInterp, Resampling
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.windows import from_bounds

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)  # reported as an error below
        data = rasterio.open(path)
    with data:
        transform = data.transform
        if transform.is_identity:
            raise ValueError(f"{path.name}: no map coordinates; use a GeoTIFF or add a world file.")
        if transform.b or transform.d or transform.e >= 0:
            raise ValueError(f"{path.name}: only north-up rasters are supported.")
        grey = data.count < 3
        if data.dtypes[0] != "uint8" or (grey and data.colorinterp[0] != ColorInterp.gray):
            raise ValueError(f"{path.name}: only 8-bit colour or grey pictures are supported.")
        west = max(data.bounds.left * unit, bounds[0])
        south = max(data.bounds.bottom * unit, bounds[1])
        east = min(data.bounds.right * unit, bounds[2])
        north = min(data.bounds.top * unit, bounds[3])
        if west >= east or south >= north:
            return None
        width, height = east - west, north - south
        resolution = min(transform.a, -transform.e) * unit

        def shape(limit: int) -> tuple[int, int]:
            step = max(resolution, max(width, height) / limit)
            # Whole 4 x 4 blocks, as compression takes them.
            rows, columns = (max(4, min(limit, 4 * round(extent / step / 4))) for extent in (height, width))
            return rows, columns

        window = from_bounds(west / unit, south / unit, east / unit, north / unit, transform)
        rows, columns = shape(max_pixels)
        shrunk = columns < window.width - 0.5
        rgb = data.read(
            [1, 1, 1] if grey else [1, 2, 3],
            window=window,
            out_shape=(3, rows, columns),
            resampling=Resampling.average if shrunk else Resampling.bilinear,
        )
        valid = data.dataset_mask(window=window, out_shape=shape(mask_pixels), resampling=Resampling.nearest)
        wkt = data.crs.to_wkt() if data.crs else ""
    return Photo(west, north, width, height, np.moveaxis(rgb, 0, 2), (valid > 0).astype(np.float32), wkt)


def fits(photo: Photo, wkt: str) -> bool:
    """Whether the photo is in the projection given as WKT; True when either side does not say."""
    return same_projection(photo.wkt, wkt)
