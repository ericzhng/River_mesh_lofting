"""Typed reading of HEC-RAS HDF5 files (adapted from HECRAS-1D2D ``validation/common/hdf.py``)."""

from __future__ import annotations

import h5py
import numpy as np


def read(node: h5py.Group, path: str) -> np.ndarray:
    """Return the whole dataset at ``path`` below ``node``.

    Args:
        node: Parent HDF5 group.
        path: Path below ``node``.

    Returns:
        The dataset as an array.

    Raises:
        TypeError: If the object is not a dataset.
    """
    item = node[path]
    if not isinstance(item, h5py.Dataset):
        raise TypeError(f"'{path}' is not an HDF5 dataset.")
    return np.asarray(item[()])


def text(value: object) -> str:
    """Return a fixed-width HDF5 string (bytes) as stripped text.

    Args:
        value: Bytes, or anything with a sensible ``str``.

    Returns:
        The decoded text.
    """
    return (value.decode(errors="replace") if isinstance(value, bytes) else str(value)).strip()


def pieces(group: h5py.Group, info_name: str, value_name: str) -> list[np.ndarray]:
    """Split a HEC-RAS ragged array (``Info`` rows of start and count) into one array per feature.

    Args:
        group: Group holding both datasets.
        info_name: Dataset whose rows start with ``(start, count)``.
        value_name: Dataset holding the concatenated rows.

    Returns:
        One array per row of ``info_name``.
    """
    values = read(group, value_name)
    return [values[row[0] : row[0] + row[1]] for row in read(group, info_name)]
