"""The mean velocity of every cell, and its farthest and heaviest marker.

The NumPy version of the ``cell_extremes`` kernel; ``cell_extremes_cpp.cpp`` and
``cell_extremes_cuda.cu`` are the C++ and CUDA versions with the same arguments.
"""

# mypy: ignore-errors

from typing import TypeVar

import numpy as np

#: The element type of the velocities, float32 or float64; the arithmetic is in float64.
S = TypeVar("S", "float32", "float64")  # noqa: F821 -- kernel types
#: The element type of the weights, likewise.
W = TypeVar("W", "float32", "float64")  # noqa: F821 -- kernel types


def cell_extremes(
    cell_start: "int64[:]",
    velocities: "S[:,:]",
    weights: "W[:]",
    mean: "float[:,:]",
    spread: "float[:]",
    weight_max: "float[:]",
    invalid: "int64[:]",
) -> None:
    """Write the extremes of the markers of every cell.

    Cell ``c`` holds markers ``cell_start[c]`` to ``cell_start[c + 1] - 1``;
    ``velocities`` is ``(3, N)`` (its rows may be longer than the markers in the cells).
    Per cell: ``mean`` ``(3, cells)`` is the mean velocity (not weighted), ``spread`` the
    largest distance of a marker from it, ``weight_max`` the largest weight (0 for none),
    and ``invalid`` 1 if a velocity or weight is not finite, else 2 if a weight is
    negative, else 0.
    """
    num_cells = mean.shape[1]
    used = slice(cell_start[0], cell_start[-1])
    counts = np.diff(cell_start)
    keys = np.repeat(np.arange(num_cells), counts)
    v = np.asarray(velocities[:, used], dtype=float)
    w = np.asarray(weights[used], dtype=float)
    safe = np.maximum(counts, 1)
    for d in range(3):
        mean[d] = np.bincount(keys, weights=v[d], minlength=num_cells) / safe
    spread[...] = 0.0
    weight_max[...] = 0.0
    np.maximum.at(spread, keys, np.sqrt(np.sum((v - mean[:, keys]) ** 2, axis=0)))
    np.maximum.at(weight_max, keys, w)
    finite = np.all(np.isfinite(v), axis=0) & np.isfinite(w)
    invalid[...] = 0
    invalid[keys[w < 0.0]] = 2
    invalid[keys[~finite]] = 1
