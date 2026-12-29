"""The weight and the velocity moments of the markers of every cell.

The NumPy version of the ``cell_sums`` kernel; ``cell_sums_cpp.cpp`` is the C++ version
with the same arguments.
"""

# mypy: ignore-errors

from typing import TypeVar

import numpy as np

#: The element type of the velocities, float32 or float64; the sums are in float64.
S = TypeVar("S", "float32", "float64")  # noqa: F821 -- kernel types
#: The element type of the weights, likewise.
W = TypeVar("W", "float32", "float64")  # noqa: F821 -- kernel types


def cell_sums(
    cell_start: "int64[:]",
    velocities: "S[:,:]",
    weights: "W[:]",
    sums: "float[:,:]",
) -> None:
    """Write the sums of ``w``, ``w v_d`` and ``w |v|^2`` of every cell to ``sums``.

    Cell ``c`` holds markers ``cell_start[c]`` to ``cell_start[c + 1] - 1``;
    ``velocities`` is ``(D, N)`` (its rows may be longer than the markers in the cells)
    and ``sums`` ``(D + 2, cells)``, or ``(1, cells)`` for the weights only.
    """
    num_cells = sums.shape[1]
    used = slice(cell_start[0], cell_start[-1])
    keys = np.repeat(np.arange(num_cells), np.diff(cell_start))
    w = np.asarray(weights[used], dtype=float)
    sums[0] = np.bincount(keys, weights=w, minlength=num_cells)
    if sums.shape[0] == 1:
        return
    square = np.zeros(keys.shape[0])
    for d in range(sums.shape[0] - 2):
        v = np.asarray(velocities[d, used], dtype=float)
        sums[1 + d] = np.bincount(keys, weights=w * v, minlength=num_cells)
        square += v * v
    sums[-1] = np.bincount(keys, weights=w * square, minlength=num_cells)
