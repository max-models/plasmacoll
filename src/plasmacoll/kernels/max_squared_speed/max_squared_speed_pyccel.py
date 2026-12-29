"""The largest squared speed of markers stored as three component rows.

The Pyccel version (CPU) of the ``max_squared_speed`` kernel;
``max_squared_speed_cpp.cpp`` is the C++ and ``max_squared_speed_numpy.py`` the NumPy
version, with the same arguments.

With OpenMP the markers are split into ``CHUNKS`` contiguous chunks, shared over the
threads, each chunk finding the largest of its own (Pyccel has no ``reduction(max:
...)``), and the largest of the chunks is the result: the Monte Carlo collisions take this
bound every step, so it is a pass at the speed of the threads, not of one core. No
import from ``pyccel``, so the module also imports where Pyccel is missing (Pyodide).
"""

# mypy: ignore-errors

from typing import TypeVar

from numpy import zeros

#: The element type of the velocity rows: float32 or float64 storage (the markers'
#: precision), the arithmetic in float64 for both (every load is converted with ``float``).
S = TypeVar("S", "float32", "float64")  # noqa: F821 -- Pyccel types

#: Fewest markers worth splitting over the threads.
MIN_PARALLEL_MARKERS = 20000
#: Chunks of a split: a few per thread on any machine.
CHUNKS = 64


def _chunk_max(
    vx: "S[:]", vy: "S[:]", vz: "S[:]", stride: int, chunk: int, size: int
) -> float:
    """Return the largest squared speed of chunk ``chunk`` of ``size`` markers (0 for none).

    A conditional expression, not ``max`` (a call in Pyccel's C), and no branch.
    """
    num_markers = (vx.shape[0] + stride - 1) // stride
    first = chunk * size
    last = first + size
    if last > num_markers:
        last = num_markers
    largest = 0.0
    for i in range(first, last):
        x = float(vx[i * stride])
        y = float(vy[i * stride])
        z = float(vz[i * stride])
        square = x * x + y * y + z * z
        largest = square if square > largest else largest  # noqa: FURB136
    return largest


def max_squared_speed(
    vx: "S[:]", vy: "S[:]", vz: "S[:]", stride: int, result: "float[:]"
) -> None:
    """Write ``max(vx^2 + vy^2 + vz^2)`` (0 for no markers) to ``result[0]``.

    Marker ``i`` has the elements ``i * stride``: 1 for component rows, 3 for markers
    stored as ``(N, 3)``, whose three arrays start one element apart.
    """
    num_markers = (vx.shape[0] + stride - 1) // stride
    num_chunks = CHUNKS
    if num_markers < MIN_PARALLEL_MARKERS:
        num_chunks = 1
    size = (num_markers + num_chunks - 1) // num_chunks
    partial = zeros(num_chunks)
    # fmt: off
    #$ omp parallel for schedule(static)
    # fmt: on
    for chunk in range(num_chunks):
        partial[chunk] = _chunk_max(vx, vy, vz, stride, chunk, size)
    largest = 0.0
    for chunk in range(num_chunks):
        largest = partial[chunk] if partial[chunk] > largest else largest  # noqa: FURB136
    result[0] = largest
