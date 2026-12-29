"""The number of no-time-counter candidate pairs of every cell, and the cell bounds.

The Pyccel version (CPU) of the ``dsmc_count`` kernel, run where the C++ one
(``dsmc_count_cpp.cpp``) cannot be built; ``dsmc_count_cuda.cu`` next to
this file is the CUDA version (GPU) and ``dsmc_count_numpy.py`` runs this file as plain
Python, all with the same arguments. :func:`plasmacoll.dsmc.collide_intra` and
:func:`plasmacoll.dsmc.collide_inter` call it.
"""

# mypy: ignore-errors

from math import sqrt
from typing import TypeVar

from plasmacoll.kernels.philox_pyccel import random_bits, to_uniform

#: The element type of the velocities: float32 or float64 storage (the markers'
#: precision), the arithmetic in float64 for both (every load is converted with ``float``).
S = TypeVar("S", "float32", "float64")  # noqa: F821 -- Pyccel types
#: The element type of the weights, likewise.
W = TypeVar("W", "float32", "float64")  # noqa: F821 -- Pyccel types


def _largest_deviation(
    velocities: "S[:,:]",
    start: int,
    count: int,
    mean_x: float,
    mean_y: float,
    mean_z: float,
) -> float:
    """The largest squared distance of the markers ``start`` .. from the mean velocity."""
    largest = 0.0
    for i in range(start, start + count):
        dx = float(velocities[0, i]) - mean_x
        dy = float(velocities[1, i]) - mean_y
        dz = float(velocities[2, i]) - mean_z
        d2 = dx * dx + dy * dy + dz * dz
        if d2 > largest:
            largest = d2
    return largest


def _largest_weight(weights: "W[:]", start: int, count: int) -> float:
    """The largest weight of the markers ``start`` .. ``start + count - 1``."""
    largest = 0.0
    for i in range(start, start + count):
        weight = float(weights[i])
        if weight > largest:
            largest = weight
    return largest


def _count_cell(
    cell: int,
    start_a: "int[:]",
    start_b: "int[:]",
    velocities_a: "S[:,:]",
    velocities_b: "S[:,:]",
    weights_a: "W[:]",
    weights_b: "W[:]",
    scale: "float[:]",
    seed: int,
    sigma_g_max: "float[:]",
    weight_max: "float[:]",
    candidates: "int[:]",
    sigma_coef: float,
    exponent: float,
    same: int,
) -> None:
    """The bound, largest weight and candidates of one cell (see ``dsmc_count``)."""
    first_a = start_a[cell]
    count_a = start_a[cell + 1] - first_a
    first_b = start_b[cell]
    count_b = start_b[cell + 1] - first_b
    if same == 1:
        count_b = 0
    pairs = 0.0
    if same == 1:
        pairs = 0.5 * count_a * (count_a - 1)
    else:
        pairs = 1.0 * count_a * count_b
    sigma_g_max[cell] = 0.0
    weight_max[cell] = 0.0
    candidates[cell] = 0
    if pairs <= 0.0:
        return
    total = count_a + count_b
    mean_x = 0.0
    mean_y = 0.0
    mean_z = 0.0
    for i in range(first_a, first_a + count_a):
        mean_x += float(velocities_a[0, i])
        mean_y += float(velocities_a[1, i])
        mean_z += float(velocities_a[2, i])
    for i in range(first_b, first_b + count_b):
        mean_x += float(velocities_b[0, i])
        mean_y += float(velocities_b[1, i])
        mean_z += float(velocities_b[2, i])
    mean_x /= total
    mean_y /= total
    mean_z /= total
    largest = _largest_deviation(velocities_a, first_a, count_a, mean_x, mean_y, mean_z)
    largest_b = _largest_deviation(
        velocities_b, first_b, count_b, mean_x, mean_y, mean_z
    )
    if largest_b > largest:
        largest = largest_b
    bound = 2.0 * sqrt(largest)
    if bound <= 0.0:
        return
    sigma_g_max[cell] = sigma_coef * bound**exponent
    weight = _largest_weight(weights_a, first_a, count_a)
    weight_b = _largest_weight(weights_b, first_b, count_b)
    if weight_b > weight:
        weight = weight_b
    weight_max[cell] = weight
    expected = pairs * sigma_g_max[cell] * weight * scale[cell]
    number = int(expected)
    w0, w1, w2, w3 = random_bits(seed, cell, 3)
    if to_uniform(w0, w1) < expected - number:
        number += 1
    candidates[cell] = number


def dsmc_count(
    start_a: "int[:]",
    start_b: "int[:]",
    velocities_a: "S[:,:]",
    velocities_b: "S[:,:]",
    weights_a: "W[:]",
    weights_b: "W[:]",
    scale: "float[:]",
    seed: int,
    sigma_g_max: "float[:]",
    weight_max: "float[:]",
    candidates: "int[:]",
    sigma_coef: float,
    exponent: float,
    same: int,
) -> None:
    """Count the candidate pairs of Bird's no-time-counter scheme in every cell.

    Cell ``c`` holds markers ``start_a[c]`` to ``start_a[c + 1] - 1`` of species ``a``
    and likewise of ``b``; ``same`` = 1 for a species with itself (then the ``b``
    arguments are those of ``a`` and are not read). The bound of ``sigma g`` is exact
    for every pair in the cell: ``sigma_g_max[c] = sigma_coef * g_b**exponent`` with
    ``g_b`` twice the largest distance of a marker from the cell's mean velocity
    (``sigma g`` grows with ``g`` for ``exponent = 2 - 2 omega >= 0``).
    ``weight_max[c]`` is the largest weight in the cell. The expected number of
    candidates is ``P sigma_g_max weight_max scale[c]`` with ``P = N (N - 1) / 2``
    (``same``) or ``N_a N_b`` and ``scale`` = ``dt / V``; it is rounded down or up at
    random (a function of ``seed`` and the cell), so that its mean is exact.
    """
    # fmt: off
    #$ omp parallel for schedule(dynamic, 16)
    # fmt: on
    for cell in range(scale.shape[0]):
        _count_cell(
            cell,
            start_a,
            start_b,
            velocities_a,
            velocities_b,
            weights_a,
            weights_b,
            scale,
            seed,
            sigma_g_max,
            weight_max,
            candidates,
            sigma_coef,
            exponent,
            same,
        )
