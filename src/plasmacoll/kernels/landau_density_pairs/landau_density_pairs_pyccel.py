"""The regularised density of every marker at its own velocity, each pair of a cell once.

The Pyccel version (CPU) of the ``landau_density_pairs`` kernel, run where the C++ one
(``landau_density_pairs_cpp.cpp``) cannot be built;
``landau_density_pairs_numpy.py`` next to this file runs it as plain Python, with the
same arguments. :mod:`plasmacoll.landau` calls it.
"""

# mypy: ignore-errors
# Vectorised exp and sums: the Landau sums are the cost of the operator, and their
# rounding stays within the tolerance of the implicit step.
# cunumpy: flags -O3 -ffast-math

from math import exp

from numpy import empty


def _density_cell(
    first: int,
    last: int,
    velocities: "float[:,:]",
    weights: "float[:]",
    a: float,
    density: "float[:]",
) -> None:
    """Write the Gaussian sums of the markers ``first`` to ``last - 1``, one cell.

    The Gaussians of a marker with those after it go to ``gauss`` first, so that both
    the sum and the update of the others are simple loops the compiler vectorises. A
    function per cell, so that its variables are private to an OpenMP thread.
    """
    gauss = empty(last - first)
    for p in range(first, last):
        density[p] = weights[p]
    for p in range(first, last):
        vx = velocities[0, p]
        vy = velocities[1, p]
        vz = velocities[2, p]
        for q in range(p + 1, last):
            ux = vx - velocities[0, q]
            uy = vy - velocities[1, q]
            uz = vz - velocities[2, q]
            gauss[q - first] = exp(-a * (ux * ux + uy * uy + uz * uz))
        wp = weights[p]
        total = 0.0
        for q in range(p + 1, last):
            total += weights[q] * gauss[q - first]
            density[q] += wp * gauss[q - first]
        density[p] += total


def landau_density_pairs(
    cell_start: "int[:]",
    velocities: "float[:,:]",
    weights: "float[:]",
    inv_two_eps2: "float[:]",
    density: "float[:]",
) -> None:
    """Write ``density[p] = sum_q w_q exp(-|v_p - v_q|^2 / (2 eps^2))`` over the cell of ``p``.

    The sums of `landau_density` (marker ``p`` itself included), with the same
    ``cell_start``, ``velocities`` ``(3, N)``, ``weights`` and ``inv_two_eps2`` per
    cell; each pair is evaluated once and added to both markers.
    """
    # fmt: off
    #$ omp parallel for schedule(dynamic, 1)
    # fmt: on
    for c in range(cell_start.shape[0] - 1):
        _density_cell(
            cell_start[c],
            cell_start[c + 1],
            velocities,
            weights,
            inv_two_eps2[c],
            density,
        )
