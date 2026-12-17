"""The regularised density of every marker at its own velocity, each pair of a cell once.

The Pyccel version (CPU) of the ``landau_density_pairs`` kernel;
``landau_density_pairs_numpy.py`` next to this file runs it as plain Python, with the
same arguments. :mod:`plasmacoll.landau` calls it.
"""

# mypy: ignore-errors

from math import exp


def _density_cell(
    first: int,
    last: int,
    velocities: "float[:,:]",
    weights: "float[:]",
    a: float,
    density: "float[:]",
) -> None:
    """Write the Gaussian sums of the markers ``first`` to ``last - 1``, one cell.

    A function per cell, so that its variables are private to an OpenMP thread.
    """
    for p in range(first, last):
        density[p] = weights[p]
    for p in range(first, last):
        vx = velocities[0, p]
        vy = velocities[1, p]
        vz = velocities[2, p]
        wp = weights[p]
        total = 0.0
        for q in range(p + 1, last):
            ux = vx - velocities[0, q]
            uy = vy - velocities[1, q]
            uz = vz - velocities[2, q]
            gauss = exp(-a * (ux * ux + uy * uy + uz * uz))
            total += weights[q] * gauss
            density[q] += wp * gauss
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
