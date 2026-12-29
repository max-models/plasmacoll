"""The regularised density of every marker at its own velocity, per cell.

The Pyccel version (CPU) of the ``landau_density`` kernel, run where the C++ one
(``landau_density_cpp.cpp``) cannot be built;
``landau_density_cuda.cu`` next to this file is the CUDA version (GPU) and
``landau_density_numpy.py`` runs this file as plain Python, all with the same
arguments. :mod:`plasmacoll.landau` calls it.
"""

# mypy: ignore-errors
# Vectorised exp and sums: the Landau sums are the cost of the operator, and their
# rounding stays within the tolerance of the implicit step.
# cunumpy: flags -O3 -ffast-math

from math import exp


def _density_at(
    p: int,
    cell_start: "int[:]",
    velocities: "float[:,:]",
    weights: "float[:]",
    cell: int,
    a: float,
) -> float:
    """Return the Gaussian sum at marker ``p`` over the markers of its ``cell``.

    A function per marker, so that its variables are private to an OpenMP thread.
    """
    vx = velocities[0, p]
    vy = velocities[1, p]
    vz = velocities[2, p]
    total = 0.0
    for q in range(cell_start[cell], cell_start[cell + 1]):
        ux = vx - velocities[0, q]
        uy = vy - velocities[1, q]
        uz = vz - velocities[2, q]
        total += weights[q] * exp(-a * (ux * ux + uy * uy + uz * uz))
    return total


def landau_density(
    keys: "int[:]",
    cell_start: "int[:]",
    velocities: "float[:,:]",
    weights: "float[:]",
    inv_two_eps2: "float[:]",
    density: "float[:]",
) -> None:
    """Write ``density[p] = sum_q w_q exp(-|v_p - v_q|^2 / (2 eps^2))`` over the cell of ``p``.

    The markers are sorted by cell: marker ``p`` is in cell ``keys[p]``, which holds
    markers ``cell_start[c]`` to ``cell_start[c + 1] - 1``; ``inv_two_eps2[c]`` is
    ``1 / (2 eps^2)`` of the Gaussian of cell ``c``. ``velocities`` is ``(3, N)``. The
    Gaussian is not normalised: the constant drops out of the scores.
    """
    # fmt: off
    #$ omp parallel for schedule(dynamic, 64)
    # fmt: on
    for p in range(keys.shape[0]):
        density[p] = _density_at(
            p,
            cell_start,
            velocities,
            weights,
            keys[p],
            inv_two_eps2[keys[p]],
        )
