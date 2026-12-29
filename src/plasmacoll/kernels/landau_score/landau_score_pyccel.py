"""The gradient of the discrete entropy of every marker, per cell.

The Pyccel version (CPU) of the ``landau_score`` kernel, run where the C++ one
(``landau_score_cpp.cpp``) cannot be built; ``landau_score_cuda.cu``
next to this file is the CUDA version (GPU) and ``landau_score_numpy.py`` runs this
file as plain Python, all with the same arguments. :mod:`plasmacoll.landau` calls it.
"""

# mypy: ignore-errors
# Vectorised exp and sums: the Landau sums are the cost of the operator, and their
# rounding stays within the tolerance of the implicit step.
# cunumpy: flags -O3 -ffast-math

from math import exp


def _score_at(
    p: int,
    cell_start: "int[:]",
    velocities: "float[:,:]",
    weights: "float[:]",
    a: float,
    density: "float[:]",
    score: "float[:,:]",
    cell: int,
) -> None:
    """Write the score of marker ``p`` over the markers of its ``cell``.

    A function per marker, so that its variables are private to an OpenMP thread.
    """
    vx = velocities[0, p]
    vy = velocities[1, p]
    vz = velocities[2, p]
    inv_fp = 1.0 / density[p]
    gx = 0.0
    gy = 0.0
    gz = 0.0
    for q in range(cell_start[cell], cell_start[cell + 1]):
        ux = vx - velocities[0, q]
        uy = vy - velocities[1, q]
        uz = vz - velocities[2, q]
        factor = (
            -2.0
            * a
            * weights[q]
            * exp(-a * (ux * ux + uy * uy + uz * uz))
            * (inv_fp + 1.0 / density[q])
        )
        gx += factor * ux
        gy += factor * uy
        gz += factor * uz
    score[0, p] = gx
    score[1, p] = gy
    score[2, p] = gz


def landau_score(
    keys: "int[:]",
    cell_start: "int[:]",
    velocities: "float[:,:]",
    weights: "float[:]",
    inv_two_eps2: "float[:]",
    density: "float[:]",
    score: "float[:,:]",
) -> None:
    """Write the score ``G_p = -(1 / w_p) dS/dv_p`` of ``S = -sum_q w_q ln f(v_q)``.

    ``G_p = sum_q w_q grad psi(v_p - v_q) (1 / f_p + 1 / f_q)`` over the cell of ``p``,
    with ``psi(u) = exp(-a |u|^2)``, ``a = inv_two_eps2[c]`` and ``f`` the ``density``
    of `landau_density`; it tends to ``grad ln f`` for many markers. ``velocities``
    and ``score`` are ``(3, N)``, sorted by cell as for `landau_density`.
    """
    # fmt: off
    #$ omp parallel for schedule(dynamic, 64)
    # fmt: on
    for p in range(keys.shape[0]):
        _score_at(
            p,
            cell_start,
            velocities,
            weights,
            inv_two_eps2[keys[p]],
            density,
            score,
            keys[p],
        )
