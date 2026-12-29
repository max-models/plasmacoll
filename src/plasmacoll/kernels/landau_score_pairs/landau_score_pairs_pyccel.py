"""The gradient of the discrete entropy of every marker, each pair of a cell once.

The Pyccel version (CPU) of the ``landau_score_pairs`` kernel, run where the C++ one
(``landau_score_pairs_cpp.cpp``) cannot be built;
``landau_score_pairs_numpy.py`` next to this file runs it as plain Python, with the
same arguments. :mod:`plasmacoll.landau` calls it.
"""

# mypy: ignore-errors
# Vectorised exp and sums: the Landau sums are the cost of the operator, and their
# rounding stays within the tolerance of the implicit step.
# cunumpy: flags -O3 -ffast-math

from math import exp

from numpy import empty


def _score_cell(
    first: int,
    last: int,
    velocities: "float[:,:]",
    weights: "float[:]",
    a: float,
    density: "float[:]",
    score: "float[:,:]",
) -> None:
    """Write the scores of the markers ``first`` to ``last - 1``, one cell.

    The term of a pair is antisymmetric in ``u = v_p - v_q``. The terms of a marker
    with those after it go to buffers first, so that the sum and the update of the
    others are simple loops the compiler vectorises. A function per cell, so that its
    variables are private to an OpenMP thread.
    """
    tx = empty(last - first)
    ty = empty(last - first)
    tz = empty(last - first)
    for p in range(first, last):
        score[0, p] = 0.0
        score[1, p] = 0.0
        score[2, p] = 0.0
    for p in range(first, last):
        vx = velocities[0, p]
        vy = velocities[1, p]
        vz = velocities[2, p]
        inv_fp = 1.0 / density[p]
        for q in range(p + 1, last):
            ux = vx - velocities[0, q]
            uy = vy - velocities[1, q]
            uz = vz - velocities[2, q]
            factor = (
                -2.0
                * a
                * exp(-a * (ux * ux + uy * uy + uz * uz))
                * (inv_fp + 1.0 / density[q])
            )
            tx[q - first] = factor * ux
            ty[q - first] = factor * uy
            tz[q - first] = factor * uz
        wp = weights[p]
        gx = 0.0
        gy = 0.0
        gz = 0.0
        for q in range(p + 1, last):
            gx += weights[q] * tx[q - first]
            gy += weights[q] * ty[q - first]
            gz += weights[q] * tz[q - first]
            score[0, q] -= wp * tx[q - first]
            score[1, q] -= wp * ty[q - first]
            score[2, q] -= wp * tz[q - first]
        score[0, p] += gx
        score[1, p] += gy
        score[2, p] += gz


def landau_score_pairs(
    cell_start: "int[:]",
    velocities: "float[:,:]",
    weights: "float[:]",
    inv_two_eps2: "float[:]",
    density: "float[:]",
    score: "float[:,:]",
) -> None:
    """Write the scores ``G_p = sum_q w_q grad psi(v_p - v_q) (1 / f_p + 1 / f_q)``.

    The scores of `landau_score`, with the same ``cell_start``, ``velocities`` and
    ``score`` ``(3, N)``, ``weights``, ``inv_two_eps2`` per cell and ``density``; each
    pair is evaluated once and added to both markers.
    """
    # fmt: off
    #$ omp parallel for schedule(dynamic, 1)
    # fmt: on
    for c in range(cell_start.shape[0] - 1):
        _score_cell(
            cell_start[c],
            cell_start[c + 1],
            velocities,
            weights,
            inv_two_eps2[c],
            density,
            score,
        )
