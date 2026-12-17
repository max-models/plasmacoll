"""The gradient of the discrete entropy of every marker, each pair of a cell once.

The Pyccel version (CPU) of the ``landau_score_pairs`` kernel;
``landau_score_pairs_numpy.py`` next to this file runs it as plain Python, with the
same arguments. :mod:`plasmacoll.landau` calls it.
"""

# mypy: ignore-errors

from math import exp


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

    The term of a pair is antisymmetric in ``u = v_p - v_q``. A function per cell, so
    that its variables are private to an OpenMP thread.
    """
    for p in range(first, last):
        score[0, p] = 0.0
        score[1, p] = 0.0
        score[2, p] = 0.0
    for p in range(first, last):
        vx = velocities[0, p]
        vy = velocities[1, p]
        vz = velocities[2, p]
        wp = weights[p]
        inv_fp = 1.0 / density[p]
        gx = 0.0
        gy = 0.0
        gz = 0.0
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
            tx = factor * ux
            ty = factor * uy
            tz = factor * uz
            gx += weights[q] * tx
            gy += weights[q] * ty
            gz += weights[q] * tz
            score[0, q] -= wp * tx
            score[1, q] -= wp * ty
            score[2, q] -= wp * tz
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
