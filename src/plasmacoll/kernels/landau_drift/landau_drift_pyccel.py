"""The Landau-tensor sum of every marker over the markers of its cell.

The Pyccel version (CPU) of the ``landau_drift`` kernel, run where the C++ one
(``landau_drift_cpp.cpp``) cannot be built; ``landau_drift_cuda.cu``
next to this file is the CUDA version (GPU) and ``landau_drift_numpy.py`` runs this
file as plain Python, all with the same arguments. :mod:`plasmacoll.landau` calls it.
"""

# mypy: ignore-errors
# Vectorised exp and sums: the Landau sums are the cost of the operator, and their
# rounding stays within the tolerance of the implicit step.
# cunumpy: flags -O3 -ffast-math

from math import sqrt


def _drift_at(
    p: int,
    start_b: "int[:]",
    velocities_a: "float[:,:]",
    velocities_b: "float[:,:]",
    weights_b: "float[:]",
    score_a: "float[:,:]",
    score_b: "float[:,:]",
    drift: "float[:,:]",
    cell: int,
    delta2: float,
) -> None:
    """Write the Landau-tensor sum of marker ``p`` over the markers of ``b`` in its ``cell``.

    A function per marker, so that its variables are private to an OpenMP thread.
    """
    vx = velocities_a[0, p]
    vy = velocities_a[1, p]
    vz = velocities_a[2, p]
    gx = score_a[0, p]
    gy = score_a[1, p]
    gz = score_a[2, p]
    dx = 0.0
    dy = 0.0
    dz = 0.0
    for q in range(start_b[cell], start_b[cell + 1]):
        ux = vx - velocities_b[0, q]
        uy = vy - velocities_b[1, q]
        uz = vz - velocities_b[2, q]
        u2 = ux * ux + uy * uy + uz * uz
        soft = u2 + delta2
        if u2 > 0.0:
            ex = gx - score_b[0, q]
            ey = gy - score_b[1, q]
            ez = gz - score_b[2, q]
            proj = ux * ex + uy * ey + uz * ez
            scale = weights_b[q] / (soft * sqrt(soft))
            dx += scale * (u2 * ex - proj * ux)
            dy += scale * (u2 * ey - proj * uy)
            dz += scale * (u2 * ez - proj * uz)
    drift[0, p] = dx
    drift[1, p] = dy
    drift[2, p] = dz


def landau_drift(
    keys_a: "int[:]",
    start_b: "int[:]",
    velocities_a: "float[:,:]",
    velocities_b: "float[:,:]",
    weights_b: "float[:]",
    score_a: "float[:,:]",
    score_b: "float[:,:]",
    softening2: "float[:]",
    drift: "float[:,:]",
) -> None:
    """Write ``D_p = sum_q w_q Q(v_p - v_q) (g_p - g_q)`` for the markers ``p`` of ``a``.

    The sum runs over the markers ``q`` of ``b`` in the cell ``keys_a[p]`` of ``p``
    (``start_b[c]`` to ``start_b[c + 1] - 1``), with the softened Landau tensor ``Q(u) =
    (|u|^2 I - u u^T) / (|u|^2 + delta^2)^(3/2)``, ``delta^2 = softening2[c]``; a pair at
    zero relative velocity (``p`` itself when ``a`` is ``b``) adds nothing. ``score_a`` and ``score_b`` are the scores divided by the
    masses; all vector arrays are ``(3, N)``.
    """
    # fmt: off
    #$ omp parallel for schedule(dynamic, 64)
    # fmt: on
    for p in range(keys_a.shape[0]):
        _drift_at(
            p,
            start_b,
            velocities_a,
            velocities_b,
            weights_b,
            score_a,
            score_b,
            drift,
            keys_a[p],
            softening2[keys_a[p]],
        )
