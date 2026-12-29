"""The Landau-tensor sums of both species of a pair, each pair of markers once.

The Pyccel version (CPU) of the ``landau_drift_pairs`` kernel, run where the C++ one
(``landau_drift_pairs_cpp.cpp``) cannot be built;
``landau_drift_pairs_numpy.py`` next to this file runs it as plain Python, with the
same arguments. :mod:`plasmacoll.landau` calls it.
"""

# mypy: ignore-errors
# Vectorised exp and sums: the Landau sums are the cost of the operator, and their
# rounding stays within the tolerance of the implicit step.
# cunumpy: flags -O3 -ffast-math

from math import sqrt

from numpy import empty


def _drift_cell(
    first_a: int,
    last_a: int,
    first_b: int,
    last_b: int,
    same: int,
    velocities_a: "float[:,:]",
    velocities_b: "float[:,:]",
    weights_a: "float[:]",
    weights_b: "float[:]",
    score_a: "float[:,:]",
    score_b: "float[:,:]",
    delta2: float,
    drift_a: "float[:,:]",
    drift_b: "float[:,:]",
) -> None:
    """Write the drifts of the markers of one cell of ``a`` and of ``b``.

    The term ``t = Q(u) (g_p - g_q)`` of a pair is odd in the pair: ``p`` gets
    ``w_q t`` and ``q`` gets ``-w_p t``. With ``same`` the species are one and the
    pairs ``q > p`` of the cell are taken, all written to ``drift_a``. The terms of a
    marker go to buffers first, so that the sum and the update of the others are simple
    loops the compiler vectorises. A function per cell, so that its variables are private to an OpenMP thread.
    """
    for p in range(first_a, last_a):
        drift_a[0, p] = 0.0
        drift_a[1, p] = 0.0
        drift_a[2, p] = 0.0
    if same == 0:
        for q in range(first_b, last_b):
            drift_b[0, q] = 0.0
            drift_b[1, q] = 0.0
            drift_b[2, q] = 0.0
    count = last_b - first_b
    tx = empty(count)
    ty = empty(count)
    tz = empty(count)
    for p in range(first_a, last_a):
        vx = velocities_a[0, p]
        vy = velocities_a[1, p]
        vz = velocities_a[2, p]
        gx = score_a[0, p]
        gy = score_a[1, p]
        gz = score_a[2, p]
        start = p + 1 if same != 0 else first_b
        for q in range(start, last_b):
            ux = vx - velocities_b[0, q]
            uy = vy - velocities_b[1, q]
            uz = vz - velocities_b[2, q]
            u2 = ux * ux + uy * uy + uz * uz
            ex = gx - score_b[0, q]
            ey = gy - score_b[1, q]
            ez = gz - score_b[2, q]
            proj = ux * ex + uy * ey + uz * ez
            soft = u2 + delta2
            # a pair at zero relative velocity (u2 = 0) adds nothing
            scale = 1.0 / (soft * sqrt(soft)) if u2 > 0.0 else 0.0
            tx[q - first_b] = scale * (u2 * ex - proj * ux)
            ty[q - first_b] = scale * (u2 * ey - proj * uy)
            tz[q - first_b] = scale * (u2 * ez - proj * uz)
        wp = weights_a[p]
        dx = 0.0
        dy = 0.0
        dz = 0.0
        if same != 0:
            for q in range(start, last_b):
                dx += weights_b[q] * tx[q - first_b]
                dy += weights_b[q] * ty[q - first_b]
                dz += weights_b[q] * tz[q - first_b]
                drift_a[0, q] -= wp * tx[q - first_b]
                drift_a[1, q] -= wp * ty[q - first_b]
                drift_a[2, q] -= wp * tz[q - first_b]
        else:
            for q in range(start, last_b):
                dx += weights_b[q] * tx[q - first_b]
                dy += weights_b[q] * ty[q - first_b]
                dz += weights_b[q] * tz[q - first_b]
                drift_b[0, q] -= wp * tx[q - first_b]
                drift_b[1, q] -= wp * ty[q - first_b]
                drift_b[2, q] -= wp * tz[q - first_b]
        drift_a[0, p] += dx
        drift_a[1, p] += dy
        drift_a[2, p] += dz


def landau_drift_pairs(
    start_a: "int[:]",
    start_b: "int[:]",
    velocities_a: "float[:,:]",
    velocities_b: "float[:,:]",
    weights_a: "float[:]",
    weights_b: "float[:]",
    score_a: "float[:,:]",
    score_b: "float[:,:]",
    softening2: "float[:]",
    same: int,
    drift_a: "float[:,:]",
    drift_b: "float[:,:]",
) -> None:
    """Write the drifts of `landau_drift` of ``a`` by ``b`` and of ``b`` by ``a``.

    ``drift_a[:, p] = sum_q w_q Q(v_p - v_q) (g_p - g_q)`` over the markers ``q`` of
    ``b`` in the cell of ``p``, and ``drift_b`` the same of ``b`` over ``a``, from one
    evaluation per pair. ``start_a`` and ``start_b`` are the cell starts of the two
    species, ``softening2`` the ``delta^2`` per cell; all vector arrays are ``(3,
    N)``. With ``same`` (not 0) ``a`` and ``b`` are the same species, given twice, and
    only ``drift_a`` is written.
    """
    # fmt: off
    #$ omp parallel for schedule(dynamic, 1)
    # fmt: on
    for c in range(start_a.shape[0] - 1):
        _drift_cell(
            start_a[c],
            start_a[c + 1],
            start_b[c],
            start_b[c + 1],
            same,
            velocities_a,
            velocities_b,
            weights_a,
            weights_b,
            score_a,
            score_b,
            softening2[c],
            drift_a,
            drift_b,
        )
