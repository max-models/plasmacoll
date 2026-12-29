"""Binary Coulomb collisions of the markers of two species, per cell.

The Pyccel version (CPU) of the ``coulomb_collide_inter`` kernel, run where the C++ one
(``coulomb_collide_inter_cpp.cpp``) cannot be built;
``coulomb_collide_inter_cuda.cu`` next to this file is the CUDA version (GPU) and
``coulomb_collide_inter_numpy.py`` runs this file as plain Python, all with the same
arguments. :func:`plasmacoll.coulomb.collide_inter` calls it. The pair
scattering (``_cos_chi``, ``_scatter_pair``) is the one of ``coulomb_collide_intra``.
"""

# mypy: ignore-errors

from math import cos, exp, log, sin, sinh, sqrt
from typing import TypeVar

from plasmacoll.kernels.philox_pyccel import random_bits, to_uniform

#: The element type of the velocities: float32 or float64 storage (the markers'
#: precision), the arithmetic in float64 for both (every load is converted with ``float``).
S = TypeVar("S", "float32", "float64")  # noqa: F821 -- Pyccel types
#: The element type of the weights, likewise.
W = TypeVar("W", "float32", "float64")  # noqa: F821 -- Pyccel types

TWO_PI = 6.283185307179586


def _cos_chi(s: float, method: int, r1: float, r2: float) -> float:
    """The cosine of the scattering angle of a pair with the scattering parameter ``s``.

    ``method`` 0 (Takizuka and Abe): ``tan(chi / 2)`` is normal with the variance
    ``s / 2``, drawn by Box-Muller from ``r1`` in (0, 1] and ``r2``. ``method`` 1
    (Nanbu): the cumulative angle of all small-angle collisions in the step, with
    ``coth A - 1/A = exp(-s)`` from the fit of Perez et al. (2012), from ``r1``.
    """
    if method == 0:
        delta = sqrt(-s * log(r1)) * cos(TWO_PI * r2)
        delta2 = delta * delta
        return (1.0 - delta2) / (1.0 + delta2)
    if s < 0.1:
        cos_chi = 1.0 + s * log(r1)
    elif s < 6.0:
        if s < 3.0:
            inverse = 0.0056958 + s * (
                0.9560202
                + s
                * (-0.508139 + s * (0.47913906 + s * (-0.12788975 + s * 0.02389567)))
            )
            a = 1.0 / inverse
        else:
            a = 3.0 * exp(-s)
            inverse = 1.0 / a
        cos_chi = inverse * log(exp(-a) + 2.0 * r1 * sinh(a))
    else:
        cos_chi = 2.0 * r1 - 1.0
    if cos_chi < -1.0:
        cos_chi = -1.0
    if cos_chi > 1.0:
        cos_chi = 1.0
    return cos_chi


def _scatter_pair(
    va: "S[:,:]",
    ia: int,
    vb: "S[:,:]",
    ib: int,
    mass_a: float,
    mass_b: float,
    coef: float,
    method: int,
    weight_a: float,
    weight_b: float,
    seed: int,
    cell: int,
    k: int,
) -> None:
    """Turn the relative velocity of markers ``ia`` of ``va`` and ``ib`` of ``vb``.

    The scattering parameter is ``s = coef / u**3`` with ``u`` the relative speed;
    the change of the relative velocity is shared in the ratio of the masses
    (Takizuka and Abe 1977, eq. 4-5), which keeps the momentum and the energy of the
    pair. The heavier marker changes only with the probability ``w_light / w_heavy``.
    The pair is number ``k`` of the cell: the counters ``4 k + 1`` (the angles) and
    ``4 k + 2`` (the heavier marker, and the second number of Takizuka and Abe).
    """
    ux = float(va[0, ia]) - float(vb[0, ib])
    uy = float(va[1, ia]) - float(vb[1, ib])
    uz = float(va[2, ia]) - float(vb[2, ib])
    u2 = ux * ux + uy * uy + uz * uz
    if u2 <= 0.0:
        return
    u = sqrt(u2)
    s = coef / (u2 * u)
    w0, w1, w2, w3 = random_bits(seed, cell, 4 * k + 1)
    r1 = 1.0 - to_uniform(w0, w1)
    r3 = to_uniform(w2, w3)
    accept = 0.0
    r2 = 0.0
    if method == 0 or weight_a != weight_b:
        w0, w1, w2, w3 = random_bits(seed, cell, 4 * k + 2)
        accept = to_uniform(w0, w1) * max(weight_a, weight_b)
        r2 = to_uniform(w2, w3)
    cos_chi = _cos_chi(s, method, r1, r2)
    one_minus = 1.0 - cos_chi
    sin_chi = sqrt(max(0.0, (1.0 - cos_chi) * (1.0 + cos_chi)))
    phi = TWO_PI * r3
    cos_phi = cos(phi)
    sin_phi = sin(phi)
    u_perp = sqrt(ux * ux + uy * uy)
    if u_perp > 1.0e-12 * u:
        dux = (
            (ux / u_perp) * uz * sin_chi * cos_phi
            - (uy / u_perp) * u * sin_chi * sin_phi
            - ux * one_minus
        )
        duy = (
            (uy / u_perp) * uz * sin_chi * cos_phi
            + (ux / u_perp) * u * sin_chi * sin_phi
            - uy * one_minus
        )
        duz = -u_perp * sin_chi * cos_phi - uz * one_minus
    else:
        dux = u * sin_chi * cos_phi
        duy = u * sin_chi * sin_phi
        duz = -uz * one_minus
    total = mass_a + mass_b
    if accept < weight_b:
        fa = mass_b / total
        va[0, ia] = float(va[0, ia]) + fa * dux
        va[1, ia] = float(va[1, ia]) + fa * duy
        va[2, ia] = float(va[2, ia]) + fa * duz
    if accept < weight_a:
        fb = mass_a / total
        vb[0, ib] = float(vb[0, ib]) - fb * dux
        vb[1, ib] = float(vb[1, ib]) - fb * duy
        vb[2, ib] = float(vb[2, ib]) - fb * duz


def _shuffle(
    order: "int[:]", seed: int, cell: int, purpose: int, start: int, count: int
) -> None:
    """Write a random permutation of ``start .. start + count - 1`` to ``order``.

    Fisher-Yates, with one word of the random bits per step.
    """
    for k in range(count):
        order[start + k] = start + k
    w0 = 0
    w1 = 0
    w2 = 0
    w3 = 0
    for k in range(count - 1, 0, -1):
        if k == count - 1 or k % 4 == 3:
            w0, w1, w2, w3 = random_bits(seed, cell, 4 * (k // 4) + purpose)
        if k % 4 == 0:
            word = w0
        elif k % 4 == 1:
            word = w1
        elif k % 4 == 2:
            word = w2
        else:
            word = w3
        j = (word * (k + 1)) >> 32
        swap = order[start + k]
        order[start + k] = order[start + j]
        order[start + j] = swap


def _collide_cell(
    cell: int,
    va: "S[:,:]",
    vb: "S[:,:]",
    wa: "W[:]",
    wb: "W[:]",
    order_a: "int[:]",
    order_b: "int[:]",
    seed: int,
    start_a: int,
    count_a: int,
    start_b: int,
    count_b: int,
    coef: float,
    mass_a: float,
    mass_b: float,
    method: int,
) -> None:
    """Shuffle the markers of both species in one cell and collide them in pairs."""
    _shuffle(order_a, seed, cell, 0, start_a, count_a)
    _shuffle(order_b, seed, cell, 3, start_b, count_b)
    if count_a == 0 or count_b == 0 or coef <= 0.0:
        return
    pairs = max(count_a, count_b)
    paired = 0.0
    for k in range(pairs):
        ia = order_a[start_a + k % count_a]
        ib = order_b[start_b + k % count_b]
        weight_a = float(wa[ia])
        weight_b = float(wb[ib])
        paired += min(weight_a, weight_b)
    if paired <= 0.0:
        return
    # n_a n_b / n_ab with n_ab = paired / V: coef holds W_a W_b / V
    scale = coef / paired
    for k in range(pairs):
        ia = order_a[start_a + k % count_a]
        ib = order_b[start_b + k % count_b]
        _scatter_pair(
            va,
            ia,
            vb,
            ib,
            mass_a,
            mass_b,
            scale,
            method,
            float(wa[ia]),
            float(wb[ib]),
            seed,
            cell,
            k,
        )


def coulomb_collide_inter(
    coef: "float[:]",
    start_a: "int[:]",
    start_b: "int[:]",
    velocities_a: "S[:,:]",
    velocities_b: "S[:,:]",
    weights_a: "W[:]",
    weights_b: "W[:]",
    order_a: "int[:]",
    order_b: "int[:]",
    seed: int,
    mass_a: float,
    mass_b: float,
    method: int,
) -> None:
    """Collide the markers of species ``a`` with those of ``b``, in random pairs per cell.

    Both are sorted by cell (cell ``c`` of ``a`` holds markers ``start_a[c]`` to
    ``start_a[c + 1] - 1``) and shuffled per cell (the permutations written
    to ``order_a`` and ``order_b``). Every marker of the species with more
    markers in the cell gets one partner of the other, whose markers are reused in
    turn (Takizuka and Abe 1977). A pair of relative speed ``u`` scatters with ``s =
    coef[c] / sum_pairs min(w_i, w_j) / u**3`` (``coef`` is ``q_a^2 q_b^2 lnL dt
    W_a W_b / (4 pi eps0^2 mu^2 V)``): with equal weights the density of the
    species with fewer markers. The heavier marker of a pair changes with the
    probability ``w_light / w_heavy`` (Perez et al. 2012). The random numbers
    are a function of ``seed`` (new for every call), the cell and the pair; velocities
    are ``(3, N)``; ``method`` 0 is Takizuka-Abe, 1 Nanbu.
    """
    # fmt: off
    #$ omp parallel for schedule(dynamic, 16)
    # fmt: on
    for cell in range(coef.shape[0]):
        _collide_cell(
            cell,
            velocities_a,
            velocities_b,
            weights_a,
            weights_b,
            order_a,
            order_b,
            seed,
            start_a[cell],
            start_a[cell + 1] - start_a[cell],
            start_b[cell],
            start_b[cell + 1] - start_b[cell],
            coef[cell],
            mass_a,
            mass_b,
            method,
        )
