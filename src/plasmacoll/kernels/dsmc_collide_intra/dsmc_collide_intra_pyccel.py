"""DSMC collisions of the markers of one species with each other, per cell.

The Pyccel version (CPU) of the ``dsmc_collide_intra`` kernel, run where the C++ one
(``dsmc_collide_intra_cpp.cpp``) cannot be built;
``dsmc_collide_intra_cuda.cu`` next to this file is the CUDA version (GPU) and
``dsmc_collide_intra_numpy.py`` runs this file as plain Python, all with the same
arguments. :func:`plasmacoll.dsmc.collide_intra` calls it.
"""

# mypy: ignore-errors

from math import cos, sin, sqrt
from typing import TypeVar

from plasmacoll.kernels.philox_pyccel import random_bits, to_uniform

#: The element type of the velocities: float32 or float64 storage (the markers'
#: precision), the arithmetic in float64 for both (every load is converted with ``float``).
S = TypeVar("S", "float32", "float64")  # noqa: F821 -- Pyccel types
#: The element type of the weights, likewise.
W = TypeVar("W", "float32", "float64")  # noqa: F821 -- Pyccel types

TWO_PI = 6.283185307179586


def _sigma_g(
    va: "S[:,:]",
    ia: int,
    vb: "S[:,:]",
    ib: int,
    sigma_coef: float,
    exponent: float,
) -> float:
    """``sigma(g) g = sigma_coef g**exponent`` of markers ``ia`` of ``va`` and ``ib`` of ``vb``."""
    gx = float(va[0, ia]) - float(vb[0, ib])
    gy = float(va[1, ia]) - float(vb[1, ib])
    gz = float(va[2, ia]) - float(vb[2, ib])
    g2 = gx * gx + gy * gy + gz * gz
    if g2 <= 0.0:
        return 0.0
    return sigma_coef * sqrt(g2) ** exponent


def _scatter(
    va: "S[:,:]",
    ia: int,
    vb: "S[:,:]",
    ib: int,
    mass_a: float,
    mass_b: float,
    alpha: float,
    r_cos: float,
    r_phi: float,
    update_a: bool,
    update_b: bool,
) -> None:
    """Turn the relative velocity of a pair by the VSS angle, keeping its length.

    ``cos chi = 2 r_cos**(1/alpha) - 1`` (``alpha`` = 1: isotropic, the VHS model)
    about the old relative velocity, at the azimuth ``2 pi r_phi``; the change is
    shared in the ratio of the masses, which keeps the pair's momentum and energy, and
    applied to a marker only if its ``update_`` flag is set.
    """
    ux = float(va[0, ia]) - float(vb[0, ib])
    uy = float(va[1, ia]) - float(vb[1, ib])
    uz = float(va[2, ia]) - float(vb[2, ib])
    u2 = ux * ux + uy * uy + uz * uz
    if u2 <= 0.0:
        return
    u = sqrt(u2)
    if alpha == 1.0:
        cos_chi = 2.0 * r_cos - 1.0
    else:
        cos_chi = 2.0 * r_cos ** (1.0 / alpha) - 1.0
    one_minus = 1.0 - cos_chi
    sin_chi = sqrt(max(0.0, (1.0 - cos_chi) * (1.0 + cos_chi)))
    phi = TWO_PI * r_phi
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
    if update_a:
        fa = mass_b / total
        va[0, ia] = float(va[0, ia]) + fa * dux
        va[1, ia] = float(va[1, ia]) + fa * duy
        va[2, ia] = float(va[2, ia]) + fa * duz
    if update_b:
        fb = mass_a / total
        vb[0, ib] = float(vb[0, ib]) - fb * dux
        vb[1, ib] = float(vb[1, ib]) - fb * duy
        vb[2, ib] = float(vb[2, ib]) - fb * duz


def _collide_cell(
    cell: int,
    candidates: "int[:]",
    cell_start: "int[:]",
    velocities: "S[:,:]",
    weights: "W[:]",
    sigma_g_max: "float[:]",
    weight_max: "float[:]",
    seed: int,
    collisions: "int[:]",
    mass: float,
    sigma_coef: float,
    exponent: float,
    alpha: float,
) -> None:
    """Collide the candidates of one cell (see ``dsmc_collide_intra``)."""
    start = cell_start[cell]
    count = cell_start[cell + 1] - start
    done = 0
    for k in range(candidates[cell]):
        w0, w1, w2, w3 = random_bits(seed, cell, 4 * k)
        collide = to_uniform(w2, w3)
        first = (w0 * count) >> 32
        second = (w1 * (count - 1)) >> 32
        if second >= first:
            second += 1
        ia = start + first
        ib = start + second
        sigma_g = _sigma_g(velocities, ia, velocities, ib, sigma_coef, exponent)
        if sigma_g > sigma_g_max[cell]:
            sigma_g_max[cell] = sigma_g
        wa = float(weights[ia])
        wb = float(weights[ib])
        heavy = max(wa, wb)
        if collide * sigma_g_max[cell] * weight_max[cell] < sigma_g * heavy:
            w0, w1, w2, w3 = random_bits(seed, cell, 4 * k + 1)
            r_cos = to_uniform(w0, w1)
            r_phi = to_uniform(w2, w3)
            accept = 0.0
            if wa != wb:
                w0, w1, w2, w3 = random_bits(seed, cell, 4 * k + 2)
                accept = to_uniform(w0, w1) * heavy
            _scatter(
                velocities,
                ia,
                velocities,
                ib,
                mass,
                mass,
                alpha,
                r_cos,
                r_phi,
                accept < wb,
                accept < wa,
            )
            done += 1
    collisions[cell] = done


def dsmc_collide_intra(
    candidates: "int[:]",
    cell_start: "int[:]",
    velocities: "S[:,:]",
    weights: "W[:]",
    sigma_g_max: "float[:]",
    weight_max: "float[:]",
    seed: int,
    collisions: "int[:]",
    mass: float,
    sigma_coef: float,
    exponent: float,
    alpha: float,
) -> None:
    """Collide the candidate pairs of every cell (Bird's no-time-counter scheme).

    Cell ``c`` holds markers ``cell_start[c]`` to ``cell_start[c + 1] - 1`` and has
    ``candidates[c]`` pairs (`dsmc_count`). Candidate ``k`` picks two different markers
    at random and collides with the probability ``sigma g w_pair / (sigma_g_max
    w_max)``, where ``w_pair`` is the larger weight of the pair; a ``sigma g`` above the
    bound raises the bound. A collision turns the relative velocity (see ``_scatter``);
    the marker of the larger weight changes only with the probability ``w_light /
    w_heavy``, so equal weights keep the momentum and energy of every pair exactly.
    ``collisions[c]`` is the number of collisions. The random numbers are a function of
    ``seed`` (new for every call; it may be that of ``dsmc_count``), the cell and ``k``.
    """
    # fmt: off
    #$ omp parallel for schedule(dynamic, 16)
    # fmt: on
    for cell in range(collisions.shape[0]):
        _collide_cell(
            cell,
            candidates,
            cell_start,
            velocities,
            weights,
            sigma_g_max,
            weight_max,
            seed,
            collisions,
            mass,
            sigma_coef,
            exponent,
            alpha,
        )
