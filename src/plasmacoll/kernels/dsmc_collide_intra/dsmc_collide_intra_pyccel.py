"""DSMC collisions of the markers of one species with each other, per cell.

The Pyccel version (CPU) of the ``dsmc_collide_intra`` kernel;
``dsmc_collide_intra_cuda.cu`` next to this file is the CUDA version (GPU) and
``dsmc_collide_intra_numpy.py`` runs this file as plain Python, all with the same
arguments. :func:`plasmacoll.dsmc.collide_intra` calls it.
"""

# mypy: ignore-errors

from math import cos, sin, sqrt

TWO_PI = 6.283185307179586


def _sigma_g(
    va: "float[:,:]",
    ia: int,
    vb: "float[:,:]",
    ib: int,
    sigma_coef: float,
    exponent: float,
) -> float:
    """``sigma(g) g = sigma_coef g**exponent`` of markers ``ia`` of ``va`` and ``ib`` of ``vb``."""
    gx = va[0, ia] - vb[0, ib]
    gy = va[1, ia] - vb[1, ib]
    gz = va[2, ia] - vb[2, ib]
    g2 = gx * gx + gy * gy + gz * gz
    if g2 <= 0.0:
        return 0.0
    return sigma_coef * sqrt(g2) ** exponent


def _scatter(
    va: "float[:,:]",
    ia: int,
    vb: "float[:,:]",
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
    ux = va[0, ia] - vb[0, ib]
    uy = va[1, ia] - vb[1, ib]
    uz = va[2, ia] - vb[2, ib]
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
        va[0, ia] += fa * dux
        va[1, ia] += fa * duy
        va[2, ia] += fa * duz
    if update_b:
        fb = mass_a / total
        vb[0, ib] -= fb * dux
        vb[1, ib] -= fb * duy
        vb[2, ib] -= fb * duz


def _collide_cell(
    cell: int,
    offsets: "int[:]",
    cell_start: "int[:]",
    velocities: "float[:,:]",
    weights: "float[:]",
    sigma_g_max: "float[:]",
    weight_max: "float[:]",
    uniforms: "float[:,:]",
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
    for k in range(offsets[cell], offsets[cell + 1]):
        first = int(uniforms[0, k] * count)
        if first >= count:
            first = count - 1
        second = int(uniforms[1, k] * (count - 1))
        if second >= count - 1:
            second = count - 2
        if second >= first:
            second += 1
        ia = start + first
        ib = start + second
        sigma_g = _sigma_g(velocities, ia, velocities, ib, sigma_coef, exponent)
        if sigma_g > sigma_g_max[cell]:
            sigma_g_max[cell] = sigma_g
        wa = weights[ia]
        wb = weights[ib]
        heavy = max(wa, wb)
        if uniforms[2, k] * sigma_g_max[cell] * weight_max[cell] < sigma_g * heavy:
            accept = uniforms[5, k] * heavy
            _scatter(
                velocities,
                ia,
                velocities,
                ib,
                mass,
                mass,
                alpha,
                uniforms[3, k],
                uniforms[4, k],
                accept < wb,
                accept < wa,
            )
            done += 1
    collisions[cell] = done


def dsmc_collide_intra(
    offsets: "int[:]",
    cell_start: "int[:]",
    velocities: "float[:,:]",
    weights: "float[:]",
    sigma_g_max: "float[:]",
    weight_max: "float[:]",
    uniforms: "float[:,:]",
    collisions: "int[:]",
    mass: float,
    sigma_coef: float,
    exponent: float,
    alpha: float,
) -> None:
    """Collide the candidate pairs of every cell (Bird's no-time-counter scheme).

    Cell ``c`` holds markers ``cell_start[c]`` to ``cell_start[c + 1] - 1`` and the
    candidates ``offsets[c]`` to ``offsets[c + 1] - 1`` (`dsmc_count`). Candidate
    ``k`` picks two different markers with ``uniforms[0:2, k]`` and collides with the
    probability ``sigma g w_pair / (sigma_g_max w_max)`` (``uniforms[2, k]``), where
    ``w_pair`` is the larger weight of the pair; a ``sigma g`` above the bound raises
    the bound. A collision turns the relative velocity (``uniforms[3:5, k]``, see
    ``_scatter``); the marker of the larger weight changes only with the probability
    ``w_light / w_heavy`` (``uniforms[5, k]``), so equal weights keep the momentum and
    energy of every pair exactly. ``collisions[c]`` is the number of collisions.
    """
    # fmt: off
    #$ omp parallel for schedule(dynamic, 16)
    # fmt: on
    for cell in range(collisions.shape[0]):
        _collide_cell(
            cell,
            offsets,
            cell_start,
            velocities,
            weights,
            sigma_g_max,
            weight_max,
            uniforms,
            collisions,
            mass,
            sigma_coef,
            exponent,
            alpha,
        )
