"""Direct simulation Monte Carlo (DSMC) collisions of neutral markers, per cell.

Bird's no-time-counter (NTC) scheme on markers sorted by cell (`CellMarkers`, as for
the Coulomb collisions; the charge is not used). In a cell of volume ``V`` with ``N``
markers of a species, the step ``dt`` draws

    N_c = N (N - 1) / 2 * w_max (sigma g)_max dt / V      (N_a N_b ... for two species)

candidate pairs at random (rounded down or up at random so that the mean is exact), and
each collides with the probability ``sigma g w_pair / ((sigma g)_max w_max)``, where
``w_pair`` is the larger weight of the pair and ``w_max`` the largest in the cell. The
bound ``(sigma g)_max`` is exact: twice the largest distance of a marker from the cell's
mean velocity bounds every relative speed of the cell, and ``sigma g`` grows with ``g``
for ``omega <= 1``; it is computed afresh every step, so no state is kept between steps
(a ``sigma g`` above it, after collisions inside the step, raises it).

The cross sections are Bird's variable hard sphere (VHS) and variable soft sphere (VSS)
models (`Molecule`): ``sigma(g) = pi d^2 (2 k T_ref / (m_r g^2))^(omega - 1/2) /
Gamma(5/2 - omega)`` with the reduced mass ``m_r``; a pair of species takes the mean
diameter, exponent and VSS ``alpha``. The relative velocity turns by ``cos chi = 2
R^(1/alpha) - 1`` (``alpha = 1``: isotropic, VHS) at a random azimuth, with the centre-
of-mass velocity and the relative speed kept.

Weights: with equal weights every collision keeps the momentum and energy of the pair
exactly. Unequal weights follow the scheme of the Coulomb collisions (Nanbu and
Yonemura 1998): the lighter marker of a pair changes always, the heavier with the
probability ``w_light / w_heavy``, which gives every marker the collision rate of the
other species' density, and keeps momentum and energy only on average.

MPI ranks that share cells collide only their own markers; with ``reduce`` in
`CellMarkers.from_sorted`, ``dt / V`` is scaled by the ratio of the global to the local
weights (as `plasmacoll.coulomb`), so the rates are those of the whole gas.

The kernels are ``plasmacoll.kernels.dsmc_count``, ``dsmc_collide_intra`` and
``dsmc_collide_inter`` (C++, Pyccel, NumPy and CUDA versions).

Example:
    >>> import numpy as np
    >>> from plasmacoll.coulomb import CellMarkers
    >>> rng = np.random.default_rng(1)
    >>> velocities = rng.normal(scale=300.0, size=(3, 400))
    >>> keys = np.repeat(np.arange(4), 100)
    >>> gas = CellMarkers.from_sorted(
    ...     velocities, np.full(400, 1e12), keys, 4, ARGON.mass, 0.0)
    >>> counts = collide_intra(gas, ARGON, dt=1e-7, cell_volume=1e-6, rng=rng)

References:
    G. A. Bird, Molecular Gas Dynamics and the Direct Simulation of Gas Flows
    (Oxford, 1994), sections 4.3, 11.1 and 11.2.
    K. Koura and H. Matsumoto, Phys. Fluids A 3, 2459 (1991) (VSS).
    K. Nanbu and S. Yonemura, J. Comput. Phys. 145, 639 (1998).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cunumpy as xp
import scope_profiler as sp
from methodcard import method

from plasmacoll._profiling import PROFILE_TAGS
from plasmacoll._types import Array
from plasmacoll.constants import ATOMIC_MASS, BOLTZMANN
from plasmacoll.coulomb import CellMarkers, _rank_scale, _rng, _run
from plasmacoll.kernels.dsmc_collide_inter import kernel as _inter_kernel
from plasmacoll.kernels.dsmc_collide_intra import kernel as _intra_kernel
from plasmacoll.kernels.dsmc_count import kernel as _count_kernel
from plasmacoll.metals import (
    ARGON_VHS,
    METAL_COLLISION_DATA,
    VHS_REFERENCE_TEMPERATURE,
)

__all__ = [
    "ARGON",
    "COPPER",
    "Molecule",
    "collide_inter",
    "collide_intra",
    "collision_rate_coefficient",
    "mean_free_path",
    "pair_parameters",
    "thermal_conductivity",
    "viscosity",
]


@dataclass(frozen=True)
class Molecule:
    """A VHS or VSS molecule of the DSMC collisions.

    Attributes:
        name: A label.
        mass: The mass in kg.
        diameter: The VHS (or VSS) diameter in m at ``reference_temperature``.
        omega: The viscosity exponent, ``mu ~ T^omega``: 1/2 hard spheres, 1
            pseudo-Maxwell molecules (a collision rate independent of ``g``).
        alpha: The VSS scattering exponent; 1 is isotropic scattering (VHS).
        reference_temperature: ``T_ref`` in K.
    """

    name: str
    mass: float
    diameter: float
    omega: float
    alpha: float = 1.0
    reference_temperature: float = VHS_REFERENCE_TEMPERATURE

    def __post_init__(self) -> None:
        """Check the parameters.

        Raises:
            ValueError: If the mass, diameter or ``alpha`` is not positive or
                ``omega`` is outside [1/2, 1].
        """
        if not (self.mass > 0.0 and self.diameter > 0.0 and self.alpha > 0.0):
            raise ValueError("the mass, diameter and alpha must be positive")
        if not 0.5 <= self.omega <= 1.0:
            raise ValueError(f"omega must be in [1/2, 1], got {self.omega}")


#: Argon, VHS (`plasmacoll.metals.ARGON_VHS`: PLACEHOLDER until checked against Bird).
ARGON = Molecule("Ar", 39.948 * ATOMIC_MASS, *ARGON_VHS)

#: Copper, VHS (the PLACEHOLDER diameter and exponent of
#: `plasmacoll.metals.METAL_COLLISION_DATA`).
COPPER = Molecule(
    "Cu",
    METAL_COLLISION_DATA["Cu"].mass_u * ATOMIC_MASS,
    METAL_COLLISION_DATA["Cu"].diameter,
    METAL_COLLISION_DATA["Cu"].omega,
)


def pair_parameters(a: Molecule, b: Molecule) -> tuple[float, float, float, float]:
    """Return the reduced mass, diameter, ``omega`` and ``alpha`` of a pair (means).

    Args:
        a: The first molecule.
        b: The second molecule.

    Returns:
        ``(m_r, d, omega, alpha)``.
    """
    reduced = a.mass * b.mass / (a.mass + b.mass)
    return (
        reduced,
        0.5 * (a.diameter + b.diameter),
        0.5 * (a.omega + b.omega),
        0.5 * (a.alpha + b.alpha),
    )


def _sigma_g(a: Molecule, b: Molecule) -> tuple[float, float]:
    """Return ``(c, p)`` of ``sigma(g) g = c g^p`` of a pair (``p = 2 - 2 omega``)."""
    reduced, diameter, omega, _ = pair_parameters(a, b)
    reference = 0.5 * (a.reference_temperature + b.reference_temperature)
    coef = (
        math.pi
        * diameter**2
        * (2.0 * BOLTZMANN * reference / reduced) ** (omega - 0.5)
        / math.gamma(2.5 - omega)
    )
    return coef, 2.0 - 2.0 * omega


def collision_rate_coefficient(a: Molecule, b: Molecule, temperature: float) -> float:
    """Return ``<sigma g>`` of a pair in a Maxwellian gas of ``temperature`` (m^3/s).

    ``<sigma g> = 2 sqrt(pi) d^2 (2 k T_ref / m_r)^(1/2) (T / T_ref)^(1 - omega)``;
    the collision rate per volume is ``n_a n_b <sigma g>`` (half that for a species
    with itself), the rate of one molecule of ``a`` ``n_b <sigma g>``.

    Args:
        a: The first molecule.
        b: The second molecule.
        temperature: The temperature in K.

    Returns:
        The rate coefficient.
    """
    reduced, diameter, omega, _ = pair_parameters(a, b)
    reference = 0.5 * (a.reference_temperature + b.reference_temperature)
    return float(
        2.0
        * math.sqrt(math.pi)
        * diameter**2
        * math.sqrt(2.0 * BOLTZMANN * reference / reduced)
        * (temperature / reference) ** (1.0 - omega)
    )


def mean_free_path(molecule: Molecule, density: float, temperature: float) -> float:
    """Return the mean free path ``<c> / (n <sigma g>)`` in a gas of one species (m).

    Args:
        molecule: The molecule.
        density: The number density in m^-3.
        temperature: The temperature in K.

    Returns:
        The mean free path; ``1 / (sqrt(2) pi d^2 n)`` for hard spheres.
    """
    mean_speed = math.sqrt(8.0 * BOLTZMANN * temperature / (math.pi * molecule.mass))
    rate = density * collision_rate_coefficient(molecule, molecule, temperature)
    return mean_speed / rate


@method(
    equations={
        "viscosity": r"\mu = \frac{5(\alpha + 1)(\alpha + 2)\sqrt{\pi m k T_\mathrm{ref}}}{4\alpha(5 - 2\omega)(7 - 2\omega)\,\pi d^2}\left(\frac{T}{T_\mathrm{ref}}\right)^\omega",
        "conductivity": r"\kappa = \frac{15}{4}\frac{k}{m}\,\mu",
    },
    assumptions=(
        r"the first Chapman-Enskog approximation for a VHS ($\alpha = 1$) or VSS gas of one monatomic species",
    ),
    references=(
        "Bird, Molecular Gas Dynamics and the Direct Simulation of Gas Flows (Oxford, 1994), eqs. 4.62 and 4.64",
    ),
)
def viscosity(molecule: Molecule, temperature: float) -> float:
    """Return the viscosity of a VHS or VSS gas in Pa s.

    Args:
        molecule: The molecule.
        temperature: The temperature in K.

    Returns:
        ``mu`` of the first Chapman-Enskog approximation.
    """
    alpha, omega, reference = (
        molecule.alpha,
        molecule.omega,
        molecule.reference_temperature,
    )
    return float(
        5.0
        * (alpha + 1.0)
        * (alpha + 2.0)
        * math.sqrt(math.pi * molecule.mass * BOLTZMANN * reference)
        / (
            4.0
            * alpha
            * (5.0 - 2.0 * omega)
            * (7.0 - 2.0 * omega)
            * math.pi
            * molecule.diameter**2
        )
        * (temperature / reference) ** omega
    )


def thermal_conductivity(molecule: Molecule, temperature: float) -> float:
    """Return the thermal conductivity ``15 k mu / (4 m)`` of a monatomic gas (W/m/K).

    Args:
        molecule: The molecule.
        temperature: The temperature in K.

    Returns:
        ``kappa`` of the first Chapman-Enskog approximation.
    """
    return 3.75 * BOLTZMANN / molecule.mass * viscosity(molecule, temperature)


def _scale(a: CellMarkers, b: CellMarkers, dt: float, cell_volume: Any) -> Array:
    """Return ``dt / V`` of every cell, times the ratio of global to local weights."""
    return xp.asarray(dt / xp.asarray(cell_volume, dtype=float) * _rank_scale(a, b))


def _collide(
    a: CellMarkers,
    b: CellMarkers | None,
    molecule_a: Molecule,
    molecule_b: Molecule,
    dt: float,
    cell_volume: Any,
    rng: Any,
) -> Array:
    """Count the candidates and collide them; ``b`` None for a species with itself."""
    same = b is None
    other = a if b is None else b
    for cells in (a, other):
        if cells.velocities.shape[0] != 3:
            raise ValueError("DSMC collisions need three velocity components")
    if a.num_cells != other.num_cells:
        raise ValueError("both species must be sorted into the same cells")
    num_cells = a.num_cells
    rng = _rng(rng)
    coef, exponent = _sigma_g(molecule_a, molecule_b)
    alpha = pair_parameters(molecule_a, molecule_b)[3]
    sigma_g_max = xp.zeros(num_cells)
    weight_max = xp.zeros(num_cells)
    candidates = xp.zeros(num_cells, dtype=xp.int64)
    _run(
        _count_kernel,
        [sigma_g_max, weight_max, candidates],
        a.cell_start,
        other.cell_start,
        a.velocities,
        other.velocities,
        a.weights,
        other.weights,
        _scale(a, other, dt, cell_volume) * xp.ones(num_cells),
        xp.asarray(rng.random(num_cells)),
        sigma_g_max,
        weight_max,
        candidates,
        float(coef),
        float(exponent),
        int(same),
    )
    offsets = xp.zeros(num_cells + 1, dtype=xp.int64)
    offsets[1:] = xp.cumsum(candidates)
    total = int(offsets[-1])
    collisions = xp.zeros(num_cells, dtype=xp.int64)
    if total == 0:
        return collisions
    uniforms = xp.asarray(rng.random((6, total)))
    if same:
        _run(
            _intra_kernel,
            [a.velocities, collisions],
            offsets,
            a.cell_start,
            a.velocities,
            a.weights,
            sigma_g_max,
            weight_max,
            uniforms,
            collisions,
            float(molecule_a.mass),
            float(coef),
            float(exponent),
            float(alpha),
        )
    else:
        _run(
            _inter_kernel,
            [a.velocities, other.velocities, collisions],
            offsets,
            a.cell_start,
            other.cell_start,
            a.velocities,
            other.velocities,
            a.weights,
            other.weights,
            sigma_g_max,
            weight_max,
            uniforms,
            collisions,
            float(molecule_a.mass),
            float(molecule_b.mass),
            float(coef),
            float(exponent),
            float(alpha),
        )
    return collisions


@method(
    equations={
        "candidates": r"N_c = \tfrac12 N(N-1)\, w_\mathrm{max} (\sigma g)_\mathrm{max} \frac{\Delta t}{V}, \qquad P = \frac{\sigma(g)\, g\, w_\mathrm{pair}}{(\sigma g)_\mathrm{max}\, w_\mathrm{max}}",
        "vhs": r"\sigma(g) = \frac{\pi d^2}{\Gamma(5/2 - \omega)}\left(\frac{2 k T_\mathrm{ref}}{m_r g^2}\right)^{\omega - 1/2}",
        "scattering": r"\cos\chi = 2 R^{1/\alpha} - 1, \qquad \mathbf{v}_a' = \mathbf{V} + \frac{m_b}{m_a + m_b}\mathbf{g}', \quad |\mathbf{g}'| = |\mathbf{g}|",
    },
    assumptions=(
        r"Bird's no-time-counter selection of candidate pairs among the markers of a cell, with an exact bound of $\sigma g$ computed every step",
        r"VHS cross sections (VSS for $\alpha \ne 1$), the mean diameter, $\omega$ and $\alpha$ for a pair of species",
        r"unequal weights: the heavier marker of a pair changes with probability $w_\mathrm{light}/w_\mathrm{heavy}$; momentum and energy kept exactly per pair for equal weights, on average otherwise",
        r"the markers of a cell are uniformly mixed: the cell is smaller than a mean free path",
    ),
    references=(
        "Bird, Molecular Gas Dynamics and the Direct Simulation of Gas Flows (Oxford, 1994)",
        "K. Koura and H. Matsumoto, Phys. Fluids A 3, 2459 (1991)",
    ),
)
@sp.profile("plasmacoll.dsmc_intra", tags=PROFILE_TAGS)
def collide_intra(
    cells: CellMarkers,
    molecule: Molecule,
    dt: float,
    cell_volume: Array | float,
    rng: Any = None,
) -> Array:
    """Collide the markers of one species with each other, in place.

    Args:
        cells: The markers of the species, sorted by cell.
        molecule: Their cross section and mass (``cells.mass`` is not used).
        dt: The time step in s.
        cell_volume: The volume of a cell in m^3, or one per cell.
        rng: The generator of the random numbers (`plasmacoll.make_rng`); one
            seeded from the operating system by default.

    Returns:
        The number of collisions in every cell.

    Raises:
        ValueError: If the velocities do not have three components.
    """
    return _collide(cells, None, molecule, molecule, dt, cell_volume, rng)


@sp.profile("plasmacoll.dsmc_inter", tags=PROFILE_TAGS)
def collide_inter(
    a: CellMarkers,
    b: CellMarkers,
    molecule_a: Molecule,
    molecule_b: Molecule,
    dt: float,
    cell_volume: Array | float,
    rng: Any = None,
) -> Array:
    """Collide the markers of species ``a`` with those of ``b``, in place.

    Args:
        a: The markers of the first species, sorted by cell.
        b: The markers of the second species, sorted into the same cells.
        molecule_a: The molecule of ``a``.
        molecule_b: The molecule of ``b``.
        dt: The time step in s.
        cell_volume: The volume of a cell in m^3, or one per cell.
        rng: The generator of the random numbers (`plasmacoll.make_rng`); one
            seeded from the operating system by default.

    Returns:
        The number of collisions in every cell.

    Raises:
        ValueError: If the velocities do not have three components or the species
            are sorted into different cells.
    """
    return _collide(a, b, molecule_a, molecule_b, dt, cell_volume, rng)
