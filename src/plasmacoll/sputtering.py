"""Energies and directions of the atoms sputtered from a surface.

The sputter yield (`plasmacoll.surfaces`) says how many atoms an impact releases; this
module draws their energies and directions, so that a particle code can start them as
markers (picnic's surface processes):

- the energy from the Thompson spectrum ``f(E) ∝ E / (E + U_s)^3`` of the collision
  cascade, cut at the largest energy an atom of the target can receive from the
  projectile, ``Λ = γ E_i - U_s`` (`thompson_pdf`, `sample_thompson`,
  `thompson_mean_energy`, `max_transferred_energy`);
- the polar angle about the surface normal from a ``cos^n θ`` law per solid angle: the
  cosine law (``n = 1``), under-cosine (``n < 1``, more atoms at oblique angles, as at
  low ion energies) or over-cosine (``n > 1``) (`sample_cosine_power`); the azimuth is
  uniform (`directions_about_normals`).

`SputterEmission` puts them together for one projectile and target and returns the
velocities of the sputtered atoms of a set of impacts; `sputter_emission` builds it from
`plasmacoll.surfaces.SPUTTER_TARGETS`. The reflection of the projectile itself is a
yield: `plasmacoll.surfaces.ReflectionYield`.

Energies in eV, masses in u, velocities in m/s. The random numbers come from a NumPy
``Generator``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from methodcard import Rule, method
from plasma_params.units import convert_units, unit_metadata

from plasmacoll._types import Array
from plasmacoll.constants import ATOMIC_MASS, ELEMENTARY_CHARGE
from plasmacoll.surfaces import ATOMS, SPUTTER_TARGETS

__all__ = [
    "SputterEmission",
    "directions_about_normals",
    "max_transferred_energy",
    "sample_cosine_power",
    "sample_thompson",
    "sputter_emission",
    "thompson_mean_energy",
    "thompson_pdf",
]


def max_transferred_energy(
    incident_energy: Array | float,
    projectile_mass_u: float,
    target_mass_u: float,
    surface_binding_energy: float,
) -> np.ndarray:
    """Return the largest energy a sputtered atom can leave the surface with.

    ``Λ = γ E_i - U_s``, ``γ = 4 M_1 M_2 / (M_1 + M_2)^2``: the head-on transfer to a
    target atom less the surface binding energy (Sigmund and Thompson's cutoff).

    Args:
        incident_energy: The projectile energies ``E_i`` in eV.
        projectile_mass_u: The projectile mass in u.
        target_mass_u: The target mass in u.
        surface_binding_energy: ``U_s`` in eV.

    Returns:
        ``Λ`` in eV; zero or negative where the impact cannot sputter.
    """
    m1, m2 = projectile_mass_u, target_mass_u
    transfer = 4.0 * m1 * m2 / (m1 + m2) ** 2
    return transfer * np.asarray(incident_energy, dtype=float) - surface_binding_energy


def _thompson_cdf(energy: np.ndarray, u: float) -> np.ndarray:
    """Return ``E^2 / (E + U_s)^2`` (1 at infinity, 0 at and below zero)."""
    positive = np.maximum(energy, 0.0)
    infinite = np.isinf(positive)
    finite = np.where(infinite, 1.0, positive)
    return np.where(infinite, 1.0, finite / (finite + u)) ** 2


def thompson_pdf(
    energy: Array | float,
    surface_binding_energy: float,
    max_energy: Array | float = np.inf,
) -> np.ndarray:
    """Return the normalised Thompson spectrum of the sputtered atoms (1/eV).

    ``f(E) = 2 U_s E / (E + U_s)^3 / F(Λ)`` on ``0 <= E <= Λ``, zero beyond, with
    ``F(Λ) = Λ^2 / (Λ + U_s)^2`` the untruncated cumulative distribution at the cutoff.

    Args:
        energy: The energies of the sputtered atoms in eV.
        surface_binding_energy: ``U_s`` in eV.
        max_energy: The cutoff ``Λ`` in eV (`max_transferred_energy`); none by
            default.

    Returns:
        The probability density; zero where ``Λ <= 0``.
    """
    u = float(surface_binding_energy)
    energy = np.asarray(energy, dtype=float)
    cutoff = np.asarray(max_energy, dtype=float)
    norm = _thompson_cdf(cutoff, u)
    inside = (energy >= 0.0) & (energy <= cutoff) & (norm > 0.0)
    density = 2.0 * u * energy / (energy + u) ** 3 / np.where(norm > 0.0, norm, 1.0)
    return np.where(inside, density, 0.0)


def thompson_mean_energy(
    surface_binding_energy: float, max_energy: Array | float
) -> np.ndarray:
    """Return the mean energy of the Thompson spectrum cut at ``max_energy``.

    With ``x = Λ / U_s``: ``<E> = 2 U_s [ln(1 + x) + 2 / (1 + x) - 1 / (2 (1 + x)^2) -
    3/2] / F(Λ)``. It grows as ``2 U_s ln(Λ / U_s)``: the untruncated spectrum has no
    mean.

    Args:
        surface_binding_energy: ``U_s`` in eV.
        max_energy: The cutoff ``Λ`` in eV (> 0).

    Returns:
        The mean energy in eV.
    """
    u = float(surface_binding_energy)
    x = np.asarray(max_energy, dtype=float) / u
    integral = 2.0 * u * (np.log1p(x) + 2.0 / (1.0 + x) - 0.5 / (1.0 + x) ** 2 - 1.5)
    return integral / (x / (1.0 + x)) ** 2


def _thompson_rules() -> dict:
    """The SymPy rules of the Thompson sampler (for the tests)."""
    import sympy

    e, u, lam = sympy.symbols("energy surface_binding_energy max_energy", positive=True)
    norm = lam**2 / (lam + u) ** 2
    return {
        "pdf": Rule(
            2 * u * e / (e + u) ** 3 / norm,
            implementation=lambda energy, surface_binding_energy, max_energy: (
                thompson_pdf(energy, surface_binding_energy, max_energy)
            ),
            ranges={
                "energy": (0.0, 20.0),
                "surface_binding_energy": (2.0, 8.0),
                "max_energy": (30.0, 300.0),
            },
        ),
        "sample": Rule(
            u * sympy.sqrt(e * norm) / (1 - sympy.sqrt(e * norm)),
            implementation=lambda energy, surface_binding_energy, max_energy: (
                sample_thompson(
                    surface_binding_energy, max_energy, None, uniform=energy
                )
            ),
            ranges={
                "energy": (0.0, 1.0),
                "surface_binding_energy": (2.0, 8.0),
                "max_energy": (30.0, 300.0),
            },
        ),
    }


@method(
    equations={
        "pdf": r"f(E) = \frac{2U_s E}{(E + U_s)^3}\,\frac{(\Lambda + U_s)^2}{\Lambda^2}, \qquad 0 \le E \le \Lambda",
        "cutoff": r"\Lambda = \gamma E_i - U_s, \qquad \gamma = \frac{4M_1M_2}{(M_1 + M_2)^2}",
        "sample": r"E = U_s\,\frac{\sqrt{\xi F(\Lambda)}}{1 - \sqrt{\xi F(\Lambda)}}, \qquad F(\Lambda) = \frac{\Lambda^2}{(\Lambda + U_s)^2}, \qquad \xi \sim \mathcal{U}(0, 1)",
    },
    assumptions=(
        r"a linear collision cascade in an amorphous target with a planar surface barrier $U_s$ (the sublimation energy); the spectrum peaks at $U_s/2$ and falls as $E^{-2}$",
        r"a sharp cutoff at the largest energy a head-on collision with the projectile gives a target atom, less $U_s$; Thompson's factor $1 - \sqrt{(E + U_s)/(\gamma E_i)}$ near the cutoff is left out",
        r"energy and direction independent of each other and of the angle of incidence",
    ),
    references=(
        "[Thompson, Philos. Mag. 18, 377 (1968)](https://doi.org/10.1080/14786436808227358)",
        "[Sigmund, Phys. Rev. 184, 383 (1969)](https://doi.org/10.1103/PhysRev.184.383)",
    ),
    symbolic=_thompson_rules,
)
def sample_thompson(
    surface_binding_energy: float,
    max_energy: Array | float,
    rng: Any,
    size: int | tuple[int, ...] | None = None,
    *,
    uniform: Array | None = None,
) -> np.ndarray:
    """Draw energies of sputtered atoms from the Thompson spectrum (eV).

    Exact inversion of the cumulative distribution, cut at ``max_energy``.

    Args:
        surface_binding_energy: ``U_s`` in eV.
        max_energy: The cutoff ``Λ`` in eV, one per draw or one for all
            (`max_transferred_energy`); a draw with ``Λ <= 0`` gets energy 0.
        rng: A NumPy ``Generator``.
        size: The number (or shape) of draws; the shape of ``max_energy`` if
            ``None``.
        uniform: Uniform numbers in [0, 1) to use instead of drawing them.

    Returns:
        The energies in eV.
    """
    u = float(surface_binding_energy)
    cutoff = np.asarray(max_energy, dtype=float)
    if uniform is None:
        shape = cutoff.shape if size is None else size
        uniform = rng.random(shape)
    root = np.sqrt(np.asarray(uniform, dtype=float) * _thompson_cdf(cutoff, u))
    return u * root / (1.0 - root)


def sample_cosine_power(
    exponent: float, rng: Any, size: int | tuple[int, ...] | None = None
) -> np.ndarray:
    """Draw the cosines of polar angles from a ``cos^n θ`` law per solid angle.

    ``cos θ = ξ^(1 / (n + 1))``; the mean cosine is ``(n + 1) / (n + 2)``.
    ``n = 1`` is the cosine (Lambert) law, ``n < 1`` an under-cosine and ``n > 1`` an
    over-cosine distribution, ``n = 0`` isotropic into the half space.

    Args:
        exponent: ``n`` (> -1).
        rng: A NumPy ``Generator``.
        size: The number (or shape) of draws.

    Returns:
        The cosines, in (0, 1].
    """
    if not exponent > -1.0:
        raise ValueError(f"the exponent must be > -1, got {exponent}")
    return (1.0 - rng.random(size)) ** (1.0 / (exponent + 1.0))


def directions_about_normals(
    normals: Array, cos_polar: Array, rng: Any, nvel: int = 3
) -> np.ndarray:
    """Return unit vectors at polar angles ``cos_polar`` about ``normals``.

    The azimuth about each normal is uniform. Normals of fewer than ``nvel``
    components (a 1D or 2D domain with 3 velocity components) are padded with
    zeros.

    Args:
        normals: Unit normals, ``(k, n)`` with ``k <= nvel``.
        cos_polar: The cosines to the normals, ``(n,)``.
        rng: A NumPy ``Generator``.
        nvel: The number of velocity components (2 or 3).

    Returns:
        The ``(nvel, n)`` directions.
    """
    normals = np.asarray(normals, dtype=float)
    cosine = np.asarray(cos_polar, dtype=float)
    count = normals.shape[1]
    n = np.zeros((nvel, count))
    n[: normals.shape[0]] = normals
    sine = np.sqrt(np.maximum(1.0 - cosine**2, 0.0))
    if nvel == 2:
        # in a plane: the tangent is +-(n_y, -n_x), each side with probability 1/2
        side = np.where(rng.random(count) < 0.5, 1.0, -1.0)
        tangent = side * np.array([n[1], -n[0]])
        return cosine * n + sine * tangent
    # a tangent of uniform azimuth: an isotropic vector less its normal part
    tangent = rng.normal(size=(nvel, count))
    tangent -= np.sum(tangent * n, axis=0) * n
    length = np.linalg.norm(tangent, axis=0)
    tangent /= np.where(length > 0.0, length, 1.0)
    return cosine * n + sine * tangent


@dataclass(frozen=True)
class SputterEmission:
    """The energies and directions of the atoms sputtered by one projectile.

    Attributes:
        projectile_mass_u: The projectile mass in u.
        target_mass_u: The mass of the sputtered atoms in u.
        surface_binding_energy: ``U_s`` in eV; also an astropy Quantity or a string.
        angular_exponent: ``n`` of the ``cos^n θ`` law of the polar angle (1: the
            cosine law, < 1 under-cosine).
    """

    projectile_mass_u: float
    target_mass_u: float
    surface_binding_energy: float = field(metadata=unit_metadata("eV"))
    angular_exponent: float = 1.0

    def __post_init__(self) -> None:
        """Convert the energy and check the parameters."""
        convert_units(self)
        if min(self.projectile_mass_u, self.target_mass_u) <= 0.0:
            raise ValueError("the masses must be > 0")
        if not self.surface_binding_energy > 0.0:
            raise ValueError("the surface binding energy must be > 0")
        if not self.angular_exponent > -1.0:
            raise ValueError("the angular exponent must be > -1")

    def to_dict(self) -> dict:
        """Return the configuration-file form (the settings of the class)."""
        return asdict(self)

    def max_energy(self, incident_energy: Array | float) -> np.ndarray:
        """Return the cutoff ``Λ`` (eV) of impacts of ``incident_energy`` (eV)."""
        return max_transferred_energy(
            incident_energy,
            self.projectile_mass_u,
            self.target_mass_u,
            self.surface_binding_energy,
        )

    def mean_energy(self, incident_energy: Array | float) -> np.ndarray:
        """Return the mean energy (eV) of the atoms sputtered at ``incident_energy``."""
        return thompson_mean_energy(
            self.surface_binding_energy, self.max_energy(incident_energy)
        )

    def energies(self, incident_energy: Array | float, rng: Any) -> np.ndarray:
        """Draw one sputtered-atom energy (eV) per impact energy (eV)."""
        return sample_thompson(
            self.surface_binding_energy, self.max_energy(incident_energy), rng
        )

    def velocities(
        self, incident_energy: Array, normals: Array, rng: Any, nvel: int = 3
    ) -> np.ndarray:
        """Draw the velocities of one sputtered atom per impact.

        Args:
            incident_energy: The projectile energies in eV, ``(n,)``.
            normals: The unit normals into the domain at the impacts, ``(k, n)``
                with ``k <= nvel``.
            rng: A NumPy ``Generator``.
            nvel: The number of velocity components.

        Returns:
            The ``(nvel, n)`` velocities in m/s.
        """
        energy = self.energies(np.asarray(incident_energy, dtype=float), rng)
        speed = np.sqrt(
            2.0 * energy * ELEMENTARY_CHARGE / (self.target_mass_u * ATOMIC_MASS)
        )
        cosine = sample_cosine_power(self.angular_exponent, rng, speed.shape)
        return speed * directions_about_normals(normals, cosine, rng, nvel)


def sputter_emission(
    projectile: str, target: str, angular_exponent: float = 1.0
) -> SputterEmission:
    """Return the `SputterEmission` of a projectile on a target of `SPUTTER_TARGETS`.

    Args:
        projectile: The symbol of the projectile atom (a key of `ATOMS`).
        target: The symbol of the target (a key of `SPUTTER_TARGETS`).
        angular_exponent: ``n`` of the ``cos^n θ`` law.

    Returns:
        The emission.
    """
    if target not in SPUTTER_TARGETS:
        raise KeyError(f"no data for target {target!r}: {sorted(SPUTTER_TARGETS)}")
    material = SPUTTER_TARGETS[target]
    return SputterEmission(
        ATOMS[projectile][1],
        material.mass_u,
        material.surface_binding_energy,
        angular_exponent,
    )
