"""Yields of particles that hit a surface: secondary emission, reflection, conversion.

A yield is the mean number of particles a surface sends back per incident one, as a
function of the incident kinetic energy (eV) and of the cosine of the angle between
the incident velocity and the surface normal. The same form serves the secondary
electrons released by ions or electrons, the reflected or backscattered fraction of a
species, and the conversion of one species into another at a surface (H⁻ from
H⁺ on a caesiated grid). A particle code draws the products of each impact from
it; see picnic's ``surface_processes``.

- `ConstantYield`: one number, whatever the energy and angle (the Townsend
  ``gamma`` of a discharge).
- `TabulatedYield`: a table of yields against energy, linear in between and constant
  beyond its ends (measured or fitted curves, such as Phelps and Petrović's
  ion-induced secondary emission of argon).
- `VaughanYield`: Vaughan's empirical formula for the secondary emission by
  electrons, with its dependence on the angle of incidence.

Sputter yields, atoms sputtered per incident ion or atom (the ion's charge does not
matter, only its energy and its atom):

- `PowerLawYield`: ``Y = a E^b`` above a threshold (the fits of the ionization
  region models of magnetrons).
- `BohdanskyYield`: Bohdansky's formula with the Kr-C nuclear stopping.
- `YamamuraTawaraYield`: the empirical formula of Yamamura and Tawara (1996),
  with the Thomas-Fermi nuclear stopping and Lindhard's electronic stopping.
- `YamamuraAngularYield`: Yamamura's dependence on the angle of incidence, on top
  of any of the energy laws above.

`ReflectionYield` is the particle reflection coefficient of the projectile, with the
mean energy the reflected particles keep.

`SPUTTER_TARGETS` holds the data of a few target materials and `sputter_yield`
builds the yield of a projectile on one of them (`reflection_yield` its reflection). `potential_emission_yield` is
Baragiola's secondary-electron yield of slow ions by potential emission.

`surface_yield` builds a yield from a configuration-file entry.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np
from methodcard import Rule, method
from plasma_params.units import convert_units, to_array, unit_field, unit_metadata

from plasmacoll._types import Array

__all__ = [
    "ATOMS",
    "SPUTTER_TARGETS",
    "BohdanskyYield",
    "ConstantYield",
    "PowerLawYield",
    "ReflectionYield",
    "SputterTarget",
    "SurfaceYield",
    "TabulatedYield",
    "VaughanYield",
    "YamamuraAngularYield",
    "YamamuraTawaraYield",
    "bohdansky_threshold",
    "krc_nuclear_stopping",
    "potential_emission_yield",
    "reduced_energy",
    "reflection_yield",
    "sputter_yield",
    "surface_yield",
    "thomas_fermi_nuclear_stopping",
    "yamamura_threshold",
]


class SurfaceYield(Protocol):
    """The mean number of particles a surface returns per incident particle."""

    def to_dict(self) -> dict:
        """Return the configuration-file form (`surface_yield` reads it)."""
        ...

    def __call__(
        self, energy: Array | float, cos_incidence: Array | float = 1.0
    ) -> np.ndarray:
        """Return the yield at ``energy`` (eV) and the incidence cosines."""
        ...


def _energies(
    energy: Array | float, cos_incidence: Array | float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the energies and cosines as float arrays of one shape."""
    energy = np.asarray(energy, dtype=float)
    cosine = np.asarray(cos_incidence, dtype=float)
    energy, cosine = np.broadcast_arrays(energy, cosine)
    return energy, cosine


@dataclass(frozen=True)
class ConstantYield:
    """The same yield at every energy and angle.

    Attributes:
        value: Particles returned per incident one (>= 0).
    """

    value: float

    def __post_init__(self) -> None:
        """Check the yield."""
        if not float(self.value) >= 0.0:
            raise ValueError(f"a yield must be >= 0, got {self.value}")
        object.__setattr__(self, "value", float(self.value))

    def to_dict(self) -> dict:
        """Return the configuration-file form."""
        return {"model": "constant", "value": self.value}

    def __call__(
        self, energy: Array | float, cos_incidence: Array | float = 1.0
    ) -> np.ndarray:
        """Return `value` in the shape of ``energy`` and ``cos_incidence``."""
        energy, _ = _energies(energy, cos_incidence)
        return np.full(energy.shape, self.value)


@dataclass(frozen=True)
class TabulatedYield:
    """A yield tabulated against the incident energy, independent of the angle.

    Linear interpolation between the points; below the first and above the last
    point the yield of the end point holds (set an end point to 0 for a threshold).

    Attributes:
        energy: Incident energies in eV, increasing; also an astropy Quantity
            or a string such as ``"[10, 100, 1000] eV"``.
        values: The yields at ``energy`` (>= 0).
    """

    energy: tuple[float, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        """Convert the energies and check the table."""
        energy = np.asarray(to_array(self.energy, "eV", "energy"), dtype=float)
        values = np.asarray(self.values, dtype=float)
        if energy.ndim != 1 or energy.shape != values.shape or energy.size < 1:
            raise ValueError("energy and values must be 1-D and of the same length")
        if np.any(np.diff(energy) <= 0.0):
            raise ValueError("the energies of a yield table must increase")
        if np.any(values < 0.0):
            raise ValueError("a yield must be >= 0")
        object.__setattr__(self, "energy", tuple(float(e) for e in energy))
        object.__setattr__(self, "values", tuple(float(v) for v in values))

    def to_dict(self) -> dict:
        """Return the configuration-file form."""
        return {
            "model": "table",
            "energy": list(self.energy),
            "values": list(self.values),
        }

    def __call__(
        self, energy: Array | float, cos_incidence: Array | float = 1.0
    ) -> np.ndarray:
        """Return the interpolated yield at ``energy`` (eV)."""
        energy, _ = _energies(energy, cos_incidence)
        return np.asarray(np.interp(energy, self.energy, self.values))


def _vaughan_rules() -> dict:
    """The SymPy rule of `VaughanYield` below the high-energy tail (for the tests)."""
    import sympy

    e, d, em, e0 = sympy.symbols(
        "energy max_yield energy_at_max threshold", positive=True
    )
    v = (e - e0) / (em - e0)
    return {
        "yield": Rule(
            d * (v * sympy.exp(1 - v)) ** sympy.Rational(56, 100),
            implementation=lambda energy, max_yield, energy_at_max, threshold: (
                VaughanYield(max_yield, energy_at_max, threshold)(energy, 1.0)
            ),
            ranges={
                "energy": (60.0, 250.0),
                "max_yield": (0.5, 3.0),
                "energy_at_max": (300.0, 600.0),
                "threshold": (5.0, 50.0),
            },
        )
    }


@method(
    equations={
        "yield": r"\delta(E, \theta) = \delta_\mathrm{max}(\theta)\,\big(v\,e^{1 - v}\big)^{k}, \qquad v = \frac{E - E_0}{E_\mathrm{max}(\theta) - E_0}, \qquad k = \begin{cases} 0.56 & v < 1 \\ 0.25 & 1 \le v \le 3.6 \end{cases}",
        "tail": r"\delta = 1.125\,\delta_\mathrm{max}(\theta)\,v^{-0.35}, \qquad v > 3.6",
        "angle": r"\delta_\mathrm{max}(\theta) = \delta_\mathrm{max}\Big(1 + \frac{k_s\theta^2}{2\pi}\Big), \qquad E_\mathrm{max}(\theta) = E_\mathrm{max}\Big(1 + \frac{k_s\theta^2}{2\pi}\Big)",
    },
    assumptions=(
        r"$\theta$ the angle between the incident velocity and the surface normal, $k_s$ the smoothness (1 for a dull surface, 2 for a polished one, 0 without angular dependence)",
        r"no emission at or below the threshold $E_0$",
    ),
    references=(
        "[Vaughan, IEEE Trans. Electron Devices 36, 1963 (1989)](https://doi.org/10.1109/16.34278)",
        "[Vaughan, IEEE Trans. Electron Devices 40, 830 (1993)](https://doi.org/10.1109/16.202798)",
    ),
    symbolic=lambda: _vaughan_rules(),
)
@dataclass(frozen=True)
class VaughanYield:
    """Vaughan's secondary-electron yield of a surface hit by electrons.

    The yield rises from the threshold to ``max_yield`` at ``energy_at_max`` (both
    at normal incidence) and falls slowly beyond; oblique incidence raises both
    (``smoothness``). It counts the true secondaries and the backscattered
    electrons together, as the fits in the literature do.

    Attributes:
        max_yield: ``delta_max`` at normal incidence.
        energy_at_max: ``E_max`` at normal incidence, in eV; also an astropy
            Quantity or a string.
        threshold: ``E_0`` in eV, below which nothing is emitted (12.5 eV in
            Vaughan's 1993 revision).
        smoothness: ``k_s``: 1 for a dull surface, 2 for a polished one, 0 for no
            dependence on the angle.
    """

    max_yield: float
    energy_at_max: float = unit_field("eV", 400.0)
    threshold: float = unit_field("eV", 12.5)
    smoothness: float = 1.0

    def __post_init__(self) -> None:
        """Convert the energies and check them."""
        convert_units(self)
        if not self.max_yield >= 0.0:
            raise ValueError("max_yield must be >= 0")
        if not 0.0 <= self.threshold < self.energy_at_max:
            raise ValueError("need 0 <= threshold < energy_at_max")
        if not self.smoothness >= 0.0:
            raise ValueError("smoothness must be >= 0")

    def to_dict(self) -> dict:
        """Return the configuration-file form."""
        return {
            "model": "vaughan",
            "max_yield": self.max_yield,
            "energy_at_max": self.energy_at_max,
            "threshold": self.threshold,
            "smoothness": self.smoothness,
        }

    def __call__(
        self, energy: Array | float, cos_incidence: Array | float = 1.0
    ) -> np.ndarray:
        """Return the yield at ``energy`` (eV) and the incidence cosines."""
        energy, cosine = _energies(energy, cos_incidence)
        theta = np.arccos(np.clip(np.abs(cosine), 0.0, 1.0))
        angle = 1.0 + self.smoothness * theta**2 / (2.0 * np.pi)
        peak = self.max_yield * angle
        energy_at_max = self.energy_at_max * angle
        v = np.maximum(energy - self.threshold, 0.0) / (energy_at_max - self.threshold)
        exponent = np.where(v < 1.0, 0.56, 0.25)
        rising = peak * (v * np.exp(1.0 - v)) ** exponent
        tail = 1.125 * peak / np.maximum(v, 3.6) ** 0.35
        return np.where(energy <= self.threshold, 0.0, np.where(v <= 3.6, rising, tail))


#: ``e^2 / (4 pi eps0)`` in eV Angstrom.
_E2 = 14.399645
#: The Lindhard screening length ``(9 pi^2 / 128)^(1/3) a_0`` in Angstrom.
_LINDHARD = 0.46850


def reduced_energy(
    energy: Array | float,
    projectile_z: int,
    projectile_mass_u: float,
    target_z: int,
    target_mass_u: float,
) -> np.ndarray:
    """Return Lindhard's reduced energy of a projectile on a target atom.

    ``eps = E M_2 / (M_1 + M_2) a_L / (Z_1 Z_2 e^2)`` with the screening length
    ``a_L = 0.4685 A / sqrt(Z_1^(2/3) + Z_2^(2/3))``.

    Args:
        energy: The projectile energy in eV.
        projectile_z: The atomic number of the projectile.
        projectile_mass_u: The projectile mass in u.
        target_z: The atomic number of the target atom.
        target_mass_u: The target mass in u.

    Returns:
        The reduced energy (dimensionless).
    """
    z1, z2 = projectile_z, target_z
    screening = _LINDHARD / np.sqrt(z1 ** (2.0 / 3.0) + z2 ** (2.0 / 3.0))
    mass = target_mass_u / (projectile_mass_u + target_mass_u)
    return np.asarray(energy, dtype=float) * mass * screening / (z1 * z2 * _E2)


def krc_nuclear_stopping(epsilon: Array | float) -> np.ndarray:
    """Return the reduced nuclear stopping of the Kr-C potential (Eckstein's fit).

    ``s_n = 0.5 ln(1 + 1.2288 eps) / (eps + 0.1728 sqrt(eps) + 0.008 eps^0.1504)``.

    Args:
        epsilon: The reduced energy (`reduced_energy`).

    Returns:
        The reduced nuclear stopping.
    """
    eps = np.maximum(np.asarray(epsilon, dtype=float), 1e-300)
    return (
        0.5
        * np.log1p(1.2288 * eps)
        / (eps + 0.1728 * np.sqrt(eps) + 0.008 * eps**0.1504)
    )


def thomas_fermi_nuclear_stopping(epsilon: Array | float) -> np.ndarray:
    """Return the reduced nuclear stopping of the Thomas-Fermi potential.

    The fit of Matsunami et al. that Yamamura and Tawara use:
    ``s_n = 3.441 sqrt(eps) ln(eps + 2.718) / (1 + 6.355 sqrt(eps) + eps (6.882
    sqrt(eps) - 1.708))``.

    Args:
        epsilon: The reduced energy (`reduced_energy`).

    Returns:
        The reduced nuclear stopping.
    """
    eps = np.maximum(np.asarray(epsilon, dtype=float), 0.0)
    root = np.sqrt(eps)
    return (
        3.441
        * root
        * np.log(eps + 2.718)
        / (1.0 + 6.355 * root + eps * (6.882 * root - 1.708))
    )


def _transfer(projectile_mass_u: float, target_mass_u: float) -> float:
    """Return the energy transfer factor ``4 M_1 M_2 / (M_1 + M_2)^2``."""
    m1, m2 = projectile_mass_u, target_mass_u
    return 4.0 * m1 * m2 / (m1 + m2) ** 2


def bohdansky_threshold(
    projectile_mass_u: float, target_mass_u: float, surface_binding_energy: float
) -> float:
    """Return Bohdansky's empirical sputter threshold at normal incidence.

    ``E_th = U_s / (g (1 - g))`` for ``M_1 / M_2 <= 0.2`` (light ions),
    ``E_th = 8 U_s (M_1 / M_2)^(2/5)`` otherwise; ``g = 4 M_1 M_2 / (M_1 + M_2)^2``.

    Args:
        projectile_mass_u: The projectile mass in u.
        target_mass_u: The target mass in u.
        surface_binding_energy: ``U_s`` in eV.

    Returns:
        The threshold in eV.
    """
    m1, m2 = projectile_mass_u, target_mass_u
    if m1 / m2 <= 0.2:
        transfer = _transfer(m1, m2)
        return surface_binding_energy / (transfer * (1.0 - transfer))
    return 8.0 * surface_binding_energy * (m1 / m2) ** 0.4


def yamamura_threshold(
    projectile_mass_u: float, target_mass_u: float, surface_binding_energy: float
) -> float:
    """Return the sputter threshold of Yamamura and Tawara at normal incidence.

    ``E_th = 6.7 U_s / g`` for ``M_1 >= M_2``, ``E_th = (1 + 5.7 M_1 / M_2) U_s / g``
    otherwise; ``g = 4 M_1 M_2 / (M_1 + M_2)^2``.

    Args:
        projectile_mass_u: The projectile mass in u.
        target_mass_u: The target mass in u.
        surface_binding_energy: ``U_s`` in eV.

    Returns:
        The threshold in eV.
    """
    m1, m2 = projectile_mass_u, target_mass_u
    transfer = _transfer(m1, m2)
    if m1 >= m2:
        return 6.7 * surface_binding_energy / transfer
    return (1.0 + 5.7 * m1 / m2) * surface_binding_energy / transfer


def _check_pair(
    projectile_mass_u: float, target_mass_u: float, surface_binding_energy: float
) -> None:
    """Check the masses and the surface binding energy of a sputter yield."""
    if min(projectile_mass_u, target_mass_u) <= 0.0:
        raise ValueError("the masses must be > 0")
    if not surface_binding_energy > 0.0:
        raise ValueError("the surface binding energy must be > 0")


@dataclass(frozen=True)
class PowerLawYield:
    """A sputter yield ``Y = a E^b`` above a threshold, zero at and below it.

    The fits of the ionization region models of magnetrons (Raadu et al. 2011,
    Gudmundsson et al. 2022) have no threshold. Independent of the angle.

    Attributes:
        a: The yield at 1 eV, in atoms per ion per eV^b (>= 0).
        b: The exponent (> 0).
        threshold: In eV; also an astropy Quantity or a string.
    """

    a: float
    b: float
    threshold: float = unit_field("eV", 0.0)

    def __post_init__(self) -> None:
        """Convert the threshold and check the fit."""
        convert_units(self)
        if self.a < 0.0 or self.b <= 0.0 or self.threshold < 0.0:
            raise ValueError("a power-law yield needs a >= 0, b > 0, threshold >= 0")

    def to_dict(self) -> dict:
        """Return the configuration-file form."""
        return {
            "model": "power_law",
            "a": self.a,
            "b": self.b,
            "threshold": self.threshold,
        }

    def __call__(
        self, energy: Array | float, cos_incidence: Array | float = 1.0
    ) -> np.ndarray:
        """Return the yield at ``energy`` (eV)."""
        energy, _ = _energies(energy, cos_incidence)
        positive = np.maximum(energy, 0.0)
        return np.where(energy > self.threshold, self.a * positive**self.b, 0.0)


def _bohdansky_rules() -> dict:
    """The SymPy rule of `BohdanskyYield` for Ar on Cu (for the tests)."""
    import sympy

    e, q, th = sympy.symbols("energy q threshold", positive=True)
    z1, m1, z2, m2 = 18, 39.948, 29, 63.546
    screening = sympy.Float(_LINDHARD) / sympy.sqrt(
        sympy.Integer(z1) ** sympy.Rational(2, 3)
        + sympy.Integer(z2) ** sympy.Rational(2, 3)
    )
    eps = e * sympy.Float(m2 / (m1 + m2)) * screening / (z1 * z2 * sympy.Float(_E2))
    stopping = (
        sympy.Rational(1, 2)
        * sympy.log(1 + sympy.Float("1.2288") * eps)
        / (
            eps
            + sympy.Float("0.1728") * sympy.sqrt(eps)
            + sympy.Float("0.008") * eps ** sympy.Float("0.1504")
        )
    )
    rule = q * stopping * (1 - (th / e) ** sympy.Rational(2, 3)) * (1 - th / e) ** 2
    return {
        "yield": Rule(
            rule,
            implementation=lambda energy, q, threshold: BohdanskyYield(
                z1, m1, z2, m2, 3.49, q, threshold
            )(energy),
            ranges={
                "energy": (100.0, 1000.0),
                "q": (1.0, 10.0),
                "threshold": (5.0, 30.0),
            },
        )
    }


@method(
    equations={
        "yield": r"Y(E) = Q\, s_n^\mathrm{KrC}(\varepsilon)\left[1 - \left(\frac{E_\mathrm{th}}{E}\right)^{2/3}\right]\left(1 - \frac{E_\mathrm{th}}{E}\right)^2 \quad (E > E_\mathrm{th})",
        "reduced_energy": r"\varepsilon = E\,\frac{M_2}{M_1 + M_2}\,\frac{a_L}{Z_1 Z_2 e^2}, \qquad a_L = \frac{0.4685\ \text{Å}}{\sqrt{Z_1^{2/3} + Z_2^{2/3}}}",
        "stopping": r"s_n^\mathrm{KrC} = \frac{0.5\ln(1 + 1.2288\,\varepsilon)}{\varepsilon + 0.1728\sqrt\varepsilon + 0.008\,\varepsilon^{0.1504}}",
        "threshold": r"E_\mathrm{th} = \frac{U_s}{\gamma(1 - \gamma)}\ \left(\tfrac{M_1}{M_2} \le 0.2\right), \qquad E_\mathrm{th} = 8 U_s \left(\frac{M_1}{M_2}\right)^{2/5}\ \text{otherwise}, \qquad \gamma = \frac{4 M_1 M_2}{(M_1 + M_2)^2}",
    },
    assumptions=(
        r"normal incidence on a clean, amorphous target (`YamamuraAngularYield` adds the angle); the ion's charge does not matter, only its energy",
        r"$Q$ a fitted factor per projectile–target pair (PLACEHOLDER in `SPUTTER_TARGETS`: anchored at one yield at 500 eV); $U_s$ the sublimation energy",
        r"good to some tens of percent above a few times $E_\mathrm{th}$, poorer near the threshold",
    ),
    references=(
        "[Bohdansky, Nucl. Instrum. Methods B 2, 587 (1984)](https://doi.org/10.1016/0168-583X(84)90271-4)",
        "Eckstein, in Sputtering by Particle Bombardment, Topics Appl. Phys. 110 (2007)",
    ),
    symbolic=_bohdansky_rules,
)
@dataclass(frozen=True)
class BohdanskyYield:
    """The sputter yield of Bohdansky's formula, at normal incidence.

    ``Y = Q s_n(eps) (1 - (E_th / E)^(2/3)) (1 - E_th / E)^2`` above the threshold,
    zero below, with the Kr-C nuclear stopping `krc_nuclear_stopping` of the
    reduced energy `reduced_energy`. Independent of the angle: wrap it in a
    `YamamuraAngularYield` for oblique incidence.

    Attributes:
        projectile_z: The atomic number of the projectile.
        projectile_mass_u: The projectile mass in u.
        target_z: The atomic number of the target.
        target_mass_u: The target mass in u.
        surface_binding_energy: ``U_s`` in eV (the sublimation energy).
        q: The fitted factor ``Q`` (atoms per ion).
        threshold: ``E_th`` in eV; `bohdansky_threshold` of the masses and ``U_s``
            if ``None``.
    """

    projectile_z: int
    projectile_mass_u: float
    target_z: int
    target_mass_u: float
    surface_binding_energy: float = field(metadata=unit_metadata("eV"))
    q: float = 1.0
    threshold: float | None = unit_field("eV", None)

    def __post_init__(self) -> None:
        """Convert the energies, check the parameters and fill in the threshold."""
        convert_units(self)
        _check_pair(
            self.projectile_mass_u, self.target_mass_u, self.surface_binding_energy
        )
        if self.q < 0.0:
            raise ValueError("a sputter yield needs Q >= 0")
        if self.threshold is None:
            threshold = bohdansky_threshold(
                self.projectile_mass_u, self.target_mass_u, self.surface_binding_energy
            )
            object.__setattr__(self, "threshold", threshold)

    @classmethod
    def anchored(
        cls,
        projectile_z: int,
        projectile_mass_u: float,
        target_z: int,
        target_mass_u: float,
        surface_binding_energy: float,
        energy: float,
        value: float,
    ) -> BohdanskyYield:
        """Return the yield whose ``Q`` gives ``value`` atoms per ion at ``energy``.

        Args:
            projectile_z: The atomic number of the projectile.
            projectile_mass_u: The projectile mass in u.
            target_z: The atomic number of the target.
            target_mass_u: The target mass in u.
            surface_binding_energy: ``U_s`` in eV.
            energy: The energy of the anchor in eV (above the threshold).
            value: The yield at ``energy``.

        Returns:
            The yield.
        """
        args = (
            projectile_z,
            projectile_mass_u,
            target_z,
            target_mass_u,
            surface_binding_energy,
        )
        unit = float(cls(*args, 1.0)(energy))
        if unit <= 0.0:
            raise ValueError("the anchor energy must be above the threshold")
        return cls(*args, value / unit)

    def to_dict(self) -> dict:
        """Return the configuration-file form."""
        return {"model": "bohdansky", **asdict(self)}

    def __call__(
        self, energy: Array | float, cos_incidence: Array | float = 1.0
    ) -> np.ndarray:
        """Return the yield at ``energy`` (eV), at normal incidence."""
        energy, _ = _energies(energy, cos_incidence)
        threshold = float(self.threshold or 0.0)
        safe = np.maximum(energy, threshold) + 1e-300
        ratio = threshold / safe
        eps = reduced_energy(
            safe,
            self.projectile_z,
            self.projectile_mass_u,
            self.target_z,
            self.target_mass_u,
        )
        value = (
            self.q
            * krc_nuclear_stopping(eps)
            * (1.0 - ratio ** (2.0 / 3.0))
            * (1.0 - ratio) ** 2
        )
        return np.where(energy > threshold, value, 0.0)


def _yamamura_tawara_rules() -> dict:
    """The SymPy rule of `YamamuraTawaraYield` for Ar on Cu (for the tests)."""
    import sympy

    e, q, w = sympy.symbols("energy q w", positive=True)
    z1, m1, z2, m2, us = 18, 39.948, 29, 63.546, 3.49
    zz = sympy.sqrt(
        sympy.Integer(z1) ** sympy.Rational(2, 3) + z2 ** sympy.Rational(2, 3)
    )
    eps = (
        e
        * sympy.Float(m2 / (m1 + m2))
        * sympy.Float(_LINDHARD)
        / (zz * z1 * z2 * sympy.Float(_E2))
    )
    root = sympy.sqrt(eps)
    s_tf = (
        sympy.Float("3.441")
        * root
        * sympy.log(eps + sympy.Float("2.718"))
        / (
            1
            + sympy.Float("6.355") * root
            + eps * (sympy.Float("6.882") * root - sympy.Float("1.708"))
        )
    )
    s_n = sympy.Float("84.78") * z1 * z2 / zz * sympy.Float(m1 / (m1 + m2)) * s_tf
    k_e = (
        sympy.Float("0.079")
        * sympy.Float((m1 + m2) ** 1.5 / (m1**1.5 * m2**0.5))
        * sympy.Integer(z1) ** sympy.Rational(2, 3)
        * sympy.sqrt(z2)
        / zz ** sympy.Rational(3, 2)
    )
    ratio = sympy.Float(m2 / m1)
    alpha = sympy.Float("0.249") * ratio ** sympy.Float("0.56") + sympy.Float(
        "0.0035"
    ) * ratio ** sympy.Float("1.5")
    gamma = w / (1 + sympy.Float(m1 / 7.0) ** 3)
    threshold = sympy.Float(yamamura_threshold(m1, m2, us))
    rule = (
        sympy.Float("0.042")
        * q
        * alpha
        / us
        * s_n
        / (1 + gamma * k_e * eps ** sympy.Float("0.3"))
        * (1 - sympy.sqrt(threshold / e)) ** sympy.Float("2.5")
    )
    return {
        "yield": Rule(
            rule,
            implementation=lambda energy, q, w: YamamuraTawaraYield(
                z1, m1, z2, m2, us, q, w
            )(energy),
            ranges={"energy": (50.0, 5000.0), "q": (0.5, 2.0), "w": (0.5, 3.0)},
        )
    }


@method(
    equations={
        "yield": r"Y(E) = 0.042\,\frac{Q\,\alpha^*(M_2/M_1)}{U_s}\,\frac{S_n(E)}{1 + \Gamma k_e \varepsilon^{0.3}}\left[1 - \sqrt{\frac{E_\mathrm{th}}{E}}\right]^{s} \quad (E > E_\mathrm{th})",
        "nuclear": r"S_n(E) = \frac{84.78\,Z_1 Z_2}{\sqrt{Z_1^{2/3} + Z_2^{2/3}}}\,\frac{M_1}{M_1 + M_2}\,s_n^\mathrm{TF}(\varepsilon), \qquad s_n^\mathrm{TF} = \frac{3.441\sqrt\varepsilon\,\ln(\varepsilon + 2.718)}{1 + 6.355\sqrt\varepsilon + \varepsilon(6.882\sqrt\varepsilon - 1.708)}",
        "electronic": r"k_e = 0.079\,\frac{(M_1 + M_2)^{3/2}}{M_1^{3/2} M_2^{1/2}}\,\frac{Z_1^{2/3} Z_2^{1/2}}{(Z_1^{2/3} + Z_2^{2/3})^{3/4}}, \qquad \Gamma = \frac{W}{1 + (M_1/7)^3}",
        "alpha": r"\alpha^* = 0.249\,(M_2/M_1)^{0.56} + 0.0035\,(M_2/M_1)^{1.5}\ (M_1 \le M_2), \qquad \alpha^* = 0.0875\,(M_2/M_1)^{-0.15} + 0.165\,M_2/M_1\ (M_1 \ge M_2)",
        "threshold": r"\frac{E_\mathrm{th}}{U_s} = \frac{6.7}{\gamma}\ (M_1 \ge M_2), \qquad \frac{E_\mathrm{th}}{U_s} = \frac{1 + 5.7\,M_1/M_2}{\gamma}\ (M_1 \le M_2)",
    },
    assumptions=(
        r"normal incidence on a clean, amorphous, monatomic target (`YamamuraAngularYield` adds the angle); $S_n$ in units of $10^{-15}$ eV cm², $\varepsilon$ Lindhard's reduced energy (`reduced_energy`)",
        r"$Q$, $W$ and $s$ fitted per target to the measured yields of many projectiles; the values in `SPUTTER_TARGETS` are PLACEHOLDERS",
        r"good to some tens of percent for heavy ions above a few times $E_\mathrm{th}$",
    ),
    references=(
        "[Yamamura and Tawara, At. Data Nucl. Data Tables 62, 149 (1996)](https://doi.org/10.1006/adnd.1996.0005)",
        "[Matsunami et al., At. Data Nucl. Data Tables 31, 1 (1984)](https://doi.org/10.1016/0092-640X(84)90016-0)",
    ),
    symbolic=_yamamura_tawara_rules,
)
@dataclass(frozen=True)
class YamamuraTawaraYield:
    """The sputter yield of Yamamura and Tawara's empirical formula, at normal incidence.

    The nuclear stopping of the Thomas-Fermi potential, reduced by Lindhard's
    electronic stopping, times a threshold factor; ``Q``, ``W`` and ``s`` are fitted
    per target. Independent of the angle: wrap it in a `YamamuraAngularYield`
    for oblique incidence.

    Attributes:
        projectile_z: The atomic number of the projectile.
        projectile_mass_u: The projectile mass in u.
        target_z: The atomic number of the target.
        target_mass_u: The target mass in u.
        surface_binding_energy: ``U_s`` in eV (the sublimation energy).
        q: The fitted factor ``Q``.
        w: The fitted factor ``W`` of the electronic stopping.
        s: The exponent of the threshold factor (2.5 for heavy ions).
        threshold: ``E_th`` in eV; `yamamura_threshold` of the masses and ``U_s``
            if ``None``.
    """

    projectile_z: int
    projectile_mass_u: float
    target_z: int
    target_mass_u: float
    surface_binding_energy: float = field(metadata=unit_metadata("eV"))
    q: float = 1.0
    w: float = 0.0
    s: float = 2.5
    threshold: float | None = unit_field("eV", None)

    def __post_init__(self) -> None:
        """Convert the energies, check the parameters and fill in the threshold."""
        convert_units(self)
        _check_pair(
            self.projectile_mass_u, self.target_mass_u, self.surface_binding_energy
        )
        if self.q < 0.0 or self.w < 0.0 or self.s <= 0.0:
            raise ValueError("a sputter yield needs Q >= 0, W >= 0 and s > 0")
        if self.threshold is None:
            threshold = yamamura_threshold(
                self.projectile_mass_u, self.target_mass_u, self.surface_binding_energy
            )
            object.__setattr__(self, "threshold", threshold)

    def to_dict(self) -> dict:
        """Return the configuration-file form."""
        return {"model": "yamamura_tawara", **asdict(self)}

    def __call__(
        self, energy: Array | float, cos_incidence: Array | float = 1.0
    ) -> np.ndarray:
        """Return the yield at ``energy`` (eV), at normal incidence."""
        energy, _ = _energies(energy, cos_incidence)
        z1, m1 = self.projectile_z, self.projectile_mass_u
        z2, m2 = self.target_z, self.target_mass_u
        threshold = float(self.threshold or 0.0)
        safe = np.maximum(energy, threshold) + 1e-300
        eps = reduced_energy(safe, z1, m1, z2, m2)
        zz = np.sqrt(z1 ** (2.0 / 3.0) + z2 ** (2.0 / 3.0))
        nuclear = (
            84.78 * z1 * z2 / zz * m1 / (m1 + m2) * thomas_fermi_nuclear_stopping(eps)
        )
        k_e = (
            0.079
            * (m1 + m2) ** 1.5
            / (m1**1.5 * m2**0.5)
            * z1 ** (2.0 / 3.0)
            * z2**0.5
            / zz**1.5
        )
        ratio = m2 / m1
        if m1 <= m2:
            alpha = 0.249 * ratio**0.56 + 0.0035 * ratio**1.5
        else:
            alpha = 0.0875 * ratio**-0.15 + 0.165 * ratio
        gamma = self.w / (1.0 + (m1 / 7.0) ** 3)
        value = (
            0.042
            * self.q
            * alpha
            / self.surface_binding_energy
            * nuclear
            / (1.0 + gamma * k_e * eps**0.3)
            * (1.0 - np.sqrt(threshold / safe)) ** self.s
        )
        return np.where(energy > threshold, value, 0.0)


def _angular_rules() -> dict:
    """The SymPy rule of `YamamuraAngularYield` (for the tests)."""
    import sympy

    c, f, opt = sympy.symbols("cos_incidence f theta_opt", positive=True)
    t = 1 / c
    rule = t**f * sympy.exp(-f * sympy.cos(opt * sympy.pi / 180) * (t - 1))
    return {
        "angle": Rule(
            rule,
            implementation=lambda cos_incidence, f, theta_opt: YamamuraAngularYield(
                ConstantYield(1.0), f, theta_opt
            )(100.0, cos_incidence),
            ranges={
                "cos_incidence": (0.05, 1.0),
                "f": (1.0, 3.0),
                "theta_opt": (40.0, 80.0),
            },
        )
    }


@method(
    equations={
        "angle": r"\frac{Y(E, \theta)}{Y(E, 0)} = t^{f} \exp\!\big[-\Sigma\,(t - 1)\big], \qquad t = \frac{1}{\cos\theta}, \qquad \Sigma = f\cos\theta_\mathrm{opt}",
    },
    assumptions=(
        r"$\theta$ the angle between the incident velocity and the surface normal; the yield peaks at $\theta_\mathrm{opt}$ and falls to zero at grazing incidence",
        r"$f$ and $\theta_\mathrm{opt}$ constant in energy (Yamamura's $f$ grows near the threshold); fitted per projectile–target pair, PLACEHOLDERS in `SPUTTER_TARGETS`",
    ),
    references=(
        "[Yamamura, Radiat. Eff. 80, 57 (1984)](https://doi.org/10.1080/00337578408222489)",
        "Eckstein, in Sputtering by Particle Bombardment, Topics Appl. Phys. 110 (2007)",
    ),
    symbolic=_angular_rules,
)
@dataclass(frozen=True)
class YamamuraAngularYield:
    """A sputter yield at normal incidence times Yamamura's dependence on the angle.

    Attributes:
        energy_law: The yield at normal incidence: any surface yield, or its
            configuration-file entry; it is evaluated at ``cos_incidence = 1``.
        f: Yamamura's exponent ``f`` (> 0).
        theta_opt: The angle of the largest yield, in degrees from the normal
            (0 <= theta_opt < 90); also an astropy Quantity or a string.
    """

    energy_law: SurfaceYield
    f: float
    theta_opt: float = field(metadata=unit_metadata("deg"))

    def __post_init__(self) -> None:
        """Build the energy law and check the angular parameters."""
        convert_units(self)
        object.__setattr__(self, "energy_law", surface_yield(self.energy_law))
        if not self.f > 0.0:
            raise ValueError("f must be > 0")
        if not 0.0 <= self.theta_opt < 90.0:
            raise ValueError("theta_opt must be in [0, 90) degrees")

    def to_dict(self) -> dict:
        """Return the configuration-file form."""
        return {
            "model": "yamamura_angle",
            "energy_law": self.energy_law.to_dict(),
            "f": self.f,
            "theta_opt": self.theta_opt,
        }

    def angular_factor(self, cos_incidence: Array | float) -> np.ndarray:
        """Return ``Y(E, theta) / Y(E, 0)`` at the incidence cosines.

        Args:
            cos_incidence: The cosines of the angle to the normal (signs ignored).

        Returns:
            The factor, 1 at normal incidence and 0 at grazing incidence.
        """
        cosine = np.clip(np.abs(np.asarray(cos_incidence, dtype=float)), 0.0, 1.0)
        t = 1.0 / np.maximum(cosine, 1e-12)
        sigma = self.f * np.cos(np.deg2rad(self.theta_opt))
        factor = np.exp(self.f * np.log(t) - sigma * (t - 1.0))
        return np.where(cosine > 0.0, factor, 0.0)

    def __call__(
        self, energy: Array | float, cos_incidence: Array | float = 1.0
    ) -> np.ndarray:
        """Return the yield at ``energy`` (eV) and the incidence cosines."""
        energy, cosine = _energies(energy, cos_incidence)
        return self.energy_law(energy, 1.0) * self.angular_factor(cosine)


def _emission_rules() -> dict:
    """The SymPy rule of `potential_emission_yield` (for the tests)."""
    import sympy

    i, w = sympy.symbols("ionization_energy work_function", positive=True)
    rule = sympy.Float("0.032") * (sympy.Float("0.78") * i - 2 * w)
    return {
        "gamma": Rule(
            rule,
            ranges={"ionization_energy": (15.0, 25.0), "work_function": (3.0, 5.0)},
        )
    }


@method(
    equations={
        "gamma": r"\gamma = 0.032\,(0.78\, E_\mathrm{iz} - 2W) \quad (0.78\,E_\mathrm{iz} > 2W), \qquad 0 \text{ otherwise}",
    },
    assumptions=(
        r"potential emission only (no kinetic emission: ion energies below about 1 keV); clean metal surfaces",
        r"$E_\mathrm{iz}$ the energy the neutralization releases: the first ionization energy for a singly charged ion, the second for a doubly charged one",
    ),
    references=(
        "[Baragiola et al., Surf. Sci. 90, 240 (1979)](https://doi.org/10.1016/0039-6028(79)90341-8)",
        "[Anders, Appl. Phys. Lett. 92, 201501 (2008)](https://doi.org/10.1063/1.2936307)",
    ),
    symbolic=_emission_rules,
)
def potential_emission_yield(
    ionization_energy: Array | float, work_function: Array | float
) -> np.ndarray:
    """Return the secondary electrons per ion by potential emission (Baragiola).

    ``gamma = 0.032 (0.78 E_iz - 2 W)`` where positive, else zero. For a singly
    charged metal ion on its own target ``0.78 E_iz < 2 W``: no emission; for argon
    or a doubly charged metal ion, a few tenths at most. A `ConstantYield` of it
    is the surface yield.

    Args:
        ionization_energy: ``E_iz`` in eV, the ionization energy of the incoming
            ion's last charge state.
        work_function: ``W`` in eV, the work function of the target.

    Returns:
        The yield.
    """
    gamma = 0.032 * (
        0.78 * np.asarray(ionization_energy, dtype=float)
        - 2.0 * np.asarray(work_function, dtype=float)
    )
    return np.maximum(gamma, 0.0)


#: Atomic number and standard atomic mass (u) of the projectiles and targets.
ATOMS: dict[str, tuple[int, float]] = {
    "Al": (13, 26.982),
    "Ar": (18, 39.948),
    "Ti": (22, 47.867),
    "Cr": (24, 51.996),
    "Cu": (29, 63.546),
}


@dataclass(frozen=True)
class SputterPair:
    """The data of one projectile on one target that are not the target's own.

    Attributes:
        yield_at_500: The yield at 500 eV, normal incidence, the anchor of the
            `BohdanskyYield`.
        f: Yamamura's angular exponent (`YamamuraAngularYield`).
        theta_opt: The angle of the largest yield in degrees.
        reflection: The coefficients of the particle reflection coefficient
            (`ReflectionYield`).
        reflected_energy: The coefficients of the energy reflection coefficient.
    """

    yield_at_500: float
    f: float
    theta_opt: float
    reflection: tuple[float, ...]
    reflected_energy: tuple[float, ...]


@dataclass(frozen=True)
class SputterTarget:
    """A target material: its atom, its surface and the fits of its yields.

    Attributes:
        symbol: The chemical symbol (a key of `ATOMS`).
        surface_binding_energy: ``U_s`` in eV (the sublimation energy).
        work_function: ``W`` in eV (`potential_emission_yield`).
        q: Yamamura and Tawara's ``Q``.
        w: Yamamura and Tawara's ``W``.
        s: Yamamura and Tawara's exponent ``s``.
        pairs: The `SputterPair` of each projectile (by symbol).
    """

    symbol: str
    surface_binding_energy: float
    work_function: float
    q: float
    w: float
    s: float
    pairs: Mapping[str, SputterPair]

    @property
    def z(self) -> int:
        """Return the atomic number."""
        return ATOMS[self.symbol][0]

    @property
    def mass_u(self) -> float:
        """Return the atomic mass in u."""
        return ATOMS[self.symbol][1]


def _shape(scale: float) -> tuple[float, ...]:
    """Return PLACEHOLDER reflection coefficients of the value ``scale`` at low energy."""
    return (scale, 5.0, 3.0, 0.5, 10.0, 1.5)


#: Target materials of magnetron sputtering.
#:
#: Checked: the atomic numbers and masses (`ATOMS`), the surface binding energies
#: (the sublimation energies of Kittel's table of cohesive energies) and the work
#: functions (polycrystalline, CRC Handbook).
#:
#: PLACEHOLDERS, not checked against a source: Yamamura and Tawara's ``Q``, ``W`` and
#: ``s`` (as remembered from their table; they give Ar+ yields at 500 eV within about
#: 20 % of the measured ones); the anchors of the Bohdansky yields at 500 eV (Ar+: as
#: remembered from Laegreid and Wehner 1961 and Matsunami et al. 1984; the
#: self-sputter yields guessed of the same order); Yamamura's angular ``f`` and
#: ``theta_opt`` of every pair (guessed of the typical size); the reflection
#: coefficients of every pair (one guessed shape in the reduced energy, scaled to a
#: guessed low-energy value that grows with the mass ratio). Replace by Yamamura and
#: Tawara's table (At. Data Nucl. Data Tables 62, 149, 1996), Eckstein's fits (Topics
#: Appl. Phys. 110, 2007) or SDTrimSP runs.
SPUTTER_TARGETS: dict[str, SputterTarget] = {
    "Cu": SputterTarget(
        "Cu",
        3.49,
        4.65,
        q=1.30,
        w=2.14,
        s=2.5,
        pairs={
            "Ar": SputterPair(2.0, 1.8, 65.0, _shape(0.12), _shape(0.035)),
            "Cu": SputterPair(2.2, 1.6, 60.0, _shape(0.04), _shape(0.01)),
        },
    ),
    "Ti": SputterTarget(
        "Ti",
        4.85,
        4.33,
        q=0.54,
        w=2.57,
        s=2.5,
        pairs={
            "Ar": SputterPair(0.51, 1.8, 65.0, _shape(0.06), _shape(0.015)),
            "Ti": SputterPair(0.45, 1.6, 60.0, _shape(0.04), _shape(0.01)),
        },
    ),
    "Cr": SputterTarget(
        "Cr",
        4.10,
        4.5,
        q=1.23,
        w=1.97,
        s=2.5,
        pairs={
            "Ar": SputterPair(1.18, 1.8, 65.0, _shape(0.08), _shape(0.025)),
            "Cr": SputterPair(1.1, 1.6, 60.0, _shape(0.04), _shape(0.01)),
        },
    ),
    "Al": SputterTarget(
        "Al",
        3.39,
        4.28,
        q=1.09,
        w=2.17,
        s=2.5,
        pairs={
            "Ar": SputterPair(1.05, 1.8, 65.0, _shape(0.01), _shape(0.002)),
            "Al": SputterPair(0.9, 1.6, 60.0, _shape(0.04), _shape(0.01)),
        },
    ),
}


def _pair(projectile: str, target: str) -> tuple[SputterTarget, SputterPair]:
    """Return the target and the pair data of ``projectile`` on ``target``."""
    if target not in SPUTTER_TARGETS:
        raise KeyError(
            f"no sputter data for target {target!r}: {sorted(SPUTTER_TARGETS)}"
        )
    material = SPUTTER_TARGETS[target]
    if projectile not in material.pairs:
        raise KeyError(
            f"no sputter data for {projectile!r} on {target!r}: {sorted(material.pairs)}"
        )
    return material, material.pairs[projectile]


def sputter_yield(
    projectile: str,
    target: str,
    law: str = "yamamura_tawara",
    angular: bool = True,
) -> SurfaceYield:
    """Return the sputter yield of a projectile on a target of `SPUTTER_TARGETS`.

    The data are PLACEHOLDERS (see `SPUTTER_TARGETS`).

    Args:
        projectile: The symbol of the projectile atom (a key of `ATOMS`): ``"Ar"``
            for Ar+ and fast Ar, ``"Cu"`` for Cu+ on copper.
        target: The symbol of the target (a key of `SPUTTER_TARGETS`).
        law: The energy law: ``"yamamura_tawara"`` or ``"bohdansky"``.
        angular: Multiply by Yamamura's angular dependence (`YamamuraAngularYield`)
            with the pair's ``f`` and ``theta_opt``.

    Returns:
        The yield, a function of the energy (eV) and the incidence cosine.
    """
    material, pair = _pair(projectile, target)
    z1, m1 = ATOMS[projectile]
    atoms = (z1, m1, material.z, material.mass_u, material.surface_binding_energy)
    energy_law: SurfaceYield
    if law == "yamamura_tawara":
        energy_law = YamamuraTawaraYield(*atoms, material.q, material.w, material.s)
    elif law == "bohdansky":
        energy_law = BohdanskyYield.anchored(*atoms, 500.0, pair.yield_at_500)
    else:
        raise ValueError(f"law must be 'yamamura_tawara' or 'bohdansky', got {law!r}")
    if not angular:
        return energy_law
    return YamamuraAngularYield(energy_law, pair.f, pair.theta_opt)


def _reflection_fit(epsilon: np.ndarray, c: tuple[float, ...]) -> np.ndarray:
    """Return ``c1 ln(c2 eps + e) / (1 + c3 eps^c4 + c5 eps^c6)``."""
    eps = np.maximum(epsilon, 0.0)
    return (
        c[0]
        * np.log(c[1] * eps + np.e)
        / (1.0 + c[2] * eps ** c[3] + c[4] * eps ** c[5])
    )


@method(
    equations={
        "particle": r"R_N(\varepsilon) = \frac{a_1 \ln(a_2\varepsilon + e)}{1 + a_3\varepsilon^{a_4} + a_5\varepsilon^{a_6}}",
        "energy": r"R_E(\varepsilon) = \frac{b_1 \ln(b_2\varepsilon + e)}{1 + b_3\varepsilon^{b_4} + b_5\varepsilon^{b_6}}, \qquad \frac{\langle E_r\rangle}{E} = \frac{R_E}{R_N}",
    },
    assumptions=(
        r"$\varepsilon$ Lindhard's reduced energy (`reduced_energy`); normal incidence (the reflection grows at oblique incidence, not modelled)",
        r"the coefficients $a_i$, $b_i$ depend on the projectile–target pair through the mass ratio; those of `SPUTTER_TARGETS` are PLACEHOLDERS",
    ),
    references=(
        "Ito et al., report IPPJ-AM-41, Institute of Plasma Physics, Nagoya University (1985)",
        "[Thomas, Janev and Smith, Nucl. Instrum. Methods B 69, 427 (1992)](https://doi.org/10.1016/0168-583X(92)95302-U)",
    ),
)
@dataclass(frozen=True)
class ReflectionYield:
    """The particle reflection coefficient of a projectile on a target.

    The yield of a reflection process: the fraction ``R_N`` of the projectiles that
    leave the surface again, as fast neutrals, as a function of the incident energy;
    `mean_energy_fraction` gives the mean energy they keep. Both follow the fitted
    form of Ito et al., in the reduced energy.

    Attributes:
        projectile_z: The atomic number of the projectile.
        projectile_mass_u: The projectile mass in u.
        target_z: The atomic number of the target.
        target_mass_u: The target mass in u.
        particle: The six coefficients ``a_i`` of ``R_N``.
        energy: The six coefficients ``b_i`` of the energy reflection ``R_E``.
    """

    projectile_z: int
    projectile_mass_u: float
    target_z: int
    target_mass_u: float
    particle: tuple[float, ...]
    energy: tuple[float, ...]

    def __post_init__(self) -> None:
        """Check the coefficients."""
        for name in ("particle", "energy"):
            values = tuple(float(c) for c in getattr(self, name))
            if len(values) != 6 or values[0] < 0.0:
                raise ValueError(f"{name} needs six coefficients, the first >= 0")
            object.__setattr__(self, name, values)

    def to_dict(self) -> dict:
        """Return the configuration-file form."""
        out = {"model": "reflection", **asdict(self)}
        out["particle"], out["energy"] = list(self.particle), list(self.energy)
        return out

    def _epsilon(self, energy: np.ndarray) -> np.ndarray:
        """Return the reduced energy of ``energy`` (eV)."""
        return reduced_energy(
            energy,
            self.projectile_z,
            self.projectile_mass_u,
            self.target_z,
            self.target_mass_u,
        )

    def energy_coefficient(self, energy: Array | float) -> np.ndarray:
        """Return the energy reflection coefficient ``R_E`` at ``energy`` (eV)."""
        energy = np.asarray(energy, dtype=float)
        return _reflection_fit(self._epsilon(energy), self.energy)

    def mean_energy_fraction(self, energy: Array | float) -> np.ndarray:
        """Return ``R_E / R_N``, the mean energy of a reflected particle over ``E``."""
        particle = self(energy)
        ratio = self.energy_coefficient(energy) / np.where(particle > 0, particle, 1.0)
        return np.where(particle > 0.0, ratio, 0.0)

    def __call__(
        self, energy: Array | float, cos_incidence: Array | float = 1.0
    ) -> np.ndarray:
        """Return the particle reflection coefficient ``R_N`` at ``energy`` (eV)."""
        energy, _ = _energies(energy, cos_incidence)
        return _reflection_fit(self._epsilon(energy), self.particle)


def reflection_yield(projectile: str, target: str) -> ReflectionYield:
    """Return the `ReflectionYield` of a projectile on a target of `SPUTTER_TARGETS`.

    The coefficients are PLACEHOLDERS (see `SPUTTER_TARGETS`).

    Args:
        projectile: The symbol of the projectile atom (a key of `ATOMS`).
        target: The symbol of the target (a key of `SPUTTER_TARGETS`).

    Returns:
        The reflection coefficient.
    """
    material, pair = _pair(projectile, target)
    z1, m1 = ATOMS[projectile]
    return ReflectionYield(
        z1, m1, material.z, material.mass_u, pair.reflection, pair.reflected_energy
    )


_MODELS: dict[str, Callable[..., SurfaceYield]] = {
    "constant": ConstantYield,
    "table": TabulatedYield,
    "vaughan": VaughanYield,
    "power_law": PowerLawYield,
    "bohdansky": BohdanskyYield,
    "yamamura_tawara": YamamuraTawaraYield,
    "yamamura_angle": YamamuraAngularYield,
    "sputter": sputter_yield,
    "reflection": ReflectionYield,
}


def surface_yield(entry: float | Mapping[str, Any] | SurfaceYield) -> SurfaceYield:
    """Return the yield of a configuration-file entry.

    Args:
        entry: A number (a `ConstantYield`), a mapping with ``model``
            (``"constant"``, ``"table"``, ``"vaughan"``, ``"power_law"``,
            ``"bohdansky"``, ``"yamamura_tawara"``, ``"yamamura_angle"``,
            ``"reflection"``) and the
            settings of that class, ``model: "sputter"`` with the arguments of
            `sputter_yield`, or a yield, which is returned as it is.

    Returns:
        The yield.
    """
    if isinstance(entry, (int, float)) and not isinstance(entry, bool):
        return ConstantYield(float(entry))
    if not isinstance(entry, Mapping):
        if callable(entry):
            return entry
        raise TypeError(f"cannot make a surface yield of {entry!r}")
    params = dict(entry)
    model = str(params.pop("model", "constant")).lower()
    if model not in _MODELS:
        raise ValueError(f"yield model must be one of {sorted(_MODELS)}, got {model!r}")
    return _MODELS[model](**params)
