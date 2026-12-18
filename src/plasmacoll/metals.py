"""Collisions of sputtered metal atoms and ions: the Lotz ionization and a full set.

Cross-section sets for metals are scarce: LXCat has e + Cu in the SIGLO
database (digitized from Tkachev, Fedenev and Yakovlenko, Laser Phys. 17, 775
(2007)), which `plasmacoll.cross_sections.read_lxcat` reads like any
other set, and nothing for Ti. Where there is no set, the empirical formula of
W. Lotz, Z. Phys. 206, 205 (1967) and Z. Phys. 216, 241 (1968) gives the
ionization cross section as a sum over the subshells ``i`` of the target::

    sigma(E) = sum_i a_i q_i ln(E/P_i) / (E P_i) [1 - b_i exp(-c_i (E/P_i - 1))]

for ``E >= P_i``, with ``q_i`` electrons of binding energy ``P_i`` (eV). With
``b_i = c_i = 0`` and ``a_i = 4.5e-14 cm^2 eV^2`` it is Lotz's simplified
formula, which needs only the binding energies.

`metal_ionization_cross_section` applies the simplified formula to the
outermost subshell of Cu, Ti and their singly charged ions, at the ionization
energy of the NIST Atomic Spectra Database. That leaves out the deeper
subshells (the 3d electrons of Cu, the 3d and 3p electrons of Ti), which add to
the cross section above their own binding energies: it is a lower estimate,
and `lotz_cross_section` takes any subshells for which binding energies
are at hand.

`metal_collision_set` gives the rest of what a magnetron model needs of the
metal, as processes of `plasmacoll.mcc.MonteCarloCollisions` keyed by the
incident species: electron momentum transfer and lumped excitation of the atom
(`drawin_cross_section`), the ionization of the atom and the ion (Lotz), the
thermalization of the sputtered atoms in the gas (variable hard spheres,
`vhs_cross_section`), Penning ionization by argon metastables, the charge
transfer ``Ar+ + M -> Ar + M+`` and the resonant charge exchange of ``M+`` in
its own vapour. Copper and titanium so far: a metal is one entry of
`METAL_COLLISION_DATA`, whose numbers are PLACEHOLDERS except the masses and
ionization energies.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from methodcard import Rule, method
from plasma_params.units import convert_units, to_unit, unit_field

from plasmacoll._types import Array
from plasmacoll.constants import ATOMIC_MASS, BOLTZMANN, ELEMENTARY_CHARGE
from plasmacoll.cross_sections import CrossSection
from plasmacoll.process import CollisionProcess

__all__ = [
    "ARGON_VHS",
    "LOTZ_CONSTANT",
    "METAL_COLLISION_DATA",
    "METAL_MASSES",
    "METAL_OUTER_SUBSHELLS",
    "VHS_REFERENCE_TEMPERATURE",
    "LotzSubshell",
    "MetalCollisionData",
    "drawin_cross_section",
    "lotz_cross_section",
    "lotz_table",
    "metal_charge_transfer_cross_section",
    "metal_collision_set",
    "metal_elastic_cross_section",
    "metal_excitation_cross_section",
    "metal_gas_elastic_cross_section",
    "metal_ionization_cross_section",
    "penning_cross_section",
    "penning_rate_coefficient",
    "resonant_charge_exchange_cross_section",
    "vhs_cross_section",
]

#: The mass of an argon atom in u.
_ARGON_MASS_U = 39.948

#: Lotz's ``a = 4.5e-14 cm^2 eV^2`` of the simplified formula, in m^2 eV^2.
LOTZ_CONSTANT = 4.5e-18

#: Atomic masses in kg (standard atomic weights in u).
METAL_MASSES = {
    "Cu": 63.546 * ATOMIC_MASS,
    "Ti": 47.867 * ATOMIC_MASS,
}

#: ``(element, charge) -> (subshell, electrons, ionization energy in eV)`` of the
#: ground configurations and ionization energies of the NIST Atomic Spectra
#: Database: Cu I 3d10 4s, Cu II 3d10, Ti I 3d2 4s2, Ti II 3d2 4s.
METAL_OUTER_SUBSHELLS: dict[tuple[str, int], tuple[str, int, float]] = {
    ("Cu", 0): ("4s", 1, 7.726380),
    ("Cu", 1): ("3d", 10, 20.29239),
    ("Ti", 0): ("4s", 2, 6.828120),
    ("Ti", 1): ("4s", 1, 13.5755),
}


@dataclass(frozen=True)
class LotzSubshell:
    """One subshell of the Lotz formula.

    ``binding_energy`` and ``a`` take astropy Quantities, strings or plain
    numbers in the units below.

    Attributes:
        binding_energy: ``P_i`` in eV, the threshold of the subshell.
        electrons: ``q_i``, the number of electrons in the subshell.
        a: ``a_i`` in m^2 eV^2 (Lotz's ``4.5e-14 cm^2 eV^2`` by default).
        b: ``b_i``, the near-threshold reduction; 0 in the simplified formula.
        c: ``c_i``, its energy scale; 0 in the simplified formula.
    """

    binding_energy: float
    electrons: float
    a: float = unit_field("m^2 eV^2", LOTZ_CONSTANT)
    b: float = 0.0
    c: float = 0.0

    def __post_init__(self) -> None:
        """Convert the quantities and validate the parameters."""
        convert_units(self)
        energy = to_unit(self.binding_energy, "eV", "binding_energy")
        object.__setattr__(self, "binding_energy", energy)
        if self.binding_energy <= 0.0:
            raise ValueError("binding_energy must be > 0")
        if self.electrons <= 0.0:
            raise ValueError("electrons must be > 0")
        if self.a < 0.0 or not 0.0 <= self.b <= 1.0 or self.c < 0.0:
            raise ValueError("need a >= 0, 0 <= b <= 1 and c >= 0")


def _lotz_rules() -> dict:
    """The SymPy rule of `lotz_cross_section` for one subshell (for the tests)."""
    import sympy

    e, p, q, b, c = sympy.symbols("energy binding_energy electrons b c", positive=True)
    rule = sympy.Float(LOTZ_CONSTANT) * q * sympy.log(e / p) / (e * p)
    rule *= 1 - b * sympy.exp(-c * (e / p - 1))
    return {
        "lotz": Rule(
            rule,
            implementation=lambda energy, binding_energy, electrons, b, c: (
                lotz_cross_section(
                    energy, [LotzSubshell(binding_energy, electrons, b=b, c=c)]
                )[0]
            ),
            ranges={
                "energy": (20.0, 1.0e3),
                "binding_energy": (5.0, 15.0),
                "electrons": (1.0, 4.0),
                "b": (0.0, 1.0),
                "c": (0.0, 2.0),
            },
        )
    }


@method(
    equations={
        "lotz": r"\sigma(E) = \sum_i a_i q_i\,\frac{\ln(E/P_i)}{E P_i}\Big[1 - b_i\,e^{-c_i(E/P_i - 1)}\Big], \qquad E \ge P_i",
    },
    assumptions=(
        r"$q_i$ electrons of binding energy $P_i$ (eV) per subshell; $E$ in eV, $\sigma$ in m$^2$",
        r"simplified: $b_i = c_i = 0$, $a_i = 4.5\cdot10^{-14}$ cm$^2$ eV$^2$",
    ),
    references=(
        "[Lotz, Z. Phys. 206, 205 (1967)](https://doi.org/10.1007/BF01325928)",
        "[Lotz, Z. Phys. 216, 241 (1968)](https://doi.org/10.1007/BF01392963)",
    ),
    symbolic=lambda: _lotz_rules(),
)
def lotz_cross_section(
    energy: Array | float, subshells: Sequence[LotzSubshell]
) -> np.ndarray:
    """Return the Lotz ionization cross section in m^2 at ``energy`` (eV).

    Args:
        energy: Electron energies in eV.
        subshells: The subshells of the target.
    """
    energy = np.atleast_1d(np.asarray(energy, dtype=float))
    sigma = np.zeros_like(energy)
    for shell in subshells:
        ratio = energy / shell.binding_energy
        above = ratio >= 1.0
        r = ratio[above]
        sigma[above] += (
            shell.a
            * shell.electrons
            * np.log(r)
            / (energy[above] * shell.binding_energy)
            * (1.0 - shell.b * np.exp(-shell.c * (r - 1.0)))
        )
    return sigma


def lotz_table(
    subshells: Sequence[LotzSubshell],
    max_energy: float = 1.0e4,
    num: int = 400,
    label: str = "",
) -> CrossSection:
    """Tabulate `lotz_cross_section` from the lowest binding energy up.

    The table has ``num`` logarithmically spaced points from the threshold to
    ``max_energy`` (eV), plus a point at every other binding energy; the
    threshold of the table is the lowest binding energy.

    Args:
        subshells: The subshells of the target.
        max_energy: Last table energy in eV (or a Quantity).
        num: Number of logarithmically spaced points.
        label: A name for plots and messages.
    """
    max_energy = to_unit(max_energy, "eV", "max_energy")
    if not subshells:
        raise ValueError("subshells must not be empty")
    threshold = min(shell.binding_energy for shell in subshells)
    if max_energy <= threshold:
        raise ValueError("max_energy must exceed the lowest binding energy")
    energy = np.unique(
        np.concatenate(
            [
                np.geomspace(threshold, max_energy, num),
                [s.binding_energy for s in subshells if s.binding_energy < max_energy],
            ]
        )
    )
    return CrossSection.from_function(
        lambda e: lotz_cross_section(e, subshells),
        energy,
        threshold=threshold,
        label=label or "Lotz ionization",
    )


@method(
    equations={
        "simplified": r"\sigma(E) = a\,q\,\frac{\ln(E/P)}{E P}, \qquad a = 4.5\cdot10^{-14}\ \mathrm{cm^2\,eV^2}",
        "peak": r"E_\mathrm{peak} = e_\mathrm{Euler}\,P, \qquad \sigma_{\max} = \frac{a\,q}{e_\mathrm{Euler} P^2}",
    },
    assumptions=(
        r"the outermost subshell only (Cu 4s$^1$, Cu$^+$ 3d$^{10}$, Ti 4s$^2$, Ti$^+$ 4s$^1$) at the NIST ionization energies: a lower estimate, the deeper subshells left out",
        r"400 logarithmic points from $P$ to 10 keV, the last value beyond",
    ),
    references=(
        "[Lotz, Z. Phys. 206, 205 (1967)](https://doi.org/10.1007/BF01325928)",
        "[Lotz, Z. Phys. 216, 241 (1968)](https://doi.org/10.1007/BF01392963)",
        "NIST Atomic Spectra Database (ionization energies)",
    ),
    components=("plasmacoll.metals.lotz_cross_section",),
)
def metal_ionization_cross_section(
    element: str,
    charge: int = 0,
    max_energy: float = 1.0e4,
    num: int = 400,
) -> CrossSection:
    """Return the simplified Lotz cross section of the outermost subshell of a metal.

    The ionization ``M^(charge)+ + e -> M^(charge+1)+ + 2e`` of the elements
    and charges in `METAL_OUTER_SUBSHELLS`, a lower estimate (see the
    module docstring).

    Args:
        element: ``"Cu"`` or ``"Ti"``.
        charge: 0 for the atom, 1 for the singly charged ion.
        max_energy: Last table energy in eV (or a Quantity).
        num: Number of table points.

    Raises:
        KeyError: If the element and charge are not in the table.
    """
    key = (element, charge)
    if key not in METAL_OUTER_SUBSHELLS:
        raise KeyError(
            f"No outer subshell for {element} with charge {charge}; "
            f"known: {sorted(METAL_OUTER_SUBSHELLS)}"
        )
    subshell, electrons, energy = METAL_OUTER_SUBSHELLS[key]
    name = element + ("+" * charge)
    return lotz_table(
        [LotzSubshell(energy, electrons)],
        max_energy=max_energy,
        num=num,
        label=f"e + {name} ionization (Lotz, {subshell}^{electrons})",
    )


#: Bohr radius in m and the Rydberg energy in eV (CODATA 2018).
_BOHR = 5.29177210903e-11
_RYDBERG = 13.605693122994


@dataclass(frozen=True)
class MetalCollisionData:
    """The parameters of the collision set of one metal (`metal_collision_set`).

    Attributes:
        symbol: The chemical symbol.
        mass_u: The atomic mass in u.
        excitation_energy: The lumped excitation level in eV.
        oscillator_strength: Its absorption oscillator strength (`drawin_cross_section`).
        elastic: ``(sigma_0, E_0)`` of the electron momentum transfer
            ``sigma_0 / (1 + E / E_0)``, in m^2 and eV.
        diameter: The VHS diameter of the atom in m, at `VHS_REFERENCE_TEMPERATURE`.
        omega: The VHS viscosity exponent (0.5 for hard spheres).
        penning: The Penning ionization cross section by Ar metastables in m^2.
        charge_exchange: The cross section of ``Ar+ + M -> Ar + M+`` in m^2.
        resonant: ``(a, b)`` of the resonant charge exchange ``M+ + M``,
            ``sqrt(sigma) = a - b ln(E / 1 eV)`` (Rapp and Francis' form), in m.
    """

    symbol: str
    mass_u: float
    excitation_energy: float
    oscillator_strength: float
    elastic: tuple[float, float]
    diameter: float
    omega: float
    penning: float
    charge_exchange: float
    resonant: tuple[float, float]


#: The reference temperature in K of the VHS diameters.
VHS_REFERENCE_TEMPERATURE = 273.0

#: ``(diameter in m, omega)`` of argon's VHS model (Bird 1994, Table A1, as
#: remembered: PLACEHOLDER until checked).
ARGON_VHS = (4.17e-10, 0.81)

#: The collision data of the metals.
#:
#: Checked: the masses (standard atomic weights); the ionization energies are those
#: of `METAL_OUTER_SUBSHELLS` (NIST).
#:
#: PLACEHOLDERS, not checked against a source: the lumped excitation level of Cu
#: (the 4p resonance levels near 3.8 eV, with the summed oscillator strength of the
#: 324.8 and 327.4 nm lines as remembered); the electron momentum transfer (a guessed
#: shape of the size of the SIGLO set); the VHS diameter and exponent of Cu (guessed
#: from the atomic radius); the Penning cross section (of the size of the measured
#: rate coefficients of a few 1e-10 cm^3/s); the cross section of Ar+ + Cu charge
#: transfer and the resonant Cu+ + Cu charge exchange (guessed sizes). Replace by the
#: LXCat SIGLO e + Cu set (`plasmacoll.cross_sections.read_lxcat`), measured Penning
#: rates and charge-transfer data.
#:
#: Ti, all PLACEHOLDERS but the mass: the lumped excitation at the 3d2 4s4p resonance
#: levels near 3.4 eV (the 364-365 nm lines) with a guessed summed oscillator strength;
#: the electron momentum transfer and the Penning and charge-transfer cross sections of
#: Cu's size; the VHS diameter Cu's scaled by the atomic radii (147 pm against 128 pm);
#: the resonant Ti+ + Ti charge exchange a little larger than Cu's (lower ionization
#: energy). Enough for a titanium-like target in a model (its sputter and self-sputter
#: yields are in `plasmacoll.surfaces`), not for a titanium result.
METAL_COLLISION_DATA: dict[str, MetalCollisionData] = {
    "Cu": MetalCollisionData(
        symbol="Cu",
        mass_u=63.546,
        excitation_energy=3.8,
        oscillator_strength=0.65,
        elastic=(5.0e-19, 5.0),
        diameter=3.0e-10,
        omega=0.75,
        penning=8.0e-19,
        charge_exchange=5.0e-20,
        resonant=(7.75e-10, 3.3e-11),
    ),
    "Ti": MetalCollisionData(
        symbol="Ti",
        mass_u=47.867,
        excitation_energy=3.4,
        oscillator_strength=0.5,
        elastic=(5.0e-19, 5.0),
        diameter=3.4e-10,
        omega=0.75,
        penning=8.0e-19,
        charge_exchange=5.0e-20,
        resonant=(8.5e-10, 3.6e-11),
    ),
}


def _metal(element: str) -> MetalCollisionData:
    """Return the collision data of ``element``."""
    if element not in METAL_COLLISION_DATA:
        raise KeyError(
            f"no collision data for {element!r}; known: {sorted(METAL_COLLISION_DATA)}"
        )
    return METAL_COLLISION_DATA[element]


def _drawin_rules() -> dict:
    """The SymPy rule of `drawin_cross_section` (for the tests)."""
    import sympy

    e, ex, f = sympy.symbols(
        "energy excitation_energy oscillator_strength", positive=True
    )
    u = e / ex
    rule = (
        4
        * sympy.pi
        * sympy.Float(_BOHR) ** 2
        * (sympy.Float(_RYDBERG) / ex) ** 2
        * f
        * (u - 1)
        / u**2
        * sympy.log(sympy.Rational(5, 4) * u)
    )
    return {
        "drawin": Rule(
            rule,
            implementation=lambda energy, excitation_energy, oscillator_strength: (
                drawin_cross_section(energy, excitation_energy, oscillator_strength)[0]
            ),
            ranges={
                "energy": (12.0, 500.0),
                "excitation_energy": (2.0, 10.0),
                "oscillator_strength": (0.1, 1.0),
            },
        )
    }


@method(
    equations={
        "drawin": r"\sigma(E) = 4\pi a_0^2 \Big(\frac{\mathrm{Ry}}{E_x}\Big)^2 f\,\alpha\,\frac{u - 1}{u^2}\ln(1.25\,\beta u), \qquad u = \frac{E}{E_x} \ge 1",
    },
    assumptions=(
        r"an optically allowed transition of energy $E_x$ (eV) and absorption oscillator strength $f$; $\alpha = \beta = 1$ by default",
        r"good to a factor of about two for resonance transitions of atoms; a lumped level stands for several",
    ),
    references=(
        "Drawin, report EUR-CEA-FC 383, Fontenay-aux-Roses (1967)",
        "[Lieberman and Lichtenberg, Principles of Plasma Discharges and Materials Processing, 2nd ed. (2005)](https://doi.org/10.1002/0471724254)",
    ),
    symbolic=lambda: _drawin_rules(),
)
def drawin_cross_section(
    energy: Array | float,
    excitation_energy: float,
    oscillator_strength: float,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> np.ndarray:
    """Return Drawin's electron-impact excitation cross section in m^2.

    Args:
        energy: Electron energies in eV.
        excitation_energy: The excitation energy ``E_x`` in eV.
        oscillator_strength: The absorption oscillator strength ``f``.
        alpha: Drawin's ``alpha``.
        beta: Drawin's ``beta``.

    Returns:
        The cross section, zero below ``E_x``.
    """
    energy = np.atleast_1d(np.asarray(energy, dtype=float))
    u = np.maximum(energy / excitation_energy, 1.0)
    sigma = (
        4.0
        * np.pi
        * _BOHR**2
        * (_RYDBERG / excitation_energy) ** 2
        * oscillator_strength
        * alpha
        * (u - 1.0)
        / u**2
        * np.log(1.25 * beta * u)
    )
    return np.where(energy >= excitation_energy, np.maximum(sigma, 0.0), 0.0)


def _vhs_rules() -> dict:
    """The SymPy rule of `vhs_cross_section` (for the tests)."""
    import sympy

    e, d, w = sympy.symbols("energy diameter omega", positive=True)
    kt = sympy.Float(BOLTZMANN * VHS_REFERENCE_TEMPERATURE / ELEMENTARY_CHARGE)
    rule = (
        sympy.pi
        * d**2
        * (kt / e) ** (w - sympy.Rational(1, 2))
        / sympy.gamma(sympy.Rational(5, 2) - w)
    )
    return {
        "vhs": Rule(
            rule,
            implementation=lambda energy, diameter, omega: vhs_cross_section(
                energy, diameter, omega
            )[0],
            ranges={
                "energy": (0.01, 50.0),
                "diameter": (2e-10, 5e-10),
                "omega": (0.5, 1.0),
            },
        )
    }


@method(
    equations={
        "vhs": r"\sigma(E) = \pi d^2\,\frac{(kT_\mathrm{ref}/E)^{\omega - 1/2}}{\Gamma(5/2 - \omega)}, \qquad E = \tfrac12\mu g^2",
        "mixture": r"d = \tfrac12(d_1 + d_2), \qquad \omega = \tfrac12(\omega_1 + \omega_2)",
    },
    assumptions=(
        r"Bird's variable hard sphere: isotropic scattering in the centre-of-mass frame, the total cross section falling with the relative speed so that the viscosity goes as $T^\omega$; $\omega = 1/2$ is a hard sphere",
        r"$d$ the diameter at $T_\mathrm{ref}$ (273 K); a pair of species takes the mean diameter and exponent",
    ),
    references=(
        "Bird, Molecular Gas Dynamics and the Direct Simulation of Gas Flows (Oxford, 1994)",
    ),
    symbolic=lambda: _vhs_rules(),
)
def vhs_cross_section(
    energy: Array | float,
    diameter: float,
    omega: float,
    reference_temperature: float = VHS_REFERENCE_TEMPERATURE,
) -> np.ndarray:
    """Return the variable-hard-sphere cross section in m^2.

    Args:
        energy: Centre-of-mass energies in eV.
        diameter: The VHS diameter in m at ``reference_temperature``.
        omega: The viscosity exponent (0.5: hard spheres).
        reference_temperature: ``T_ref`` in K.

    Returns:
        The total (= momentum-transfer, isotropic) cross section.
    """
    energy = np.maximum(np.atleast_1d(np.asarray(energy, dtype=float)), 1e-300)
    kt = BOLTZMANN * reference_temperature / ELEMENTARY_CHARGE
    return (
        np.pi * diameter**2 * (kt / energy) ** (omega - 0.5) / math.gamma(2.5 - omega)
    )


def _grid(start: float, num: int = 200) -> np.ndarray:
    """Return logarithmic table energies from ``start`` to 10 keV."""
    return np.geomspace(start, 1.0e4, num)


def metal_excitation_cross_section(element: str = "Cu") -> CrossSection:
    """Return the lumped electron-impact excitation of a metal atom (Drawin).

    PLACEHOLDER data (see `METAL_COLLISION_DATA`).

    Args:
        element: A key of `METAL_COLLISION_DATA`.

    Returns:
        The cross section, with the excitation energy as its threshold.
    """
    data = _metal(element)
    return CrossSection.from_function(
        lambda e: drawin_cross_section(
            e, data.excitation_energy, data.oscillator_strength
        ),
        _grid(data.excitation_energy),
        threshold=data.excitation_energy,
        label=f"e + {element} excitation (Drawin, placeholder)",
    )


def metal_elastic_cross_section(element: str = "Cu") -> CrossSection:
    """Return the electron momentum transfer of a metal atom.

    PLACEHOLDER: ``sigma_0 / (1 + E / E_0)`` (see `METAL_COLLISION_DATA`); the
    LXCat SIGLO set has a measured one for Cu.

    Args:
        element: A key of `METAL_COLLISION_DATA`.

    Returns:
        The cross section against the electron energy.
    """
    sigma, scale = _metal(element).elastic
    return CrossSection.from_function(
        lambda e: sigma / (1.0 + e / scale),
        np.concatenate([[0.0], _grid(1e-3)]),
        label=f"e + {element} momentum transfer (placeholder)",
    )


def metal_gas_elastic_cross_section(
    element: str = "Cu", gas: tuple[float, float] = ARGON_VHS
) -> CrossSection:
    """Return the VHS cross section of a metal atom in a gas (thermalization).

    Args:
        element: A key of `METAL_COLLISION_DATA`.
        gas: ``(diameter in m, omega)`` of the gas (`ARGON_VHS`).

    Returns:
        The cross section against the centre-of-mass energy (PLACEHOLDER data).
    """
    data = _metal(element)
    diameter = 0.5 * (data.diameter + gas[0])
    omega = 0.5 * (data.omega + gas[1])
    return CrossSection.from_function(
        lambda e: vhs_cross_section(e, diameter, omega),
        np.geomspace(1e-4, 1e4, 200),
        label=f"{element} + gas elastic (VHS, placeholder)",
    )


def penning_cross_section(element: str = "Cu") -> CrossSection:
    """Return the Penning ionization ``Ar* + M -> Ar + M+ + e`` (constant, PLACEHOLDER).

    Args:
        element: A key of `METAL_COLLISION_DATA`.

    Returns:
        The cross section against the centre-of-mass energy.
    """
    sigma = _metal(element).penning
    return CrossSection(
        energy=(1e-4, 1e4),
        sigma=(sigma, sigma),
        label=f"Ar* + {element} Penning (placeholder)",
    )


def penning_rate_coefficient(element: str = "Cu", temperature: float = 300.0) -> float:
    """Return the Penning rate coefficient ``sigma <g>`` in m^3/s of a thermal gas.

    ``<g> = sqrt(8 k T / (pi mu))`` the mean relative speed of argon and the metal
    at ``temperature`` (K), for a fluid or zero-dimensional model.

    Args:
        element: A key of `METAL_COLLISION_DATA`.
        temperature: The gas temperature in K.

    Returns:
        The rate coefficient (PLACEHOLDER data).
    """
    data = _metal(element)
    mu = data.mass_u * _ARGON_MASS_U / (data.mass_u + _ARGON_MASS_U) * ATOMIC_MASS
    speed = math.sqrt(8.0 * BOLTZMANN * temperature / (math.pi * mu))
    return data.penning * speed


def metal_charge_transfer_cross_section(element: str = "Cu") -> CrossSection:
    """Return the charge transfer ``Ar+ + M -> Ar + M+`` (constant, PLACEHOLDER).

    Args:
        element: A key of `METAL_COLLISION_DATA`.

    Returns:
        The cross section against the centre-of-mass energy.
    """
    sigma = _metal(element).charge_exchange
    return CrossSection(
        energy=(1e-4, 1e4),
        sigma=(sigma, sigma),
        label=f"Ar+ + {element} charge transfer (placeholder)",
    )


def resonant_charge_exchange_cross_section(element: str = "Cu") -> CrossSection:
    """Return the resonant charge exchange ``M+ + M`` (Rapp and Francis' form).

    ``sqrt(sigma) = a - b ln(E / 1 eV)``, zero where negative; PLACEHOLDER ``a``
    and ``b`` (see `METAL_COLLISION_DATA`).

    Args:
        element: A key of `METAL_COLLISION_DATA`.

    Returns:
        The cross section against the centre-of-mass energy.
    """
    a, b = _metal(element).resonant
    return CrossSection.from_function(
        lambda e: np.maximum(a - b * np.log(e), 0.0) ** 2,
        np.geomspace(1e-3, 1e4, 200),
        label=f"{element}+ + {element} resonant charge exchange (placeholder)",
    )


@method(
    equations={
        "set": r"e + \mathrm{M} \to e + \mathrm{M},\ e + \mathrm{M}^*,\ 2e + \mathrm{M^+}; \quad e + \mathrm{M^+} \to 2e + \mathrm{M^{2+}}; \quad \mathrm{M} + \mathrm{Ar} \to \mathrm{M} + \mathrm{Ar}; \quad \mathrm{Ar^*} + \mathrm{M} \to \mathrm{Ar} + \mathrm{M^+} + e; \quad \mathrm{Ar^+} + \mathrm{M} \to \mathrm{Ar} + \mathrm{M^+}; \quad \mathrm{M^+} + \mathrm{M} \to \mathrm{M} + \mathrm{M^+}",
    },
    assumptions=(
        r"electron processes against the electron energy (lab frame) with isotropic scattering; the heavy ones against the centre-of-mass energy",
        r"M + Ar elastic: VHS, isotropic in the centre-of-mass frame (`vhs_cross_section`)",
        r"Penning as `stripping` of the metal atom on an Ar* background: the atom becomes M$^+$ at its own velocity and the electron starts with it, without the excess energy $E^* - E_\mathrm{iz}$; the metastable is not consumed",
        r"Ar$^+$ + M as `charge_transfer` (the new M$^+$ at the atom's velocity, the energy defect not added); M$^+$ + M as `backscatter`",
        r"PLACEHOLDER data except the Lotz ionization (see `METAL_COLLISION_DATA`)",
    ),
    components=(
        "plasmacoll.metals.drawin_cross_section",
        "plasmacoll.metals.vhs_cross_section",
        "plasmacoll.metals.metal_ionization_cross_section",
        "plasmacoll.process.CollisionProcess",
    ),
)
def metal_collision_set(
    element: str = "Cu",
    *,
    electron: str = "e",
    gas: str = "Ar",
    gas_ion: str = "Ar+",
    metastable: str = "Ar*",
    gas_vhs: tuple[float, float] = ARGON_VHS,
    gas_neutral: str | None = None,
    background: str | None = None,
    ion_background: str | None = None,
    energy_sharing: str = "equal",
) -> dict[str, list[CollisionProcess]]:
    """Return the collision processes of a sputtered metal, by incident species.

    The keys are the incident species, as `plasmacoll.mcc.MonteCarloCollisions`
    takes them: the electrons on the metal atoms and ions, the metal atoms on the
    gas and its metastables, the gas ions and the metal ions on the metal atoms.
    Merge them with the gas's own processes (`plasmacoll.argon`). The metal
    species are named ``M``, ``M+`` and ``M2+`` (``"Cu"``, ``"Cu+"``, ``"Cu2+"``).

    Args:
        element: A key of `METAL_COLLISION_DATA` (and of `METAL_OUTER_SUBSHELLS`).
        electron: The electron species.
        gas: The background of the gas atoms.
        gas_ion: The species of the gas ions.
        metastable: The background of the gas metastables.
        gas_vhs: ``(diameter, omega)`` of the gas atoms.
        gas_neutral: A species for the fast gas atom of the charge transfer;
            dropped if None.
        background: The background of the metal atoms; ``element`` if None.
        ion_background: The background (or dynamic profile) of the metal ions
            for their ionization by electrons; ``M+`` if None.
        energy_sharing: The energy sharing of the electron-impact ionizations.

    Returns:
        ``{electron: [...], M: [...], M+: [...], gas_ion: [...]}``.
    """
    _metal(element)
    ion, double_ion = f"{element}+", f"{element}2+"
    atoms = background or element
    ions = ion_background or ion
    electron_processes = [
        CollisionProcess(
            "elastic",
            atoms,
            metal_elastic_cross_section(element),
            name=f"e_{element}_elastic",
            energy_frame="lab",
        ),
        CollisionProcess(
            "excitation",
            atoms,
            metal_excitation_cross_section(element),
            name=f"e_{element}_excitation",
            energy_frame="lab",
        ),
        CollisionProcess(
            "ionization",
            atoms,
            metal_ionization_cross_section(element),
            name=f"e_{element}_ionization",
            energy_frame="lab",
            products={"electron": electron, "ion": ion},
            energy_sharing=energy_sharing,
        ),
        CollisionProcess(
            "ionization",
            ions,
            metal_ionization_cross_section(element, 1),
            name=f"e_{ion}_ionization",
            energy_frame="lab",
            products={"electron": electron, "ion": double_ion},
            energy_sharing=energy_sharing,
        ),
    ]
    atom_processes = [
        CollisionProcess(
            "elastic",
            gas,
            metal_gas_elastic_cross_section(element, gas_vhs),
            name=f"{element}_{gas}_elastic",
        ),
        CollisionProcess(
            "stripping",
            metastable,
            penning_cross_section(element),
            name=f"{element}_penning",
            products={"projectile": ion, "electron": electron},
        ),
    ]
    ion_processes = [
        CollisionProcess(
            "backscatter",
            atoms,
            resonant_charge_exchange_cross_section(element),
            name=f"{ion}_{element}_charge_exchange",
        ),
    ]
    gas_ion_processes = [
        CollisionProcess(
            "charge_transfer",
            atoms,
            metal_charge_transfer_cross_section(element),
            name=f"{gas_ion}_{element}_charge_transfer",
            products={"ion": ion}
            if gas_neutral is None
            else {"ion": ion, "neutral": gas_neutral},
        ),
    ]
    return {
        electron: electron_processes,
        element: atom_processes,
        ion: ion_processes,
        gas_ion: gas_ion_processes,
    }
