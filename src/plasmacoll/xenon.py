"""Electrons and Xe+ ions in xenon, the gas of Hall thruster models.

Electron-xenon cross sections come from a set the user downloads from LXCat, e.g.
the Biagi database. LXCat does not allow third parties to redistribute its data,
so none is included here; `xenon_electron_processes` turns a downloaded file into
the processes of `plasmacoll.mcc.MonteCarloCollisions`, with double ionization
(``e + Xe -> 3e + Xe++``) if the set has it.

The Xe+ + Xe cross sections are two fits against the relative speed ``g``, as
J. J. Szabo quotes and uses them (Ph.D. thesis, MIT, 2001, Eqs. (2.90) and (2.93))::

    Q_cex = (15.1262 - 0.8821 ln g)^2 1e-20   m^2, g in m/s   (Rapp and Francis)
    Q_el  = 8.28072e-16 / g                   m^2, g in m/s

The first is the resonant charge exchange, the second the elastic scattering,
which has a constant rate coefficient ``Q_el g``. Szabo's comparison with the
calculation of Sakabe and Izawa differs by a factor of 1 to 2.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import numpy as np
from methodcard import Rule, method
from plasma_params.units import to_unit

from plasmacoll._rare_gas import (
    elastic_and_excitations,
    ion_processes,
    ionization_blocks,
    lxcat_blocks,
)
from plasmacoll._types import PathLikeStr
from plasmacoll.constants import ATOMIC_MASS, ELEMENTARY_CHARGE
from plasmacoll.cross_sections import CrossSection, LXCatProcess
from plasmacoll.process import CollisionProcess

__all__ = [
    "XENON_IONIZATION_ENERGIES",
    "XENON_IONS",
    "XENON_MASS",
    "XENON_OPAL_ENERGY",
    "xenon_electron_processes",
    "xenon_ion_charge_exchange",
    "xenon_ion_cross_sections",
    "xenon_ion_elastic",
    "xenon_ion_processes",
]

#: Mass of a xenon atom in kg (standard atomic weight 131.293 u).
XENON_MASS = 131.293 * ATOMIC_MASS
#: Ionization energies in eV of Xe and Xe+ (NIST Handbook of Basic Atomic
#: Spectroscopic Data); their sum is the threshold of double ionization.
XENON_IONIZATION_ENERGIES = (12.12984, 20.9750)
#: The parameter ``w`` in eV of Opal-Peterson-Beaty energy sharing in xenon, as
#: Szabo (2001), Eq. (3.169), takes it from Opal, Peterson and Beaty, J. Chem.
#: Phys. 55, 4100 (1971), who call the form a poor fit for xenon.
XENON_OPAL_ENERGY = 8.7
#: The ion species of the ionization blocks by charge.
XENON_IONS: Mapping[int, str | None] = {1: "Xe+", 2: "Xe++"}

_CEX_SLOPE = -0.8821
_CEX_OFFSET = 15.1262
_ELASTIC_RATE = 8.28072e-16  # m^3/s


def _speed(energy: np.ndarray) -> np.ndarray:
    """The relative speed (m/s) of Xe+ and Xe at centre-of-mass energies (eV)."""
    energy = np.asarray(energy, dtype=float)
    if np.any(energy <= 0.0):
        raise ValueError("the Xe+ + Xe fits need energies > 0")
    return np.sqrt(4.0 * energy * ELEMENTARY_CHARGE / XENON_MASS)


def _rule(kind: str) -> dict:
    """The SymPy rule of a fit (for the tests)."""
    import sympy

    e = sympy.symbols("energy", positive=True)
    f = sympy.Float
    g = sympy.sqrt(4 * e * f(ELEMENTARY_CHARGE) / f(XENON_MASS))
    if kind == "elastic":
        expression = f(_ELASTIC_RATE) / g
        function = xenon_ion_elastic
    else:
        expression = (f(_CEX_SLOPE) * sympy.log(g) + f(_CEX_OFFSET)) ** 2 * f(1.0e-20)
        function = xenon_ion_charge_exchange
    return {
        kind: Rule(
            expression,
            implementation=lambda energy: function(np.array([energy]))[0],
            ranges={"energy": (1.0e-3, 1.0e3)},
        )
    }


@method(
    equations={
        "charge_exchange": r"Q_\mathrm{cex} = (15.1262 - 0.8821 \ln g)^2 \cdot 10^{-20}\ \mathrm{m}^2, \qquad g = \sqrt{\frac{4 e E}{M_\mathrm{Xe}}}",
    },
    assumptions=(
        r"$E$ the centre-of-mass energy in eV, $> 0$; $g$ the relative speed in m/s, both atoms of the mass $M_\mathrm{Xe}$",
        r"the constants as Szabo quotes them; in use for 10 to 300 eV; within a factor of 1 to 2 of Sakabe and Izawa's calculation there",
    ),
    references=(
        "Szabo, Fully Kinetic Numerical Modeling of a Plasma Thruster, Ph.D. thesis, MIT (2001), eq. (2.90), after Rapp and Francis",
    ),
    symbolic=lambda: _rule("charge_exchange"),
)
def xenon_ion_charge_exchange(energy: np.ndarray) -> np.ndarray:
    """Return the resonant charge exchange cross section of Xe+ + Xe in m^2.

    Args:
        energy: Centre-of-mass energies in eV, > 0 (half the ion's energy if
            the atom is at rest).
    """
    return (_CEX_SLOPE * np.log(_speed(energy)) + _CEX_OFFSET) ** 2 * 1.0e-20


@method(
    equations={
        "elastic": r"Q_\mathrm{el} = \frac{8.28072 \cdot 10^{-16}\ \mathrm{m}^3/\mathrm{s}}{g}, \qquad g = \sqrt{\frac{4 e E}{M_\mathrm{Xe}}}",
    },
    assumptions=(
        r"$E$ the centre-of-mass energy in eV, $> 0$; $g$ the relative speed in m/s, both atoms of the mass $M_\mathrm{Xe}$",
        r"a constant rate coefficient $Q_\mathrm{el}\,g$",
    ),
    references=(
        "Szabo, Fully Kinetic Numerical Modeling of a Plasma Thruster, Ph.D. thesis, MIT (2001), eq. (2.93)",
    ),
    symbolic=lambda: _rule("elastic"),
)
def xenon_ion_elastic(energy: np.ndarray) -> np.ndarray:
    """Return the elastic scattering cross section of Xe+ + Xe in m^2.

    Args:
        energy: Centre-of-mass energies in eV, > 0 (half the ion's energy if
            the atom is at rest).
    """
    return _ELASTIC_RATE / _speed(energy)


def xenon_ion_cross_sections(
    min_energy: float = 1.0e-4, max_energy: float = 1.0e4, num: int = 401
) -> dict[str, CrossSection]:
    """Tabulate the Xe+ + Xe fits against the centre-of-mass energy.

    The tables have ``num`` logarithmically spaced points from ``min_energy``
    to ``max_energy`` (eV); below and above them the end values are used. The
    energies take astropy Quantities, strings such as ``"10 keV"`` or plain
    numbers in eV.

    Args:
        min_energy: First table energy in eV.
        max_energy: Last table energy in eV.
        num: Number of table points.

    Returns:
        ``{"isotropic": Q_el, "backscatter": Q_cex}``.
    """
    min_energy = to_unit(min_energy, "eV", "min_energy")
    max_energy = to_unit(max_energy, "eV", "max_energy")
    if not 0.0 < min_energy < max_energy:
        raise ValueError("need 0 < min_energy < max_energy")
    energy = np.geomspace(min_energy, max_energy, num)
    return {
        "isotropic": CrossSection.from_function(
            xenon_ion_elastic, energy, label="Xe+ + Xe elastic (Szabo 2001)"
        ),
        "backscatter": CrossSection.from_function(
            xenon_ion_charge_exchange,
            energy,
            label="Xe+ + Xe charge exchange (Rapp and Francis)",
        ),
    }


@method(
    equations={
        "momentum_transfer": r"Q_m = Q_\mathrm{el} + 2 Q_\mathrm{cex}",
    },
    assumptions=(
        r"$Q_\mathrm{el}$ as `elastic` with isotropic scattering, $Q_\mathrm{cex}$ as `backscatter` (the ion leaves with the neutral's velocity), both against the centre-of-mass energy",
        r"the fits on 401 logarithmic energies from $10^{-4}$ to $10^4$ eV with the end values outside, or the `ISOTROPIC` and `BACKSCAT` blocks of an LXCat file",
    ),
    components=(
        "plasmacoll.xenon.xenon_ion_elastic",
        "plasmacoll.xenon.xenon_ion_charge_exchange",
        "plasmacoll.process.CollisionProcess",
    ),
)
def xenon_ion_processes(
    cross_sections: Mapping[str, CrossSection]
    | Sequence[LXCatProcess]
    | PathLikeStr
    | None = None,
    *,
    background: str = "Xe",
    neutral: str | None = None,
) -> list[CollisionProcess]:
    """Return the elastic and charge exchange processes of Xe+ in xenon.

    Both are looked up at the centre-of-mass energy. The charge exchange
    reverses the relative velocity, so the ion leaves with the neutral's
    velocity.

    Args:
        cross_sections: ``None`` for the fits (`xenon_ion_cross_sections`), a
            mapping with the keys ``"isotropic"`` and ``"backscatter"``, or the
            ``ISOTROPIC`` and ``BACKSCAT`` blocks of an LXCat file, read with
            `plasmacoll.cross_sections.read_lxcat` or given as its path.
        background: The name of the xenon background.
        neutral: A species name for the fast neutral of the charge exchange;
            dropped if None.

    Raises:
        KeyError: If a table is missing.
    """
    if cross_sections is None:
        cross_sections = xenon_ion_cross_sections()
    return ion_processes(
        cross_sections, background=background, neutral=neutral, prefix="xe_ion"
    )


def _ion_charge(block: LXCatProcess) -> int:
    """Return the ion's charge from a product such as ``Xe^+``, ``Xe++`` or ``Xe^2+``."""
    ion = rf"{re.escape(block.target)}\s*\^?\(?(\d*)(\++)(\d*)"
    match = re.search(ion, block.product)
    digits = "" if match is None else match[1] or match[3]
    if (
        match is None
        or (match[1] and match[3])
        or (digits and (len(match[2]) > 1 or int(digits) < 1))
    ):
        raise ValueError(
            f"cannot read the ion's charge from the IONIZATION block "
            f"{block.target!r} -> {block.product!r} at {block.threshold} eV; "
            "pass the blocks as a list with a product such as 'Xe^++'"
        )
    return int(digits) if digits else len(match[2])


def xenon_electron_processes(
    lxcat: Sequence[LXCatProcess] | PathLikeStr,
    *,
    background: str = "Xe",
    target: str = "Xe",
    electron: str = "e",
    ions: Mapping[int, str | None] = XENON_IONS,
    energy_sharing: str = "opal",
    sharing_energy: float | None = XENON_OPAL_ENERGY,
) -> list[CollisionProcess]:
    """Return the electron-xenon processes of an LXCat set.

    The set must have an ``ELASTIC`` or an ``EFFECTIVE`` block (the latter less
    the inelastic blocks, see `plasmacoll.cross_sections.elastic_from_lxcat`)
    and at least one ``IONIZATION`` block; every ``EXCITATION`` block becomes an
    excitation process. All are looked up at the electron's energy
    (``energy_frame="lab"``) with isotropic scattering.

    The charge of the ion is read from the product of each ionization block
    (``Xe^+``, ``Xe^++``, ``Xe^2+``). A block of charge ``q`` releases ``q``
    electrons and makes the ion ``ions[q]``. A set without multiple ionization
    gives single ionization only. With it, `plasmacoll.mcc` collides the
    electrons with array operations instead of its compiled kernel.

    Args:
        lxcat: The processes from `plasmacoll.cross_sections.read_lxcat`,
            or the path of the downloaded file.
        background: The name of the xenon background.
        target: The target name of the blocks to use (other gases and ion
            blocks in the same file are skipped).
        electron: The electron species.
        ions: The ion species by charge; ``None`` leaves that charge out (its
            electrons and energy loss too).
        energy_sharing: Ionization energy sharing, see
            `plasmacoll.process.CollisionProcess`.
        sharing_energy: The ``w`` of ``"opal"`` sharing in eV (or a Quantity).

    Raises:
        KeyError: If the set has no momentum-transfer or no ionization block, or
            a block's charge is not in ``ions``.
        ValueError: If the ion's charge cannot be read from a block.
    """
    selected = lxcat_blocks(lxcat, target)
    result = elastic_and_excitations(selected, background=background, target=target)
    seen: dict[int, int] = {}
    for block in ionization_blocks(selected, target):
        charge = _ion_charge(block)
        if charge not in ions:
            raise KeyError(
                f"The set has ionization to charge {charge} ({block.product!r}, "
                f"{block.threshold} eV): name its ion in ions, or set it to None "
                "to leave it out"
            )
        ion = ions[charge]
        if ion is None:
            continue
        name = "ionization" if charge == 1 else f"ionization_{charge}+"
        seen[charge] = seen.get(charge, 0) + 1
        result.append(
            CollisionProcess(
                kind="ionization",
                background=background,
                cross_section=block.cross_section,
                name=name if seen[charge] == 1 else f"{name}_{seen[charge]}",
                energy_frame="lab",
                products={"electron": electron, "ion": ion},
                energy_sharing=energy_sharing,
                sharing_energy=sharing_energy,
                electrons=charge,
            )
        )
    return result
