"""Elastic, momentum-transfer and charge-exchange cross sections of H+ on H and H2.

P. S. Krstić and D. R. Schultz, "Elastic and Related Transport Cross Sections
for Collisions among Isotopomers of H+ + H, H+ + H2, H+ + He, H + H and
H + H2", Atomic and Plasma-Material Interaction Data for Fusion, vol. 8 (IAEA,
Vienna, 1998), openly available at
https://www-pub.iaea.org/MTCD/Publications/PDF/Pub23vol8_web.pdf. The volume
tabulates fully quantal integral cross sections at ten centre-of-mass
energies from 0.1 to 100 eV and fits each to

    sigma(E) = sum_i a_i (ln E)^i / (1 + sum_j b_j (ln E)^j)   [a0^2],

E the centre-of-mass energy in eV (the form printed with the tables; eq. (118)
on p. 37 has misprints). This module ships both:

==================  =================================  ==================
system, kind        reaction                           volume
==================  =================================  ==================
H+ + H, elastic     H+ + H -> H+ + H, integral         p. 78
H+ + H, momentum    the same, momentum transfer        p. 78
H+ + H, exchange    H+ + H -> H + H+ (spin exchange)   p. 78
H+ + H2, elastic    H+ + H2 -> H+ + H2, integral       p. 162
H+ + H2, momentum   the same, momentum transfer        p. 162
==================  =================================  ==================

`krstic_schultz_cross_section` interpolates the tabulated values (the
calculations) linearly in log-log onto a fine grid, the end values beyond
0.1 to 100 eV; `krstic_schultz_fit` evaluates the published fit, which follows
the tables within about 2 % (H+ + H momentum transfer and exchange, 0.2 to 50
eV) to 10 % and deviates at the ends (H+ + H2 momentum transfer: -42 % at
100 eV).

For H+ + H the nuclei are indistinguishable (the volume's note on p. 77): the
elastic and momentum-transfer cross sections include the resonant charge
exchange ("spin exchange"), so used together with a separate charge-exchange
process they count it twice (the volume puts the error of separating them at
up to 10 %). The H+ + H2 calculations are for the molecule in its ground state.
"""

from __future__ import annotations

import numpy as np
from methodcard import Rule, method

from plasmacoll._types import Array
from plasmacoll.cross_sections import CrossSection

__all__ = [
    "BOHR_AREA",
    "KRSTIC_SCHULTZ_1998",
    "KRSTIC_SCHULTZ_ENERGIES",
    "KRSTIC_SCHULTZ_FITS",
    "KRSTIC_SCHULTZ_TABLES",
    "krstic_schultz_cross_section",
    "krstic_schultz_fit",
]

#: The volume the data come from.
KRSTIC_SCHULTZ_1998 = (
    "P. S. Krstić and D. R. Schultz, Atomic and Plasma-Material Interaction Data "
    "for Fusion, vol. 8 (IAEA, Vienna, 1998)"
)
#: 1 a.u. of area, a0^2, as the volume gives it (2.80028e-17 cm^2), in m^2.
BOHR_AREA = 2.80028e-21

#: The centre-of-mass energies of the tables [eV], as printed.
KRSTIC_SCHULTZ_ENERGIES: tuple[float, ...] = (
    0.1000, 0.1995, 0.5012, 1.0000, 1.9950, 5.0120, 10.0000, 19.9500, 50.1200, 100.0000,
)  # fmt: skip

#: The tabulated cross sections [a0^2] by (target, kind), pp. 78 and 162.
KRSTIC_SCHULTZ_TABLES: dict[tuple[str, str], tuple[float, ...]] = {
    ("H", "elastic"): (
        7.497140e2, 8.008751e2, 6.788025e2, 5.818901e2, 5.159863e2,
        4.494761e2, 3.913207e2, 3.521385e2, 3.017505e2, 2.613514e2,
    ),
    ("H", "momentum_transfer"): (
        3.984958e2, 3.877637e2, 3.598458e2, 3.189998e2, 2.984566e2,
        2.656117e2, 2.419587e2, 2.194783e2, 1.907449e2, 1.702493e2,
    ),
    ("H", "charge_exchange"): (
        1.997208e2, 2.026141e2, 1.720196e2, 1.621056e2, 1.492323e2,
        1.327140e2, 1.210393e2, 1.096942e2, 9.535670e1, 8.510442e1,
    ),
    ("H2", "elastic"): (
        7.78452e2, 6.75857e2, 5.23936e2, 4.20996e2, 3.38864e2,
        2.67759e2, 2.21530e2, 1.78201e2, 1.44591e2, 1.32202e2,
    ),
    ("H2", "momentum_transfer"): (
        1.92634e2, 1.47005e2, 1.12769e2, 8.20252e1, 5.03173e1,
        1.04435e1, 2.47040, 8.03974e-1, 1.15788e-1, 3.23259e-2,
    ),
}  # fmt: skip

#: The fits (a_0.., b_1..) of the tables [a0^2], pp. 78 and 162.
KRSTIC_SCHULTZ_FITS: dict[tuple[str, str], tuple[tuple[float, ...], tuple[float, ...]]] = {
    ("H", "elastic"): ((5.91039e2, -8.77354e1, 2.56830), ()),
    ("H", "momentum_transfer"): ((3.24832e2, -3.92017e1, 1.24924), ()),
    ("H", "charge_exchange"): ((1.60892e2, -1.56336e1), (1.08112e-2,)),
    ("H2", "elastic"): ((4.16955e2, 1.32513e2, -1.78991e1), (5.98580e-1, 7.55960e-2)),
    ("H2", "momentum_transfer"): (
        (8.41830e1, -3.96599e1, 7.94799, -6.90359e-1),
        (3.24975e-4, 1.75412e-1, 2.03844e-1, 1.29582e-1, 2.93031e-2),
    ),
}  # fmt: skip

_PAGES = {"H": "p. 78", "H2": "p. 162"}
_REACTIONS = {
    ("H", "elastic"): "H+ + H -> H+ + H (elastic)",
    ("H", "momentum_transfer"): "H+ + H -> H+ + H (momentum transfer)",
    ("H", "charge_exchange"): "H+ + H -> H + H+ (spin exchange)",
    ("H2", "elastic"): "H+ + H2 -> H+ + H2 (elastic)",
    ("H2", "momentum_transfer"): "H+ + H2 -> H+ + H2 (momentum transfer)",
}
#: Target mass over the target's plus the proton's, to turn E_cm into the lab energy.
_MASS_NUMBERS = {"H": 1.0, "H2": 2.0}


def _key(target: str, kind: str) -> tuple[str, str]:
    if (target, kind) not in KRSTIC_SCHULTZ_TABLES:
        raise ValueError(
            f"no data for H+ + {target} {kind}; there are "
            f"{sorted(KRSTIC_SCHULTZ_TABLES)}"
        )
    return target, kind


def _fit_rules() -> dict:
    """The SymPy rule of `krstic_schultz_fit` for H+ + H2 elastic (for the tests)."""
    import sympy

    e = sympy.symbols("energy", positive=True)
    f = sympy.Float
    x = sympy.log(e)
    rule = (
        f(BOHR_AREA)
        * (f(4.16955e2) + f(1.32513e2) * x - f(1.78991e1) * x**2)
        / (1 + f(5.98580e-1) * x + f(7.55960e-2) * x**2)
    )
    return {
        "fit": Rule(
            rule,
            implementation=lambda energy: krstic_schultz_fit("H2", "elastic", energy),
            ranges={"energy": (0.1, 100.0)},
        )
    }


@method(
    equations={
        "fit": r"\sigma(E) = \frac{\sum_{i} a_i (\ln E)^i}{1 + \sum_{j \ge 1} b_j (\ln E)^j}\ a_0^2, \qquad a_0^2 = 2.80028\cdot10^{-17}\ \mathrm{cm}^2",
    },
    assumptions=(
        r"$E$ the centre-of-mass energy in eV; recommended from 0.1 to 100 eV, the end values beyond (the rationals turn negative outside)",
        r"the coefficients printed with the tables (pp. 78, 162); within 2 to 10 % of the tables, -42 % for H$^+$ + H$_2$ momentum transfer at 100 eV",
    ),
    references=(
        "[Krstić and Schultz, APID vol. 8 (IAEA 1998)](https://www-pub.iaea.org/MTCD/Publications/PDF/Pub23vol8_web.pdf), pp. 78, 162",
    ),
    symbolic=lambda: _fit_rules(),
)
def krstic_schultz_fit(target: str, kind: str, energy: Array | float) -> np.ndarray:
    """Return the published fit of H+ + ``target`` ``kind`` in m^2.

    Args:
        target: ``"H"`` or ``"H2"``.
        kind: ``"elastic"``, ``"momentum_transfer"`` or (H only)
            ``"charge_exchange"``.
        energy: The centre-of-mass energy in eV (positive); beyond 0.1 to
            100 eV the fit's end values hold (the fits turn negative outside).

    Raises:
        ValueError: If an energy is not positive.
    """
    a, b = KRSTIC_SCHULTZ_FITS[_key(target, kind)]
    energy = np.asarray(energy, dtype=float)
    if np.any(energy <= 0.0):
        raise ValueError("energy must be > 0")
    # the end values beyond the fitted range: the rationals turn negative outside it
    x = np.log(np.clip(energy, KRSTIC_SCHULTZ_ENERGIES[0], KRSTIC_SCHULTZ_ENERGIES[-1]))
    numerator = np.zeros_like(x)
    for i, c in enumerate(a):
        numerator = numerator + c * x**i
    denominator = np.ones_like(x)
    for j, c in enumerate(b):
        denominator = denominator + c * x ** (j + 1)
    return BOHR_AREA * numerator / denominator


@method(
    equations={
        "table": r"\ln\sigma(E) = \ln\sigma_i + \frac{\ln\sigma_{i+1} - \ln\sigma_i}{\ln E_{i+1} - \ln E_i}(\ln E - \ln E_i), \qquad E_i \le E \le E_{i+1}",
        "lab": r"E_\mathrm{lab} = \frac{m_p + m_t}{m_t}E_\mathrm{cm}, \qquad m_t/m_p = 1, 2",
    },
    assumptions=(
        r"the ten tabulated energies of the volume, 0.1 to 100 eV (centre of mass), interpolated linearly in log-log onto ``num`` logarithmic points; the end values beyond (`CrossSection`)",
        r"the lab energy of the proton with mass numbers 1 (H$^+$, H) and 2 (H$_2$)",
    ),
    references=(
        "[Krstić and Schultz, APID vol. 8 (IAEA 1998)](https://www-pub.iaea.org/MTCD/Publications/PDF/Pub23vol8_web.pdf), pp. 78, 162",
    ),
    components=("plasmacoll.cross_sections.CrossSection",),
)
def krstic_schultz_cross_section(
    target: str, kind: str, energy_frame: str = "center_of_mass", num: int = 181
) -> CrossSection:
    """Return the tabulated cross section of H+ + ``target`` ``kind`` for a process.

    Args:
        target: ``"H"`` or ``"H2"``.
        kind: ``"elastic"``, ``"momentum_transfer"`` or (H only)
            ``"charge_exchange"``.
        energy_frame: ``"center_of_mass"`` (the volume's) or ``"lab"`` (the
            proton's energy with the target at rest), as the process uses it.
        num: Points of the fine table.
    """
    key = _key(target, kind)
    if energy_frame not in ("center_of_mass", "lab"):
        raise ValueError("energy_frame must be 'center_of_mass' or 'lab'")
    log_e = np.log(KRSTIC_SCHULTZ_ENERGIES)
    log_sigma = np.log(KRSTIC_SCHULTZ_TABLES[key])
    # the fine grid holds the tabulated energies, so the table passes through them
    energy = np.union1d(
        np.geomspace(KRSTIC_SCHULTZ_ENERGIES[0], KRSTIC_SCHULTZ_ENERGIES[-1], num),
        KRSTIC_SCHULTZ_ENERGIES,
    )
    sigma = BOHR_AREA * np.exp(np.interp(np.log(energy), log_e, log_sigma))
    scale = 1.0
    if energy_frame == "lab":
        scale = (1.0 + _MASS_NUMBERS[target]) / _MASS_NUMBERS[target]
    frame = "E_cm" if energy_frame == "center_of_mass" else "E_lab"
    return CrossSection(
        energy=energy * scale,
        sigma=sigma,
        label=f"{_REACTIONS[key]}, {frame}: Krstić and Schultz (1998), {_PAGES[target]}",
    )
