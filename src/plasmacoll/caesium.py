"""Caesium in a hydrogen plasma: e + Cs ionization and the Cs and Cs+ collisions with H2.

Caesium evaporated into a negative-ion source drifts through the hydrogen
plasma, where electrons ionize it, ``e + Cs -> Cs+ + 2e``, and it scatters on
the H2 gas. The ionizing electrons are a background with a density ``n_e(x)``
and a temperature ``T_e(x)`` (`electron_background`), not markers: the
ionization is a ``stripping`` process of the Cs marker on that background
(`caesium_ionization_process`), which turns the marker into a Cs+ of the
same weight and does not track the new electron. The null-collision method
samples the electron velocities from the Maxwellian of the local
temperature, so the rate is ``n_e <sigma v>(T_e)`` at every marker.

The data, and how good they are:

=================  ======================================================  ===========
process            cross section                                           status
=================  ======================================================  ===========
e + Cs -> Cs+      Lotz 6s shell plus the measured 5p6 autoionization      measured + fit
                   cross section (Borovik and Kupliauskiene 2009; peak
                   4.8e-16 cm^2 at 14.7 eV, threshold 12.31 eV)
Cs + H2 elastic    van der Waals sigma ~ v^-2/5 (Rothe and Bernstein 1959),   data-calibrated
                   rate 3.3e5 s^-1 at 5e19 m^-3 and 1200 K (Gutser et al.
                   2011, Table 1)
Cs+ + H2 elastic   Langevin capture, H2 polarizability 0.8045 A^3 (CRC      model
                   Handbook), rate 7.4e4 s^-1 in Gutser et al. 2011
=================  ======================================================  ===========

The Lotz cross section of the 6s electron peaks at about 1.1e-19 m^2 near
10.6 eV. It leaves out the 5p shell and its autoionization, which add to the
cross section above about 12 eV, so it is a lower estimate there; a measured
set (none in LXCat today) should replace it.
The Cs + H2 cross section is the geometric one; CsFlow3D (Gutser et al., Plasma
Phys. Control. Fusion 53, 105014 (2011)) and Mimo et al. (2017) cite their own
data, which are not at hand. Charge transfer Cs+ + H2 -> Cs + H2+ is
endothermic by about 11.5 eV and left out, as is the ionization of Cs+ (23.2 eV).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from methodcard import Rule, method

from plasmacoll.background import NeutralBackground, Profile
from plasmacoll.constants import ATOMIC_MASS, ELECTRON_MASS, ELEMENTARY_CHARGE
from plasmacoll.cross_sections import CrossSection
from plasmacoll.mcc import MonteCarloCollisions
from plasmacoll.metals import LotzSubshell, lotz_cross_section, lotz_table
from plasmacoll.process import CollisionProcess
from plasmacoll.units import to_unit

__all__ = [
    "CAESIUM_IONIZATION_ENERGY",
    "CAESIUM_MASS",
    "CS_AUTOIONIZATION_PEAK",
    "CS_AUTOIONIZATION_PEAK_ENERGY",
    "CS_AUTOIONIZATION_THRESHOLD",
    "GUTSER_CS_H2_RATE",
    "GUTSER_H2_DENSITY",
    "GUTSER_H2_TEMPERATURE",
    "H2_MASS",
    "H2_POLARIZABILITY",
    "caesium_autoionization_cross_section",
    "caesium_collisions",
    "caesium_h2_elastic_cross_section",
    "caesium_h2_elastic_process",
    "caesium_ion_h2_elastic_process",
    "caesium_ionization_cross_section",
    "caesium_ionization_process",
    "electron_background",
    "langevin_rate_coefficient",
]

#: Mass of 133Cs in kg (standard atomic weight 132.90545196 u).
CAESIUM_MASS = 132.90545196 * ATOMIC_MASS
#: Mass of H2 in kg.
H2_MASS = 2.01588 * ATOMIC_MASS
#: First ionization energy of Cs in eV (NIST Atomic Spectra Database).
CAESIUM_IONIZATION_ENERGY = 3.893906
#: Polarizability volume of H2 in m^3 (0.8045 A^3, CRC Handbook).
H2_POLARIZABILITY = 0.8045e-30
#: Gutser et al. (2011), Table 1, reference plasma phase: H2 density [m^-3],
#: gas temperature [K] and Cs + H2 reaction rate [s^-1].
GUTSER_H2_DENSITY = 5.0e19
GUTSER_H2_TEMPERATURE = 1200.0
GUTSER_CS_H2_RATE = 3.3e5
#: The measured 5p6 autoionization resonance of e + Cs (Borovik and
#: Kupliauskiene 2009): threshold and peak energy [eV] and peak cross section [m^2].
CS_AUTOIONIZATION_THRESHOLD = 12.31
CS_AUTOIONIZATION_PEAK_ENERGY = 14.7
CS_AUTOIONIZATION_PEAK = 4.8e-20
CS_AUTOIONIZATION_WIDTH = 0.9
_EPSILON_0 = 8.8541878128e-12
_BOLTZMANN = 1.380649e-23


@method(
    equations={
        "lotz": r"\sigma(E) = a\,\frac{\ln(E/P)}{E P}, \qquad P = 3.893906\ \mathrm{eV}, \quad a = 4.5\cdot10^{-14}\ \mathrm{cm^2\,eV^2}",
        "peak": r"E_\mathrm{peak} = e_\mathrm{Euler}\,P \approx 10.6\ \mathrm{eV}, \qquad \sigma_{\max} \approx 1.1\cdot10^{-19}\ \mathrm{m}^2",
    },
    assumptions=(
        r"the 6s electron only: the 5p shell and its autoionization are left out, a lower estimate above about 12 eV",
    ),
    references=(
        "[Lotz, Z. Phys. 216, 241 (1968)](https://doi.org/10.1007/BF01392963)",
        "NIST Atomic Spectra Database (ionization energy)",
    ),
    components=("plasmacoll.metals.lotz_cross_section",),
)
def caesium_autoionization_cross_section(
    max_energy: float = 1.0e4, num: int = 400
) -> CrossSection:
    """Return a measured-fit 5p6 autoionization contribution to ``e + Cs`` ionization.

    Borovik and Kupliauskiene (2009) measured the autoionization contribution from
    the 5p6 threshold at 12.31 eV to 16.6 eV, with its maximum 4.8e-16 cm^2 at
    14.7 eV.  The resonance shape is represented by a Gaussian of that peak and a
    half width of 0.9 eV, set to zero below the threshold.  It is added to the Lotz
    6s cross section in `caesium_ionization_cross_section`.

    Args:
        max_energy: Last table energy in eV (or a Quantity).
        num: Number of table points.
    """
    max_energy = to_unit(max_energy, "eV", "max_energy")
    threshold = CS_AUTOIONIZATION_THRESHOLD
    energy = np.unique(
        np.concatenate(
            [
                np.geomspace(threshold, max_energy, num),
                [threshold, CS_AUTOIONIZATION_PEAK_ENERGY],
            ]
        )
    )
    sigma = CS_AUTOIONIZATION_PEAK * np.exp(
        -(((energy - CS_AUTOIONIZATION_PEAK_ENERGY) / CS_AUTOIONIZATION_WIDTH) ** 2)
    )
    sigma[energy < threshold] = 0.0
    return CrossSection.from_function(
        lambda e: np.where(
            e < threshold,
            0.0,
            CS_AUTOIONIZATION_PEAK
            * np.exp(
                -(((e - CS_AUTOIONIZATION_PEAK_ENERGY) / CS_AUTOIONIZATION_WIDTH) ** 2)
            ),
        ),
        energy,
        threshold=threshold,
        label="e + Cs autoionization (Borovik and Kupliauskiene 2009 fit)",
    )


@method(
    equations={
        "lotz": r"\sigma_6s(E) = a\,\frac{\ln(E/P)}{E P}, \qquad P = 3.893906\ \mathrm{eV}, \quad a = 4.5\cdot10^{-14}\ \mathrm{cm^2\,eV^2}",
        "autoionization": r"\sigma_\mathrm{aut}(E) = \sigma_\mathrm{peak}\exp\left[-\left(\frac{E - E_\mathrm{peak}}{w}\right)^2\right], \qquad E \ge 12.31\ \mathrm{eV}",
        "total": r"\sigma(E) = \sigma_{6s}(E) + \sigma_\mathrm{aut}(E)",
        "peak": r"E_\mathrm{peak,6s} = e\,P \approx 10.6\ \mathrm{eV}, \qquad \sigma_{6s,\max} \approx 1.1\cdot10^{-19}\ \mathrm{m}^2",
    },
    assumptions=(
        r"the 6s Lotz shell and a Gaussian fit to the measured 5p6 autoionization resonance (peak $4.8\cdot10^{-16}$ cm$^2$ at 14.7 eV, threshold 12.31 eV, half width 0.9 eV); the fit replaces the Lotz underestimate above about 12 eV",
    ),
    references=(
        "[Lotz, Z. Phys. 216, 241 (1968)](https://doi.org/10.1007/BF01392963)",
        "NIST Atomic Spectra Database (ionization energy)",
        "[Borovik and Kupliauskiene, J. Phys. B 42, 165202 (2009)](https://doi.org/10.1088/0953-4075/42/16/165202)",
    ),
)
def caesium_ionization_cross_section(
    max_energy: float = 1.0e4, num: int = 400
) -> CrossSection:
    """Return the ``e + Cs -> Cs+ + 2e`` single-ionization cross section in m^2.

    The Lotz 6s shell plus the measured 5p6 autoionization resonance of Borovik
    and Kupliauskiene (2009), whose peak at 14.7 eV accounts for the rise above
    the ~12 eV threshold where the Lotz 6s formula alone is low.

    Args:
        max_energy: Last table energy in eV (or a Quantity).
        num: Number of table points.
    """
    max_energy = to_unit(max_energy, "eV", "max_energy")
    subshells = [LotzSubshell(CAESIUM_IONIZATION_ENERGY, 1)]
    lotz = lotz_table(subshells, max_energy=max_energy, num=num)
    threshold = CS_AUTOIONIZATION_THRESHOLD
    energy = np.unique(
        np.concatenate(
            [
                lotz.energy,
                np.linspace(CS_AUTOIONIZATION_THRESHOLD, 17.0, 101),
                [CS_AUTOIONIZATION_PEAK_ENERGY],
            ]
        )
    )
    energy = energy[energy <= max_energy]

    def sigma(e):
        e = np.asarray(e, dtype=float)
        auto = np.where(
            e < threshold,
            0.0,
            CS_AUTOIONIZATION_PEAK
            * np.exp(
                -(((e - CS_AUTOIONIZATION_PEAK_ENERGY) / CS_AUTOIONIZATION_WIDTH) ** 2)
            ),
        )
        return lotz_cross_section(e, subshells) + auto

    return CrossSection.from_function(
        sigma,
        energy,
        threshold=CAESIUM_IONIZATION_ENERGY,
        label="e + Cs ionization (Lotz 6s + measured autoionization)",
    )


def electron_background(
    density: float,
    temperature: float,
    density_profile: Profile | None = None,
    temperature_profile: Profile | None = None,
    name: str = "e",
) -> NeutralBackground:
    """Return the ionizing electrons as a background, ``n_e(x)`` and ``T_e(x)``.

    ``density`` and ``temperature`` take astropy Quantities, strings or plain
    numbers, as for `plasmacoll.background.NeutralBackground`.

    Args:
        density: Reference electron density in m^-3.
        temperature: Reference electron temperature ``kT`` in eV.
        density_profile: Factor of ``density`` against position.
        temperature_profile: Factor of ``temperature`` against position.
        name: The background's name.
    """
    return NeutralBackground(
        name,
        density,
        temperature,
        ELECTRON_MASS,
        profile=density_profile,
        temperature_profile=temperature_profile,
    )


def caesium_ionization_process(
    background: str = "e", ion: str = "Cs+", max_energy: float = 1.0e4
) -> CollisionProcess:
    """Return the ionization of a Cs marker by the electron background.

    The marker becomes ``ion`` with its weight and velocity; the electron is
    not tracked.

    Args:
        background: Name of the electron background.
        ion: The product species.
        max_energy: Last table energy of the cross section in eV (or a Quantity).
    """
    return CollisionProcess(
        "stripping",
        background,
        caesium_ionization_cross_section(max_energy),
        name="ionization:Cs",
        products={"projectile": ion},
        charge_change=1,
    )


def _maxwell_mean_speed_power(p: float, temperature: float, mass: float) -> float:
    """Return ``<v^p>`` for a 3D Maxwellian at ``temperature`` (K) and ``mass`` (kg)."""
    a = math.sqrt(_BOLTZMANN * temperature / mass)
    return (
        2.0 ** ((p + 2.0) / 2.0)
        / math.sqrt(math.pi)
        * math.gamma((p + 3.0) / 2.0)
        * a**p
    )


def _van_der_waals_coefficient() -> float:
    """Return ``C`` in ``sigma(v) = C v^-2/5`` for Cs + H2 (m^2 (m/s)^2/5)."""
    mu = CAESIUM_MASS * H2_MASS / (CAESIUM_MASS + H2_MASS)
    rate = GUTSER_CS_H2_RATE / GUTSER_H2_DENSITY
    mean = _maxwell_mean_speed_power(0.6, GUTSER_H2_TEMPERATURE, mu)
    return rate / mean


@method(
    equations={
        "vdw": r"\sigma(g) = C\,g^{-2/5}, \qquad C = \frac{K_\mathrm{Gutser}}{\langle g^{3/5}\rangle}",
    },
    assumptions=(
        r"Rothe and Bernstein (1959) van der Waals velocity dependence for alkali atoms on H$_2$, calibrated to the Gutser et al. (2011) Table 1 reaction rate $3.3\cdot10^5$ s$^{-1}$ at $n_\mathrm{H_2} = 5\cdot10^{19}$ m$^{-3}$ and 1200 K; isotropic elastic scattering",
    ),
    references=(
        "[Rothe and Bernstein, J. Chem. Phys. 31, 1619 (1959)](https://doi.org/10.1063/1.1730662)",
        "[Gutser, Wimmer and Fantz, Plasma Phys. Control. Fusion 53, 105014 (2011)](https://doi.org/10.1088/0741-3335/53/10/105014)",
    ),
)
def caesium_h2_elastic_cross_section(
    max_energy: float = 1.0e4, num: int = 400
) -> CrossSection:
    """Return the Cs + H2 elastic cross section from the Rothe-Bernstein v^-2/5 law.

    The coefficient is fixed to the CsFlow3D reaction rate reported by Gutser et
    al. (2011), Table 1, at their plasma-phase gas conditions (5e19 m^-3, 1200 K).

    Args:
        max_energy: Last table energy in eV (or a Quantity).
        num: Number of table points.
    """
    max_energy = to_unit(max_energy, "eV", "max_energy")
    mu = CAESIUM_MASS * H2_MASS / (CAESIUM_MASS + H2_MASS)
    coefficient = _van_der_waals_coefficient()
    threshold = 1.0e-4

    def sigma(e):
        the_e = np.maximum(np.asarray(e, dtype=float), threshold)
        speed = np.sqrt(2.0 * the_e * ELEMENTARY_CHARGE / mu)
        return np.maximum(coefficient * speed**-0.4, 0.0)

    energy = np.geomspace(threshold, max_energy, num)
    return CrossSection.from_function(
        sigma,
        energy,
        threshold=0.0,
        label="Cs + H2 elastic (Rothe-Bernstein v^-2/5, Gutser 2011 rate)",
    )


def caesium_h2_elastic_process(background: str = "H2") -> CollisionProcess:
    """Return isotropic elastic scattering of Cs on H2.

    Args:
        background: Name of the H2 background.
    """
    return CollisionProcess(
        "elastic",
        background,
        caesium_h2_elastic_cross_section(),
        name="elastic:Cs-H2",
    )


def _langevin_rules() -> dict:
    """The SymPy rule of `langevin_rate_coefficient` (for the tests)."""
    import sympy

    alpha, mu = sympy.symbols("polarizability reduced_mass", positive=True)
    e, eps0 = sympy.Float(ELEMENTARY_CHARGE), sympy.Float(_EPSILON_0)
    rule = 2 * sympy.pi * sympy.sqrt(alpha * e**2 / (4 * sympy.pi * eps0 * mu))
    ranges = {"polarizability": (1.0e-31, 1.0e-29), "reduced_mass": (1.0e-27, 1.0e-25)}
    return {"langevin": Rule(rule, ranges=ranges)}


@method(
    equations={
        "langevin": r"K_L = \sigma_L g = 2\pi\sqrt{\frac{\alpha e^2}{4\pi\varepsilon_0\mu}}",
        "cross_section": r"\sigma_L(g) = \frac{2\pi}{g}\sqrt{\frac{\alpha e^2}{4\pi\varepsilon_0\mu}}",
    },
    assumptions=(
        r"$\alpha$ the polarizability volume of the neutral (m$^3$), $\mu$ the reduced mass: capture in the polarization potential, independent of the speed",
    ),
    symbolic=lambda: _langevin_rules(),
)
def langevin_rate_coefficient(polarizability: float, reduced_mass: float) -> float:
    """Return the Langevin capture rate ``2 pi sqrt(alpha e^2 / (4 pi eps0 mu))`` (m^3/s).

    Args:
        polarizability: Polarizability volume of the neutral in m^3 (or a
            Quantity, e.g. ``"0.8 Angstrom3"``).
        reduced_mass: Reduced mass of ion and neutral in kg (or a Quantity).
    """
    polarizability = to_unit(polarizability, "m^3", "polarizability")
    reduced_mass = to_unit(reduced_mass, "kg", "reduced_mass")
    if polarizability <= 0.0 or reduced_mass <= 0.0:
        raise ValueError("polarizability and reduced_mass must be > 0")
    return (
        2.0
        * math.pi
        * math.sqrt(
            polarizability
            * ELEMENTARY_CHARGE**2
            / (4.0 * math.pi * _EPSILON_0 * reduced_mass)
        )
    )


@method(
    equations={
        "cross_section": r"\sigma(E) = \frac{K_L}{g}, \qquad K_L = 2\pi\sqrt{\frac{\alpha_\mathrm{H_2} e^2}{4\pi\varepsilon_0\mu}} \approx 1.49\cdot10^{-15}\ \mathrm{m^3/s}",
    },
    assumptions=(
        r"Langevin capture with isotropic scattering, $\alpha_\mathrm{H_2} = 0.8045$ Å$^3$ (CRC Handbook), entered as a Maxwell-molecule cross section",
        r"Cs$^+$ + H$_2$ charge transfer (endothermic by about 11.5 eV) and the ionization of Cs$^+$ (23.2 eV) left out",
    ),
    components=(
        "plasmacoll.caesium.langevin_rate_coefficient",
        "plasmacoll.cross_sections.CrossSection.maxwell_molecule",
    ),
)
def caesium_ion_h2_elastic_process(background: str = "H2") -> CollisionProcess:
    """Return Langevin capture of Cs+ on H2 with isotropic scattering.

    Args:
        background: Name of the H2 background.
    """
    reduced_mass = CAESIUM_MASS * H2_MASS / (CAESIUM_MASS + H2_MASS)
    return CollisionProcess(
        "elastic",
        background,
        CrossSection.maxwell_molecule(
            langevin_rate_coefficient(H2_POLARIZABILITY, reduced_mass),
            reduced_mass,
            label="Cs+ + H2 Langevin",
        ),
        name="elastic:Cs+-H2",
    )


@method(
    equations={
        "ionization": r"\nu_\mathrm{iz}(\mathbf x) = n_e(\mathbf x)\,\langle\sigma v\rangle\big(T_e(\mathbf x)\big)",
    },
    assumptions=(
        r"the electrons a Maxwellian background with profiles $n_e(\mathbf x)$, $T_e(\mathbf x)$, not markers; the ionization a `stripping` of the Cs marker into Cs$^+$ of the same weight, the new electron not tracked",
        r"Cs scatters on H$_2$ with the van der Waals $\sigma \propto v^{-2/5}$ law calibrated to Gutser et al. (2011); Cs$^+$ by Langevin capture",
    ),
    components=(
        "plasmacoll.caesium.caesium_ionization_cross_section",
        "plasmacoll.caesium.caesium_h2_elastic_cross_section",
        "plasmacoll.caesium.caesium_ion_h2_elastic_process",
    ),
)
def caesium_collisions(
    electrons: NeutralBackground,
    gas: NeutralBackground,
    seed: int | None = None,
    **kwargs: Any,
) -> MonteCarloCollisions:
    """Return the collisions of ``Cs`` and ``Cs+`` markers in a hydrogen plasma.

    ``Cs`` is ionized by ``electrons`` (see `electron_background`) and
    scatters on ``gas``; ``Cs+`` scatters on ``gas``.

    Args:
        electrons: The electron background.
        gas: The H2 background.
        seed: Seed of the random stream.
        **kwargs: Passed on to `plasmacoll.mcc.MonteCarloCollisions`.
    """
    return MonteCarloCollisions(
        {"Cs": CAESIUM_MASS, "Cs+": CAESIUM_MASS - ELECTRON_MASS},
        [electrons, gas],
        {
            "Cs": (
                caesium_ionization_process(electrons.name),
                caesium_h2_elastic_process(gas.name),
            ),
            "Cs+": (caesium_ion_h2_elastic_process(gas.name),),
        },
        seed=seed,
        **kwargs,
    )
