"""Hydrogen cross sections from the analytic fits of Janev, Reiter and Samm (2003).

R. K. Janev, D. Reiter and U. Samm, "Collision Processes in Low-Temperature
Hydrogen Plasmas", Forschungszentrum Jülich report Jül-4105 (2003), openly
available at https://eirene.de/Documentation/report_4105.pdf. The report gives
its cross sections as analytic fits to critically assessed data; this module
implements the fits for the electron collisions with H2 and the collisions of
H- that a negative-ion source needs, with the equation and table numbers of the
report:

====================================  =========================================  ===================
key                                   reaction                                   report
====================================  =========================================  ===================
``e_h2_vibrational_1``, ``_2``        e + H2(v=0) -> e + H2(v=1, 2)              eq. (74)
``e_h2_singlet_B`` ... ``_Dprime``    e + H2(X, v=0) -> e + H2(B, B', B'', C,    eq. (80), table 15
                                      D, D')
``e_h2_singlet_EF`` ... ``_I``        e + H2(X, v=0) -> e + H2(EF, HH, GK, I)    eq. (81), table 16
``e_h2_triplet_a`` ... ``_d``         e + H2(X, v=0) -> e + H2(a, b, c, e, d)    eq. (95), table 22
``e_h2_ionization``                   e + H2 -> 2e + H2+                         eq. (106)
``e_h2_dissociative_ionization``      e + H2 -> 2e + H+ + H                      eqs. (107a), (107b)
``e_h2_dissociative_attachment_v``    e + H2(v) -> H- + H, v = 0..14             eq. (124), table 27
``e_hminus_detachment``               e + H- -> 2e + H                           eq. (58)
``mutual_neutralization``             H+ + H- -> H(n=2, 3) + H                   eq. (63), table 10
``hminus_h_associative_detachment``   H- + H -> H2 + e                           eq. (71), table 11
``hminus_h_detachment``               H- + H -> 2H + e                           eq. (71), table 11
``proton_h2_charge_exchange``         H+ + H2(v=0) -> H + H2+                    eqs. (144), (145),
                                                                                 table 31
``hminus_h2_detachment``              H- + H2(v=0) -> H + H2 + e                 eq. (159)
``proton_h2_charge_exchange_v``       H+ + H2(v) -> H + H2+, v = 0..14           eqs. (144) to (147),
                                                                                 table 31
``h2plus_dissociative_recombination`` e + H2+ -> H(1s) + H(n >= 2), total        eq. (185)
``h2plus_dissociative_recombination`` e + H2+(v) -> H(1s) + H(n >= 2), v = 0..18 eq. (186), table 38
``_v``
``h3plus_dissociative_recombination`` e + H3+(v=0) -> H2 + H, 3H                 eqs. (230), (231)
``h_h2_vibrational_v``                H + H2(v=0) -> H + H2(v'), v' = 1..5       eqs. (161), (162),
                                                                                 table 34
====================================  =========================================  ===================

Energies are in eV and cross sections in m^2 (the report's are in cm^2).
Electron collisions with H2 are fitted against the electron's energy with the
molecule at rest (``energy_frame="lab"``), the collisions of H- against the
centre-of-mass energy (``energy_frame="center_of_mass"``; for e + H- the two
agree to O(m_e/M)), the collisions of fast H+ and H- with H2 against the
projectile's energy with the molecule at rest (``"lab"``). The report gives the H- polynomial fits (eqs. (63), (71))
against E_CM and as valid from 0.1 eV to 20 keV; the same coefficients are in
HYDHEL (from Janev, Langer, Evans and Post 1987) with the mass of 1 u on their
energy scale, i.e. against E = m_p g^2 / 2 = 2 E_CM. This module follows the
2003 report, so their energy is E_CM.

Each fit's `HydrogenFit.cross_section` tabulates it for the collision
operator: beyond the fit's range of validity the end values hold. Elastic
collisions are outside the report's scope (its section 1), so the elastic
momentum-transfer cross sections of e + H2 and e + H are not here.

The two fast-projectile fits reach the beam energies of a neutral beam
injector: eq. (159) is fitted to measurements from the threshold to the MeV
region; eqs. (144), (145) to about 200 keV, beyond which the fit's own power-law
tail is kept (not the end value), an extrapolation. The report states the
energy of eq. (159) in keV, but its magnitudes (the maximum of 1e-15 cm^2 at 2
to 8 keV, its Figure 34) and its threshold of 2.18 eV hold with the energy in
eV, which this module uses.

The per-level fits are functions of the level: `proton_h2_charge_exchange_fit`,
`h2plus_dissociative_recombination_fit` (no level: the total of eq. (185)) and
`h3plus_dissociative_recombination_fit`, `hydrogen_atom_vibrational_excitation_fit`
(the V-T excitation by H atoms). The dissociative recombinations are
against the electron's energy relative to the ion (``"center_of_mass"``).
Table 25's measured population of H2+(v) formed by electron impact on H2(v=0),
behind eq. (185), is `H2PLUS_ELECTRON_IMPACT_POPULATIONS`.

The electron excitation of H2 starts from H2(X, v=0), as the report's fits do.
The dissociative attachment depends strongly on the vibrational level:
`dissociative_attachment` weights the levels with a
`plasmacoll.vibrational.VibrationalDistribution`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from methodcard import Rule, method
from plasma_params.units import to_unit

from plasmacoll._types import Array
from plasmacoll.cross_sections import CrossSection
from plasmacoll.vibrational import VibrationalDistribution

__all__ = [
    "DISSOCIATIVE_ATTACHMENT_E0",
    "DISSOCIATIVE_ATTACHMENT_LEVELS",
    "H2PLUS_DISSOCIATIVE_RECOMBINATION_LEVELS",
    "H2PLUS_ELECTRON_IMPACT_POPULATIONS",
    "H2_VIBRATIONAL_ENERGIES",
    "H3PLUS_DISSOCIATIVE_RECOMBINATION_BRANCHING",
    "HYDROGEN_ATOM_VIBRATIONAL_EXCITATION",
    "HMINUS_H_COEFFICIENTS",
    "H_MINUS_BINDING_ENERGY",
    "JANEV_2003",
    "JANEV_FITS",
    "MUTUAL_NEUTRALIZATION_COEFFICIENTS",
    "PROTON_H2_CHARGE_EXCHANGE_LEVELS",
    "PROTON_H2_CHARGE_EXCHANGE_MAX_LEVEL",
    "HydrogenFit",
    "dissociative_attachment",
    "dissociative_attachment_fit",
    "dissociative_attachment_levels",
    "h2plus_dissociative_recombination_fit",
    "h3plus_dissociative_recombination_fit",
    "hydrogen_atom_vibrational_excitation_fit",
    "proton_h2_charge_exchange_fit",
]

#: The report the fits come from.
JANEV_2003 = (
    "R. K. Janev, D. Reiter and U. Samm, Collision Processes in Low-Temperature "
    "Hydrogen Plasmas, Forschungszentrum Jülich report Jül-4105 (2003)"
)
_SHORT = "Janev, Reiter and Samm (2003)"

#: 1e-16 cm^2 and 1 cm^2 in m^2.
_A2 = 1.0e-20
_CM2 = 1.0e-4

#: Binding energy of the outer electron of H- [eV] (section 3.1.1).
H_MINUS_BINDING_ENERGY = 0.754

#: Dissociative attachment to H2(X, v): (E_th,v [eV], sigma_v^(0) [1e-16 cm^2]) for
#: v = 0..14, table 27. E_th,v < 0 for v >= 10 (exothermic attachment).
DISSOCIATIVE_ATTACHMENT_LEVELS: tuple[tuple[float, float], ...] = (
    (3.72, 3.22e-5),
    (3.21, 5.18e-4),
    (2.72, 4.16e-3),
    (2.26, 2.20e-2),
    (1.83, 1.22e-1),
    (1.43, 4.53e-1),
    (1.36, 1.51),
    (0.713, 4.48),
    (0.397, 10.1),
    (0.113, 13.9),
    (-0.139, 11.8),
    (-0.354, 8.87),
    (-0.529, 7.11),
    (-0.659, 5.00),
    (-0.736, 3.35),
)
#: The decay energy E_0 [eV] of eq. (124).
DISSOCIATIVE_ATTACHMENT_E0 = 0.45
#: Table 11: the coefficients a_0..a_8 of eq. (71) for H- + H -> H + H + e
#: (``"detachment"``) and H- + H -> H2 + e (``"associative_detachment"``).
HMINUS_H_COEFFICIENTS: dict[str, tuple[float, ...]] = {
    "detachment": (
        -3.61799082e1,
        1.16615172,
        -1.41928602e-1,
        -1.11195959e-2,
        -1.72505995e-3,
        1.59040356e-3,
        -2.53196144e-4,
        1.66978235e-5,
        -4.09725797e-7,
    ),
    "associative_detachment": (
        -3.44152907e1,
        -3.39348209e-1,
        5.66591705e-2,
        -9.05150459e-3,
        7.66060418e-4,
        -4.27126462e-5,
        -1.57273749e-7,
        2.57607677e-7,
        -1.20071919e-8,
    ),
}


def _hydrogen_fit_rules() -> dict:
    """The SymPy rules of the fits of `JANEV_FITS`, one per form (for the tests)."""
    import sympy

    e = sympy.symbols("energy", positive=True)
    f = sympy.Float
    a2 = f(1.0e-20)

    def x_over(delta):
        return e / f(delta)

    def rule(key: str, expr, low: float, high: float) -> Rule:
        return Rule(
            expr,
            implementation=lambda energy: JANEV_FITS[key](energy),
            ranges={"energy": (low, high)},
        )

    x = x_over(0.516)
    vibrational = (
        a2 * f(5.78) / f(0.516) ** 4 / x**2 * (1 - 1 / x) ** (6.11 / f(0.516) ** 0.5)
    )
    x = x_over(12.754)
    bracket = f(3.651e-2) - f(0.8405) / x + f(1.2365) / x**2 + f(2.5236) * sympy.log(x)
    singlet_u = a2 * f(5.984) / (f(12.754) * x) * (1 - 1 / x) ** f(0.550) * bracket
    x = x_over(13.13)
    singlet_g = a2 * f(5.984) * f(0.8322) / (f(13.13) * x) * (1 - 1 / x) ** f(2.71)
    x = x_over(7.93)
    triplet = a2 * f(11.16) / x**3 * (1 - x ** f(-2.33)) ** f(3.78)
    x = x_over(15.42)
    ionization = (
        a2 * f(1.828) / x * (1 - x ** f(-0.92)) ** f(2.19) * sympy.log(f(2.05) * e)
    )
    xg, xu = x_over(18.15), x_over(30.6)
    dissociative = a2 * (
        f(0.02905) / xg ** f(1.25) * (1 - xg ** f(-2.78)) ** f(1.886)
        + f(0.5927) / xu ** f(1.20) * (1 - xu ** f(-1.22)) ** f(3.375)
    )
    detachment = (
        f(1.0e-17)
        * f(2.06)
        / e
        * sympy.log(sympy.E + f(2.335e-4) * e)
        * sympy.exp(-f(13.75) / e ** f(0.868))
        * (1 - (f(0.754) / e) ** 2)
    )
    log_e = sympy.log(e)
    polynomial = f(1.0e-4) * sympy.exp(
        sum(f(a) * log_e**j for j, a in enumerate(HMINUS_H_COEFFICIENTS["detachment"]))
    )
    low = f(18.60) * e ** f(-1.66) * (1 - (f(2.67) / e) ** f(2.53)) ** f(1.93)
    high = (
        f(17.3)
        * sympy.exp(-f(105.0) / e**2)
        / (
            f(1.0e4) * e ** f(-1.12)
            + f(3.64e-4) * e ** f(0.90)
            + f(5.03e-19) * e ** f(4.00)
            + f(5.87e-28) * e ** f(5.50)
        )
    )
    capture = a2 * (low + high)
    stripping = a2 * (
        f(81.10)
        / (e ** f(0.63) * (1 + f(2.03e-6) * e ** f(1.95)))
        * (1 - sympy.exp(-f(0.057) * (e / f(2.18) - 1) ** f(0.94)))
        + f(1.22e3)
        / (e ** f(0.5) * (1 + f(6.91e-4) * e ** f(0.40)))
        * sympy.exp(-f(125.0) / e ** f(0.663))
    )
    return {
        "vibrational": rule("e_h2_vibrational_1", vibrational, 1.0, 100.0),
        "singlet_u": rule("e_h2_singlet_B", singlet_u, 20.0, 1.0e3),
        "singlet_g": rule("e_h2_singlet_EF", singlet_g, 20.0, 1.0e3),
        "triplet": rule("e_h2_triplet_b", triplet, 10.0, 1.0e3),
        "ionization": rule("e_h2_ionization", ionization, 20.0, 1.0e3),
        "dissociative_ionization": rule(
            "e_h2_dissociative_ionization", dissociative, 40.0, 1.0e3
        ),
        "hminus_detachment": rule("e_hminus_detachment", detachment, 2.0, 1.0e3),
        "log_polynomial": rule("hminus_h_detachment", polynomial, 0.2, 1.0e4),
        "proton_h2_charge_exchange": rule(
            "proton_h2_charge_exchange", capture, 5.0, 1.0e5
        ),
        "hminus_h2_detachment": rule("hminus_h2_detachment", stripping, 5.0, 1.0e5),
    }


@method(
    equations={
        "evaluation": r"\sigma(E) = \begin{cases} 0 & E \le E_\mathrm{th} \\ \sigma_\mathrm{fit}\big(\min(\max(E, E_\mathrm{from}), E_\mathrm{to})\big) & E > E_\mathrm{th} \end{cases}, \qquad x = \frac{E}{\Delta E}",
        "vibrational": r"\sigma = \frac{5.78\,\xi}{\Delta E^4}\,\frac{1}{x^2}\Big(1 - \frac1x\Big)^{6.11/\sqrt{\Delta E}} \quad [10^{-16}\,\mathrm{cm}^2], \qquad \text{eq. (74)}",
        "singlet_u": r"\sigma = \frac{5.984}{\Delta E\,x}\Big(1 - \frac1x\Big)^\alpha \Big[A_0 + \frac{A_1}{x} + \frac{A_2}{x^2} + A_3\ln x\Big], \qquad \text{eq. (80), table 15}",
        "singlet_g": r"\sigma = \frac{5.984\,A_1}{\Delta E\,x}\Big(1 - \frac1x\Big)^\alpha, \qquad \text{eq. (81), table 16}",
        "triplet": r"\sigma = \frac{A}{x^3}\big(1 - x^{-\beta}\big)^\gamma, \qquad \text{eq. (95), table 22}",
        "ionization": r"\sigma = \frac{1.828}{x}\big(1 - x^{-0.92}\big)^{2.19}\ln(2.05\,\Delta E\,x), \qquad \Delta E = 15.42\ \mathrm{eV}, \qquad \text{eq. (106)}",
        "dissociative_ionization": r"\sigma = \frac{0.02905}{x_g^{1.25}}\big(1 - x_g^{-2.78}\big)^{1.886} + \frac{0.5927}{x_u^{1.20}}\big(1 - x_u^{-1.22}\big)^{3.375}, \qquad x_g = \frac{E}{18.15\ \mathrm{eV}}, \ x_u = \frac{E}{30.6\ \mathrm{eV}}, \qquad \text{eqs. (107a), (107b)}",
        "hminus_detachment": r"\sigma = \frac{2.06}{E}\ln(e + 2.335\cdot10^{-4}E)\,e^{-13.75/E^{0.868}}\Big(1 - \Big(\frac{0.754}{E}\Big)^2\Big) \quad [10^{-13}\,\mathrm{cm}^2], \qquad \text{eq. (58)}",
        "log_polynomial": r"\ln\sigma[\mathrm{cm}^2] = \sum_{j=0}^{8} a_j (\ln E)^j, \qquad \text{eqs. (63), (71), tables 10, 11}",
        "proton_h2_charge_exchange": r"\sigma = a_1 E^{a_2}\Big(1 - \Big(\frac{E_0}{E}\Big)^{a_3}\Big)^{a_4} e^{-a_5 E^{a_6}} + \frac{b_1 e^{-b_2/E^{b_3}}}{b_4 E^{b_5} + b_6 E^{b_7} + b_8 E^{b_9} + b_{10} E^{b_{11}}}, \qquad \text{eqs. (144), (145), table 31}",
        "hminus_h2_detachment": r"\sigma = \frac{81.10}{E^{0.63}(1 + 2.03\cdot10^{-6}E^{1.95})}\Big(1 - e^{-0.057(E/2.18 - 1)^{0.94}}\Big) + \frac{1.22\cdot10^3}{E^{0.5}(1 + 6.91\cdot10^{-4}E^{0.40})}\,e^{-125/E^{0.663}}, \qquad \text{eq. (159)}",
    },
    assumptions=(
        r"$E$ in eV, $\sigma$ in $10^{-16}$ cm$^2$ unless stated, returned in m$^2$; the fits are evaluated above the threshold only, with the end values beyond $[E_\mathrm{from}, E_\mathrm{to}]$",
        r"e + H$_2$ from H$_2$(X, v = 0), against the electron's energy (lab); the H$^-$ collisions against the centre-of-mass energy; fast H$^+$ and H$^-$ on H$_2$ against the projectile's energy (lab)",
        r"the log-polynomials (eqs. 63, 71) valid from 0.1 eV to 20 keV against $E_\mathrm{cm}$, as the 2003 report gives them (HYDHEL has the same coefficients against $2E_\mathrm{cm}$)",
        r"eqs. (144), (145) fitted to about 200 keV; above, the fit's power-law tail is kept, an extrapolation",
        r"eq. (159) with $E$ in eV, although the report prints keV: its magnitudes and its 2.18 eV threshold hold in eV",
        r"the report's stated accuracy of the fits; elastic collisions are outside its scope",
    ),
    references=(
        "[Janev, Reiter and Samm, Jül-4105 (2003)](https://eirene.de/Documentation/report_4105.pdf)",
    ),
    symbolic=lambda: _hydrogen_fit_rules(),
)
@dataclass(frozen=True)
class HydrogenFit:
    """One analytic cross-section fit of the report.

    Attributes:
        key: The name of the fit in `JANEV_FITS`.
        reaction: The reaction, e.g. ``"e + H2(X, v=0) -> e + H2(B)"``.
        source: Equation and table of the report, e.g. ``"eq. (80), table 15"``.
        threshold: Energy in eV below which the cross section is zero.
        energy_frame: ``"lab"`` (incident energy, target at rest) or
            ``"center_of_mass"``, as for `plasmacoll.CollisionProcess`.
        function: The fit, cross section in m^2 against energy in eV, for
            energies above the threshold.
        valid_from: Lowest energy in eV of the fit's validity (0: the threshold).
        valid_to: Highest energy in eV of the fit's validity.
    """

    key: str
    reaction: str
    source: str
    threshold: float
    energy_frame: str
    function: Callable[[np.ndarray], np.ndarray]
    valid_from: float = 0.0
    valid_to: float = math.inf

    @property
    def label(self) -> str:
        """The reaction and its source, for plots and messages."""
        return f"{self.reaction}: {_SHORT}, {self.source}"

    @method(
        equations={
            "grid": r"E_i \in \{E_\mathrm{th}\} \cup \Big(E_\mathrm{th} + \mathrm{geomspace}\big(10^{-6}E_\mathrm{th},\ E_{\max} - E_\mathrm{th},\ 241\big)\Big), \qquad E_{\max} = \min(\texttt{max\_energy}, E_\mathrm{to})",
        },
        assumptions=(
            r"logarithmic in the energy above the threshold, which resolves the rise there",
            r"for $E_\mathrm{th} = 0$ or $E_\mathrm{from} > E_\mathrm{th}$: 241 logarithmic points from $E_\mathrm{from}$ (or 1 meV) to $E_{\max}$",
            r"the end values below and above the table (`CrossSection`)",
        ),
        components=(
            "plasmacoll.janev.HydrogenFit",
            "plasmacoll.cross_sections.CrossSection",
        ),
    )
    def cross_section(self, max_energy: float = 1.0e4, num: int = 241) -> CrossSection:
        """Tabulate the fit up to ``max_energy`` (eV, or a Quantity) for the collision operator.

        The table starts at the threshold (or at ``valid_from``) and is spaced
        logarithmically in the energy above the threshold, which resolves the
        rise of the cross section there. Below ``valid_from`` and above the last
        point the end values hold (see `plasmacoll.CrossSection`).
        """
        upper = min(to_unit(max_energy, "eV", "max_energy"), self.valid_to)
        if self.threshold <= 0.0 or self.valid_from > self.threshold:
            energy = np.geomspace(self.valid_from or 1.0e-3, upper, num)
            sigma = self.function(energy)
        else:
            offset = np.geomspace(1.0e-6 * self.threshold, upper - self.threshold, num)
            energy = np.concatenate([[self.threshold], self.threshold + offset])
            sigma = self(energy)
        return CrossSection(
            energy=energy, sigma=sigma, threshold=self.threshold, label=self.label
        )

    def __call__(self, energy: Array | float) -> np.ndarray:
        """Return the fit in m^2 at ``energy`` (eV), zero at and below the threshold."""
        energy = np.asarray(energy, dtype=float)
        above = energy > self.threshold
        # evaluate above the threshold only (the fits are singular or complex below),
        # with the end values beyond the range of validity, as the table has them
        lower = max(self.valid_from, self.threshold * (1.0 + 1.0e-12), 1.0e-12)
        safe = np.clip(np.where(above, energy, lower), lower, self.valid_to)
        return np.where(above, self.function(safe), 0.0)


# --------------------------------------------------------------------------- #
# The fit functions, in the report's units (cm^2), converted to m^2.
# --------------------------------------------------------------------------- #
def _vibrational(delta_e: float, xi: float) -> Callable[[np.ndarray], np.ndarray]:
    """Eq. (74): 5.78 xi / dE^4 / x^2 (1 - 1/x)^(6.11/sqrt(dE)) [1e-16 cm^2]."""

    def fit(energy: np.ndarray) -> np.ndarray:
        x = energy / delta_e
        power = 6.11 / math.sqrt(delta_e)
        return _A2 * 5.78 * xi / delta_e**4 / x**2 * (1.0 - 1.0 / x) ** power

    return fit


def _singlet_u(
    delta_e: float, alpha: float, a: Sequence[float]
) -> Callable[[np.ndarray], np.ndarray]:
    """Eq. (80): dipole-allowed X -> N 1Lambda_u, table 15."""

    def fit(energy: np.ndarray) -> np.ndarray:
        x = energy / delta_e
        bracket = a[0] + a[1] / x + a[2] / x**2 + a[3] * np.log(x)
        return _A2 * 5.984 / (delta_e * x) * (1.0 - 1.0 / x) ** alpha * bracket

    return fit


def _singlet_g(
    delta_e: float, alpha: float, a1: float
) -> Callable[[np.ndarray], np.ndarray]:
    """Eq. (81): symmetry-forbidden X -> N 1Lambda_g, table 16."""

    def fit(energy: np.ndarray) -> np.ndarray:
        x = energy / delta_e
        return _A2 * 5.984 * a1 / (delta_e * x) * (1.0 - 1.0 / x) ** alpha

    return fit


def _triplet(
    delta_e: float, a: float, beta: float, gamma: float
) -> Callable[[np.ndarray], np.ndarray]:
    """Eq. (95): X -> N 3Lambda, A / x^3 (1 - 1/x^beta)^gamma [1e-16 cm^2], table 22."""

    def fit(energy: np.ndarray) -> np.ndarray:
        x = energy / delta_e
        return _A2 * a / x**3 * (1.0 - x**-beta) ** gamma

    return fit


def _ionization(energy: np.ndarray) -> np.ndarray:
    """Eq. (106): e + H2 -> 2e + H2+, with C_0 = 2.05 dE and dE = 15.42 eV."""
    delta_e = 15.42
    x = energy / delta_e
    return _A2 * 1.828 / x * (1.0 - x**-0.92) ** 2.19 * np.log(2.05 * delta_e * x)


def _dissociative_ionization(energy: np.ndarray) -> np.ndarray:
    """Eqs. (107a) + (107b): via H2+(2Sigma_g, dE = 18.15 eV) and H2+(2Sigma_u, 30.6 eV)."""
    xg = energy / 18.15
    sigma_g = np.where(
        xg > 1.0,
        0.02905 / xg**1.25 * (1.0 - np.maximum(xg, 1.0) ** -2.78) ** 1.886,
        0.0,
    )
    xu = energy / 30.6
    sigma_u = np.where(
        xu > 1.0,
        0.5927 / xu**1.20 * (1.0 - np.maximum(xu, 1.0) ** -1.22) ** 3.375,
        0.0,
    )
    return _A2 * (sigma_g + sigma_u)


def _hminus_detachment(energy: np.ndarray) -> np.ndarray:
    """Eq. (58): e + H- -> 2e + H [1e-13 cm^2]."""
    return (
        1.0e-13
        * _CM2
        * 2.06
        / energy
        * np.log(math.e + 2.335e-4 * energy)
        * np.exp(-13.75 / energy**0.868)
        * (1.0 - (H_MINUS_BINDING_ENERGY / energy) ** 2)
    )


#: Table 31: (E_0v [eV], (a_1..a_6), (b_1..b_11)) of eqs. (145a), (145b) for
#: H+ + H2(X, v) -> H + H2+, v = 0..8 (E_0v the lab-frame threshold).
PROTON_H2_CHARGE_EXCHANGE_LEVELS: tuple[
    tuple[float, tuple[float, ...], tuple[float, ...]], ...
] = (
    (2.67, (18.60, -1.66, 2.53, 1.93, 0.0, 0.0),
     (17.3, 105.0, 2.0, 1.0e4, -1.12, 3.64e-4, 0.90, 5.03e-19, 4.00, 5.87e-28, 5.50)),
    (1.74, (2.51, -0.56, 4.21, 4.07, 1.0e-5, 1.00),
     (58.0, 11.28, 0.246, 1.00, 0.00, 3.92e-5, 1.11, 4.95e-17, 3.65, 3.88e-26, 5.20)),
    (1.17, (3.01, -0.63, 7.04, 10.74, 1.0e-5, 1.00),
     (26.53, 25.20, 0.65, 1.00, 0.00, 1.56e-6, 1.45, 5.50e-19, 4.00, 8.50e-27, 5.30)),
    (0.48, (4.50, -0.57, 5.00, 14.62, 1.0e-5, 1.00),
     (39.50, 9.35, 0.51, 1.00, 0.00, 5.32e-7, 1.60, 3.52e-20, 4.25, 3.50e-27, 5.40)),
    (0.0, (24.0, 0.32, 0.0, 0.0, 0.145, 1.84),
     (10.8, 0.0, 0.0, 1.00, -0.297, 2.92e-4, 0.76, 4.93e-11, 2.35, 2.62e-27, 5.50)),
    (0.0, (11.75, 0.092, 0.0, 0.0, 3.86e-3, 2.86),
     (20.0, 0.0, 0.0, 1.00, -0.193, 1.36e-5, 1.15, 4.46e-12, 2.61, 4.31e-27, 5.50)),
    (0.0, (11.58, 0.091, 0.0, 0.0, 3.84e-3, 2.87),
     (20.04, 0.0, 0.0, 1.00, -0.192, 1.34e-5, 1.15, 4.46e-12, 2.61, 4.31e-27, 5.50)),
    (0.0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
     (33.0, 0.0, 0.0, 1.00, -0.022, 1.22e-2, 0.36, 6.51e-8, 1.78, 3.25e-23, 4.86)),
    (0.0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
     (30.0, 0.0, 0.0, 1.00, -0.017, 1.87e-2, 0.375, 9.0e-10, 2.18, 1.85e-25, 5.25)),
)  # fmt: skip
#: The highest level of the charge-exchange fits (eqs. (146), (147) for v >= 9).
PROTON_H2_CHARGE_EXCHANGE_MAX_LEVEL = 14


def _charge_exchange_table31(level: int) -> Callable[[np.ndarray], np.ndarray]:
    """Eqs. (144), (145) with the parameters of table 31 [m^2], E the proton's lab energy."""
    e0, (a1, a2, a3, a4, a5, a6), b = PROTON_H2_CHARGE_EXCHANGE_LEVELS[level]
    b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11 = b

    def fit(energy: np.ndarray) -> np.ndarray:
        low = (
            a1
            * energy**a2
            * (1.0 - (e0 / energy) ** a3) ** a4
            * np.exp(-a5 * energy**a6)
        )
        high = (
            b1
            * np.exp(-b2 / energy**b3)
            / (b4 * energy**b5 + b6 * energy**b7 + b8 * energy**b9 + b10 * energy**b11)
        )
        return _A2 * (low + high)

    return fit


def _hminus_h2_detachment(energy: np.ndarray) -> np.ndarray:
    """Eq. (159): H- + H2(v=0) -> H + H2 + e [1e-16 cm^2], E the H-'s lab energy in eV."""
    low = (
        81.10
        / (energy**0.63 * (1.0 + 2.03e-6 * energy**1.95))
        * (1.0 - np.exp(-0.057 * (energy / 2.18 - 1.0) ** 0.94))
    )
    high = (
        1.22e3
        / (energy**0.5 * (1.0 + 6.91e-4 * energy**0.40))
        * np.exp(-125.0 / energy**0.663)
    )
    return _A2 * (low + high)


def _log_polynomial(*coefficients: float) -> Callable[[np.ndarray], np.ndarray]:
    """Eqs. (63) and (71): ln sigma[cm^2] = sum_j a_j (ln E)^j."""

    def fit(energy: np.ndarray) -> np.ndarray:
        log_e = np.log(energy)
        return _CM2 * np.exp(sum(a * log_e**j for j, a in enumerate(coefficients)))

    return fit


#: Table 10: the coefficients a_0..a_8 of eq. (63) for the mutual neutralization
#: H+ + H- -> H(n) + H into n = 2 and n = 3.
MUTUAL_NEUTRALIZATION_COEFFICIENTS: dict[int, tuple[float, ...]] = {
    2: (
        -3.49880888e1,
        2.15245051e-1,
        -2.35628664e-2,
        5.49471553e-2,
        5.37932888e-3,
        -6.05507021e-3,
        9.99168329e-4,
        -6.63625564e-5,
        1.61228385e-6,
    ),
    3: (
        -3.11479336e1,
        -7.73020527e-1,
        5.49204378e-2,
        -2.73324984e-3,
        -1.22831288e-3,
        4.35049828e-4,
        -6.21659501e-5,
        4.12046807e-6,
        -1.039784996e-7,
    ),
}


def _mutual_neutralization(energy: np.ndarray) -> np.ndarray:
    """Eq. (63): the sum of the n = 2 and n = 3 channels."""
    n2, n3 = (_log_polynomial(*MUTUAL_NEUTRALIZATION_COEFFICIENTS[n]) for n in (2, 3))
    return n2(energy) + n3(energy)


#: Table 15: (dE [eV], alpha, A1..A4) of the dipole-allowed singlet excitations.
_SINGLET_U = {
    "B": ("B 1Sigma_u", 12.754, 0.550, (3.651e-2, -0.8405, 1.2365, 2.5236)),
    "Bprime": ("B' 1Sigma_u", 14.85, 0.550, (6.827e-3, -0.1572, 0.23122, 0.47191)),
    "Bdoubleprime": (
        "B'' 1Sigma_u",
        15.47,
        0.550,
        (2.446e-3, -5.631e-2, 6.2846e-2, 0.16908),
    ),
    "C": ("C 1Pi_u", 13.29, 0.552, (3.653e-2, -0.8398, 1.2368, 2.8740)),
    "D": ("D 1Pi_u", 14.996, 0.552, (8.913e-3, -0.2049, 0.30178, 0.70126)),
    "Dprime": ("D' 1Pi_u", 15.555, 0.552, (3.872e-3, -8.902e-2, 0.13110, 0.30464)),
}
#: Table 16: (dE [eV], alpha, A1) of the symmetry-forbidden singlet excitations
#: (alpha and A1 of GK are the report's estimates).
_SINGLET_G = {
    "EF": ("EF 1Sigma_g", 13.13, 2.71, 0.8322),
    "HH": ("HHbar 1Sigma_g", 14.98, 2.71, 2.913e-2),
    "GK": ("GK 1Sigma_g", 14.816, 2.75, 1.43e-2),
    "I": ("I 1Pi_g", 14.824, 2.80, 5.409e-2),
}
#: Table 22: (dE [eV], A, beta, gamma) of the triplet excitations.
_TRIPLET = {
    "a": ("a 3Sigma_g", 11.72, 0.544, 4.5, 1.55),
    "b": ("b 3Sigma_u", 7.93, 11.16, 2.33, 3.78),
    "c": ("c 3Pi_u", 11.72, 1.43, 5.5, 1.65),
    "e": ("e 3Sigma_u", 13.0, 0.190, 4.5, 1.60),
    "d": ("d 3Pi_u", 13.6, 0.375, 5.5, 1.75),
}


def _fits() -> dict[str, HydrogenFit]:
    fits = [
        HydrogenFit(
            "e_h2_vibrational_1", "e + H2(v=0) -> e + H2(v=1)", "eq. (74)",
            0.516, "lab", _vibrational(0.516, 1.0),
        ),
        HydrogenFit(
            "e_h2_vibrational_2", "e + H2(v=0) -> e + H2(v=2)", "eq. (74)",
            1.003, "lab", _vibrational(1.003, 0.628),
        ),
    ]  # fmt: skip
    for key, (state, delta_e, alpha, a) in _SINGLET_U.items():
        fits.append(
            HydrogenFit(
                f"e_h2_singlet_{key}", f"e + H2(X, v=0) -> e + H2({state})",
                "eq. (80), table 15", delta_e, "lab", _singlet_u(delta_e, alpha, a),
            )
        )  # fmt: skip
    for key, (state, delta_e, alpha, a1) in _SINGLET_G.items():
        fits.append(
            HydrogenFit(
                f"e_h2_singlet_{key}", f"e + H2(X, v=0) -> e + H2({state})",
                "eq. (81), table 16", delta_e, "lab", _singlet_g(delta_e, alpha, a1),
            )
        )  # fmt: skip
    for key, (state, delta_e, a, beta, gamma) in _TRIPLET.items():
        products = "H(1s) + H(1s)" if key == "b" else f"H2({state})"
        fits.append(
            HydrogenFit(
                f"e_h2_triplet_{key}", f"e + H2(X, v=0) -> e + {products}",
                "eq. (95), table 22", delta_e, "lab", _triplet(delta_e, a, beta, gamma),
            )
        )  # fmt: skip
    fits += [
        HydrogenFit(
            "e_h2_ionization", "e + H2 -> 2e + H2+", "eq. (106)",
            15.42, "lab", _ionization,
        ),
        HydrogenFit(
            "e_h2_dissociative_ionization", "e + H2 -> 2e + H+ + H",
            "eqs. (107a) and (107b)", 18.15, "lab", _dissociative_ionization,
        ),
        HydrogenFit(
            "e_hminus_detachment", "e + H- -> 2e + H", "eq. (58)",
            H_MINUS_BINDING_ENERGY, "center_of_mass", _hminus_detachment,
        ),
        HydrogenFit(
            "mutual_neutralization", "H+ + H- -> H(n=2, 3) + H",
            "eq. (63), table 10", 0.0, "center_of_mass", _mutual_neutralization,
            valid_from=0.1, valid_to=2.0e4,
        ),
        HydrogenFit(
            "hminus_h_associative_detachment", "H- + H -> H2 + e",
            "eq. (71), table 11", 0.0, "center_of_mass",
            _log_polynomial(*HMINUS_H_COEFFICIENTS["associative_detachment"]),
            valid_from=0.1, valid_to=2.0e4,
        ),
        HydrogenFit(
            "hminus_h_detachment", "H- + H -> H + H + e", "eq. (71), table 11",
            0.0, "center_of_mass",
            _log_polynomial(*HMINUS_H_COEFFICIENTS["detachment"]),
            valid_from=0.1, valid_to=2.0e4,
        ),
        HydrogenFit(
            "proton_h2_charge_exchange", "H+ + H2(v=0) -> H + H2+",
            "eqs. (144) and (145), table 31", 2.67, "lab", _charge_exchange_table31(0),
        ),
        HydrogenFit(
            "hminus_h2_detachment", "H- + H2(v=0) -> H + H2 + e", "eq. (159)",
            2.18, "lab", _hminus_h2_detachment,
        ),
    ]  # fmt: skip
    return {fit.key: fit for fit in fits}


#: Every fit of the module by key (see the module docstring); the dissociative
#: attachment levels are `dissociative_attachment_fit`.
JANEV_FITS: dict[str, HydrogenFit] = _fits()


def _attachment_rules() -> dict:
    """The SymPy rule of `dissociative_attachment_fit` at v = 5 (for the tests)."""
    import sympy

    e = sympy.symbols("energy", positive=True)
    rule = sympy.Float(0.453e-20) * sympy.exp(
        -(e - sympy.Float(1.43)) / sympy.Float(0.45)
    )
    return {
        "attachment": Rule(
            rule,
            implementation=lambda energy: dissociative_attachment_fit(5)(energy),
            ranges={"energy": (1.5, 10.0)},
        )
    }


@method(
    equations={
        "attachment": r"\sigma_v(E) = \sigma_v^{(0)}\exp\Big(-\frac{E - |E_{\mathrm{th},v}|}{E_0}\Big), \qquad E \ge |E_{\mathrm{th},v}|, \qquad E_0 = 0.45\ \mathrm{eV}",
    },
    assumptions=(
        r"$v = 0..14$, thresholds and peak values $\sigma_v^{(0)}$ of table 27; $|E_{\mathrm{th},v}|$ also for the exothermic levels $v \ge 10$, as printed",
        r"the prefactor of eq. (125), 2.95 times the Maxwellian average of this fit, is not used: rate coefficients come from the cross section",
    ),
    references=(
        "[Janev, Reiter and Samm, Jül-4105 (2003)](https://eirene.de/Documentation/report_4105.pdf), eq. (124), table 27",
    ),
    symbolic=lambda: _attachment_rules(),
)
def dissociative_attachment_fit(level: int) -> HydrogenFit:
    """The dissociative attachment e + H2(X, v) -> H- + H of one level, eq. (124).

    sigma_v(E) = sigma_v^(0) exp(-(E - |E_th,v|) / E_0) above |E_th,v|, with
    E_0 = 0.45 eV and the thresholds and peak values of table 27. The report
    writes the fit, and its rate coefficient (eq. (125)), with |E_th,v| also for
    the exothermic levels v >= 10, whose E_th,v < 0; it is used as printed.

    Eq. (125) has the temperature dependence of the Maxwellian average of this
    fit, but its prefactor, 1.972e-8 cm^3/s per 1e-16 cm^2 and eV^(1/2), is
    2.95 times sqrt(8 e / (pi m_e)) = 0.669e-8 of that average; compute rate
    coefficients from the cross section (`plasmacoll.rate_coefficient`).

    Args:
        level: The vibrational level v, 0 to 14.
    """
    if not 0 <= level < len(DISSOCIATIVE_ATTACHMENT_LEVELS):
        raise ValueError(
            f"level must be in [0, {len(DISSOCIATIVE_ATTACHMENT_LEVELS) - 1}]"
        )
    threshold_v, peak = DISSOCIATIVE_ATTACHMENT_LEVELS[level]
    onset = abs(threshold_v)

    def fit(energy: np.ndarray) -> np.ndarray:
        return _A2 * peak * np.exp(-(energy - onset) / DISSOCIATIVE_ATTACHMENT_E0)

    return HydrogenFit(
        f"e_h2_dissociative_attachment_{level}",
        f"e + H2(X, v={level}) -> H- + H",
        "eq. (124), table 27",
        onset,
        "lab",
        fit,
    )


def dissociative_attachment_levels(max_energy: float = 30.0) -> list[CrossSection]:
    """The tabulated dissociative attachment cross sections of v = 0..14.

    The table of each level starts at the peak value at its onset |E_th,v|
    (zero below it) and ends at ``max_energy`` (eV, or a Quantity), where the
    exponential has fallen by many orders of magnitude.
    """
    max_energy = to_unit(max_energy, "eV", "max_energy")
    tables = []
    for level in range(len(DISSOCIATIVE_ATTACHMENT_LEVELS)):
        fit = dissociative_attachment_fit(level)
        offset = np.geomspace(1.0e-5, max_energy - fit.threshold, 161)
        energy = np.concatenate([[fit.threshold], fit.threshold + offset])
        sigma = fit.function(energy)
        tables.append(
            CrossSection(
                energy=energy, sigma=sigma, threshold=fit.threshold, label=fit.label
            )
        )
    return tables


@method(
    equations={
        "mixture": r"\sigma_\mathrm{DA}(E) = \frac{\sum_v n_v\,\sigma_v(E)}{\sum_v n_v}, \qquad v = 0..14",
    },
    assumptions=(
        r"one table per level: its onset plus 161 logarithmic offsets from $10^{-5}$ eV to 30 eV $- |E_{\mathrm{th},v}|$, the last value beyond",
        r"the populations of a prescribed `VibrationalDistribution` (15 levels of H$_2$(X))",
    ),
    components=(
        "plasmacoll.janev.dissociative_attachment_fit",
        "plasmacoll.cross_sections.CrossSection.vibrational_mixture",
    ),
)
def dissociative_attachment(
    distribution: VibrationalDistribution, label: str = ""
) -> CrossSection:
    """The dissociative attachment to H2 over a vibrational population, eq. (124).

    ``sum_v n_v sigma_v(E)`` with the populations of ``distribution`` (15 levels,
    v = 0..14, e.g. ``VibrationalDistribution.h2_ground_state_from_kelvin(5000)``),
    as one cross section per H2 molecule.

    Raises:
        ValueError: If the distribution does not have the 15 levels of H2(X).
    """
    if distribution.num_levels != len(DISSOCIATIVE_ATTACHMENT_LEVELS):
        raise ValueError(
            f"the distribution has {distribution.num_levels} levels, the fits "
            f"{len(DISSOCIATIVE_ATTACHMENT_LEVELS)} (v = 0..14)"
        )
    return CrossSection.vibrational_mixture(
        dissociative_attachment_levels(),
        distribution.populations,
        label=label
        or (
            f"e + H2(v) -> H- + H at T_vib = {distribution.temperature_ev:.3g} eV: "
            f"{_SHORT}, eq. (124), table 27"
        ),
    )


# --------------------------------------------------------------------------- #
# H+ + H2(v) charge exchange, eqs. (144) to (147), table 31.
# --------------------------------------------------------------------------- #


def _charge_exchange_resonant(level: int) -> Callable[[np.ndarray], np.ndarray]:
    """Eqs. (146), (147) for v >= 9 [m^2], E the proton's lab energy."""
    f = 1.0 if level == 9 else 1.97 / (level - 8) ** 1.23

    def fit(energy: np.ndarray) -> np.ndarray:
        return (
            _A2
            * 27.0
            * f
            / (energy**0.033 + 9.85e-10 * energy**2.16 + 1.66e-25 * f * energy**5.25)
        )

    return fit


def _charge_exchange_rules() -> dict:
    """The SymPy rules of `proton_h2_charge_exchange_fit` at v = 5 and 10 (for the tests)."""
    import sympy

    e = sympy.symbols("energy", positive=True)
    f = sympy.Float
    low = f(11.75) * e ** f(0.092) * sympy.exp(-f(3.86e-3) * e ** f(2.86))
    high = f(20.0) / (
        e ** f(-0.193)
        + f(1.36e-5) * e ** f(1.15)
        + f(4.46e-12) * e ** f(2.61)
        + f(4.31e-27) * e ** f(5.50)
    )
    fv = f(1.97) / f(2) ** f(1.23)
    resonant = (
        f(27.0)
        * fv
        / (e ** f(0.033) + f(9.85e-10) * e ** f(2.16) + f(1.66e-25) * fv * e ** f(5.25))
    )
    return {
        "table31": Rule(
            f(1.0e-20) * (low + high),
            implementation=lambda energy: proton_h2_charge_exchange_fit(5)(energy),
            ranges={"energy": (0.1, 1.0e5)},
        ),
        "resonant": Rule(
            f(1.0e-20) * resonant,
            implementation=lambda energy: proton_h2_charge_exchange_fit(10)(energy),
            ranges={"energy": (0.1, 1.0e5)},
        ),
    }


@method(
    equations={
        "table31": r"\sigma_v = a_1 E^{a_2}\Big(1 - \Big(\frac{E_{0v}}{E}\Big)^{a_3}\Big)^{a_4} e^{-a_5 E^{a_6}} + \frac{b_1 e^{-b_2/E^{b_3}}}{b_4 E^{b_5} + b_6 E^{b_7} + b_8 E^{b_9} + b_{10} E^{b_{11}}} \quad [10^{-16}\,\mathrm{cm}^2], \qquad v \le 8, \ \text{eqs. (144), (145), table 31}",
        "resonant": r"\sigma_v = \frac{27.0\,f(v)}{E^{0.033} + 9.85\cdot10^{-10}E^{2.16} + 1.66\cdot10^{-25}f(v)E^{5.25}}, \qquad f(9) = 1, \ f(v \ge 10) = \frac{1.97}{(v - 8)^{1.23}}, \qquad \text{eqs. (146), (147)}",
    },
    assumptions=(
        r"$E$ the proton's energy with the molecule at rest (lab) in eV; total over the final $v'$ of H$_2^+$",
        r"valid from the threshold $E_{0v}$ (thermal energies for the exothermic $v \ge 4$) to about 200 keV; above, the fit's power-law tail is kept, an extrapolation",
        r"the report's 10 to 20 % accuracy for v = 0; the $v \ge 1$ fits rest on IOSA and trajectory surface-hopping calculations",
    ),
    references=(
        "[Janev, Reiter and Samm, Jül-4105 (2003)](https://eirene.de/Documentation/report_4105.pdf), eqs. (144) to (147), table 31",
    ),
    symbolic=lambda: _charge_exchange_rules(),
)
def proton_h2_charge_exchange_fit(level: int) -> HydrogenFit:
    """The charge exchange H+ + H2(X, v) -> H + H2+ of one level, eqs. (144) to (147).

    The total over the final levels of H2+, against the proton's energy with the
    molecule at rest. Table 31 gives the parameters of eqs. (145a), (145b) for
    v = 0..8 (endothermic up to v = 3, with the lab threshold E_0v); eqs. (146),
    (147) are the resonant v >= 9. Above 20 to 25 keV all levels approach v = 0,
    the report says; the fits do so within 20 % up to v = 9, while eqs. (146),
    (147) give 0.77 (v = 10) down to 0.21 (v = 14) of v = 0 at 50 keV.

    Args:
        level: The vibrational level v of H2, 0 to 14.
    """
    if not 0 <= level <= PROTON_H2_CHARGE_EXCHANGE_MAX_LEVEL:
        raise ValueError(f"level must be in [0, {PROTON_H2_CHARGE_EXCHANGE_MAX_LEVEL}]")
    if level < len(PROTON_H2_CHARGE_EXCHANGE_LEVELS):
        threshold = PROTON_H2_CHARGE_EXCHANGE_LEVELS[level][0]
        function, source = (
            _charge_exchange_table31(level),
            "eqs. (144), (145), table 31",
        )
    else:
        threshold = 0.0
        function, source = _charge_exchange_resonant(level), "eqs. (146), (147)"
    return HydrogenFit(
        f"proton_h2_charge_exchange_{level}",
        f"H+ + H2(X, v={level}) -> H + H2+",
        source,
        threshold,
        "lab",
        function,
        valid_from=0.0 if threshold > 0.0 else 1.0e-2,
        valid_to=2.0e5,
    )


# --------------------------------------------------------------------------- #
# Dissociative recombination of H2+ (eqs. (185), (186)) and H3+ (eqs. (230), (231)).
# --------------------------------------------------------------------------- #

#: Table 38: (A, a, alpha, b, beta, E_c [eV]) of eq. (186) for e + H2+(v), v = 0..18;
#: b = 0 (no resonance term) for v >= 8, where the table has none.
H2PLUS_DISSOCIATIVE_RECOMBINATION_LEVELS: tuple[tuple[float, ...], ...] = (
    (3.758, 0.69, 1.37, 0.350, 0.12, 9.0),
    (5.037, 0.56, 1.54, 0.422, 0.18, 7.0),
    (2.505, 0.66, 1.82, 1.391, 0.22, 5.5),
    (4.575, 0.0025, 3.12, 1.292, 0.28, 4.5),
    (16.72, 0.011, 3.12, 0.443, 0.66, 3.5),
    (34.04, 0.026, 3.14, 0.199, 0.60, 2.5),
    (28.32, 0.018, 3.14, 1.708, 0.80, 2.0),
    (52.83, 0.056, 3.14, 0.269, 0.85, 1.5),
    (85.23, 0.17, 2.96, 0.0, 0.0, 0.0),
    (133.43, 0.43, 2.85, 0.0, 0.0, 0.0),
    (114.37, 0.41, 2.84, 0.0, 0.0, 0.0),
    (92.04, 0.71, 2.52, 0.0, 0.0, 0.0),
    (66.71, 0.52, 2.58, 0.0, 0.0, 0.0),
    (50.65, 0.39, 2.68, 0.0, 0.0, 0.0),
    (37.58, 0.38, 2.58, 0.0, 0.0, 0.0),
    (28.86, 0.37, 2.56, 0.0, 0.0, 0.0),
    (21.29, 0.40, 2.56, 0.0, 0.0, 0.0),
    (10.46, 0.37, 2.55, 0.0, 0.0, 0.0),
    (3.16, 0.44, 2.50, 0.0, 0.0, 0.0),
)
#: Table 25, "Ref. [148]": the populations of H2+(v') formed by electron impact on
#: H2(v = 0), v' = 0..18, measured; the population behind the total of eq. (185).
H2PLUS_ELECTRON_IMPACT_POPULATIONS: tuple[float, ...] = (
    0.119, 0.190, 0.188, 0.152, 0.125, 0.075, 0.052, 0.037, 0.024, 0.016,
    0.0117, 0.0082, 0.0057, 0.00374, 0.00258, 0.00175, 0.00109, 0.00056, 0.00012,
)  # fmt: skip
#: Section 8.1.3: the branching of e + H3+(v=0) below 0.3 eV into H2 + H and 3H.
H3PLUS_DISSOCIATIVE_RECOMBINATION_BRANCHING: dict[str, float] = {
    "H2 + H": 0.24,
    "H + H + H": 0.76,
}


def _h2plus_dr(
    big_a: float, a: float, alpha: float, b: float, beta: float, e_c: float
) -> Callable[[np.ndarray], np.ndarray]:
    """Eqs. (185), (186) [m^2], E the collision energy in eV."""

    def fit(energy: np.ndarray) -> np.ndarray:
        direct = 1.0 / (energy**0.665 * (1.0 + 1.1 * energy**0.512 + a * energy**alpha))
        return _A2 * big_a * (direct + b * np.exp(-beta * (energy - e_c) ** 2))

    return fit


def _h2plus_total(energy: np.ndarray) -> np.ndarray:
    """Eq. (185) [m^2]: as eq. (186) with 1.10, 0.011, 3.10 and the resonance at 6.05 eV."""
    direct = 1.0 / (energy**0.665 * (1.0 + 1.10 * energy**0.512 + 0.011 * energy**3.10))
    return _A2 * 17.3 * (direct + 0.133 * np.exp(-0.35 * (energy - 6.05) ** 2))


def _h3plus_dr(energy: np.ndarray) -> np.ndarray:
    """Eqs. (230), (231) [m^2], E the relative energy in eV."""
    low = 3.00 / (energy**0.725 * (1.0 + 4.45 * energy**1.20))
    below = 0.0646 * energy**1.478
    above = 634.22 / energy**2.605
    return _A2 * (low + 1.0 / (1.0 / below + 1.0 / above))


def _recombination_rules() -> dict:
    """The SymPy rules of the dissociative recombination fits (for the tests)."""
    import sympy

    e = sympy.symbols("energy", positive=True)
    f = sympy.Float
    total = f(17.3) * (
        1 / (e ** f(0.665) * (1 + f(1.10) * e ** f(0.512) + f(0.011) * e ** f(3.10)))
        + f(0.133) * sympy.exp(-f(0.35) * (e - f(6.05)) ** 2)
    )
    level = f(34.04) * (
        1 / (e ** f(0.665) * (1 + f(1.1) * e ** f(0.512) + f(0.026) * e ** f(3.14)))
        + f(0.199) * sympy.exp(-f(0.60) * (e - f(2.5)) ** 2)
    )
    a2 = f(1.0e-20)
    return {
        "h2plus_total": Rule(
            a2 * total,
            implementation=lambda energy: h2plus_dissociative_recombination_fit()(
                energy
            ),
            ranges={"energy": (0.01, 10.0)},
        ),
        "h2plus_level": Rule(
            a2 * level,
            implementation=lambda energy: h2plus_dissociative_recombination_fit(5)(
                energy
            ),
            ranges={"energy": (0.01, 10.0)},
        ),
    }


def _h3plus_rules() -> dict:
    """The SymPy rule of `h3plus_dissociative_recombination_fit` (for the tests)."""
    import sympy

    e = sympy.symbols("energy", positive=True)
    f = sympy.Float
    high = 1 / (1 / (f(0.0646) * e ** f(1.478)) + e ** f(2.605) / f(634.22))
    h3 = f(3.00) / (e ** f(0.725) * (1 + f(4.45) * e ** f(1.20))) + high
    return {
        "h3plus": Rule(
            f(1.0e-20) * h3,
            implementation=lambda energy: h3plus_dissociative_recombination_fit()(
                energy
            ),
            ranges={"energy": (1.0e-3, 30.0)},
        )
    }


@method(
    equations={
        "h2plus_total": r"\sigma_\mathrm{DR}^\mathrm{tot} = 17.3\Big\{\frac{1}{E^{0.665}(1 + 1.10E^{0.512} + 0.011E^{3.10})} + 0.133\,e^{-0.35(E - 6.05)^2}\Big\} \quad [10^{-16}\,\mathrm{cm}^2], \qquad \text{eq. (185)}",
        "h2plus_level": r"\sigma_\mathrm{DR}(v) = A\Big\{\frac{1}{E^{0.665}(1 + 1.1E^{0.512} + aE^\alpha)} + b\,e^{-\beta(E - E_c)^2}\Big\}, \qquad \text{eq. (186), table 38}",
    },
    assumptions=(
        r"$E$ the electron's energy relative to the ion in eV (centre of mass, equal to the lab energy to $O(m_e/M)$)",
        r"e + H$_2^+$: eq. (185) is the total over the measured H$_2^+$ population of table 25 (Ref. [148]), valid from 0.01 to 10 eV, 10 to 15 % accuracy up to 3 eV; eq. (186) per level v = 0..18 from MQDT calculations normalised to it, the resonance term only for $v \le 7$",
        r"beyond the range of validity the end values hold (`HydrogenFit`)",
    ),
    references=(
        "[Janev, Reiter and Samm, Jül-4105 (2003)](https://eirene.de/Documentation/report_4105.pdf), eqs. (185), (186), tables 25, 38",
    ),
    symbolic=lambda: _recombination_rules(),
)
def h2plus_dissociative_recombination_fit(level: int | None = None) -> HydrogenFit:
    """The dissociative recombination e + H2+(v) -> H + H(n >= 2), eqs. (185), (186).

    Args:
        level: The vibrational level v of H2+, 0 to 18 (eq. (186), table 38);
            ``None`` for the total over the population of H2+ formed by
            electron impact on H2(v = 0) (eq. (185)), which the measurements
            have.
    """
    if level is None:
        return HydrogenFit(
            "h2plus_dissociative_recombination",
            "e + H2+ -> H(1s) + H(n >= 2)",
            "eq. (185)",
            0.0,
            "center_of_mass",
            _h2plus_total,
            valid_from=0.01,
            valid_to=10.0,
        )
    if not 0 <= level < len(H2PLUS_DISSOCIATIVE_RECOMBINATION_LEVELS):
        raise ValueError(
            f"level must be in [0, {len(H2PLUS_DISSOCIATIVE_RECOMBINATION_LEVELS) - 1}]"
        )
    return HydrogenFit(
        f"h2plus_dissociative_recombination_{level}",
        f"e + H2+(v={level}) -> H(1s) + H(n >= 2)",
        "eq. (186), table 38",
        0.0,
        "center_of_mass",
        _h2plus_dr(*H2PLUS_DISSOCIATIVE_RECOMBINATION_LEVELS[level]),
        valid_from=0.01,
        valid_to=10.0,
    )


@method(
    equations={
        "h3plus": r"\sigma_\mathrm{DR} = \frac{3.00}{E^{0.725}(1 + 4.45E^{1.20})} + \Big(\frac{1}{0.0646E^{1.478}} + \frac{E^{2.605}}{634.22}\Big)^{-1} \quad [10^{-16}\,\mathrm{cm}^2], \qquad \text{eqs. (230), (231)}",
    },
    assumptions=(
        r"H$_3^+$ in v = 0, $E$ the relative energy in eV, from $5\cdot10^{-4}$ to 30 eV; the end values beyond",
        r"the two channels summed: below 0.3 eV 24 % H$_2$ + H, 76 % 3H (`H3PLUS_DISSOCIATIVE_RECOMBINATION_BRANCHING`)",
    ),
    references=(
        "[Janev, Reiter and Samm, Jül-4105 (2003)](https://eirene.de/Documentation/report_4105.pdf), eqs. (230), (231), section 8.1.3",
    ),
    symbolic=lambda: _h3plus_rules(),
)
def h3plus_dissociative_recombination_fit() -> HydrogenFit:
    """The dissociative recombination e + H3+(v=0) -> H2 + H or 3H, eqs. (230), (231).

    The total of the two channels, fitted to the storage-ring measurement
    (CRYRING) from 5e-4 to 30 eV; `H3PLUS_DISSOCIATIVE_RECOMBINATION_BRANCHING`
    has their shares below 0.3 eV.
    """
    return HydrogenFit(
        "h3plus_dissociative_recombination",
        "e + H3+(v=0) -> H2 + H, H + H + H",
        "eqs. (230), (231)",
        0.0,
        "center_of_mass",
        _h3plus_dr,
        valid_from=5.0e-4,
        valid_to=30.0,
    )


# --------------------------------------------------------------------------- #
# Vibrational excitation of H2 by H-atom impact (V-T), eqs. (161), (162), table 34.
# --------------------------------------------------------------------------- #

#: Table 34: (E_0v' [eV], (a_1..a_4), (b_1..b_6)) of eqs. (162a), (162b) for
#: H + H2(v=0) -> H + H2(v'), v' = 1..5; no a_i (sigma< = 0) for v' = 4, 5.
HYDROGEN_ATOM_VIBRATIONAL_EXCITATION: dict[
    int, tuple[float, tuple[float, ...], tuple[float, ...]]
] = {
    1: (1.55, (3.15, 1.00, 9.84, 16.58), (16.50, 37.45, 1.29, 0.57, 5.22e-4, 0.94)),
    2: (2.04, (4.33, 1.61, 12.5, 3.92), (3.55, 31.31, 1.47, 0.50, 3.25e-4, 0.96)),
    3: (2.50, (9.56, 1.56, 8.16, 16.20), (4.57, 213.7, 1.88, 0.66, 1.45e-4, 1.13)),
    4: (0.0, (), (4.03, 132.0, 2.82, 0.76, 4.31e-4, 1.12)),
    5: (0.0, (), (7.14, 91.4, 1.77, 0.80, 2.54e-4, 1.12)),
}  # fmt: skip
#: Table 23: the excitation energies E_exc(v) of H2(X, v) [eV], v = 0..14.
H2_VIBRATIONAL_ENERGIES: tuple[float, ...] = (
    0.0, 0.516, 1.003, 1.461, 1.891, 2.293, 2.667, 3.012, 3.327, 3.611,
    3.863, 4.086, 4.254, 4.384, 4.461,
)  # fmt: skip


def _hydrogen_atom_vt(level: int) -> Callable[[np.ndarray], np.ndarray]:
    """Eqs. (161), (162) [m^2], E the H atom's lab energy in eV."""
    e0, a, (b1, b2, b3, b4, b5, b6) = HYDROGEN_ATOM_VIBRATIONAL_EXCITATION[level]

    def fit(energy: np.ndarray) -> np.ndarray:
        high = b1 * np.exp(-b2 / energy**b3) / (energy**b4 * (1.0 + b5 * energy**b6))
        if not a:
            return _A2 * high
        a1, a2, a3, a4 = a
        low = a1 / energy**a2 * (1.0 - (e0 / energy) ** a3) ** a4
        return _A2 * (low + high)

    return fit


def _vt_rules() -> dict:
    """The SymPy rule of `hydrogen_atom_vibrational_excitation_fit` at v' = 1 (for the tests)."""
    import sympy

    e = sympy.symbols("energy", positive=True)
    f = sympy.Float
    low = f(3.15) / e * (1 - (f(1.55) / e) ** f(9.84)) ** f(16.58)
    high = (
        f(16.50)
        * sympy.exp(-f(37.45) / e ** f(1.29))
        / (e ** f(0.57) * (1 + f(5.22e-4) * e ** f(0.94)))
    )
    return {
        "vt": Rule(
            f(1.0e-20) * (low + high),
            implementation=lambda energy: hydrogen_atom_vibrational_excitation_fit(1)(
                energy
            ),
            ranges={"energy": (2.0, 1.0e3)},
        )
    }


@method(
    equations={
        "vt": r"\sigma(0 \to v') = \frac{a_1}{E^{a_2}}\Big[1 - \Big(\frac{E_{0v'}}{E}\Big)^{a_3}\Big]^{a_4} + \frac{b_1 e^{-b_2/E^{b_3}}}{E^{b_4}(1 + b_5E^{b_6})} \quad [10^{-16}\,\mathrm{cm}^2], \qquad \text{eqs. (161), (162), table 34}",
    },
    assumptions=(
        r"$E$ the H atom's energy with H$_2$(v = 0) at rest (lab), in eV; $v' = 1..5$, fitted to IOSA close-coupling results ($E_\mathrm{cm} \lesssim 100$ eV)",
        r"the threshold: $E_{0v'}$ of table 34 for $v' = 1..3$; for $v' = 4, 5$, which have no $a_i$, the lab threshold $\frac32 E_\mathrm{exc}(v')$ of table 23",
        r"eq. (163), the scaling of $v' \ge 6$ from $v' = 5$, is not implemented: as printed ($E' = E\,E_{v'}/E_5$) it shifts the higher levels to lower energies",
    ),
    references=(
        "[Janev, Reiter and Samm, Jül-4105 (2003)](https://eirene.de/Documentation/report_4105.pdf), eqs. (161), (162), tables 23, 34",
    ),
    symbolic=lambda: _vt_rules(),
)
def hydrogen_atom_vibrational_excitation_fit(level: int) -> HydrogenFit:
    """The V-T excitation H + H2(v=0) -> H + H2(v'), v' = 1..5, eqs. (161), (162).

    Against the H atom's energy with the molecule at rest. The de-excitation
    follows by detailed balance (`plasmacoll.CollisionProcess` with
    ``statistical_weight_ratio``).

    Args:
        level: The final vibrational level v', 1 to 5.
    """
    if level not in HYDROGEN_ATOM_VIBRATIONAL_EXCITATION:
        raise ValueError("level must be in [1, 5]")
    e0, a, _ = HYDROGEN_ATOM_VIBRATIONAL_EXCITATION[level]
    threshold = e0 if a else 1.5 * H2_VIBRATIONAL_ENERGIES[level]
    return HydrogenFit(
        f"h_h2_vibrational_{level}",
        f"H + H2(v=0) -> H + H2(v={level})",
        "eqs. (161), (162), table 34",
        threshold,
        "lab",
        _hydrogen_atom_vt(level),
    )
