"""Excitation of H2 by fast protons: calculated cross sections, or an estimate.

Plowman, Scarlett, Zammit, Bray and Fursa (Plasma Phys. Control. Fusion 68,
035006, 2026) calculated the excitation of 11 singlet states of H2 by protons of
1 keV to 5 MeV (semi-classical convergent close coupling, about 10 %). A proton
excites no triplet states: the target's spin cannot change. The numbers are in
the MCCC database, https://mccc-db.org, whose terms do not allow others to
distribute them, so plasmacoll does not ship them. Download the files "sum over
v_f" of ``proton``, ``H2``, ``X, v = 0`` (one per state) and read them with
`read_mccc`, or a folder of them with `proton_h2_excitation`.

Without the files `proton_h2_excitation` takes the electron cross sections of
`plasmacoll.janev` at the proton's speed after the collision, which keeps the
threshold. The sum over the states is then within 15 % of the calculation from
50 keV to 1 MeV, but 1.6 times too large at 20 keV and 1.8 times at 10 keV.
Single states are further off: the dipole-forbidden ones (EF, GK, H, I) are up
to 30 times too small.

The cross sections are for a rate or a stopping power. As an ``excitation``
process of `plasmacoll.mcc` they would scatter the proton isotropically about
the centre of mass, while a fast proton goes on almost straight.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import cunumpy as xp
import numpy as np
from methodcard import method
from plasma_params.units import to_unit

from plasmacoll.constants import ATOMIC_MASS, ELECTRON_MASS
from plasmacoll.cross_sections import CrossSection
from plasmacoll.janev import JANEV_FITS

__all__ = [
    "H2_SINGLET_ENERGIES",
    "MCCC_REFERENCE",
    "ProtonExcitation",
    "proton_h2_excitation",
    "read_mccc",
]

#: The calculation behind the MCCC files.
MCCC_REFERENCE = (
    "Plowman et al., Plasma Phys. Control. Fusion 68, 035006 (2026); "
    "MCCC Database, https://mccc-db.org"
)
#: One Hartree in eV and the square of the Bohr radius in m^2 (CODATA 2018).
_HARTREE = 27.211386245988
_BOHR_AREA = 5.29177210903e-11**2
_PROTON_MASS = 1.67262192369e-27
_H2_MASS = 2.01565 * ATOMIC_MASS
#: Electronic energies in Hartree of the singlet states at the mean separation
#: of H2(X, v = 0), 1.448 a_0 (table 1 of Plowman et al., CC BY 4.0).
_ELECTRONIC_ENERGIES = {
    "X1Sg": -1.166, "B1Su": -0.708, "EF1Sg": -0.693, "Bp1Su": -0.632,
    "GK1Sg": -0.629, "H1Sg": -0.627, "Bpp1Su": -0.605, "C1Pu": -0.691,
    "I1Pg": -0.629, "D1Pu": -0.626, "Dp1Pu": -0.603, "J1Dg": -0.628,
}  # fmt: skip
#: The vertical excitation energies in eV of the states: what the proton loses.
H2_SINGLET_ENERGIES: dict[str, float] = {
    state: _HARTREE * (energy - _ELECTRONIC_ENERGIES["X1Sg"])
    for state, energy in _ELECTRONIC_ENERGIES.items()
    if state != "X1Sg"
}
#: The electron fits of `JANEV_FITS` by state; the report has none for J.
_ELECTRON_FITS = {
    "B1Su": "B", "EF1Sg": "EF", "Bp1Su": "Bprime", "GK1Sg": "GK", "H1Sg": "HH",
    "Bpp1Su": "Bdoubleprime", "C1Pu": "C", "I1Pg": "I", "D1Pu": "D",
    "Dp1Pu": "Dprime",
}  # fmt: skip
_REACTION = re.compile(r"p \+ H2\(X1Sg,vi=0\) -> p \+ H2\((\w+)\)")
_THRESHOLD = re.compile(r"Threshold:\s*([0-9.Ee+-]+)\s*eV")


@dataclass(frozen=True)
class ProtonExcitation:
    """The excitation of one state of H2(X, v = 0) by protons.

    Attributes:
        state: The state, a key of `H2_SINGLET_ENERGIES`.
        cross_section: Against the proton's energy in eV, H2 at rest.
        energy_loss: The vertical excitation energy in eV.
        source: Where the cross section comes from.
        estimate: Whether it is the scaled electron cross section.
    """

    state: str
    cross_section: CrossSection
    energy_loss: float
    source: str
    estimate: bool = False


def _lab_threshold(energy_loss: float) -> float:
    """The proton's lab energy whose centre-of-mass energy is ``energy_loss``."""
    return energy_loss * (1.0 + _PROTON_MASS / _H2_MASS)


def read_mccc(path: str | PathLike[str]) -> ProtonExcitation:
    """Read one excitation cross section of the MCCC database for protons on H2.

    Args:
        path: A file ``MCCC-prot-H2-<state>_total.X1Sg_vi=0.txt``: energies in
            eV and cross sections in ``a_0^2``, summed over the final vibrational
            levels.

    Returns:
        The excitation. Its cross section starts from zero at the threshold of
        the file, or at the vertical energy in the lab frame if that is larger.

    Raises:
        ValueError: If the file is of another reaction or has no threshold.
    """
    text = Path(path).read_text(encoding="utf-8")
    reaction, threshold = _REACTION.search(text), _THRESHOLD.search(text)
    if reaction is None or reaction[1] not in H2_SINGLET_ENERGIES:
        raise ValueError(
            f"{path}: not an MCCC file of p + H2(X1Sg,vi=0) into a singlet state"
        )
    if "sum over all final vibrational levels" not in text:
        raise ValueError(f"{path}: not summed over the final vibrational levels")
    if "CS (a_0^2)" not in text or threshold is None:
        raise ValueError(f"{path}: no threshold, or cross sections not in a_0^2")
    state = reaction[1]
    energy, sigma = np.loadtxt(text.splitlines(), ndmin=2).T
    start = max(float(threshold[1]), _lab_threshold(H2_SINGLET_ENERGIES[state]))
    return ProtonExcitation(
        state,
        CrossSection(
            energy=xp.asarray(np.concatenate([[start], energy])),
            sigma=xp.asarray(np.concatenate([[0.0], sigma * _BOHR_AREA])),
            threshold=start,
            label=f"H+ + H2 -> H+ + H2({state})",
        ),
        H2_SINGLET_ENERGIES[state],
        MCCC_REFERENCE,
    )


@method(
    equations={
        "same_speed_after": r"\sigma_p(E) = \sigma_e(E_e), \qquad E_e = E_e^\mathrm{th} + \frac{m_e}{m_p}\,(E - E_e^\mathrm{th})",
        "threshold": r"E_\mathrm{th} = \Delta E\,\Big(1 + \frac{m_p}{m_{\mathrm{H}_2}}\Big)",
    },
    assumptions=(
        r"an estimate, used without the files of the MCCC database: the summed cross section is within 15 % of the calculation from 50 keV to 1 MeV, 1.6 times too large at 20 keV and 1.8 times at 10 keV",
        r"$\sigma_e$ the fits of Janev et al. for 10 singlet states of H$_2$(X, v = 0), $E_e^\mathrm{th}$ their thresholds; $\Delta E$ the vertical excitation energy, which is also the energy lost; the state J has no fit",
        r"241 logarithmic energies from the threshold to `max_energy`, the last value beyond",
    ),
    references=(
        "[Plowman et al., Plasma Phys. Control. Fusion 68, 035006 (2026)](https://doi.org/10.1088/1361-6587/ae464e), section 3.4",
        "[Janev, Reiter and Samm, Jül-4105 (2003)](https://eirene.de/Documentation/report_4105.pdf)",
    ),
    components=("plasmacoll.janev.HydrogenFit",),
)
def _scaled(state: str, max_energy: float) -> ProtonExcitation:
    """Return the estimate for ``state`` from the electron cross section."""
    fit = JANEV_FITS[f"e_h2_singlet_{_ELECTRON_FITS[state]}"]
    loss = fit.threshold
    start = _lab_threshold(H2_SINGLET_ENERGIES[state])
    grid = np.geomspace(start, max_energy, 241)

    def sigma(energy: np.ndarray) -> np.ndarray:
        scaled = loss + ELECTRON_MASS / _PROTON_MASS * (energy - loss)
        return np.asarray(xp.to_numpy(fit(scaled)))

    return ProtonExcitation(
        state,
        CrossSection.from_function(
            sigma, grid, start, f"H+ + H2 -> H+ + H2({state}), scaled electron data"
        ),
        H2_SINGLET_ENERGIES[state],
        f"estimate: {fit.label} at the proton's speed after the collision",
        estimate=True,
    )


def proton_h2_excitation(
    folder: str | PathLike[str] | None = None, max_energy: float = 5.0e6
) -> tuple[ProtonExcitation, ...]:
    """Return the excitation of the singlet states of H2 by protons.

    Args:
        folder: A folder with the files of the MCCC database (see the module
            docstring), one for each of the 11 states. If None, the estimate
            from the electron cross sections, 10 states.
        max_energy: The last energy in eV of the estimate's tables; also an
            astropy Quantity or a string such as ``"1 MeV"``.

    Returns:
        One entry per state. Only ``n <= 3`` and B'', D' are in it: about 5 %
        of the total excitation at its maximum are missing.

    Raises:
        ValueError: If the folder lacks a state or holds one twice.
    """
    if folder is None:
        max_energy = to_unit(max_energy, "eV", "max_energy")
        if max_energy <= _lab_threshold(max(H2_SINGLET_ENERGIES.values())):
            raise ValueError("max_energy must be above the thresholds")
        return tuple(_scaled(state, max_energy) for state in _ELECTRON_FITS)
    files = sorted(Path(folder).glob("MCCC-prot-H2-*_total.X1Sg_vi=0.txt"))
    excitations = tuple(read_mccc(path) for path in files)
    states = [excitation.state for excitation in excitations]
    if sorted(states) != sorted(H2_SINGLET_ENERGIES):
        missing = sorted(set(H2_SINGLET_ENERGIES) - set(states))
        raise ValueError(
            f"{folder}: needs one file per state; missing {missing}, found {states}"
        )
    return excitations
