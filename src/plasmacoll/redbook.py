"""Recommended cross sections of fast hydrogen on H2 from the ORNL "Redbook".

C. F. Barnett (ed.), Atomic Data for Fusion, Vol. 1: Collisions of H, H2, He
and Li Atoms and Ions with Atoms and Molecules, ORNL-6086/V1 (1990), a public
report of the US government (https://www.osti.gov/biblio/6570226), tabulates
recommended cross sections against the projectile's energy per atomic mass
unit. `REDBOOK_H2` holds the tables that a fast beam in H2 needs:

===================  ============================  =====  ========
key                  reaction                      page   accuracy
===================  ============================  =====  ========
``capture``          H+ + H2 -> H                  A-28   10 %
``ionization_by_h``  H + H2 -> H + H2+ + e         D-4    30 %
``stripping``        H + H2 -> H+ + H2 + e         E-6    30 %
``double_stripping``  H- + H2 -> H+ + H2 + 2e      F-10   30 %
===================  ============================  =====  ========

The capture's accuracy is stated above 100 eV/amu only. The report prints
Chebyshev fits beside the tables; the tables are used, as the fits miss them by
up to 30 % (stripping, at 10 keV/amu) and 41 % (capture, at 10 eV/amu). The
fits' coefficients are in the tests, where they check the digits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from methodcard import method

from plasmacoll.constants import ATOMIC_MASS

__all__ = ["REDBOOK", "REDBOOK_H2", "RedbookTable"]

#: The report the tables come from.
REDBOOK = (
    "C. F. Barnett (ed.), Atomic Data for Fusion, Vol. 1, ORNL-6086/V1 (1990), "
    "https://www.osti.gov/biblio/6570226"
)


@dataclass(frozen=True)
class RedbookTable:
    """One recommended cross section of the report.

    Attributes:
        reaction: The reaction, e.g. ``"H + H2 -> H+ + H2 + e"``.
        page: The page of the table in the report.
        accuracy: The stated relative accuracy.
        points: ``(energy in eV/amu, cross section in cm^2)``, as printed.
    """

    reaction: str
    page: str
    accuracy: float
    points: tuple[tuple[float, float], ...]

    @property
    def source(self) -> str:
        """The reaction, the page and the range of the table."""
        first, last = self.points[0][0], self.points[-1][0]
        return (
            f"{self.reaction}: Barnett (1990), ORNL-6086/V1, p. {self.page}, "
            f"{first:g} to {last:g} eV/amu"
        )

    @method(
        equations={
            "energy_per_mass": r"\epsilon = \frac{E}{m / u}",
            "interpolation": r"\ln\sigma(\epsilon) = \ln\sigma_i + \frac{\ln(\epsilon/\epsilon_i)}{\ln(\epsilon_{i+1}/\epsilon_i)}\,\ln\frac{\sigma_{i+1}}{\sigma_i}",
        },
        assumptions=(
            r"recommended values $(\epsilon_i, \sigma_i)$ of the report; outside the table the power law of its first or last two points, an extrapolation",
            r"$E$ in the lab frame with the target at rest; only the speed counts, so a deuterium beam takes the same table",
        ),
        references=(
            "[Barnett (ed.), Atomic Data for Fusion, Vol. 1, ORNL-6086/V1 (1990)](https://www.osti.gov/biblio/6570226)",
        ),
    )
    def __call__(self, energy: np.ndarray | float, mass: float) -> np.ndarray:
        """Return the cross section in m^2 of a projectile of ``mass`` (kg).

        Args:
            energy: The projectile's energies in eV, > 0, the target at rest.
            mass: The projectile's mass in kg.
        """
        log_energy, log_sigma = np.log(np.asarray(self.points)).T
        x = np.log(np.asarray(energy, dtype=float) * ATOMIC_MASS / mass)
        i = np.clip(np.searchsorted(log_energy, x) - 1, 0, log_energy.size - 2)
        slope = (log_sigma[i + 1] - log_sigma[i]) / (log_energy[i + 1] - log_energy[i])
        return 1.0e-4 * np.exp(log_sigma[i] + slope * (x - log_energy[i]))


# fmt: off
#: The tables for hydrogen beams on H2, see the module docstring.
REDBOOK_H2: dict[str, RedbookTable] = {
    "capture": RedbookTable("H+ + H2 -> H", "A-28", 0.10, (
        (2.6, 1.81e-17), (4.0, 4.96e-17), (4.7, 5.68e-17), (7.0, 2.76e-17),
        (1.0e1, 1.30e-17), (1.4e1, 1.01e-17), (2.0e1, 1.11e-17), (4.0e1, 1.68e-17),
        (7.0e1, 2.61e-17), (1.0e2, 3.65e-17), (2.0e2, 6.96e-17), (4.0e2, 1.56e-16),
        (7.0e2, 2.93e-16), (1.0e3, 4.26e-16), (2.0e3, 6.88e-16), (4.0e3, 9.33e-16),
        (7.0e3, 9.57e-16), (1.0e4, 8.66e-16), (2.0e4, 5.79e-16), (4.0e4, 2.50e-16),
        (7.0e4, 7.78e-17), (1.0e5, 2.91e-17), (2.0e5, 1.76e-18), (4.0e5, 6.09e-20),
        (7.0e5, 3.64e-21), (1.0e6, 4.14e-22), (2.0e6, 1.68e-23), (4.0e6, 1.03e-24),
    )),
    "ionization_by_h": RedbookTable("H + H2 -> H + H2+ + e", "D-4", 0.30, (
        (2.0e2, 4.04e-19), (4.0e2, 1.42e-18), (7.0e2, 3.32e-18), (1.0e3, 5.48e-18),
        (2.0e3, 1.49e-17), (4.0e3, 3.71e-17), (7.0e3, 6.72e-17), (1.0e4, 9.30e-17),
        (2.0e4, 1.45e-16), (2.8e4, 1.54e-16), (4.0e4, 1.46e-16), (7.0e4, 1.23e-16),
        (1.0e5, 1.08e-16), (2.0e5, 8.13e-17), (4.0e5, 4.99e-17),
    )),
    "stripping": RedbookTable("H + H2 -> H+ + H2 + e", "E-6", 0.30, (
        (6.0e1, 1.17e-19), (7.0e1, 1.91e-19), (1.0e2, 5.24e-19), (1.5e2, 1.37e-18),
        (2.0e2, 2.39e-18), (4.0e2, 8.32e-18), (7.0e2, 2.09e-17), (1.0e3, 3.37e-17),
        (1.5e3, 5.08e-17), (2.0e3, 6.36e-17), (4.0e3, 8.63e-17), (7.0e3, 9.09e-17),
        (1.0e4, 9.21e-17), (1.5e4, 1.06e-16), (2.0e4, 1.36e-16), (4.0e4, 1.54e-16),
        (7.3e4, 1.34e-16), (1.0e5, 1.10e-16), (1.5e5, 8.61e-17), (2.0e5, 7.04e-17),
        (4.0e5, 4.20e-17), (7.0e5, 2.63e-17), (1.0e6, 1.91e-17), (1.5e6, 1.30e-17),
        (2.0e6, 9.74e-18), (4.0e6, 4.60e-18), (7.0e6, 2.46e-18), (1.0e7, 1.65e-18),
        (1.5e7, 1.02e-18), (2.0e7, 7.34e-19),
    )),
    "double_stripping": RedbookTable("H- + H2 -> H+ + H2 + 2e", "F-10", 0.30, (
        (1.0e3, 1.48e-17), (2.0e3, 2.31e-17), (4.0e3, 3.24e-17), (7.0e3, 3.79e-17),
        (1.0e4, 4.03e-17), (1.5e4, 4.16e-17), (2.0e4, 4.11e-17), (4.0e4, 3.97e-17),
        (7.0e4, 3.36e-17), (1.0e5, 2.84e-17), (1.5e5, 2.20e-17), (2.0e5, 1.76e-17),
        (4.0e5, 8.71e-18), (7.0e5, 4.98e-18), (1.0e6, 3.42e-18), (1.5e6, 2.23e-18),
        (2.0e6, 1.67e-18), (4.0e6, 8.12e-19), (7.0e6, 4.52e-19), (1.0e7, 3.13e-19),
    )),
}
# fmt: on
