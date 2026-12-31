"""Barnett's tables (ORNL-6086/V1) against the fits printed beside them."""

from __future__ import annotations

import numpy as np
import pytest

from plasmacoll.constants import ATOMIC_MASS
from plasmacoll.redbook import REDBOOK_H2

#: The Chebyshev coefficients A0, A1, ... printed below each table, and the
#: printed rms and largest deviation (in %) with the energy (eV/amu) of the latter.
FITS = {
    "capture": (
        (-82.5164, -6.70755, -6.10977, -2.62810, 0.709759, 0.639033, 0.102980,
         0.261240, -0.263817), 15.5, 41.3, 1.0e1,
    ),
    "ionization_by_h": (
        (-77.1205, 2.47663, -1.43551, -0.126243, 0.100447, 0.0662120, -0.0477593),
        2.7, 4.1, 7.0e4,
    ),
    "stripping": (
        (-79.0892, 0.346403, -3.04496, 0.508490, -0.0758661, 0.108006, 0.00593450),
        10.7, 29.8, 1.0e4,
    ),
    "double_stripping": (
        (-79.0159, -2.10252, -1.24073, 0.174799, 0.106249, -0.000434273, -0.0465674),
        2.0, 4.3, 4.0e5,
    ),
}  # fmt: skip


@pytest.mark.parametrize("key", FITS)
def test_redbook_digits_give_the_printed_deviations(key: str) -> None:
    """A misread digit changes the deviation of the table from its own fit.

    It finds every single error of 10 % in D-4 and F-10. The fits of A-28 and E-6
    are looser: there most errors of 20 % show, but only half of those of 5 %.
    """
    coefficients, rms, largest, where = FITS[key]
    energy, sigma = np.array(REDBOOK_H2[key].points).T
    x = np.log(energy**2 / (energy[0] * energy[-1])) / np.log(energy[-1] / energy[0])
    a = np.array(coefficients)
    a[0] *= 0.5  # the report's series starts with A0 / 2
    deviation = 100.0 * (np.exp(np.polynomial.chebyshev.chebval(x, a)) / sigma - 1.0)
    assert np.sqrt(np.mean(deviation**2)) == pytest.approx(rms, abs=0.1)
    assert abs(deviation[energy == where][0]) == pytest.approx(largest, abs=0.1)
    # table D-4 deviates by 4.5 % at 20 keV/amu, more than the 4.1 % it prints
    assert np.abs(deviation).max() < largest + 0.5


def test_redbook_interpolation() -> None:
    table = REDBOOK_H2["stripping"]
    energy, sigma = np.array(table.points).T
    # at the points, in m^2, for a projectile of 1 u and of 2 u
    assert table(energy, ATOMIC_MASS) == pytest.approx(1e-4 * sigma)
    assert table(2.0 * energy, 2.0 * ATOMIC_MASS) == pytest.approx(1e-4 * sigma)
    # the geometric mean half-way between two points on the logarithmic scale
    middle = np.sqrt(energy[3] * energy[4])
    assert float(table(middle, ATOMIC_MASS)) == pytest.approx(
        1e-4 * np.sqrt(sigma[3] * sigma[4])
    )
    # a power law outside, continuous at the ends
    for end, neighbour in ((0, 1), (-1, -2)):
        ratio = energy[end] / energy[neighbour]
        outside = float(table(energy[end] * ratio, ATOMIC_MASS))
        assert outside == pytest.approx(1e-4 * sigma[end] ** 2 / sigma[neighbour])
    assert "p. E-6" in table.source
