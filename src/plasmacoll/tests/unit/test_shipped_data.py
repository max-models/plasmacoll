"""The shipped data: each table loads, names its source and reproduces its source.

The values quoted from Janev, Reiter and Samm, Jül-4105 (2003)
(https://eirene.de/Documentation/report_4105.pdf) are from its text and its
figures, read to about 10 %; each check allows the accuracy the report states.
"""

from __future__ import annotations

import math

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import rate_coefficient
from plasmacoll.atomic_hydrogen import (
    _scaled_e1,
    radiative_recombination_rate,
    three_body_recombination_rate,
    vriens_smeets_ionization_rate,
)
from plasmacoll.catalogue import (
    get_collision_catalogue_entry,
    list_collision_catalogue_names,
)
from plasmacoll.charge_exchange import proton_hydrogen_charge_exchange
from plasmacoll.constants import ELECTRON_MASS
from plasmacoll.cross_sections import CrossSection
from plasmacoll.hydrogen import (
    proton_hydrogen_cross_sections,
    proton_hydrogen_processes,
)
from plasmacoll.janev import (
    H2PLUS_DISSOCIATIVE_RECOMBINATION_LEVELS,
    H2PLUS_ELECTRON_IMPACT_POPULATIONS,
    H3PLUS_DISSOCIATIVE_RECOMBINATION_BRANCHING,
    JANEV_FITS,
    PROTON_H2_CHARGE_EXCHANGE_MAX_LEVEL,
    h2plus_dissociative_recombination_fit,
    h3plus_dissociative_recombination_fit,
    hydrogen_atom_vibrational_excitation_fit,
    proton_h2_charge_exchange_fit,
)
from plasmacoll.krstic_schultz import (
    BOHR_AREA,
    KRSTIC_SCHULTZ_ENERGIES,
    KRSTIC_SCHULTZ_TABLES,
    krstic_schultz_cross_section,
    krstic_schultz_fit,
)
from plasmacoll.vibrational import VibrationalDistribution

#: 1 cm^2 and 1 cm^3 in m^2 and m^3.
CM2 = 1.0e-4
CM3 = 1.0e-6


def near(expected, rel: float = 1e-9):
    """``pytest.approx`` with a relative tolerance only (its default ``abs`` of 1e-12
    would accept anything for cross sections of 1e-20 m^2)."""
    return pytest.approx(expected, rel=rel, abs=0.0)


def assert_close(actual, expected, rel: float = 1e-9) -> None:
    """Every element within ``rel`` of the expected, relative only."""
    actual, expected = (
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
    )
    assert np.all(np.abs(actual - expected) <= rel * np.abs(expected)), (
        actual,
        expected,
    )


#: Table 31 of the report, typed again row by row (rows E_0v, a_1..a_6, b_1..b_11;
#: columns v = 0..8), independently of the module's copy.
TABLE_31_ROWS = {
    "E0": (2.67, 1.74, 1.17, 0.48, 0.0, 0.0, 0.0, 0.0, 0.0),
    "a1": (18.60, 2.51, 3.01, 4.50, 24.0, 11.75, 11.58, 0.0, 0.0),
    "a2": (-1.66, -0.56, -0.63, -0.57, 0.32, 0.092, 0.091, 0.0, 0.0),
    "a3": (2.53, 4.21, 7.04, 5.00, 0.0, 0.0, 0.0, 0.0, 0.0),
    "a4": (1.93, 4.07, 10.74, 14.62, 0.0, 0.0, 0.0, 0.0, 0.0),
    "a5": (0.0, 1e-5, 1e-5, 1e-5, 0.145, 3.86e-3, 3.84e-3, 0.0, 0.0),
    "a6": (0.0, 1.00, 1.00, 1.00, 1.84, 2.86, 2.87, 0.0, 0.0),
    "b1": (17.3, 58.0, 26.53, 39.50, 10.8, 20.0, 20.04, 33.0, 30.0),
    "b2": (105.0, 11.28, 25.20, 9.35, 0.0, 0.0, 0.0, 0.0, 0.0),
    "b3": (2.0, 0.246, 0.65, 0.51, 0.0, 0.0, 0.0, 0.0, 0.0),
    "b4": (1.0e4, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    "b5": (-1.12, 0.0, 0.0, 0.0, -0.297, -0.193, -0.192, -0.022, -0.017),
    "b6": (3.64e-4, 3.92e-5, 1.56e-6, 5.32e-7, 2.92e-4, 1.36e-5, 1.34e-5, 1.22e-2, 1.87e-2),
    "b7": (0.90, 1.11, 1.45, 1.60, 0.76, 1.15, 1.15, 0.36, 0.375),
    "b8": (5.03e-19, 4.95e-17, 5.50e-19, 3.52e-20, 4.93e-11, 4.46e-12, 4.46e-12, 6.51e-8, 9.0e-10),
    "b9": (4.00, 3.65, 4.00, 4.25, 2.35, 2.61, 2.61, 1.78, 2.18),
    "b10": (5.87e-28, 3.88e-26, 8.50e-27, 3.50e-27, 2.62e-27, 4.31e-27, 4.31e-27, 3.25e-23, 1.85e-25),
    "b11": (5.50, 5.20, 5.30, 5.40, 5.50, 5.50, 5.50, 4.86, 5.25),
}  # fmt: skip
#: Table 38, typed again: A, a, alpha, b, beta, E_c for v = 0..18 (no b for v >= 8).
TABLE_38 = (
    (3.758, 0.69, 1.37, 0.350, 0.12, 9.0), (5.037, 0.56, 1.54, 0.422, 0.18, 7.0),
    (2.505, 0.66, 1.82, 1.391, 0.22, 5.5), (4.575, 0.0025, 3.12, 1.292, 0.28, 4.5),
    (16.72, 0.011, 3.12, 0.443, 0.66, 3.5), (34.04, 0.026, 3.14, 0.199, 0.60, 2.5),
    (28.32, 0.018, 3.14, 1.708, 0.80, 2.0), (52.83, 0.056, 3.14, 0.269, 0.85, 1.5),
    (85.23, 0.17, 2.96, 0, 0, 0), (133.43, 0.43, 2.85, 0, 0, 0),
    (114.37, 0.41, 2.84, 0, 0, 0), (92.04, 0.71, 2.52, 0, 0, 0),
    (66.71, 0.52, 2.58, 0, 0, 0), (50.65, 0.39, 2.68, 0, 0, 0),
    (37.58, 0.38, 2.58, 0, 0, 0), (28.86, 0.37, 2.56, 0, 0, 0),
    (21.29, 0.40, 2.56, 0, 0, 0), (10.46, 0.37, 2.55, 0, 0, 0),
    (3.16, 0.44, 2.50, 0, 0, 0),
)  # fmt: skip
#: Table 34, typed again: E_0v', a_1..a_4 (none for v' = 4, 5), b_1..b_6 for v' = 1..5.
TABLE_34 = {
    1: (1.55, (3.15, 1.00, 9.84, 16.58), (16.50, 37.45, 1.29, 0.57, 5.22e-4, 0.94)),
    2: (2.04, (4.33, 1.61, 12.5, 3.92), (3.55, 31.31, 1.47, 0.50, 3.25e-4, 0.96)),
    3: (2.50, (9.56, 1.56, 8.16, 16.20), (4.57, 213.7, 1.88, 0.66, 1.45e-4, 1.13)),
    4: (None, None, (4.03, 132.0, 2.82, 0.76, 4.31e-4, 1.12)),
    5: (None, None, (7.14, 91.4, 1.77, 0.80, 2.54e-4, 1.12)),
}  # fmt: skip


def host(array) -> np.ndarray:
    """A table's array on the host (the tables follow the cunumpy backend)."""
    return np.asarray(xp.to_numpy(xp.asarray(array)), dtype=float)


FITS = (
    [proton_h2_charge_exchange_fit(v) for v in range(15)]
    + [h2plus_dissociative_recombination_fit()]
    + [h2plus_dissociative_recombination_fit(v) for v in range(19)]
    + [h3plus_dissociative_recombination_fit()]
    + [hydrogen_atom_vibrational_excitation_fit(v) for v in range(1, 6)]
)


@pytest.mark.parametrize("fit", FITS, ids=lambda fit: fit.key)
def test_every_table_loads_and_names_its_source(fit) -> None:
    table = fit.cross_section(max_energy=1.0e3)
    sigma = host(table.sigma)
    assert np.all(np.isfinite(sigma)) and np.all(sigma >= 0.0) and sigma.max() > 0.0
    assert "Janev, Reiter and Samm (2003)" in table.label
    assert "eq" in fit.source


def test_the_levels_have_their_tables() -> None:
    assert len(H2PLUS_DISSOCIATIVE_RECOMBINATION_LEVELS) == 19
    assert len(H2PLUS_ELECTRON_IMPACT_POPULATIONS) == 19
    assert sum(H3PLUS_DISSOCIATIVE_RECOMBINATION_BRANCHING.values()) == near(1)
    for bad in (-1, PROTON_H2_CHARGE_EXCHANGE_MAX_LEVEL + 1):
        with pytest.raises(ValueError, match="level"):
            proton_h2_charge_exchange_fit(bad)
    with pytest.raises(ValueError, match="level"):
        h2plus_dissociative_recombination_fit(19)


def test_proton_h2_charge_exchange_against_the_report() -> None:
    # v = 0 is the fit that was there, table 31's first column
    energy = np.geomspace(3.0, 1.0e5, 50)
    assert np.array_equal(
        proton_h2_charge_exchange_fit(0)(energy),
        JANEV_FITS["proton_h2_charge_exchange"](energy),
    )
    # eqs. (144), (145) by hand for v = 0..8 with table 31 typed again
    for v in range(9):
        p = {key: row[v] for key, row in TABLE_31_ROWS.items()}
        for e in (0.05, 0.5, 3.0, 10.0, 100.0, 1.0e3, 1.0e4, 1.0e5):
            if e <= p["E0"]:
                continue
            low = (
                p["a1"]
                * e ** p["a2"]
                * (1 - (p["E0"] / e) ** p["a3"]) ** p["a4"]
                * math.exp(-p["a5"] * e ** p["a6"])
            )
            high = (
                p["b1"]
                * math.exp(-p["b2"] / e ** p["b3"])
                / (
                    p["b4"] * e ** p["b5"]
                    + p["b6"] * e ** p["b7"]
                    + p["b8"] * e ** p["b9"]
                    + p["b10"] * e ** p["b11"]
                )
            )
            assert float(proton_h2_charge_exchange_fit(v)(e)) == near(
                (low + high) * 1e-20
            ), (v, e)
    # eqs. (146), (147) by hand for v = 9..14
    for v in range(9, 15):
        f = 1.0 if v == 9 else 1.97 / (v - 8) ** 1.23
        for e in (0.1, 10.0, 1.0e4):
            expected = (
                27.0 * f / (e**0.033 + 9.85e-10 * e**2.16 + 1.66e-25 * f * e**5.25)
            )
            assert float(proton_h2_charge_exchange_fit(v)(e)) == near(expected * 1e-20)
    # section 5.2.1: endothermic up to v = 3, with the lab thresholds of table 31
    for v, threshold in enumerate((2.67, 1.74, 1.17, 0.48)):
        assert proton_h2_charge_exchange_fit(v)(threshold) == 0.0
    assert proton_h2_charge_exchange_fit(4)(0.05) > 1.0e-20
    # above 20 to 25 keV all the levels converge to v = 0 (10 to 20 % accuracy): it
    # holds to v = 9; eq. (146) with f(v >= 10) gives 0.77 (v = 10) down to 0.21 (v = 14)
    reference = float(proton_h2_charge_exchange_fit(0)(5.0e4))
    for v in range(10):
        assert float(proton_h2_charge_exchange_fit(v)(5.0e4)) == near(
            reference, rel=0.2
        )
    ratios = [
        float(proton_h2_charge_exchange_fit(v)(5.0e4)) / reference
        for v in range(10, 15)
    ]
    assert ratios == sorted(ratios, reverse=True)
    assert ratios[0] == near(0.77, rel=0.05) and ratios[-1] == near(0.21, rel=0.05)
    # eq. (146): resonant, almost flat at low energy for v >= 9
    resonant = proton_h2_charge_exchange_fit(9)
    assert float(resonant(0.1) / resonant(1.0)) == near(10**0.033, rel=1e-3)


def test_h2plus_dissociative_recombination_against_the_report() -> None:
    total = h2plus_dissociative_recombination_fit()
    # figure 40: 3e-14 cm^2 at 0.01 eV, 8e-16 cm^2 at 1 eV (10 to 15 % accuracy)
    assert float(total(0.01)) == near(3.3e-14 * CM2, rel=0.15)
    assert float(total(1.0)) == near(8.0e-16 * CM2, rel=0.15)
    # section 7.1.3: "very close to" 1/E from 0.05 to 3 eV (the fit: E^-0.89)
    slope = math.log(total(3.0) / total(0.05)) / math.log(3.0 / 0.05)
    assert slope == pytest.approx(-1.0, abs=0.15)
    # eq. (186) is normalised to eq. (185) over the population of table 25,
    # below the resonances
    weights = np.asarray(H2PLUS_ELECTRON_IMPACT_POPULATIONS)
    for energy in (0.01, 0.1, 0.3):
        mixed = (
            sum(
                w * h2plus_dissociative_recombination_fit(v)(energy)
                for v, w in enumerate(weights)
            )
            / weights.sum()
        )
        assert float(mixed) == near(float(total(energy)), rel=0.05)
    # eq. (186) by hand for every level, with table 38 typed again from the report
    for v, (big_a, a, alpha, b, beta, e_c) in enumerate(TABLE_38):
        fit = h2plus_dissociative_recombination_fit(v)
        for energy in (0.01, 0.3, 1.0, 2.0, 5.0, 9.0):
            expected = big_a * (
                1.0 / (energy**0.665 * (1.0 + 1.1 * energy**0.512 + a * energy**alpha))
                + b * math.exp(-beta * (energy - e_c) ** 2)
            )
            assert float(fit(energy)) == near(expected * 1e-20), (v, energy)


def test_h3plus_dissociative_recombination_against_the_report() -> None:
    fit = h3plus_dissociative_recombination_fit()
    # figure 49: 8e-15 cm^2 at 0.01 eV, a minimum of 3.5e-17 cm^2 near 2 eV and the
    # resonance peak of 1e-16 cm^2 near 8 eV
    assert float(fit(0.01)) == near(8.0e-15 * CM2, rel=0.15)
    energy = np.geomspace(0.5, 30.0, 2001)
    sigma = fit(energy)
    low = int(np.argmin(sigma[energy < 5.0]))
    assert 1.0 < energy[low] < 3.0
    assert sigma[low] == near(3.5e-17 * CM2, rel=0.15)
    high = int(np.argmax(np.where(energy > 3.0, sigma, 0.0)))
    assert 5.0 < energy[high] < 12.0
    assert sigma[high] == near(1.0e-16 * CM2, rel=0.15)
    # E^-0.725 at the lowest energies (section 8.1.3)
    slope = math.log(fit(2.0e-3) / fit(1.0e-3)) / math.log(2.0)
    assert slope == pytest.approx(-0.725, abs=0.02)
    # its thermal rate at 300 K is 3.8e-8 cm^3/s: below the 1 - 2e-7 the
    # report's text quotes for the storage rings (a finding, see the module)
    rate = rate_coefficient(fit.cross_section(30.0), 300.0 / 11604.518, ELECTRON_MASS)
    assert float(rate) == near(3.8e-8 * CM3, rel=0.05)


def test_the_exponential_integral() -> None:
    # Abramowitz and Stegun, table 5.1
    for x, e1 in ((0.01, 4.03792957653811), (0.1, 1.82292395841939),
                  (1.0, 0.219383934395520), (5.0, 1.148295591275e-3),
                  (10.0, 4.15696892968532e-6)):  # fmt: skip
        assert float(_scaled_e1(x)) * math.exp(-x) == near(e1, rel=1e-10)


def test_radiative_recombination_against_the_report() -> None:
    # section 2.1.4: alpha(1s) exceeds 1e-13 cm^3/s only for T <= 2 eV
    assert float(radiative_recombination_rate("1s", 2.0)) == near(
        1.0e-13 * CM3, rel=0.05
    )
    assert radiative_recombination_rate("1s", 1.5) > 1.0e-13 * CM3
    assert radiative_recombination_rate("1s", 3.0) < 1.0e-13 * CM3
    # eq. (21) by hand, 2p at 1 eV
    beta = 3.4
    expected = 6.22 * 0.25**0.5 * beta**1.5 / (beta + 0.61) * 1e-14 * CM3
    assert float(radiative_recombination_rate("2p", 1.0)) == near(expected)
    assert float(radiative_recombination_rate(2, 1.0)) == near(
        float(radiative_recombination_rate("2s", 1.0) + expected)
    )
    assert radiative_recombination_rate(1, 1.0) == radiative_recombination_rate(
        "1s", 1.0
    )
    # decreasing with n and T (section 2.1.4)
    t = np.array([0.5, 1.0, 5.0])
    rates = np.array([radiative_recombination_rate(n, t) for n in range(1, 8)])
    assert np.all(np.diff(rates, axis=0) < 0) and np.all(np.diff(rates, axis=1) < 0)
    with pytest.raises(ValueError, match="1s, 2s, 2p"):
        radiative_recombination_rate("3d", 1.0)


def test_three_body_recombination_is_the_detailed_balance() -> None:
    # eq. (25) with the Saha factor of detailed balance, 8 times the printed one
    a0, rydberg = 0.529e-8, 13.60
    for n, t in ((1, 1.0), (3, 0.5), (10, 2.0)):
        printed = (
            n**2
            * a0**3
            * (math.pi * rydberg / t) ** 1.5
            * math.exp(13.6 / n**2 / t)
            * vriens_smeets_ionization_rate(n, t)
            / CM3
        )
        assert float(three_body_recombination_rate(n, t)) == near(
            8.0 * printed * CM3 * CM3, rel=2e-3
        )
    # captured mainly into high n
    rates = [float(three_body_recombination_rate(n, 1.0)) for n in (1, 5, 10)]
    assert rates[0] < rates[1] < rates[2]


@pytest.mark.parametrize(
    ("key", "fit"),
    [
        ("Hp_H2_charge_exchange", proton_h2_charge_exchange_fit(0)),
        ("e_H2p_dissociative_recombination", h2plus_dissociative_recombination_fit()),
        ("e_H3p_dissociative_recombination", h3plus_dissociative_recombination_fit()),
    ],
)
def test_catalogue_entries_are_the_fits(key, fit) -> None:
    entry = get_collision_catalogue_entry(key)
    assert "Jül-4105" in entry.source and fit.source in entry.source
    energy, sigma = entry.curve_points()
    assert_close(sigma, fit(np.asarray(energy)))
    assert entry.reference_cross_section == near(float(fit(entry.reference_energy)))


def test_hydrogen_atom_vibrational_excitation_against_the_report() -> None:
    # figure 35: 0 -> 1 peaks at 1.6e-16 cm^2 near 25 eV, 0 -> 4 at 6e-17 cm^2 near 10 eV
    energy = np.geomspace(3.0, 1.0e3, 4001)
    for level, peak, low, high in ((1, 1.6e-16, 15.0, 40.0), (4, 6.0e-17, 6.0, 15.0)):
        sigma = hydrogen_atom_vibrational_excitation_fit(level)(energy)
        assert sigma.max() == near(peak * CM2, rel=0.1)
        assert low < energy[np.argmax(sigma)] < high
    # eqs. (161), (162) by hand for v' = 1..5 with table 34 typed again
    for level, (e0, a, b) in TABLE_34.items():
        for e in (4.0, 10.0, 30.0, 300.0):
            high = (
                b[0]
                * math.exp(-b[1] / e ** b[2])
                / (e ** b[3] * (1 + b[4] * e ** b[5]))
            )
            low = (
                0.0
                if a is None or e0 is None
                else a[0] / e ** a[1] * (1 - (e0 / e) ** a[2]) ** a[3]
            )
            assert float(hydrogen_atom_vibrational_excitation_fit(level)(e)) == near(
                (low + high) * 1e-20
            ), (level, e)
    # no a_i for v' = 4, 5: the threshold is 3/2 E_exc(v') of table 23
    assert hydrogen_atom_vibrational_excitation_fit(5).threshold == near(1.5 * 2.293)
    with pytest.raises(ValueError, match="level"):
        hydrogen_atom_vibrational_excitation_fit(6)


@pytest.mark.parametrize("key", sorted(KRSTIC_SCHULTZ_TABLES), ids=str)
def test_krstic_schultz_tables_load_and_match_their_fits(key) -> None:
    table = krstic_schultz_cross_section(*key)
    assert "Krstić and Schultz (1998)" in table.label
    energy = np.asarray(KRSTIC_SCHULTZ_ENERGIES)
    values = BOHR_AREA * np.asarray(KRSTIC_SCHULTZ_TABLES[key])
    # the table goes through the calculated points
    assert_close(host(table(energy)), values)
    # the published fits follow the tables (pp. 78, 162): within 10 % from 0.5 to
    # 50 eV, within 2.5 % for H+ + H momentum transfer and exchange from 0.5 to 50 eV
    inner = (energy > 0.4) & (energy < 60.0)
    deviation = np.abs(krstic_schultz_fit(*key, energy) / values - 1.0)[inner]
    tolerance = (
        0.025 if key in (("H", "momentum_transfer"), ("H", "charge_exchange")) else 0.12
    )
    assert deviation.max() < tolerance


def test_krstic_schultz_against_janev_and_smith() -> None:
    # the spin exchange of H+ + H against the independent Janev-Smith fit, E_lab = 2 E_cm:
    # within 15 % from 5 to 100 eV (centre of mass)
    for energy, value in zip(
        KRSTIC_SCHULTZ_ENERGIES[5:],
        KRSTIC_SCHULTZ_TABLES[("H", "charge_exchange")][5:],
        strict=True,
    ):
        ratio = BOHR_AREA * value / float(proton_hydrogen_charge_exchange(2.0 * energy))
        assert ratio == pytest.approx(1.0, abs=0.15)


def test_krstic_schultz_frames_and_errors() -> None:
    cm = krstic_schultz_cross_section("H2", "momentum_transfer")
    lab = krstic_schultz_cross_section("H2", "momentum_transfer", "lab")
    assert float(lab(15.0)) == near(float(cm(10.0)))
    with pytest.raises(ValueError, match="no data"):
        krstic_schultz_cross_section("H2", "charge_exchange")
    with pytest.raises(ValueError, match="energy_frame"):
        krstic_schultz_cross_section("H", "elastic", "target")


def test_shipped_proton_hydrogen_tables() -> None:
    tables = proton_hydrogen_cross_sections()
    assert set(tables) == {"mt_h", "mt_h2", "cx_h", "cx_h2"}
    constant = CrossSection(energy=[0.1, 10.0], sigma=[1e-20, 1e-20])
    processes = proton_hydrogen_processes(
        {**tables, "rot_h2": constant, "vib_h2": constant}
    )
    assert [process.name for process in processes][:4] == [
        "mt_h",
        "mt_h2",
        "cx_h",
        "cx_h2",
    ]
    # cx_h2 is the population-weighted mean of the levels
    cold = VibrationalDistribution.h2_ground_state_from_kelvin(300.0)
    cx = proton_hydrogen_cross_sections(cold)["cx_h2"]
    assert float(cx(100.0)) == near(
        float(proton_h2_charge_exchange_fit(0)(100.0)), rel=1e-3
    )
    with pytest.raises(ValueError, match="levels"):
        proton_hydrogen_cross_sections(VibrationalDistribution((0.0, 0.5), 0.1))


@pytest.mark.parametrize("target", ["H", "H2"])
def test_momentum_transfer_catalogue_entries(target) -> None:
    entry = get_collision_catalogue_entry(f"Hp_{target}_momentum_transfer")
    assert "Krstić" in entry.source
    energy, sigma = entry.curve_points()
    assert_close(
        sigma,
        host(
            krstic_schultz_cross_section(target, "momentum_transfer")(
                np.asarray(energy)
            )
        ),
    )


def test_h3plus_branching_is_the_reports() -> None:
    # section 8.1.3: 0.24 into H2 + H and 0.76 into 3H below 0.3 eV
    assert H3PLUS_DISSOCIATIVE_RECOMBINATION_BRANCHING == {
        "H2 + H": 0.24,
        "H + H + H": 0.76,
    }


def test_three_body_recombination_at_low_temperature() -> None:
    # finite where exp(I_n / T) alone overflows (n = 1 below 0.0192 eV): the formula
    # with the exponents cancelled, by hand
    t = 0.01
    eps = 13.6 / t
    thermal = (
        6.62607015e-34**2 / (2 * math.pi * 9.1093837015e-31 * t * 1.602176634e-19)
    ) ** 1.5
    forward = 9.56e-6 * 1e-6 * t**-1.5 / (eps**2.33 + 4.38 * eps**1.72 + 1.32 * eps)
    assert float(three_body_recombination_rate(1, t)) == near(thermal * forward)
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="temperature"):
            three_body_recombination_rate(1, bad)
        with pytest.raises(ValueError, match="temperature"):
            radiative_recombination_rate("1s", bad)


def test_krstic_schultz_fits_hold_their_end_values() -> None:
    key = ("H2", "momentum_transfer")
    assert float(krstic_schultz_fit(*key, 1.0e4)) == near(
        float(krstic_schultz_fit(*key, 100.0))
    )
    assert float(krstic_schultz_fit(*key, 1.0e-4)) == near(
        float(krstic_schultz_fit(*key, 0.1))
    )
    assert np.all(krstic_schultz_fit(*key, np.geomspace(1e-6, 1e6, 200)) > 0.0)
    with pytest.raises(ValueError, match="energy"):
        krstic_schultz_fit(*key, 0.0)


def test_the_shipped_proton_set_has_the_momentum_transfer_of_its_source() -> None:
    # Krstić and Schultz's H+ + H momentum transfer contains the charge exchange; the
    # set's mt_h plus the backscatter's 2 cx_h (lab energy 2 E_cm) gives it back
    tables = proton_hydrogen_cross_sections()
    energy = np.asarray(KRSTIC_SCHULTZ_ENERGIES)
    total = host(tables["mt_h"](energy)) + 2.0 * host(tables["cx_h"](2.0 * energy))
    expected = BOHR_AREA * np.asarray(KRSTIC_SCHULTZ_TABLES[("H", "momentum_transfer")])
    assert_close(total, expected, rel=0.05)
    # above the join, cx_h is Janev and Smith's fit
    assert float(host(tables["cx_h"](1.0e3))) == near(
        float(proton_hydrogen_charge_exchange(1.0e3)), rel=1e-2
    )


def test_every_shipped_table_has_a_catalogue_entry() -> None:
    names = list_collision_catalogue_names()
    assert len(names) == len(set(names))
    for v in range(15):
        entry = get_collision_catalogue_entry(f"Hp_H2v{v}_charge_exchange")
        energy, sigma = entry.curve_points()
        assert_close(sigma, proton_h2_charge_exchange_fit(v)(np.asarray(energy)))
    for v in range(19):
        entry = get_collision_catalogue_entry(f"e_H2pv{v}_dissociative_recombination")
        energy, sigma = entry.curve_points()
        assert_close(
            sigma, h2plus_dissociative_recombination_fit(v)(np.asarray(energy))
        )
    for v in range(1, 6):
        entry = get_collision_catalogue_entry(f"H_H2_vibrational_{v}")
        energy, sigma = entry.curve_points()
        assert_close(
            sigma, hydrogen_atom_vibrational_excitation_fit(v)(np.asarray(energy))
        )
    for name, kind, target in (
        ("Hp_H_elastic", "elastic", "H"),
        ("Hp_H_spin_exchange", "charge_exchange", "H"),
        ("Hp_H2_elastic", "elastic", "H2"),
    ):
        entry = get_collision_catalogue_entry(name)
        assert "Krstić" in entry.source
        assert_close(
            entry.cross_section_curve,
            BOHR_AREA * np.asarray(KRSTIC_SCHULTZ_TABLES[(target, kind)]),
        )


#: The tables of pp. 78 and 162 of Krstić and Schultz, typed again as printed.
PRINTED_TABLES = {
    (
        "H",
        "elastic",
    ): "7.497140E+02 8.008751E+02 6.788025E+02 5.818901E+02 5.159863E+02 "
    "4.494761E+02 3.913207E+02 3.521385E+02 3.017505E+02 2.613514E+02",
    ("H", "momentum_transfer"): "3.984958E+02 3.877637E+02 3.598458E+02 3.189998E+02 "
    "2.984566E+02 2.656117E+02 2.419587E+02 2.194783E+02 1.907449E+02 1.702493E+02",
    ("H", "charge_exchange"): "1.997208E+02 2.026141E+02 1.720196E+02 1.621056E+02 "
    "1.492323E+02 1.327140E+02 1.210393E+02 1.096942E+02 9.535670E+01 8.510442E+01",
    ("H2", "elastic"): ".778452E+03 .675857E+03 .523936E+03 .420996E+03 .338864E+03 "
    ".267759E+03 .221530E+03 .178201E+03 .144591E+03 .132202E+03",
    ("H2", "momentum_transfer"): ".192634E+03 .147005E+03 .112769E+03 .820252E+02 "
    ".503173E+02 .104435E+02 .247040E+01 .803974E+00 .115788E+00 .323259E-01",
}
#: The fit coefficients a_i | b_j of pp. 78 and 162, typed again as printed.
PRINTED_FITS = {
    ("H", "elastic"): (".591039E+03 -.877354E+02 .256830E+01", ""),
    ("H", "momentum_transfer"): (".324832E+03 -.392017E+02 .124924E+01", ""),
    ("H", "charge_exchange"): (".160892E+03 -.156336E+02", ".108112E-01"),
    ("H2", "elastic"): (
        ".416955E+03 .132513E+03 -.178991E+02",
        ".598580E+00 .755960E-01",
    ),
    ("H2", "momentum_transfer"): (
        ".841830E+02 -.396599E+02 .794799E+01 -.690359E+00",
        ".324975E-03 .175412E+00 .203844E+00 .129582E+00 .293031E-01",
    ),
}


@pytest.mark.parametrize("key", sorted(PRINTED_TABLES), ids=str)
def test_krstic_schultz_numbers_are_the_printed_ones(key) -> None:
    printed = [float(value) for value in PRINTED_TABLES[key].split()]
    assert_close(
        host(krstic_schultz_cross_section(*key)(np.asarray(KRSTIC_SCHULTZ_ENERGIES))),
        BOHR_AREA * np.asarray(printed),
    )
    a, b = ([float(value) for value in part.split()] for part in PRINTED_FITS[key])
    for energy in (0.1, 1.0, 10.0, 100.0):
        x = math.log(energy)
        expected = sum(c * x**i for i, c in enumerate(a)) / (
            1.0 + sum(c * x ** (j + 1) for j, c in enumerate(b))
        )
        assert float(krstic_schultz_fit(*key, energy)) == near(expected * 2.80028e-21)
