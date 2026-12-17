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
from plasmacoll.catalogue import get_collision_catalogue_entry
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
    assert sum(H3PLUS_DISSOCIATIVE_RECOMBINATION_BRANCHING.values()) == pytest.approx(1)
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
    # eq. (145) by hand, v = 3 at 10 eV
    a = (4.50, -0.57, 5.00, 14.62, 1.0e-5, 1.00)
    b = (39.50, 9.35, 0.51, 1.00, 0.00, 5.32e-7, 1.60, 3.52e-20, 4.25, 3.50e-27, 5.40)
    e = 10.0
    low = a[0] * e ** a[1] * (1 - (0.48 / e) ** a[2]) ** a[3] * math.exp(-a[4] * e)
    high = (
        b[0]
        * math.exp(-b[1] / e ** b[2])
        / (b[3] + b[5] * e ** b[6] + b[7] * e ** b[8] + b[9] * e ** b[10])
    )
    assert float(proton_h2_charge_exchange_fit(3)(e)) == pytest.approx(
        (low + high) * 1e-20
    )
    # section 5.2.1: endothermic up to v = 3, with the lab thresholds of table 31
    for v, threshold in enumerate((2.67, 1.74, 1.17, 0.48)):
        assert proton_h2_charge_exchange_fit(v)(threshold) == 0.0
    assert proton_h2_charge_exchange_fit(4)(0.05) > 1.0e-20
    # above 20 to 25 keV all the levels converge to v = 0 (10 to 20 % accuracy)
    reference = float(proton_h2_charge_exchange_fit(0)(5.0e4))
    for v in range(11):
        assert float(proton_h2_charge_exchange_fit(v)(5.0e4)) == pytest.approx(
            reference, rel=0.2
        )
    # eq. (146): resonant, almost flat at low energy for v >= 9
    resonant = proton_h2_charge_exchange_fit(9)
    assert float(resonant(0.1) / resonant(1.0)) == pytest.approx(10**0.033, rel=1e-3)


def test_h2plus_dissociative_recombination_against_the_report() -> None:
    total = h2plus_dissociative_recombination_fit()
    # figure 40: 3e-14 cm^2 at 0.01 eV, 8e-16 cm^2 at 1 eV (10 to 15 % accuracy)
    assert float(total(0.01)) == pytest.approx(3.3e-14 * CM2, rel=0.15)
    assert float(total(1.0)) == pytest.approx(8.0e-16 * CM2, rel=0.15)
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
        assert float(mixed) == pytest.approx(float(total(energy)), rel=0.05)
    # the same low-energy behaviour for all v (eq. (186)): sigma ~ A E^-0.665
    for v, (big_a, *_rest) in enumerate(H2PLUS_DISSOCIATIVE_RECOMBINATION_LEVELS):
        fit = h2plus_dissociative_recombination_fit(v)
        assert float(fit(0.01)) == pytest.approx(big_a * 0.01**-0.665 * 1e-20, rel=0.06)


def test_h3plus_dissociative_recombination_against_the_report() -> None:
    fit = h3plus_dissociative_recombination_fit()
    # figure 49: 8e-15 cm^2 at 0.01 eV, a minimum of 3.5e-17 cm^2 near 2 eV and the
    # resonance peak of 1e-16 cm^2 near 8 eV
    assert float(fit(0.01)) == pytest.approx(8.0e-15 * CM2, rel=0.15)
    energy = np.geomspace(0.5, 30.0, 2001)
    sigma = fit(energy)
    low = int(np.argmin(sigma[energy < 5.0]))
    assert 1.0 < energy[low] < 3.0
    assert sigma[low] == pytest.approx(3.5e-17 * CM2, rel=0.15)
    high = int(np.argmax(np.where(energy > 3.0, sigma, 0.0)))
    assert 5.0 < energy[high] < 12.0
    assert sigma[high] == pytest.approx(1.0e-16 * CM2, rel=0.15)
    # E^-0.725 at the lowest energies (section 8.1.3)
    slope = math.log(fit(2.0e-3) / fit(1.0e-3)) / math.log(2.0)
    assert slope == pytest.approx(-0.725, abs=0.02)
    # its thermal rate at 300 K is 3.8e-8 cm^3/s: below the 1 - 2e-7 the
    # report's text quotes for the storage rings (a finding, see the module)
    rate = rate_coefficient(fit.cross_section(30.0), 300.0 / 11604.518, ELECTRON_MASS)
    assert float(rate) == pytest.approx(3.8e-8 * CM3, rel=0.05)


def test_the_exponential_integral() -> None:
    # Abramowitz and Stegun, table 5.1
    for x, e1 in ((0.01, 4.03792957653811), (0.1, 1.82292395841939),
                  (1.0, 0.219383934395520), (5.0, 1.148295591275e-3),
                  (10.0, 4.15696892968532e-6)):  # fmt: skip
        assert float(_scaled_e1(x)) * math.exp(-x) == pytest.approx(e1, rel=1e-10)


def test_radiative_recombination_against_the_report() -> None:
    # section 2.1.4: alpha(1s) exceeds 1e-13 cm^3/s only for T <= 2 eV
    assert float(radiative_recombination_rate("1s", 2.0)) == pytest.approx(
        1.0e-13 * CM3, rel=0.05
    )
    assert radiative_recombination_rate("1s", 1.5) > 1.0e-13 * CM3
    assert radiative_recombination_rate("1s", 3.0) < 1.0e-13 * CM3
    # eq. (21) by hand, 2p at 1 eV
    beta = 3.4
    expected = 6.22 * 0.25**0.5 * beta**1.5 / (beta + 0.61) * 1e-14 * CM3
    assert float(radiative_recombination_rate("2p", 1.0)) == pytest.approx(expected)
    assert float(radiative_recombination_rate(2, 1.0)) == pytest.approx(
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
        assert float(three_body_recombination_rate(n, t)) == pytest.approx(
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
    assert np.allclose(sigma, fit(np.asarray(energy)))
    assert entry.reference_cross_section == pytest.approx(
        float(fit(entry.reference_energy))
    )


def test_hydrogen_atom_vibrational_excitation_against_the_report() -> None:
    # figure 35: 0 -> 1 peaks at 1.6e-16 cm^2 near 25 eV, 0 -> 4 at 6e-17 cm^2 near 10 eV
    energy = np.geomspace(3.0, 1.0e3, 4001)
    for level, peak, low, high in ((1, 1.6e-16, 15.0, 40.0), (4, 6.0e-17, 6.0, 15.0)):
        sigma = hydrogen_atom_vibrational_excitation_fit(level)(energy)
        assert sigma.max() == pytest.approx(peak * CM2, rel=0.1)
        assert low < energy[np.argmax(sigma)] < high
    # eq. (162) by hand, 0 -> 2 at 5 eV
    e = 5.0
    expected = 4.33 / e**1.61 * (1 - (2.04 / e) ** 12.5) ** 3.92 + 3.55 * math.exp(
        -31.31 / e**1.47
    ) / (e**0.50 * (1 + 3.25e-4 * e**0.96))
    assert float(hydrogen_atom_vibrational_excitation_fit(2)(e)) == pytest.approx(
        expected * 1e-20
    )
    # no a_i for v' = 4, 5: the threshold is 3/2 E_exc(v') of table 23
    assert hydrogen_atom_vibrational_excitation_fit(5).threshold == pytest.approx(
        1.5 * 2.293
    )
    with pytest.raises(ValueError, match="level"):
        hydrogen_atom_vibrational_excitation_fit(6)


@pytest.mark.parametrize("key", sorted(KRSTIC_SCHULTZ_TABLES), ids=str)
def test_krstic_schultz_tables_load_and_match_their_fits(key) -> None:
    table = krstic_schultz_cross_section(*key)
    assert "Krstić and Schultz (1998)" in table.label
    energy = np.asarray(KRSTIC_SCHULTZ_ENERGIES)
    values = BOHR_AREA * np.asarray(KRSTIC_SCHULTZ_TABLES[key])
    # the table goes through the calculated points
    assert np.allclose(host(table(energy)), values, rtol=1e-9)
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
    assert float(lab(15.0)) == pytest.approx(float(cm(10.0)))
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
    assert float(cx(100.0)) == pytest.approx(
        float(proton_h2_charge_exchange_fit(0)(100.0)), rel=1e-3
    )
    with pytest.raises(ValueError, match="levels"):
        proton_hydrogen_cross_sections(VibrationalDistribution((0.0, 0.5), 0.1))


@pytest.mark.parametrize("target", ["H", "H2"])
def test_momentum_transfer_catalogue_entries(target) -> None:
    entry = get_collision_catalogue_entry(f"Hp_{target}_momentum_transfer")
    assert "Krstić" in entry.source
    energy, sigma = entry.curve_points()
    assert np.allclose(
        sigma,
        host(
            krstic_schultz_cross_section(target, "momentum_transfer")(
                np.asarray(energy)
            )
        ),
    )
