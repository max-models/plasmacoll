"""The Lotz formula and the metal ionization cross sections built on it."""

from __future__ import annotations

import math

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import (
    LotzSubshell,
    MonteCarloCollisions,
    NeutralBackground,
    lotz_cross_section,
    metal_collision_set,
    metal_ionization_cross_section,
    vhs_cross_section,
)
from plasmacoll.argon import ARGON_MASS
from plasmacoll.constants import ATOMIC_MASS, ELECTRON_MASS
from plasmacoll.metals import (
    LOTZ_CONSTANT,
    METAL_COLLISION_DATA,
    METAL_MASSES,
    METAL_OUTER_SUBSHELLS,
    lotz_table,
)


def test_lotz_constant_is_4_5e_14_cm2_ev2() -> None:
    assert LOTZ_CONSTANT == pytest.approx(4.5e-14 * 1e-4)


def test_lotz_cross_section_follows_the_formula() -> None:
    shell = LotzSubshell(binding_energy=10.0, electrons=2, b=0.5, c=0.3)
    energy = 40.0
    expected = (
        LOTZ_CONSTANT
        * 2
        * math.log(4.0)
        / (40.0 * 10.0)
        * (1.0 - 0.5 * math.exp(-0.3 * 3.0))
    )
    assert lotz_cross_section(energy, [shell])[0] == pytest.approx(expected)


def test_lotz_cross_section_is_zero_below_threshold_and_adds_subshells() -> None:
    outer = LotzSubshell(7.0, 1)
    inner = LotzSubshell(20.0, 10)
    energy = np.asarray([5.0, 7.0, 15.0, 50.0])
    both = lotz_cross_section(energy, [outer, inner])
    assert both[0] == 0.0 and both[1] == 0.0
    assert both[2] == lotz_cross_section(15.0, [outer])[0]
    assert both[3] == pytest.approx(
        lotz_cross_section(50.0, [outer])[0] + lotz_cross_section(50.0, [inner])[0]
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"binding_energy": 0.0, "electrons": 1},
        {"binding_energy": 1.0, "electrons": 0},
        {"binding_energy": 1.0, "electrons": 1, "b": 1.5},
    ],
)
def test_lotz_subshell_rejects_bad_parameters(kwargs) -> None:
    with pytest.raises(ValueError):
        LotzSubshell(**kwargs)


def test_lotz_table_starts_at_the_lowest_binding_energy() -> None:
    table = lotz_table([LotzSubshell(20.0, 10), LotzSubshell(7.0, 1)], num=50)
    assert table.threshold == 7.0
    assert float(table.energy[0]) == 7.0
    assert bool(xp.any(table.energy == 20.0))
    assert float(table(xp.asarray([6.9]))[0]) == 0.0
    with pytest.raises(ValueError, match="empty"):
        lotz_table([])
    with pytest.raises(ValueError, match="max_energy"):
        lotz_table([LotzSubshell(20.0, 1)], max_energy=10.0)


@pytest.mark.parametrize(
    ("element", "charge", "threshold"),
    [("Cu", 0, 7.726380), ("Cu", 1, 20.29239), ("Ti", 0, 6.828120), ("Ti", 1, 13.5755)],
)
def test_metal_ionization_starts_at_the_nist_ionization_energy(
    element: str, charge: int, threshold: float
) -> None:
    table = metal_ionization_cross_section(element, charge)
    assert table.threshold == threshold
    _, electrons, _ = METAL_OUTER_SUBSHELLS[(element, charge)]
    energy = 3.0 * threshold
    assert float(table(xp.asarray([energy]))[0]) == pytest.approx(
        LOTZ_CONSTANT * electrons * math.log(3.0) / (energy * threshold), rel=1e-3
    )
    assert bool(xp.all(table.sigma >= 0.0))


def test_metal_ionization_needs_a_known_element() -> None:
    with pytest.raises(KeyError, match="Al"):
        metal_ionization_cross_section("Al")


# the metal collision set


def test_drawin_follows_its_formula_and_starts_at_the_threshold() -> None:
    from plasmacoll.metals import drawin_cross_section

    sigma = drawin_cross_section(np.array([2.0, 3.8, 11.4]), 3.8, 0.65)
    assert sigma[0] == 0.0 and sigma[1] == 0.0
    a0, ry = 5.29177210903e-11, 13.605693122994
    expected = 4 * np.pi * a0**2 * (ry / 3.8) ** 2 * 0.65 * 2 / 9 * np.log(3.75)
    assert sigma[2] == pytest.approx(expected)


def test_vhs_is_a_hard_sphere_at_omega_one_half() -> None:
    from plasmacoll.metals import VHS_REFERENCE_TEMPERATURE

    d = 3.5e-10
    energy = np.array([0.01, 1.0, 100.0])
    assert vhs_cross_section(energy, d, 0.5) == pytest.approx(np.pi * d**2)
    sigma = vhs_cross_section(energy, d, 0.8)
    assert sigma[1] / sigma[2] == pytest.approx(100.0**0.3)
    kt = 1.380649e-23 * VHS_REFERENCE_TEMPERATURE / 1.602176634e-19
    assert vhs_cross_section(kt, d, 0.8)[0] == pytest.approx(
        np.pi * d**2 / math.gamma(1.7)
    )


@pytest.mark.parametrize("element", ["Cu", "Ti"])
def test_the_metal_tables_have_their_thresholds_and_signs(element: str) -> None:
    from plasmacoll.metals import (
        METAL_COLLISION_DATA,
        metal_charge_transfer_cross_section,
        metal_elastic_cross_section,
        metal_excitation_cross_section,
        metal_gas_elastic_cross_section,
        penning_cross_section,
        resonant_charge_exchange_cross_section,
    )

    data = METAL_COLLISION_DATA[element]
    excitation = metal_excitation_cross_section(element)
    assert excitation.threshold == data.excitation_energy
    assert float(excitation(xp.asarray([3.0]))[0]) == 0.0
    assert float(excitation(xp.asarray([12.0]))[0]) > 0.0
    elastic = metal_elastic_cross_section(element)
    assert float(elastic(xp.asarray([0.0]))[0]) == pytest.approx(data.elastic[0])
    gas = metal_gas_elastic_cross_section(element)
    low, high = (float(v) for v in gas(xp.asarray([0.01, 10.0])))
    assert low > high > 0.0
    assert float(penning_cross_section(element)(xp.asarray([0.03]))[0]) == data.penning
    transfer = metal_charge_transfer_cross_section(element)
    assert float(transfer(xp.asarray([1.0]))[0]) == data.charge_exchange
    resonant = resonant_charge_exchange_cross_section(element)
    values = xp.to_numpy(resonant(xp.asarray([0.1, 1.0, 1000.0])))
    assert np.all(np.diff(values) < 0.0) and values[-1] > 0.0
    assert values[1] == pytest.approx(data.resonant[0] ** 2, rel=1e-3)
    with pytest.raises(KeyError):
        metal_excitation_cross_section("W")


def test_the_penning_rate_is_sigma_times_the_mean_relative_speed() -> None:
    from plasmacoll.metals import METAL_COLLISION_DATA, penning_rate_coefficient

    mu = 63.546 * 39.948 / (63.546 + 39.948) * 1.66053906660e-27
    speed = np.sqrt(8 * 1.380649e-23 * 300.0 / (np.pi * mu))
    assert penning_rate_coefficient("Cu", 300.0) == pytest.approx(
        METAL_COLLISION_DATA["Cu"].penning * speed
    )


def _set_operator(processes) -> MonteCarloCollisions:
    masses = {
        "e": ELECTRON_MASS,
        "Cu": METAL_MASSES["Cu"],
        "Cu+": METAL_MASSES["Cu"],
        "Cu2+": METAL_MASSES["Cu"],
        "Ar+": ARGON_MASS,
        "Ar": ARGON_MASS,
    }
    backgrounds = [
        NeutralBackground("Ar", 1.0e21, 0.0, ARGON_MASS),
        NeutralBackground("Ar*", 1.0e17, 0.0, ARGON_MASS),
        NeutralBackground("Cu", 1.0e19, 0.0, METAL_MASSES["Cu"]),
        NeutralBackground("Cu+", 1.0e17, 0.0, METAL_MASSES["Cu"]),
    ]
    return MonteCarloCollisions(masses, backgrounds, processes, seed=3)


def test_the_titanium_set_has_its_mass_and_species() -> None:
    processes = metal_collision_set("Ti", gas_neutral="Ar")
    assert set(processes) == {"e", "Ti", "Ti+", "Ar+"}
    assert METAL_COLLISION_DATA["Ti"].mass_u * ATOMIC_MASS == pytest.approx(
        METAL_MASSES["Ti"]
    )


def test_the_set_builds_a_monte_carlo_operator() -> None:
    processes = metal_collision_set("Cu", gas_neutral="Ar")
    assert set(processes) == {"e", "Cu", "Cu+", "Ar+"}
    kinds = {p.name: p.kind for group in processes.values() for p in group}
    assert kinds["Cu_penning"] == "stripping"
    assert kinds["Ar+_Cu_charge_transfer"] == "charge_transfer"
    assert kinds["Cu+_Cu_charge_exchange"] == "backscatter"
    mcc = _set_operator(processes)
    # Penning turns a metal atom into an ion and an electron
    num = 2000
    velocities = xp.zeros((num, 3))
    velocities[:, 0] = 2000.0
    penning = [p for p in processes["Cu"] if p.kind == "stripping"]
    only = _set_operator({"Cu": penning})
    result = only.collide_now("Cu", xp.zeros((num, 1)), velocities, xp.ones(num))
    assert int(xp.to_numpy(result.removed).sum()) == num
    assert sum(len(b.weights) for b in result.created["Cu+"]) == num
    assert sum(len(b.weights) for b in result.created["e"]) == num
    assert mcc.species_masses["Cu"] == METAL_MASSES["Cu"]
    without = metal_collision_set("Cu")
    assert "neutral" not in without["Ar+"][0].products
    with pytest.raises(KeyError):
        metal_collision_set("W")


def test_sputtered_atoms_lose_the_mean_energy_fraction_in_argon() -> None:
    """Isotropic scattering on argon at rest keeps 1 - 2 m M / (m + M)^2 on average."""
    processes = metal_collision_set("Cu")
    elastic = [p for p in processes["Cu"] if p.kind == "elastic"]
    mcc = _set_operator({"Cu": elastic})
    num = 100_000
    velocities = xp.zeros((num, 3))
    velocities[:, 2] = 4000.0
    result = mcc.collide_now("Cu", xp.zeros((num, 1)), velocities, xp.ones(num))
    kept = float(xp.mean(xp.sum(result.velocities**2, axis=1))) / 4000.0**2
    m, big = METAL_MASSES["Cu"], ARGON_MASS
    assert kept == pytest.approx(1 - 2 * m * big / (m + big) ** 2, abs=4e-3)
