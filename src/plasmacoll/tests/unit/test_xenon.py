"""Xenon process sets: the LXCat reader, double ionization and the Xe+ + Xe fits.

The electron-xenon file is `plasmacoll.testing.fake_xenon_set`: synthetic numbers in
LXCat's layout, not physical data. The values of the ion fits are those that Szabo's
thesis (MIT, 2001), pp. 99 to 100, states beside its Eqs. (2.90) and (2.93).
"""

from __future__ import annotations

import os
from pathlib import Path

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import (
    CollisionProcess,
    CrossSection,
    MonteCarloCollisions,
    NeutralBackground,
    rate_coefficient,
    read_lxcat,
    solve_eedf,
    xenon_electron_processes,
    xenon_ion_cross_sections,
    xenon_ion_processes,
)
from plasmacoll.boltzmann import _cell_of, _channel, _sharing_kernel
from plasmacoll.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from plasmacoll.testing import fake_xenon_set, lxcat_block
from plasmacoll.xenon import (
    XENON_IONIZATION_ENERGIES,
    XENON_MASS,
    XENON_OPAL_ENERGY,
    xenon_ion_charge_exchange,
    xenon_ion_elastic,
)

from ._helpers import constant, speed_for

MASSES = {
    "e": ELECTRON_MASS,
    "Xe+": XENON_MASS - ELECTRON_MASS,
    "Xe++": XENON_MASS - 2.0 * ELECTRON_MASS,
}
SHARING = [("equal", None), ("uniform", None), ("opal", XENON_OPAL_ENERGY)]


def host(array) -> np.ndarray:
    return np.asarray(xp.to_numpy(array), dtype=float)


def tiny(expected: float, rel: float = 1e-6):
    """`pytest.approx` without its absolute tolerance of 1e-12, far above any cross section."""
    return pytest.approx(expected, rel=rel, abs=0.0)


def operator(processes, incident="e", temperature=0.0, seed=5) -> MonteCarloCollisions:
    return MonteCarloCollisions(
        species_masses=MASSES,
        backgrounds=[NeutralBackground("Xe", 1.0e20, temperature, XENON_MASS)],
        processes={incident: processes},
        seed=seed,
    )


def ionization(electrons: int, sharing: str = "opal", width=None, **kwargs):
    return CollisionProcess(
        "ionization",
        "Xe",
        constant(1.0e-20, threshold=33.1),
        energy_frame="lab",
        products={"electron": "e", "ion": "Xe++" if electrons == 2 else "Xe+"},
        energy_sharing=sharing,
        sharing_energy=width,
        electrons=electrons,
        **kwargs,
    )


def beam(num: int, energy: float, mass: float = ELECTRON_MASS):
    velocities = xp.zeros((num, 3))
    velocities[:, 0] = speed_for(energy, mass)
    return velocities


# --- the electron set -------------------------------------------------------------


def test_every_process_has_the_values_and_threshold_of_its_table(tmp_path: Path):
    path = fake_xenon_set(tmp_path)
    processes = xenon_electron_processes(path)
    assert [(p.kind, p.name, p.electrons) for p in processes] == [
        ("elastic", "elastic", 1),
        ("excitation", "excitation_0:Xe*(8.3eV)", 1),
        ("excitation", "excitation_1:Xe*(9.4eV)", 1),
        ("ionization", "ionization", 1),
        ("ionization", "ionization_2+", 2),
    ]
    assert all(p.energy_frame == "lab" and p.background == "Xe" for p in processes)
    assert [p.loss for p in processes] == [0.0, 8.3, 9.4, 12.13, 33.1]
    single, double = processes[3:]
    assert single.products == {"electron": "e", "ion": "Xe+"}
    assert double.products == {"electron": "e", "ion": "Xe++"}
    assert (double.energy_sharing, double.sharing_energy) == ("opal", 8.7)
    plateau = [2.0e-19, 1.0e-20, 1.0e-20, 4.0e-20, 4.0e-21]
    for process, block, sigma in zip(processes, read_lxcat(path), plateau, strict=True):
        assert process.cross_section.threshold == block.threshold
        energy = block.cross_section.energy
        np.testing.assert_array_equal(
            host(process.cross_section(energy)), host(block.cross_section.sigma)
        )
        # held at the last value above the table, zero below the threshold
        assert float(process.cross_section(1.0e5)) == tiny(sigma)
        if block.threshold:
            assert float(process.cross_section(0.99 * block.threshold)) == 0.0
    # below the first point of the elastic table: its first value
    assert float(processes[0].cross_section(0.0)) == tiny(2.0e-19)


def test_xenon_set_without_double_ionization(tmp_path: Path) -> None:
    path = fake_xenon_set(tmp_path, double_ionization=False)
    names = [p.name for p in xenon_electron_processes(path) if p.kind == "ionization"]
    assert names == ["ionization"]
    # the default ions do not ask for a block that is not there
    assert operator(xenon_electron_processes(path)).kernel_plan("e") is not None


def _with_ionization(tmp_path: Path, *products: tuple[str, float]) -> Path:
    path = fake_xenon_set(tmp_path, double_ionization=False)
    text = path.read_text()
    text = text[: text.index("IONIZATION\n")]
    for product, threshold in products:
        table = [(threshold, 0.0), (1000.0, 1.0e-20)]
        text += lxcat_block("IONIZATION", f"Xe -> {product}", threshold, "x", table)
    path.write_text(text)
    return path


@pytest.mark.parametrize(
    ("product", "charge"),
    [
        ("Xe^+", 1),
        ("Xe+", 1),
        ("Xe+(12.13eV)", 1),
        ("Xe^++", 2),
        ("Xe++", 2),
        ("Xe^2+", 2),
        ("Xe^+2", 2),
        ("Xe^++ + 2e", 2),
        ("Xe^+++", 3),
        ("Xe3+", 3),
    ],
)
def test_xenon_ion_charge_from_the_label(tmp_path: Path, product: str, charge: int):
    path = _with_ionization(tmp_path, (product, 40.0))
    ions = {1: "a", 2: "b", 3: "c"}
    process = xenon_electron_processes(path, ions=ions)[-1]
    assert (process.electrons, process.products["ion"]) == (charge, ions[charge])


@pytest.mark.parametrize("product", ["", "ions", "Xe", "Xe^2++", "Xe^0+", "Xe^2+2"])
def test_an_unreadable_xenon_ion_is_an_error(tmp_path: Path, product: str) -> None:
    path = _with_ionization(tmp_path, (product, 33.1))
    with pytest.raises(ValueError, match=r"charge.*33\.1 eV"):
        xenon_electron_processes(path)


def test_higher_charges_of_xenon_need_a_name_or_none(tmp_path: Path) -> None:
    path = _with_ionization(
        tmp_path, ("Xe^+", 12.13), ("Xe^+++", 64.2), ("Xe^+", 676.0)
    )
    with pytest.raises(KeyError, match=r"charge 3.*64\.2 eV"):
        xenon_electron_processes(path)
    processes = xenon_electron_processes(path, ions={1: "Xe+", 3: None})
    assert [p.name for p in processes[-2:]] == ["ionization", "ionization_2"]


def test_xenon_set_with_an_effective_cross_section(tmp_path: Path) -> None:
    path = fake_xenon_set(tmp_path)
    path.write_text(path.read_text().replace("ELASTIC", "EFFECTIVE"))
    elastic, *inelastic = xenon_electron_processes(path)
    energy = xp.asarray([1.0, 20.0, 100.0, 500.0])
    expected = 2.0e-19 - sum(host(p.cross_section(energy)) for p in inelastic)
    np.testing.assert_allclose(host(elastic.cross_section(energy)), expected, rtol=1e-9)


def test_missing_xenon_blocks_are_key_errors(tmp_path: Path) -> None:
    text = fake_xenon_set(tmp_path).read_text()
    path = tmp_path / "part.txt"
    path.write_text(text[: text.index("IONIZATION\n")])
    with pytest.raises(KeyError, match="IONIZATION block for target 'Xe'"):
        xenon_electron_processes(path)
    path.write_text(text[text.index("EXCITATION\n") :])
    with pytest.raises(KeyError, match="'Xe'"):
        xenon_electron_processes(path)


def test_xenon_rates_agree_with_a_quadrature(tmp_path: Path) -> None:
    """The Maxwellian rate of each process against an independent integration."""
    nodes, weights = np.polynomial.legendre.leggauss(12)

    def quadrature(sigma: CrossSection, temperature: float, mass: float) -> float:
        table = host(sigma.energy)
        breaks = np.unique(
            np.concatenate(
                [table, np.linspace(0.0, 60.0 * temperature, 4000), [sigma.threshold]]
            )
        )
        breaks = breaks[breaks <= 60.0 * temperature]
        half = 0.5 * np.diff(breaks)[:, None]
        energy = 0.5 * (breaks[1:] + breaks[:-1])[:, None] + half * nodes
        values = host(sigma(xp.asarray(energy.ravel()))).reshape(energy.shape)
        integrand = energy * np.exp(-energy / temperature) * values
        mean = np.sqrt(8.0 * temperature * ELEMENTARY_CHARGE / (np.pi * mass))
        return float(mean * np.sum(integrand * half * weights) / temperature**2)

    for process in xenon_electron_processes(fake_xenon_set(tmp_path)):
        rate = rate_coefficient(process.cross_section, 20.0, ELECTRON_MASS, num=40_000)
        expected = quadrature(process.cross_section, 20.0, ELECTRON_MASS)
        assert float(rate) == tiny(expected, 1e-6), process.name
    for process in xenon_ion_processes():
        rate = rate_coefficient(
            process.cross_section, 5.0, 0.5 * XENON_MASS, num=40_000
        )
        expected = quadrature(process.cross_section, 5.0, 0.5 * XENON_MASS)
        assert float(rate) == tiny(expected, 1e-6), process.name


# --- double ionization -------------------------------------------------------------


@pytest.mark.parametrize("scattering", ["isotropic", "vahedi_surendra"])
@pytest.mark.parametrize(("sharing", "width"), SHARING)
@pytest.mark.parametrize("electrons", [2, 3])
def test_xenon_double_ionization_conserves_charge_and_energy(
    sharing: str, width: float | None, scattering: str, electrons: int
) -> None:
    num, energy = 4000, 150.0
    process = CollisionProcess(
        "ionization",
        "Xe",
        constant(1.0e-20, threshold=33.1),
        energy_frame="lab",
        products={"electron": "e", "ion": "Xe++"},
        energy_sharing=sharing,
        sharing_energy=width,
        scattering=scattering,
        electrons=electrons,
    )
    weights = xp.asarray(np.linspace(0.5, 2.0, num))
    result = operator([process]).collide_now(
        "e", xp.zeros((num, 1)), beam(num, energy), weights
    )
    (ion,) = result.created["Xe++"]
    released = result.created["e"]
    assert len(released) == electrons  # a marker each
    # charge: the incident electron stays, q electrons and one ion of charge q appear
    total = sum(host(new.weights) for new in released)
    np.testing.assert_allclose(total, electrons * host(ion.weights), rtol=1e-14)
    np.testing.assert_array_equal(host(ion.weights), host(weights))
    assert result.diagnostics.counts[process.name] == num

    def kinetic(velocities) -> np.ndarray:
        squared = np.sum(host(velocities) ** 2, axis=1)
        return 0.5 * ELECTRON_MASS * squared / ELEMENTARY_CHARGE

    parts = [kinetic(new.velocities) for new in released]
    primary = kinetic(result.velocities)
    np.testing.assert_allclose(primary + sum(parts), energy - 33.1, rtol=1e-9)
    for part in parts:
        np.testing.assert_allclose(part, parts[0], rtol=1e-9, atol=1e-9)
    if sharing == "equal":
        np.testing.assert_allclose(primary, (energy - 33.1) / (electrons + 1.0))
    # the electrons leave in directions of their own
    first, second = (host(new.velocities) for new in released[:2])
    assert not np.any(np.all(first == second, axis=1))


def test_xenon_double_ionization_at_threshold_leaves_electrons_at_rest() -> None:
    result = operator([ionization(2, width=8.7)]).collide_now(
        "e", xp.zeros((10, 1)), beam(10, 33.1), xp.ones(10)
    )
    for new in result.created["e"]:
        assert np.max(np.abs(host(new.velocities))) < 1.0e-3 * speed_for(
            33.1, ELECTRON_MASS
        )


def test_xenon_double_ionization_in_a_time_step(tmp_path: Path) -> None:
    """The electrons and the charge of a full set, collided through `collide`."""
    processes = xenon_electron_processes(fake_xenon_set(tmp_path))
    mcc = operator(processes)
    num = 20_000
    result = mcc.collide(
        "e", xp.zeros((num, 1)), beam(num, 200.0), xp.ones(num), dt=5.0e-9
    )
    counts = result.diagnostics.counts
    single, double = counts["ionization"], counts["ionization_2+"]
    assert single > 0 and double > 0
    made = {
        name: sum(float(xp.sum(new.weights)) for new in new_markers)
        for name, new_markers in result.created.items()
    }
    assert made["Xe+"] == single and made["Xe++"] == double
    assert made["e"] == made["Xe+"] + 2.0 * made["Xe++"]


def test_xenon_double_ionization_skips_the_compiled_kernel() -> None:
    """Also when it is the only ionization, where the kernel would make one electron."""
    elastic = CollisionProcess("elastic", "Xe", constant(1.0e-19))
    assert operator([elastic, ionization(1, width=8.7)]).kernel_plan("e") is not None
    assert operator([elastic, ionization(2, width=8.7)]).kernel_plan("e") is None


@pytest.mark.parametrize("electrons", [0, -1, 1.5])
def test_xenon_electrons_must_be_a_whole_number(electrons: float) -> None:
    with pytest.raises(ValueError, match="whole number"):
        ionization(electrons, "equal")  # type: ignore[arg-type]


def test_refused_uses_of_multiple_ionization_in_xenon() -> None:
    with pytest.raises(ValueError, match="only for ionization by electron impact"):
        CollisionProcess("excitation", "Xe", constant(1e-20, 8.0), electrons=2)
    with pytest.raises(ValueError, match="not ion impact"):
        operator([ionization(2, width=8.7)], incident="Xe+")


@pytest.mark.parametrize(("sharing", "width"), SHARING[1:])
def test_xenon_boltzmann_kernel_shares_like_the_monte_carlo(sharing: str, width):
    """Three electrons per event, with the energies the Monte Carlo collisions give."""
    process = ionization(2, sharing, width)
    residual = 60.0
    edges = np.linspace(0.0, 70.0, 701)
    column = _sharing_kernel(process, np.asarray([residual]), edges)[:, 0]
    centres = 0.5 * (edges[1:] + edges[:-1])
    assert column.sum() == pytest.approx(3.0, rel=1e-12)
    assert column @ centres == pytest.approx(residual, rel=1e-4)
    num = 200_000
    result = operator([process]).collide_now(
        "e", xp.zeros((num, 1)), beam(num, residual + 33.1), xp.ones(num)
    )
    velocities = [result.velocities, *(new.velocities for new in result.created["e"])]
    energies = np.concatenate(
        [
            0.5 * ELECTRON_MASS * np.sum(host(v) ** 2, axis=1) / ELEMENTARY_CHARGE
            for v in velocities
        ]
    )
    for energy in (2.0, 5.0, 15.0, 30.0, 45.0):
        below = column[centres < energy].sum()
        # 5 standard errors of three markers per event
        assert np.sum(energies < energy) / num == pytest.approx(below, abs=0.012)


def test_xenon_boltzmann_equal_sharing_puts_three_electrons_in_one_cell() -> None:
    """Every node of an interval lands where a third of the energy left belongs."""
    process = ionization(2, "equal")
    edges = np.linspace(0.0, 150.0, 98)  # cells that no threshold lines up with
    channel = _channel(process, 1.0, edges)
    assert channel.multiplicity == 3.0
    third = (channel.energy - process.loss) / 3.0
    np.testing.assert_array_equal(channel.target, _cell_of(edges, third))


@pytest.mark.parametrize(("sharing", "width"), SHARING)
@pytest.mark.parametrize("growth", ["temporal", "spatial"])
def test_xenon_boltzmann_solution_counts_two_electrons_per_double_ionization(
    sharing: str, width: float | None, growth: str
) -> None:
    elastic = CollisionProcess("elastic", "Xe", constant(1.0e-19))
    process = ionization(2, sharing, width)
    solution = solve_eedf(
        [elastic, process],
        [NeutralBackground("Xe", 1.0e20, 0.0, XENON_MASS)],
        300.0,
        0.0,
        growth=growth,
        num_cells=300,
        max_energy=150.0,
    )
    rate = solution.rate_coefficients[process.name]
    assert rate > 0.0
    assert solution.net_ionization == tiny(2.0 * rate, 1e-12)
    # the field's power goes into the collisions and the new electrons, up to the grid
    # (2.0e-3 here, 0.6e-3 on 600 cells)
    power = solution.power
    lost = power["elastic"] + power["inelastic"] + power["growth"]
    assert power["field"] == tiny(lost, 2.5e-3)


# --- Xe+ in xenon -------------------------------------------------------------------


def _energy_of(speed: float) -> float:
    """The centre-of-mass energy in eV of a relative speed in m/s."""
    return 0.25 * XENON_MASS * speed**2 / ELEMENTARY_CHARGE


def test_xenon_ion_fits_give_the_values_of_the_source() -> None:
    # the ion sound speed at 30 eV: 5.9e-15 and 1.8e-15 cm^2
    sound = np.asarray([_energy_of(np.sqrt(30.0 * ELEMENTARY_CHARGE / XENON_MASS))])
    assert xenon_ion_charge_exchange(sound)[0] == tiny(5.9e-19, 0.01)
    assert xenon_ion_elastic(sound)[0] == tiny(1.8e-19, 0.03)
    # "about 5e-15 cm^2" for ions of 10 to 300 eV on an atom at rest
    laboratory = np.asarray([10.0, 55.0, 300.0])
    np.testing.assert_allclose(
        xenon_ion_charge_exchange(0.5 * laboratory), 5.0e-19, rtol=0.35
    )


@pytest.mark.parametrize("speed", [300.0, 5.0e3, 2.0e4])
def test_xenon_ion_fits_follow_the_published_formulas(speed: float) -> None:
    energy = np.asarray([_energy_of(speed)])
    exchange = (-0.8821 * np.log(speed) + 15.1262) ** 2 * 1.0e-16  # cm^2, speed in m/s
    elastic = 8.28072e-10 / (100.0 * speed)  # cm^2, speed in cm/s
    assert xenon_ion_charge_exchange(energy)[0] == tiny(exchange * 1.0e-4)
    assert xenon_ion_elastic(energy)[0] == tiny(elastic * 1.0e-4)


def test_xenon_ion_tables_hold_their_end_values() -> None:
    tables = xenon_ion_cross_sections()
    fits = {"isotropic": xenon_ion_elastic, "backscatter": xenon_ion_charge_exchange}
    for key, fit in fits.items():
        low, high = fit(np.asarray([1.0e-4, 1.0e4]))
        assert float(tables[key](1.0e-6)) == tiny(low)
        assert float(tables[key](1.0e6)) == tiny(high)
        energy = np.geomspace(1.1e-4, 0.9e4, 300)
        np.testing.assert_allclose(
            host(tables[key](xp.asarray(energy))), fit(energy), rtol=1e-3
        )
    with pytest.raises(ValueError, match="energies > 0"):
        xenon_ion_elastic(np.asarray([0.0]))
    with pytest.raises(ValueError, match="min_energy"):
        xenon_ion_cross_sections(min_energy="1 keV", max_energy=1.0)


def test_xenon_ion_processes_move_the_ion_as_they_should() -> None:
    elastic, exchange = xenon_ion_processes(neutral="Xe_fast")
    assert (elastic.kind, exchange.kind) == ("elastic", "backscatter")
    assert exchange.products == {"neutral": "Xe_fast"}
    with pytest.raises(KeyError, match="backscatter"):
        xenon_ion_processes({"isotropic": elastic.cross_section})
    num = 100
    result = operator([xenon_ion_processes()[1]], incident="Xe+").collide_now(
        "Xe+", xp.zeros((num, 1)), beam(num, 100.0, MASSES["Xe+"]), xp.ones(num)
    )
    # the atom is at rest, and so is the ion after the exchange
    assert np.max(np.abs(host(result.velocities))) < 1.0e-5 * speed_for(
        100.0, XENON_MASS
    )


def test_xenon_ionization_energies() -> None:
    first, second = XENON_IONIZATION_ENERGIES
    assert first == pytest.approx(12.13, abs=0.005)
    assert first + second == pytest.approx(33.105, abs=0.001)


BIAGI_FILE = os.environ.get("PLASMACOLL_LXCAT_BIAGI_XE")


@pytest.mark.skipif(
    not BIAGI_FILE, reason="set PLASMACOLL_LXCAT_BIAGI_XE to a Biagi xenon file"
)
def test_downloaded_biagi_xenon_set() -> None:  # pragma: no cover
    ions = {1: "Xe+", 2: "Xe++", 3: None, 4: None, 5: None, 6: None}
    processes = xenon_electron_processes(str(BIAGI_FILE), ions=ions)
    single = next(p for p in processes if p.name == "ionization")
    assert single.loss == pytest.approx(XENON_IONIZATION_ENERGIES[0], abs=0.05)
    for process in processes:
        if process.electrons == 2:
            assert process.loss == pytest.approx(33.1, abs=0.5)
    energy = xp.asarray(np.geomspace(1e-3, 1e3, 300))
    assert bool(xp.all(processes[0].cross_section(energy) > 0.0))
