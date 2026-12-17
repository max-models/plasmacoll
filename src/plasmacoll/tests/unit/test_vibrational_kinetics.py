"""Tests for the vibrational rate equations."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import CrossSection
from plasmacoll.vibrational_kinetics import (
    VibrationalKinetics,
    eedf_electron_rates,
    landau_teller_rates,
    maxwellian_electron_rates,
    ssh_rates,
)

TOTAL = 1.0e20
GAS = 0.05  # eV
ELECTRON = 1.5  # eV


def _excitations() -> dict[tuple[int, int], CrossSection]:
    """Synthetic e-V cross sections v -> v+1 and v -> v+2 (not data)."""
    kinetics = VibrationalKinetics(GAS)
    e = kinetics.energies
    sigmas = {}
    for v in range(kinetics.num_levels):
        for jump, size in ((1, 3e-21), (2, 5e-22)):
            if v + jump < kinetics.num_levels:
                gap = float(e[v + jump] - e[v])
                sigmas[v, v + jump] = CrossSection(
                    energy=[gap, gap + 1.0, 100.0],
                    sigma=[0.0, size, size],
                    threshold=gap,
                )
    return sigmas


def _relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(actual - expected)) / expected.sum())


def test_vt_alone_relaxes_to_boltzmann_at_the_gas_temperature() -> None:
    kinetics = VibrationalKinetics(GAS).add_vt(
        landau_teller_rates(1e-19, 15, 0.2), 1e20
    )
    steady = kinetics.steady_state(TOTAL)
    expected = kinetics.boltzmann(GAS, TOTAL)
    assert _relative_error(steady, expected) < 1e-8
    # every level to a relative 1e-8, down to the top one at ~1e-39 of the total
    np.testing.assert_allclose(steady, expected, rtol=1e-8)


def test_electron_impact_alone_relaxes_to_boltzmann_at_the_electron_temperature() -> (
    None
):
    rates = maxwellian_electron_rates(_excitations(), ELECTRON)
    kinetics = VibrationalKinetics(GAS).add_electron_impact(rates, 1e17, ELECTRON)
    steady = kinetics.steady_state(TOTAL)
    expected = kinetics.boltzmann(ELECTRON, TOTAL)
    assert _relative_error(steady, expected) < 1e-8
    np.testing.assert_allclose(steady, expected, rtol=1e-8)


def test_vv_keeps_boltzmann_at_the_gas_temperature() -> None:
    kinetics = VibrationalKinetics(GAS).add_vv(ssh_rates(1e-20, 15, 0.3))
    boltzmann = kinetics.boltzmann(GAS, TOTAL)
    change = kinetics.rate_of_change(boltzmann)
    # each exchange is of order k n^2; the balance cancels it to rounding
    assert np.max(np.abs(change)) < 1e-10 * 1e-20 * TOTAL**2


def test_vv_runs_each_exchange_once() -> None:
    """H2(2) + H2(0) -> 2 H2(1) at the SSH rate, also from a full table.

    The full table holds the exchange and its mirror (1, 1) -> (0, 2); the mirror is
    the inverse, which the code builds itself, so it must not run twice.
    """
    rates = ssh_rates(1e-20, 3)
    n = np.array([1e20, 0.0, 1e20])
    expected = 2.0 * rates[2, 0] * n[2] * n[0]  # two H2(1) per exchange
    full = VibrationalKinetics(GAS, energies=[0.0, 0.5, 1.0]).add_vv(rates)
    assert full.rate_of_change(n)[1] == pytest.approx(expected, rel=1e-12)
    only = np.zeros((3, 3))
    only[2, 0] = rates[2, 0]
    half = VibrationalKinetics(GAS, energies=[0.0, 0.5, 1.0]).add_vv(only)
    np.testing.assert_allclose(half.rate_of_change(n), full.rate_of_change(n))


def test_vv_alone_keeps_the_number_of_quanta() -> None:
    kinetics = VibrationalKinetics(GAS).add_vv(ssh_rates(1e-20, 15, 0.3))
    initial = kinetics.boltzmann(0.4, TOTAL)
    history = kinetics.evolve(initial, np.geomspace(1e-9, 1e-2, 40))
    levels = np.arange(kinetics.num_levels)
    np.testing.assert_allclose(history @ levels, initial @ levels, rtol=1e-10)
    # it moves quanta up the ladder (Treanor): the top gains against Boltzmann at 0.4 eV
    assert history[-1, -1] > initial[-1]


def _full_ladder() -> VibrationalKinetics:
    rates = maxwellian_electron_rates(_excitations(), ELECTRON)
    return (
        VibrationalKinetics(GAS)
        .add_electron_impact(rates, 1e16, ELECTRON)
        .add_vt(landau_teller_rates(1e-20, 15, 0.2), 1e20)
        .add_vt(landau_teller_rates(1e-18, 15, 0.0), 1e19)
        .add_vv(ssh_rates(1e-20, 15, 0.3))
        .add_wall(0.1, 100.0)
    )


def test_transient_relaxes_to_the_steady_state() -> None:
    kinetics = _full_ladder()
    steady = kinetics.steady_state(TOTAL)
    initial = kinetics.boltzmann(GAS, TOTAL)
    history = kinetics.evolve(initial, np.geomspace(1e-9, 10.0, 120))
    assert _relative_error(history[-1], steady) < 1e-8
    np.testing.assert_allclose(kinetics.rate_of_change(steady), 0.0, atol=1e-9 * TOTAL)


def test_every_level_balances_in_the_steady_state() -> None:
    kinetics = _full_ladder()
    steady = kinetics.steady_state(TOTAL)
    outflow = -np.diag(kinetics._linear()) * steady
    # the sparse top levels too, not only to the rounding of the total
    np.testing.assert_allclose(
        kinetics.rate_of_change(steady) / outflow, 0.0, atol=1e-10
    )


def test_total_density_is_conserved_without_dissociation() -> None:
    kinetics = _full_ladder()
    history = kinetics.evolve(
        kinetics.boltzmann(GAS, TOTAL), np.geomspace(1e-9, 1.0, 50)
    )
    np.testing.assert_allclose(history.sum(axis=1), TOTAL, rtol=1e-12)


def test_loss_and_source_set_the_total() -> None:
    loss = 1e3
    source = 1e23
    kinetics = _full_ladder().add_loss(loss).add_source([source] + [0.0] * 14)
    steady = kinetics.steady_state()
    assert steady.sum() == pytest.approx(source / loss, rel=1e-10)
    history = kinetics.evolve(np.zeros(15), np.geomspace(1e-9, 1.0, 120))
    assert history[-1].sum() == pytest.approx(source / loss, rel=1e-6)


def test_a_far_guess_with_loss_balances_every_level() -> None:
    """The Newton stop is per level: the sparse top levels converge too."""
    kinetics = _full_ladder().add_loss(1e3).add_source([1e23] + [0.0] * 14)
    top = np.zeros(15)
    top[-1] = 1e17
    steady = kinetics.steady_state(initial=top)
    outflow = -np.diag(kinetics._linear()) * steady
    np.testing.assert_allclose(
        kinetics.rate_of_change(steady) / outflow, 0.0, atol=1e-10
    )
    with pytest.raises(ValueError, match="give no total_density"):
        kinetics.steady_state(5e19)


def test_unconnected_levels_are_named() -> None:
    kinetics = VibrationalKinetics(GAS).add_transitions({(0, 1): 1.0}, 1.0, GAS)
    with pytest.raises(ValueError, match="connected to no other"):
        kinetics.steady_state(TOTAL)


def test_a_refused_call_changes_nothing() -> None:
    kinetics = VibrationalKinetics(GAS)
    with pytest.raises(ValueError, match="negative"):
        kinetics.add_transitions({(1, 0): 1.0, (2, 1): -1.0})
    assert not np.any(kinetics.frequencies)


def test_backward_euler_is_first_order() -> None:
    kinetics = VibrationalKinetics(GAS, energies=[0.0, 0.5]).add_transitions(
        {(1, 0): 1.0}
    )
    exact = math.exp(-1.0)
    errors = [
        abs(
            kinetics.evolve([0.0, 1.0], np.linspace(0, 1, steps + 1)[1:])[-1, 1] - exact
        )
        for steps in (100, 200)
    ]
    assert errors[0] / errors[1] == pytest.approx(2.0, rel=0.02)


def test_wall_de_excitation_frequency() -> None:
    kinetics = VibrationalKinetics(GAS, energies=[0.0, 0.5, 1.0], mass=2e-27)
    kinetics.add_wall([0.0, 0.2, 0.4], 50.0)
    speed = math.sqrt(8 * GAS * 1.602176634e-19 / (math.pi * 2e-27))
    assert kinetics.frequencies[0, 1] == pytest.approx(0.2 * speed / 4 * 50.0)
    assert kinetics.frequencies[1, 2] == pytest.approx(0.4 * speed / 4 * 50.0)
    ground = VibrationalKinetics(GAS, energies=[0.0, 0.5, 1.0]).add_wall(0.1, 1.0, True)
    assert ground.frequencies[0, 2] > 0.0 and ground.frequencies[1, 2] == 0.0
    # the wall alone empties the excited levels
    steady = ground.steady_state(TOTAL)
    np.testing.assert_allclose(steady, [TOTAL, 0.0, 0.0], atol=1e-12 * TOTAL)


def test_a_far_initial_guess_is_damped_to_the_same_steady_state() -> None:
    kinetics = _full_ladder()
    steady = kinetics.steady_state(TOTAL)
    top = np.zeros(15)
    top[-1] = TOTAL  # every molecule in v = 14: a full Newton step overshoots below 0
    np.testing.assert_allclose(kinetics.steady_state(TOTAL, top), steady, rtol=1e-8)
    with pytest.raises(ValueError, match="15 entries"):
        kinetics.steady_state(TOTAL, np.ones(3))
    with pytest.raises(ValueError, match="none negative"):
        kinetics.steady_state(TOTAL, -np.ones(15))
    with pytest.raises(ValueError, match="all zero"):
        kinetics.steady_state(TOTAL, np.zeros(15))
    # with loss and source a far guess is not rescaled, only stepped
    lossy = _full_ladder().add_loss(1e3).add_source([1e23] + [0.0] * 14)
    np.testing.assert_allclose(
        lossy.steady_state(initial=top * 1e-3).sum(), 1e20, rtol=1e-10
    )


def test_units_and_device_arrays_are_accepted() -> None:
    kinetics = (
        VibrationalKinetics("580.2 K", mass="3.347e-27 kg")
        .add_vt(xp.asarray(landau_teller_rates(1e-19)), "1e14 cm^-3")
        .add_wall(xp.asarray(np.full(15, 0.1)), "1 cm^-1")
    )
    assert kinetics.gas_temperature == pytest.approx(0.05, rel=1e-3)
    assert kinetics.frequencies[0, 1] > 0.0
    steady = kinetics.steady_state(
        "1e14 cm^-3", xp.asarray(kinetics.boltzmann(GAS, TOTAL))
    )
    assert steady.sum() == pytest.approx(TOTAL)
    rates = maxwellian_electron_rates({(0, 1): _excitations()[0, 1]}, "17406 K")
    assert rates[0, 1] > 0.0
    history = kinetics.evolve(xp.asarray(steady), "1 s")
    np.testing.assert_allclose(history[-1], steady, rtol=1e-8)


def test_scaling_laws() -> None:
    lt = landau_teller_rates(2.0, 4, 0.5)
    np.testing.assert_allclose(lt, [0.0, 2.0, 4.0 * math.exp(0.5), 6.0 * math.exp(1.0)])
    vv = ssh_rates(3.0, 3, 0.0)
    assert vv[1, 0] == 3.0 and vv[2, 1] == 2 * 2 * 3.0
    assert np.all(vv[0] == 0.0) and np.all(vv[:, -1] == 0.0)


def test_eedf_rates_take_the_solution_inverses() -> None:
    solution = SimpleNamespace(
        rate_coefficients={"v01": 2e-15, "v01 (superelastic)": 5e-15, "v12": 1e-15}
    )
    rates = eedf_electron_rates(solution, {(0, 1): "v01", (1, 2): "v12"})
    assert rates == {(0, 1): 2e-15, (1, 0): 5e-15, (1, 2): 1e-15}
    with pytest.raises(KeyError, match="no process 'v23'"):
        eedf_electron_rates(solution, {(2, 3): "v23"})


def test_steady_state_needs_a_total_without_loss_and_source() -> None:
    kinetics = VibrationalKinetics(GAS).add_vt(landau_teller_rates(1e-19), 1e20)
    with pytest.raises(ValueError, match="total_density is needed"):
        kinetics.steady_state()
    with pytest.raises(ValueError, match="total_density must be > 0"):
        kinetics.steady_state(-1.0)
    with pytest.raises(RuntimeError, match="no steady state"):
        _full_ladder().steady_state(TOTAL, max_iterations=1, rtol=0.0)


def test_evolve_rejects_bad_input() -> None:
    kinetics = _full_ladder()
    with pytest.raises(ValueError, match="increasing"):
        kinetics.evolve(np.ones(15), [1.0, 0.5])
    with pytest.raises(ValueError, match="15 entries"):
        kinetics.evolve(np.ones(3), [1.0])
    with pytest.raises(ValueError, match="none negative"):
        kinetics.evolve(-np.ones(15), [1.0])
    with pytest.raises(ValueError, match="finite"):
        kinetics.evolve(np.full(15, np.nan), [1.0])
    with pytest.raises(RuntimeError, match="no convergence"):
        kinetics.evolve(
            kinetics.boltzmann(2.0, TOTAL), [1.0], rtol=0.0, max_iterations=1
        )


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: VibrationalKinetics(0.0), "gas_temperature"),
        (lambda: VibrationalKinetics(GAS, energies=[1.0, 0.5]), "increasing"),
        (lambda: VibrationalKinetics(GAS, mass=0.0), "mass"),
        (lambda: VibrationalKinetics(GAS).boltzmann(0.0), "temperature"),
        (
            lambda: VibrationalKinetics(GAS).add_transitions({(0, 1): 1.0}, -1.0),
            "density",
        ),
        (
            lambda: VibrationalKinetics(GAS).add_transitions({(0, 1): 1.0}, 1.0, 0.0),
            "balance_temperature",
        ),
        (lambda: VibrationalKinetics(GAS).add_transitions({(0, 15): 1.0}), "not in"),
        (lambda: VibrationalKinetics(GAS).add_transitions({(2, 2): 1.0}), "change"),
        (lambda: VibrationalKinetics(GAS).add_transitions({(0, 1): -1.0}), "negative"),
        (lambda: VibrationalKinetics(GAS).add_vt([1.0], 1.0), "one per level"),
        (lambda: VibrationalKinetics(GAS).add_vv(np.ones((2, 2))), "matrix"),
        (lambda: VibrationalKinetics(GAS).add_vv(-np.ones((15, 15))), ">= 0"),
        (lambda: VibrationalKinetics(GAS).add_wall(2.0, 1.0), r"\[0, 1\]"),
        (lambda: VibrationalKinetics(GAS).add_wall(0.1, -1.0), "area_per_volume"),
        (lambda: VibrationalKinetics(GAS).add_loss(-1.0), "loss"),
        (lambda: VibrationalKinetics(GAS).add_source(-1.0), "sources"),
        (lambda: landau_teller_rates(-1.0), "k10"),
        (lambda: ssh_rates(-1.0), "k10_01"),
        (lambda: maxwellian_electron_rates({}, 0.0), "temperature"),
        (lambda: VibrationalKinetics(math.nan), "finite"),
        (lambda: VibrationalKinetics(GAS, mass=math.inf), "finite"),
        (
            lambda: VibrationalKinetics(GAS).add_transitions({(1, 0): math.nan}),
            "finite",
        ),
        (
            lambda: VibrationalKinetics(GAS).add_transitions({(1, 0): 1.0}, math.inf),
            "finite",
        ),
        (lambda: VibrationalKinetics(GAS).add_transitions({(True, 0): 1.0}), "integer"),
        (lambda: VibrationalKinetics(GAS).add_transitions({(1.5, 0): 1.0}), "integer"),
        (lambda: VibrationalKinetics(GAS).add_wall(math.nan, 1.0), "finite"),
        (lambda: VibrationalKinetics(GAS).add_wall(0.1, math.nan), "finite"),
        (lambda: VibrationalKinetics(GAS).add_loss(math.nan), "finite"),
        (lambda: VibrationalKinetics(GAS).boltzmann(math.nan), "finite"),
    ],
)
def test_rejects_bad_input(call, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()


GUIDE = (
    Path(__file__).resolve().parents[4]
    / "docs/src/content/docs/guides/negative-ion-sources.md"
)


@pytest.mark.skipif(not GUIDE.exists(), reason="the docs are not in this checkout")
def test_the_guide_example_runs() -> None:
    """The code of the guide's "Vibrational kinetics" section runs and checks itself."""
    section = GUIDE.read_text().split("## Vibrational kinetics", 1)[1]
    code = section.split("```python", 1)[1].split("```", 1)[0]
    exec(compile(code, str(GUIDE), "exec"), {})  # noqa: S102
