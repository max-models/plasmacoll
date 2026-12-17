"""Superelastic collisions in the MCC: detailed balance, rates, energy and event reports."""

from __future__ import annotations

import math

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import (
    CollisionProcess,
    CrossSection,
    MonteCarloCollisions,
    NeutralBackground,
    ParticleArrays,
    ZeroDReactor,
)
from plasmacoll.constants import ATOMIC_MASS, ELEMENTARY_CHARGE
from plasmacoll.mcc import NewMarkers
from plasmacoll.process import SUPERELASTIC_FLOOR
from plasmacoll.rates import rate_coefficient

from ._helpers import HEAVY, M_E

GAIN = 1.0  # eV
DENSITY = 1.0e20
RATIO = 3.0  # g_upper / g_lower
TEMPERATURE = 2.0  # eV


def _excitation(**kwargs) -> CollisionProcess:
    table = CrossSection(
        energy=[GAIN, 2.0 * GAIN, 100.0], sigma=[0.0, 2.0e-19, 2.0e-19], threshold=GAIN
    )
    options = {"upper_state": "upper", "statistical_weight_ratio": RATIO} | kwargs
    return CollisionProcess("excitation", "lower", table, **options)


def _operator(upper_density: float, superelastic: bool = True, **kwargs):
    excitation = _excitation() if superelastic else _excitation(upper_state=None)
    elastic = CollisionProcess("elastic", "lower", CrossSection.constant(2.0e-19))
    return MonteCarloCollisions(
        species_masses={"e": M_E},
        backgrounds=[
            NeutralBackground("lower", DENSITY, 0.0, HEAVY),
            NeutralBackground("upper", upper_density, 0.0, HEAVY),
        ],
        processes={"e": [elastic, excitation]},
        seed=4,
        **kwargs,
    )


def _boltzmann_upper(temperature: float) -> float:
    return DENSITY * RATIO * math.exp(-GAIN / temperature)


def test_detailed_balance_keeps_the_maxwellian() -> None:
    """With the Boltzmann upper density the mean energy stays at 3/2 T."""
    electrons = ParticleArrays.maxwellian(200_000, M_E, TEMPERATURE, seed=1)
    operator = _operator(_boltzmann_upper(TEMPERATURE))
    collision_time = 1.0 / (
        DENSITY * 2.0e-19 * math.sqrt(2 * TEMPERATURE * 1.6e-19 / M_E)
    )
    dt = 0.02 * collision_time
    history = ZeroDReactor(operator, {"e": electrons}).run(dt, 1000, every=100)
    energy = history.mean_energy_ev["e"]
    assert np.allclose(energy, 1.5 * TEMPERATURE, rtol=0.02)
    names = history.collisions
    assert names["excitation:lower (superelastic)"][-1] > 1000
    assert names["excitation:lower"][-1] > 1000


def test_without_superelastic_collisions_the_electrons_cool() -> None:
    """The same run without the inverse loses energy to the excitations."""
    electrons = ParticleArrays.maxwellian(200_000, M_E, TEMPERATURE, seed=1)
    operator = _operator(_boltzmann_upper(TEMPERATURE), superelastic=False)
    collision_time = 1.0 / (
        DENSITY * 2.0e-19 * math.sqrt(2 * TEMPERATURE * 1.6e-19 / M_E)
    )
    dt = 0.02 * collision_time
    history = ZeroDReactor(operator, {"e": electrons}).run(dt, 1000, every=1000)
    assert history.mean_energy_ev["e"][-1] < 0.9 * 1.5 * TEMPERATURE


def test_maxwellian_rates_obey_milne() -> None:
    """K_s = K_x (g_l / g_u) exp(dE / T) for the tabulated inverse (Milne)."""
    forward = _excitation()
    inverse = forward.superelastic()
    for temperature in (0.5, 2.0, 10.0):
        k_x = rate_coefficient(forward.cross_section, temperature, M_E)
        k_s = rate_coefficient(inverse.cross_section, temperature, M_E)
        expected = k_x / RATIO * math.exp(GAIN / temperature)
        # the floor lowers the rate by about floor dE / (2 T)
        assert k_s == pytest.approx(expected, rel=2e-3 + SUPERELASTIC_FLOOR * GAIN)


def test_superelastic_rate_matches_the_frequencies() -> None:
    """The superelastic events of one step match the summed probabilities."""
    upper = 5.0e18
    operator = _operator(upper)
    electrons = ParticleArrays.maxwellian(400_000, M_E, TEMPERATURE, seed=2)
    process = operator.processes["e"][2]
    assert process.name == "excitation:lower (superelastic)"
    speed = xp.sqrt(xp.sum(electrons.velocities**2, axis=1))
    dt = 1.0e-11
    expected = float(xp.sum(operator.process_frequency("e", process, speed))) * dt
    result = operator.collide(
        "e", electrons.positions, electrons.velocities, electrons.weights, dt
    )
    count = result.diagnostics.counts[process.name]
    assert abs(count - expected) < 3.0 * math.sqrt(expected) + 2.0


@pytest.mark.parametrize("mass", [HEAVY, 39.948 * ATOMIC_MASS])
def test_each_event_gains_the_excitation_energy(mass: float) -> None:
    """A superelastic event raises the relative (centre-of-mass) energy by dE, exactly."""
    table = CrossSection(
        energy=[GAIN, 2.0 * GAIN, 100.0], sigma=[0.0, 2.0e-19, 2.0e-19], threshold=GAIN
    )
    excitation = CollisionProcess(
        "excitation", "lower", table, upper_state="upper", statistical_weight_ratio=3.0
    )
    operator = MonteCarloCollisions(
        {"e": M_E},
        [
            NeutralBackground("lower", 1.0, 0.0, mass),  # (almost) no excitations
            NeutralBackground("upper", DENSITY, 0.0, mass),
        ],
        {"e": [excitation]},
        seed=4,
    )
    rng = np.random.default_rng(0)
    velocities = rng.normal(size=(50_000, 3)) * 3.0e5
    result = operator.collide(
        "e", xp.zeros((50_000, 1)), xp.asarray(velocities), xp.ones(50_000), 5.0e-9
    )
    after = xp.to_numpy(result.velocities)
    (batch,) = result.deexcited["upper"]
    rows = np.flatnonzero(np.any(after != velocities, axis=1))
    assert len(rows) == len(batch.weights) > 1000
    # the targets are at rest: g = v, and g' = (v' - V)(m + M)/M
    total = M_E + mass
    reduced = M_E * mass / total
    centre = M_E * velocities[rows] / total
    g_after = (after[rows] - centre) * total / mass
    gained = (
        0.5
        * reduced
        * (np.sum(g_after**2, axis=1) - np.sum(velocities[rows] ** 2, axis=1))
        / ELEMENTARY_CHARGE
    )
    assert np.allclose(gained, GAIN, rtol=1e-12)


@pytest.mark.parametrize("temperature", [0.5, 2.0])
def test_sampled_rate_matches_the_maxwellian_rate_coefficient(temperature) -> None:
    """Events of a Maxwellian against N n_u K_s dt, K_s = K_x (g_l/g_u) exp(dE/T)."""
    upper = 1.0e20
    operator = MonteCarloCollisions(
        {"e": M_E},
        [
            NeutralBackground("lower", 1.0, 0.0, HEAVY),
            NeutralBackground("upper", upper, 0.0, HEAVY),
        ],
        {"e": [_excitation()]},
        seed=8,
    )
    inverse = operator.processes["e"][1]
    # the independent reference: Milne's relation from the forward rate
    k_x = rate_coefficient(_excitation().cross_section, temperature, M_E)
    k_s = k_x / RATIO * math.exp(GAIN / temperature)
    num, dt, events, expected = 200_000, 1.0e-10, 0, 0.0
    for seed in range(20):
        electrons = ParticleArrays.maxwellian(num, M_E, temperature, seed=seed)
        result = operator.collide(
            "e", electrons.positions, electrons.velocities, electrons.weights, dt
        )
        events += result.diagnostics.counts[inverse.name]
        # the null-collision method collides with P = 1 - exp(-nu_max dt) per step
        probability = result.diagnostics.collision_probability
        expected += num * upper * k_s * dt * probability / -math.log1p(-probability)
    assert events > 1500
    assert abs(events - expected) < 3.0 * math.sqrt(expected)


def test_event_reports_match_the_counts() -> None:
    """excited and deexcited hold one weight per event, at the event's position."""
    operator = _operator(DENSITY)
    electrons = ParticleArrays.maxwellian(100_000, M_E, 5.0, seed=3)
    electrons.positions[:] = np.linspace(0, 1, 100_000)[:, None]
    excited: dict[str, list[NewMarkers]] = {}
    deexcited: dict[str, list[NewMarkers]] = {}
    diagnostics = operator.collide_species(
        {"e": electrons}, 1.0e-10, excited=excited, deexcited=deexcited
    )
    counts = diagnostics["e"].counts
    assert sum(len(b.weights) for b in excited["upper"]) == counts["excitation:lower"]
    assert (
        sum(len(b.weights) for b in deexcited["upper"])
        == counts["excitation:lower (superelastic)"]
    )
    assert counts["excitation:lower"] > 0
    assert excited["upper"][0].positions.shape[1] == 1


def test_zero_upper_density_gives_no_events() -> None:
    operator = _operator(0.0)
    electrons = ParticleArrays.maxwellian(10_000, M_E, 5.0, seed=3)
    result = operator.collide(
        "e", electrons.positions, electrons.velocities, electrons.weights, 1.0e-9
    )
    assert result.diagnostics.counts["excitation:lower (superelastic)"] == 0
    assert result.deexcited == {}


def test_frequency_is_finite_at_zero_energy() -> None:
    operator = _operator(DENSITY)
    process = operator.processes["e"][2]
    frequency = xp.to_numpy(
        operator.process_frequency("e", process, xp.asarray([0.0, 1.0, 1.0e3]))
    )
    assert np.all(np.isfinite(frequency))
    assert frequency[0] == 0.0


def test_upper_state_cannot_be_the_background() -> None:
    with pytest.raises(ValueError, match="its own background 'lower'"):
        _excitation(upper_state="lower")


def test_boltzmann_uses_the_same_inverse() -> None:
    from plasmacoll.boltzmann import _sigma_superelastic

    forward = _excitation()
    inverse = forward.superelastic()
    energy = np.asarray([0.5, 1.0, 7.0])
    assert np.allclose(
        _sigma_superelastic(forward, energy),
        xp.to_numpy(inverse.cross_section(xp.asarray(energy))),
        rtol=1e-3,
    )


def test_unknown_upper_state_names_it() -> None:
    with pytest.raises(ValueError, match="'nowhere'.*backgrounds"):
        MonteCarloCollisions(
            {"e": M_E},
            [NeutralBackground("lower", DENSITY, 0.0, HEAVY)],
            {"e": [_excitation(upper_state="nowhere")]},
        )


@pytest.mark.parametrize("ratio", [0.0, -1.0, float("inf"), float("nan")])
def test_bad_statistical_weight_ratio_is_rejected(ratio: float) -> None:
    with pytest.raises(ValueError, match="statistical_weight_ratio"):
        _excitation(statistical_weight_ratio=ratio)


def test_superelastic_kind_needs_a_gain() -> None:
    with pytest.raises(ValueError, match="gain"):
        CollisionProcess("superelastic", "upper", CrossSection.constant(1e-20))
    process = CollisionProcess(
        "superelastic", "upper", CrossSection.constant(1e-20), energy_loss=2.0
    )
    assert process.loss == -2.0


def test_inverse_needs_an_excitation_with_a_state() -> None:
    with pytest.raises(ValueError, match="upper_state"):
        _excitation(upper_state=None).superelastic()
    zero = CollisionProcess(
        "excitation",
        "lower",
        CrossSection.constant(1e-20),
        upper_state="upper",
    )
    with pytest.raises(ValueError, match="positive energy loss"):
        zero.superelastic()
    with pytest.raises(ValueError, match="floor"):
        _excitation().superelastic(floor=1.5)


def test_explicit_energy_loss_sets_the_gain() -> None:
    inverse = _excitation(energy_loss=1.5).superelastic()
    assert inverse.loss == -1.5
    assert inverse.cross_section.energy[0] == pytest.approx(1.5 * SUPERELASTIC_FLOOR)


def test_excitations_with_a_state_skip_the_kernel() -> None:
    assert _operator(DENSITY).kernel_plan("e") is None
    assert _operator(DENSITY, superelastic=False).kernel_plan("e") is not None
