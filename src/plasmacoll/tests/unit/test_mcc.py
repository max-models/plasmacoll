"""Physics and bookkeeping of the null-collision Monte Carlo collision operator."""

from __future__ import annotations

import math
import warnings

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import (
    CollisionProcess,
    CrossSection,
    DensityProfile,
    MonteCarloCollisions,
    NeutralBackground,
    ParticleArrays,
    make_rng,
)
from plasmacoll.constants import ELEMENTARY_CHARGE

from ._helpers import (
    HEAVY,
    M_E,
    M_HE,
    M_P,
    beam,
    constant,
    energy_ev,
    operator,
    speed_for,
)


def _ones(num: int):
    return xp.ones(num)


def _origin(num: int):
    return xp.zeros((num, 1))


# --------------------------------------------------------------------- #
# Collision rates
# --------------------------------------------------------------------- #
def test_collision_probability_matches_the_frequency() -> None:
    """The fraction of markers that collide per step is 1 - exp(-nu dt)."""
    density, sigma, energy = 1.0e20, 1.0e-19, 10.0
    mcc = operator(
        [CollisionProcess("elastic", "gas", constant(sigma))],
        {"e": M_E},
        density=density,
        bound_safety=1.02,
    )
    num = 200_000
    speed = speed_for(energy, M_E)
    dt = 0.1 / (density * sigma * speed)

    result = mcc.collide("e", _origin(num), beam(num, energy, M_E), _ones(num), dt)

    nu = density * sigma * speed
    expected = 1.0 - math.exp(-nu * dt)
    collided = result.diagnostics.counts["elastic:gas"] / num
    tolerance = 5.0 * math.sqrt(expected * (1.0 - expected) / num)
    assert collided == pytest.approx(expected, abs=tolerance)
    assert result.diagnostics.bound_violations == 0
    diagnostics = result.diagnostics
    assert (
        diagnostics.candidates
        == diagnostics.null_collisions + diagnostics.real_collisions
    )


def test_null_collisions_reject_in_proportion_to_frequency() -> None:
    """With a two-level cross section, slow markers collide less often."""
    table = CrossSection(
        energy=[0.0, 5.0, 5.0 + 1e-9, 100.0], sigma=[1.0e-20, 1.0e-20, 4.0e-20, 4.0e-20]
    )
    density = 1.0e24
    mcc = operator(
        [CollisionProcess("elastic", "gas", table)], {"e": M_E}, density=density
    )
    num = 100_000
    slow_speed, fast_speed = speed_for(1.0, M_E), speed_for(16.0, M_E)
    velocities = xp.concatenate([beam(num, 1.0, M_E), beam(num, 16.0, M_E)])
    dt = 5.0e-12

    result = mcc.collide("e", _origin(2 * num), velocities, _ones(2 * num), dt)

    # Elastic collisions on an infinitely heavy target only rotate the
    # velocity, so the collided markers are the ones that left the x axis.
    initial = xp.concatenate([xp.full(num, slow_speed), xp.full(num, fast_speed)])
    rotated = xp.abs(result.velocities[:, 0] - initial) > 1e-6 * initial
    slow_rate = float(xp.mean(rotated[:num]))
    fast_rate = float(xp.mean(rotated[num:]))
    expected_slow = 1.0 - math.exp(-density * 1.0e-20 * slow_speed * dt)
    expected_fast = 1.0 - math.exp(-density * 4.0e-20 * fast_speed * dt)
    for rate, expected in ((slow_rate, expected_slow), (fast_rate, expected_fast)):
        tolerance = 5.0 * math.sqrt(expected * (1.0 - expected) / num)
        assert rate == pytest.approx(expected, abs=tolerance)


def _two_processes(use_kernel: bool, **options) -> MonteCarloCollisions:
    """Elastic and excitation, 3 to 1, on a cold gas at rest: known frequencies."""
    return MonteCarloCollisions(
        species_masses={"e": M_E},
        backgrounds=[NeutralBackground("gas", 1.0e20, 0.0, HEAVY)],
        processes={
            "e": [
                CollisionProcess("elastic", "gas", constant(3.0e-20)),
                CollisionProcess(
                    "excitation", "gas", constant(1.0e-20), energy_loss=0.01
                ),
            ]
        },
        seed=21,
        use_kernel=use_kernel,
        **options,
    )


@pytest.mark.parametrize("sampling", ["random", "stratified"])
@pytest.mark.parametrize("use_kernel", [True, False])
@pytest.mark.parametrize("fastest", [1.0, 10.0])
@pytest.mark.parametrize("bound", [0.1, 0.6, 2.0])
def test_every_marker_collides_at_its_own_rate(
    bound: float, fastest: float, use_kernel: bool, sampling: str
) -> None:
    """``1 - exp(-nu dt)`` per step in the shares ``nu_k / nu``, whatever sets the bound.

    One marker, 10 times faster than the others, raises ``nu_max`` for all of them.
    """
    num, steps, speed = 20_000, 10, 1.0e6
    mcc = _two_processes(use_kernel, sampling=sampling)
    assert (mcc.kernel_plan("e") is not None) and mcc._use_kernel == use_kernel
    velocities = xp.zeros((num, 3))
    velocities[:, 0] = speed
    velocities[num // 2, 0] = fastest * speed
    dt = bound / mcc.frequency_bound("e", fastest * speed)
    counts = np.zeros(2)
    for _ in range(steps):
        result = mcc.collide("e", _origin(num), velocities, _ones(num), dt)
        assert result.diagnostics.bound_violations == 0
        counts += list(result.diagnostics.counts.values())
    p = 1.0 - math.exp(-1.0e20 * 4.0e-20 * speed * dt)
    fast = 1.0 - math.exp(-1.0e20 * 4.0e-20 * fastest * speed * dt)
    expected = steps * ((num - 1) * p + fast)
    assert counts.sum() == pytest.approx(
        expected, abs=3.0 * math.sqrt(expected * (1.0 - p))
    )
    total = counts.sum()
    assert counts[0] == pytest.approx(
        0.75 * total, abs=3.0 * math.sqrt(total * 0.75 * 0.25)
    )


@pytest.mark.parametrize("scores", [(), ("excitation:gas",)])
def test_the_rate_follows_a_density_profile_at_a_large_step(scores) -> None:
    """With a profile and with a watched process: the probability of the local density."""
    profile = DensityProfile(axis=0, positions=[0.0, 1.0], factors=[0.0, 1.0])
    gas = NeutralBackground("gas", 1.0e20, 0.0, HEAVY, profile=profile)
    mcc = MonteCarloCollisions(
        species_masses={"e": M_E},
        backgrounds=[gas],
        processes=_two_processes(False).processes,
        seed=5,
        scores=scores,
    )
    num, speed = 200_000, 1.0e6
    positions = xp.asarray(np.repeat([0.0, 0.1, 1.0], num)[:, None])
    velocities = xp.zeros((3 * num, 3))
    velocities[:, 0] = speed
    dt = 1.5 / (1.0e20 * 4.0e-20 * speed)
    result = mcc.collide("e", positions, velocities, _ones(3 * num), dt)
    collided = xp.to_numpy(xp.any(result.velocities != velocities, axis=1))
    for fraction, factor in zip(
        collided.reshape(3, num).mean(axis=1), (0.0, 0.1, 1.0), strict=True
    ):
        p = 1.0 - math.exp(-1.5 * factor)
        assert fraction == pytest.approx(p, abs=4.0 * math.sqrt(p * (1 - p) / num))


@pytest.mark.parametrize("use_kernel", [True, False])
def test_the_probability_in_a_warm_gas_is_the_mean_over_the_partners(
    use_kernel,
) -> None:
    """The neutral is drawn once per step: the mean of ``1 - exp(-nu dt)``."""
    num, thermal, sigma = 200_000, 1.0e3, 1.0e-19
    temperature = M_HE * thermal**2 / ELEMENTARY_CHARGE  # eV
    mcc = MonteCarloCollisions(
        species_masses={"ion": M_HE},
        backgrounds=[NeutralBackground("gas", 1.0e20, temperature, M_HE)],
        processes={"ion": [CollisionProcess("elastic", "gas", constant(sigma))]},
        seed=4,
        use_kernel=use_kernel,
    )
    # markers at rest: the relative speed is that of the partner
    speeds = thermal * np.sqrt(np.random.default_rng(1).chisquare(3, 2_000_000))
    dt = 1.0 / (1.0e20 * sigma * speeds.mean())
    exponents = 1.0e20 * sigma * speeds * dt
    expected = -np.expm1(-exponents).mean()
    error = 5.0 * math.sqrt(expected * (1.0 - expected) / num)
    assert 1.0 - math.exp(-1.0) - expected > 3.0 * error  # not that of the mean speed
    result = mcc.collide("ion", _origin(num), xp.zeros((num, 3)), _ones(num), dt)
    assert result.diagnostics.real_collisions / num == pytest.approx(
        expected, abs=error
    )


@pytest.mark.parametrize("use_kernel", [True, False])
def test_a_huge_step_makes_one_collision_per_marker(use_kernel: bool) -> None:
    num = 1000
    mcc = _two_processes(use_kernel)
    velocities = beam(num, 10.0, M_E)
    with pytest.warns(RuntimeWarning, match="collision probability per step"):
        result = mcc.collide("e", _origin(num), velocities, _ones(num), dt=1.0e10)
    assert result.diagnostics.real_collisions == num
    assert min(result.diagnostics.counts.values()) > 0
    for dt in (math.inf, math.nan, -1.0e-9):
        with pytest.raises(
            ValueError, match="time step must be finite and not negative"
        ):
            mcc.collide("e", _origin(num), velocities, _ones(num), dt=dt)


@pytest.mark.parametrize("use_kernel", [True, False])
def test_a_marker_above_the_bound_always_collides(monkeypatch, use_kernel) -> None:
    """Every candidate, in the shares of the processes, and counted as a violation."""
    num, speed = 100_000, 1.0e6
    mcc = _two_processes(use_kernel)
    nu = 1.0e20 * 4.0e-20 * speed
    monkeypatch.setattr(mcc, "frequency_bound", lambda species, speeds: nu / 2.0)
    velocities = xp.zeros((num, 3))
    velocities[:, 0] = speed
    with pytest.warns(RuntimeWarning, match="frequency bound"):
        result = mcc.collide("e", _origin(num), velocities, _ones(num), 1.0 / nu)
    seen = result.diagnostics
    assert seen.null_collisions == 0
    assert seen.bound_violations == seen.candidates == seen.real_collisions
    assert seen.candidates == pytest.approx(num * (1.0 - math.exp(-0.5)), rel=0.02)
    assert seen.counts["elastic:gas"] == pytest.approx(0.75 * seen.candidates, rel=0.02)


def test_frequency_bound_covers_all_speeds() -> None:
    """nu_max bounds the total frequency, including beyond the table end."""
    table = CrossSection(
        energy=[0.0, 2.0, 3.0, 50.0], sigma=[1.0e-20, 8.0e-20, 1.0e-20, 3.0e-20]
    )
    mcc = operator(
        [CollisionProcess("excitation", "gas", table.with_threshold(1.0))], {"e": M_E}
    )
    speeds = xp.asarray(np.geomspace(1.0, 2.0 * speed_for(50.0, M_E), 10_000))
    frequencies = mcc.total_frequency("e", speeds)
    bound = mcc.frequency_bound("e", float(speeds[-1]))
    assert float(xp.max(frequencies)) <= bound * (1.0 + 1e-12)
    assert mcc.frequency_bound("e", 0.0) == 0.0
    assert mcc.frequency_bound("no such species", 1.0e6) == 0.0


def test_collision_frequency_follows_the_density_profile() -> None:
    """Markers collide in proportion to the local density; none where it is 0."""
    profile = DensityProfile(axis=0, positions=[0.0, 1.0, 2.0], factors=[0.0, 0.5, 1.0])
    mcc = MonteCarloCollisions(
        species_masses={"H+": M_P},
        backgrounds=[NeutralBackground("H2", 1.0e20, 0.0, 2 * M_P, profile=profile)],
        processes={
            "H+": [CollisionProcess("charge_transfer", "H2", constant(1.0e-19))]
        },
        seed=3,
    )
    num = 300_000
    positions = xp.zeros((num, 1))
    positions[num // 3 : 2 * num // 3, 0] = 1.0  # factor 0.5
    positions[2 * num // 3 :, 0] = 2.0  # factor 1
    velocities = xp.zeros((num, 3))
    velocities[:, 0] = 1.0e4  # cold neutrals: relative speed 1e4 m/s
    # nu = 1e20 * 1e-19 * 1e4 = 1e5 /s at factor 1; dt gives P ~ 5 %
    result = mcc.collide("H+", positions, velocities, _ones(num), dt=5.0e-7)
    removed = xp.to_numpy(result.removed)
    thirds = np.array_split(removed, 3)
    expected = (1.0 - math.exp(-1.02e5 * 5.0e-7)) / 1.02
    assert thirds[0].sum() == 0
    assert thirds[2].mean() == pytest.approx(expected, rel=0.05)
    assert thirds[1].mean() == pytest.approx(0.5 * expected, rel=0.08)


# --------------------------------------------------------------------- #
# Kinematics
# --------------------------------------------------------------------- #
def test_elastic_scattering_on_heavy_target_is_isotropic_and_elastic() -> None:
    mcc = operator([CollisionProcess("elastic", "gas", constant(1.0e-18))], {"e": M_E})
    num = 50_000
    result = mcc.collide("e", _origin(num), beam(num, 10.0, M_E), _ones(num), dt=1.0)

    assert result.diagnostics.counts["elastic:gas"] == num
    speed = xp.sqrt(xp.sum(result.velocities**2, axis=1))
    assert bool(xp.allclose(speed, speed_for(10.0, M_E), rtol=1e-6))
    mean_direction = xp.mean(result.velocities / speed[:, None], axis=0)
    assert float(xp.max(xp.abs(mean_direction))) < 5.0 / math.sqrt(num)


def test_elastic_scattering_keeps_a_thermal_distribution_thermal() -> None:
    """Equal-mass ions at the gas temperature stay there (detailed balance)."""
    temperature = 0.025
    mcc = operator(
        [CollisionProcess("elastic", "gas", constant(1.0e-18))],
        {"ion": M_HE},
        neutral_mass=M_HE,
        temperature=temperature,
        incident="ion",
    )
    ions = ParticleArrays.maxwellian(200_000, M_HE, temperature, seed=0)
    before = float(xp.mean(energy_ev(ions.velocities, M_HE)))
    result = mcc.collide("ion", ions.positions, ions.velocities, ions.weights, dt=1.0)
    after = float(xp.mean(energy_ev(result.velocities, M_HE)))
    assert after == pytest.approx(before, rel=0.01)


def test_cold_ions_thermalize_to_the_background_temperature() -> None:
    """Repeated equal-mass elastic collisions relax cold ions to the gas temperature."""
    temperature = 0.025
    mcc = operator(
        [CollisionProcess("elastic", "gas", constant(1.0e-18))],
        {"ion": M_HE},
        neutral_mass=M_HE,
        temperature=temperature,
        incident="ion",
    )
    num = 100_000
    velocities = xp.zeros((num, 3))
    temperatures = []
    for _ in range(100):
        velocities = mcc.collide(
            "ion", _origin(num), velocities, _ones(num), dt=1.0
        ).velocities
        mean_square = float(xp.mean(xp.sum(velocities**2, axis=1)))
        temperatures.append(M_HE * mean_square / (3.0 * ELEMENTARY_CHARGE))
    assert temperatures[0] < temperature
    assert temperatures[-1] == pytest.approx(temperature, rel=0.02)
    assert max(temperatures[-10:]) == pytest.approx(temperature, rel=0.03)


def test_excitation_removes_exactly_the_threshold_energy() -> None:
    threshold = 19.82
    mcc = operator(
        [CollisionProcess("excitation", "gas", constant(1.0e-18, threshold=threshold))],
        {"e": M_E},
    )
    num = 1000
    result = mcc.collide("e", _origin(num), beam(num, 30.0, M_E), _ones(num), dt=1.0)
    assert bool(xp.allclose(energy_ev(result.velocities, M_E), 30.0 - threshold))


def test_excitation_is_impossible_below_threshold() -> None:
    mcc = operator(
        [CollisionProcess("excitation", "gas", constant(1.0e-18, threshold=20.0))],
        {"e": M_E},
    )
    num = 1000
    velocities = beam(num, 19.0, M_E)
    result = mcc.collide("e", _origin(num), velocities, _ones(num), dt=1.0)
    assert result.diagnostics.real_collisions == 0
    assert bool(xp.allclose(result.velocities, velocities))


def test_processes_out_of_reach_are_counted_as_zero() -> None:
    mcc = operator(
        [
            CollisionProcess("elastic", "gas", constant(1.0e-18)),
            CollisionProcess("excitation", "gas", constant(1.0e-18, threshold=50.0)),
        ],
        {"e": M_E},
    )
    result = mcc.collide("e", _origin(100), beam(100, 10.0, M_E), _ones(100), dt=1.0)
    assert result.diagnostics.counts == {"elastic:gas": 100, "excitation:gas": 0}


def test_ionization_shares_residual_energy_and_creates_pair() -> None:
    threshold = 24.59
    mcc = operator(
        [
            CollisionProcess(
                "ionization",
                "gas",
                constant(1.0e-18, threshold=threshold),
                products={"electron": "e", "ion": "ion"},
            )
        ],
        {"e": M_E, "ion": M_HE},
    )
    num = 500
    positions = xp.linspace(0.0, 1.0, num)[:, None]
    weights = xp.full(num, 7.0)
    result = mcc.collide("e", positions, beam(num, 100.0, M_E), weights, dt=1.0)

    residual = 100.0 - threshold
    assert bool(xp.allclose(energy_ev(result.velocities, M_E), residual / 2.0))
    (secondary,) = result.created["e"]
    (ion,) = result.created["ion"]
    assert bool(xp.allclose(energy_ev(secondary.velocities, M_E), residual / 2.0))
    assert bool(xp.allclose(ion.velocities, 0.0))
    assert bool(xp.allclose(secondary.positions, positions))
    assert bool(xp.allclose(ion.positions, positions))
    assert bool(xp.allclose(secondary.weights, 7.0))
    assert bool(xp.allclose(ion.weights, 7.0))
    assert not bool(xp.any(result.removed))


def test_uniform_energy_sharing_conserves_residual_energy() -> None:
    mcc = operator(
        [
            CollisionProcess(
                "ionization",
                "gas",
                constant(1.0e-18, threshold=10.0),
                products={"electron": "e", "ion": "ion"},
                energy_sharing="uniform",
            )
        ],
        {"e": M_E, "ion": M_HE},
    )
    num = 500
    result = mcc.collide("e", _origin(num), beam(num, 50.0, M_E), _ones(num), dt=1.0)
    secondary = result.created["e"][0].velocities
    total = energy_ev(result.velocities, M_E) + energy_ev(secondary, M_E)
    assert bool(xp.allclose(total, 40.0))
    assert float(xp.std(energy_ev(secondary, M_E))) > 1.0


def test_backscatter_gives_ion_the_neutral_velocity() -> None:
    mcc = operator(
        [CollisionProcess("backscatter", "gas", constant(1.0e-18))],
        {"ion": M_HE},
        neutral_mass=M_HE,
        incident="ion",
    )
    num = 100
    result = mcc.collide("ion", _origin(num), beam(num, 50.0, M_HE), _ones(num), dt=1.0)
    assert bool(xp.allclose(result.velocities, 0.0, atol=1e-9))


def test_attachment_turns_electrons_into_negative_ions() -> None:
    mcc = operator(
        [
            CollisionProcess(
                "attachment", "gas", constant(1.0e-18), products={"negative_ion": "H-"}
            )
        ],
        {"e": M_E, "H-": M_P},
    )
    num = 100
    result = mcc.collide("e", _origin(num), beam(num, 5.0, M_E), _ones(num), dt=1.0)
    assert bool(xp.all(result.removed))
    assert result.created["H-"][0].velocities.shape == (num, 3)


def test_detachment_removes_negative_ion_and_emits_electron() -> None:
    """Detachment emits an electron with the residual centre-of-mass energy."""
    threshold = 0.75
    mcc = operator(
        [
            CollisionProcess(
                "detachment",
                "gas",
                constant(1.0e-18, threshold=threshold),
                products={"electron": "e"},
            )
        ],
        {"H-": M_P, "e": M_E},
        neutral_mass=M_P,
        incident="H-",
    )
    num = 100
    velocities = beam(num, 10.0, M_P)
    result = mcc.collide("H-", _origin(num), velocities, _ones(num), dt=1.0)

    assert bool(xp.all(result.removed))
    electrons = result.created["e"][0].velocities
    center_of_mass = velocities / 2.0
    residual = 10.0 / 2.0 - threshold  # centre-of-mass energy of equal masses
    assert bool(xp.allclose(energy_ev(electrons - center_of_mass, M_E), residual))


def test_charge_transfer_removes_the_incident_and_creates_the_ion() -> None:
    """H+ + H2 -> H + H2+: the proton goes, H2+ appears with the molecule's velocity."""
    mcc = MonteCarloCollisions(
        species_masses={"H+": M_P, "H2+": 2 * M_P},
        backgrounds=[NeutralBackground("H2", 1.0e22, 0.0, 2 * M_P)],
        processes={
            "H+": [
                CollisionProcess(
                    "charge_transfer",
                    "H2",
                    constant(1.0e-17),
                    "cx_h2",
                    products={"ion": "H2+"},
                )
            ]
        },
        seed=1,
    )
    num = 1000
    velocities = xp.zeros((num, 3))
    velocities[:, 2] = 3.0e4
    result = mcc.collide("H+", _origin(num), velocities, xp.full(num, 7.0), dt=1.0e-9)
    num_removed = int(xp.count_nonzero(result.removed))
    # nu dt = 1e22 * 1e-17 * 3e4 * 1e-9 = 3: 95 % collide
    assert num_removed == result.diagnostics.counts["cx_h2"]
    assert 0.92 * num < num_removed < 0.98 * num
    (ion,) = result.created["H2+"]
    assert ion.velocities.shape == (num_removed, 3)
    assert bool(xp.all(ion.velocities == 0.0))  # a cold molecule is at rest
    assert bool(xp.all(ion.weights == 7.0))
    survivors = result.velocities[~result.removed, 2]
    assert float(xp.max(xp.abs(survivors - 3.0e4))) == 0.0


def test_charge_transfer_without_ion_species_just_removes() -> None:
    mcc = MonteCarloCollisions(
        species_masses={"H+": M_P},
        backgrounds=[NeutralBackground("H2", 1.0e22, 0.0, 2 * M_P)],
        processes={
            "H+": [CollisionProcess("charge_transfer", "H2", constant(1e-17), "cx")]
        },
        seed=1,
    )
    velocities = xp.zeros((10, 3))
    velocities[:, 0] = 1.0e4
    result = mcc.collide("H+", _origin(10), velocities, _ones(10), 1e-3)
    assert int(xp.count_nonzero(result.removed)) == result.diagnostics.counts["cx"] > 0
    assert result.created == {}


def test_batched_processes_attribute_the_correct_background(monkeypatch) -> None:
    """A marker colliding on background B must not use background A's neutral.

    Candidate selection batches every process's relative velocity into one
    array indexed by background; a wrong index would swap which neutral a
    marker collides against. ``backscatter`` is deterministic, so the outcome
    pins down exactly which neutral velocity was used.
    """
    calls: list[str] = []

    def fake_sample_velocities(self, rng, num, positions=None):
        del rng, positions
        calls.append(self.name)
        return xp.full((num, 3), 100.0 if self.name == "A" else -100.0)

    monkeypatch.setattr(NeutralBackground, "sample_velocities", fake_sample_velocities)
    mcc = MonteCarloCollisions(
        species_masses={"ion": M_HE},
        backgrounds=[
            NeutralBackground(name="A", density=1.0e20, temperature=0.0, mass=M_HE),
            NeutralBackground(name="B", density=1.0e20, temperature=0.0, mass=M_HE),
        ],
        processes={
            "ion": [
                CollisionProcess("backscatter", "A", constant(1.0e-18), name="on_A"),
                CollisionProcess("backscatter", "B", constant(1.0e-18), name="on_B"),
            ],
        },
        seed=7,
        use_kernel=False,  # the kernel samples the neutrals itself
    )
    num = 4000
    initial = beam(num, 50.0, M_HE)
    result = mcc.collide("ion", _origin(num), initial, _ones(num), dt=1.0)

    assert result.diagnostics.bound_violations == 0
    assert set(calls) == {"A", "B"}
    counts = result.diagnostics.counts
    assert counts["on_A"] > 0
    assert counts["on_B"] > 0
    collided = ~xp.isclose(result.velocities[:, 0], initial[0, 0])
    on_a = xp.all(xp.isclose(result.velocities, 100.0), axis=1)
    on_b = xp.all(xp.isclose(result.velocities, -100.0), axis=1)
    assert int(xp.count_nonzero(on_a)) == counts["on_A"]
    assert int(xp.count_nonzero(on_b)) == counts["on_B"]
    assert bool(xp.all(on_a | on_b | ~collided))


def test_kernel_attributes_the_correct_background() -> None:
    """The compiled step draws each process's neutral from its own background.

    Cold backgrounds drifting in opposite directions: a ``backscatter`` with an
    equal mass leaves the marker with the velocity of the neutral it hit.
    """
    mcc = MonteCarloCollisions(
        species_masses={"ion": M_HE},
        backgrounds=[
            NeutralBackground("A", 1.0e20, 0.0, M_HE, drift=(100.0, 100.0, 100.0)),
            NeutralBackground("B", 1.0e20, 0.0, M_HE, drift=(-100.0, -100.0, -100.0)),
        ],
        processes={
            "ion": [
                CollisionProcess("backscatter", "A", constant(1.0e-18), name="on_A"),
                CollisionProcess("backscatter", "B", constant(1.0e-18), name="on_B"),
            ],
        },
        seed=7,
    )
    assert mcc.kernel_plan("ion") is not None
    num = 4000
    initial = beam(num, 50.0, M_HE)
    result = mcc.collide("ion", _origin(num), initial, _ones(num), dt=1.0)

    counts = result.diagnostics.counts
    assert result.diagnostics.bound_violations == 0
    assert counts["on_A"] > 0
    assert counts["on_B"] > 0
    on_a = xp.all(xp.isclose(result.velocities, 100.0), axis=1)
    on_b = xp.all(xp.isclose(result.velocities, -100.0), axis=1)
    assert int(xp.count_nonzero(on_a)) == counts["on_A"]
    assert int(xp.count_nonzero(on_b)) == counts["on_B"]


@pytest.mark.parametrize("species", ["e", "ion"])
def test_kernel_matches_the_array_operations(species: str) -> None:
    """The compiled step and the array operations agree in distribution.

    Helium-like processes (elastic, two excitations, ionization for the
    electrons; isotropic and backscatter for the ions): the counts per process,
    the products and the energy change of many steps agree within their noise,
    and the reported energy change is the change of the stored markers.
    """
    elastic = CrossSection([0.0, 10.0, 100.0], [6.0e-20, 4.0e-20, 1.0e-20])
    processes = {
        "e": [
            CollisionProcess("elastic", "He", elastic, name="elastic"),
            CollisionProcess(
                "excitation", "He", CrossSection([20.0, 100.0], [1.0e-21, 2.0e-21], 20.0),
                energy_loss=20.0, name="excitation",
            ),
            CollisionProcess(
                "ionization", "He", CrossSection([24.6, 100.0], [0.0, 3.0e-21], 24.6),
                energy_loss=24.6, products={"electron": "e", "ion": "ion"},
                energy_sharing="uniform", scattering="vahedi_surendra", name="ionization",
            ),
        ],
        "ion": [
            CollisionProcess("elastic", "He", elastic, name="isotropic"),
            CollisionProcess("backscatter", "He", elastic, name="backscatter"),
        ],
    }  # fmt: skip
    masses = {"e": M_E, "ion": M_HE}
    temperature = {"e": 20.0, "ion": 0.5}[species]
    totals = {}
    for use_kernel in (False, True):
        mcc = MonteCarloCollisions(
            species_masses=masses,
            backgrounds=[NeutralBackground("He", 1.0e21, 0.025, M_HE)],
            processes={species: processes[species]},
            seed=3,
            use_kernel=use_kernel,
        )
        assert (mcc.kernel_plan(species) is not None) is True
        rng = np.random.default_rng(0)
        num = 4000
        counts: dict[str, int] = {}
        energy = 0.0
        products = 0
        for _ in range(40):
            velocities = xp.asarray(
                rng.standard_normal((num, 3))
                * math.sqrt(temperature * ELEMENTARY_CHARGE / masses[species])
            )
            weights = xp.ones(num)
            before = 0.5 * masses[species] * float(xp.sum(velocities**2))
            result = mcc.collide(species, _origin(num), velocities, weights, dt=2.0e-10)
            after = 0.5 * masses[species] * float(xp.sum(result.velocities**2))
            made = sum(
                0.5 * masses[name] * float(xp.sum(batch.velocities**2))
                for name, batches in result.created.items()
                for batch in batches
            )
            assert result.diagnostics.energy_change == pytest.approx(
                after - before + made, rel=1e-9, abs=1e-30
            )
            for name, count in result.diagnostics.counts.items():
                counts[name] = counts.get(name, 0) + count
            energy += float(xp.to_numpy(result.diagnostics.energy_change))
            products += sum(
                int(batch.weights.shape[0])
                for batches in result.created.values()
                for batch in batches
            )
        totals[use_kernel] = (counts, energy, products)
    for name, count in totals[False][0].items():
        other = totals[True][0][name]
        assert abs(count - other) <= 5.0 * math.sqrt(count + other) + 5, name
    if species == "e":
        assert totals[True][2] == totals[True][0]["ionization"] * 2
    energy_python, energy_kernel = totals[False][1], totals[True][1]
    assert energy_kernel == pytest.approx(energy_python, rel=0.15)


# --------------------------------------------------------------------- #
# Reproducibility, arguments and bookkeeping
# --------------------------------------------------------------------- #
def _two_process_operator(seed: int = 0, rank: int = 0) -> MonteCarloCollisions:
    return MonteCarloCollisions(
        species_masses={"e": M_E},
        backgrounds=[NeutralBackground("gas", 1.0e20, 0.025, M_HE)],
        processes={
            "e": [
                CollisionProcess("elastic", "gas", constant(1.0e-19), name="el"),
                CollisionProcess(
                    "excitation", "gas", constant(0.5e-19, threshold=5.0), name="exc"
                ),
            ]
        },
        seed=seed,
        rank=rank,
    )


def test_same_seed_and_rank_give_the_same_collisions() -> None:
    num = 5000
    velocities = xp.asarray(np.random.default_rng(3).normal(0.0, 2.0e6, (num, 3)))
    first = _two_process_operator(7).collide(
        "e", _origin(num), velocities, _ones(num), 1e-9
    )
    second = _two_process_operator(7).collide(
        "e", _origin(num), velocities, _ones(num), 1e-9
    )
    other_rank = _two_process_operator(7, rank=1).collide(
        "e", _origin(num), velocities, _ones(num), 1e-9
    )
    assert first.diagnostics.counts == second.diagnostics.counts
    assert bool(xp.array_equal(first.velocities, second.velocities))
    assert not bool(xp.allclose(first.velocities, other_rank.velocities))


def test_make_rng_streams_differ_by_rank() -> None:
    assert float(make_rng(1, 0).random()) == float(make_rng(1, 0).random())
    assert float(make_rng(1, 0).random()) != float(make_rng(1, 1).random())


class _NonNumpyGenerator:
    """A generator that is not a ``numpy.random.Generator``, like CuPy's."""

    def __init__(self, seed: int) -> None:
        self._rng = make_rng(seed)

    def random(self, size):
        return self._rng.random(size)

    def standard_normal(self, size):
        return self._rng.standard_normal(size)


def test_generators_without_binomial_draw_one_number_per_marker() -> None:
    """The per-marker candidate draw (CuPy's path) gives the same rate."""
    density, sigma, energy = 1.0e20, 1.0e-19, 10.0
    speed = speed_for(energy, M_E)
    dt = 0.1 / (density * sigma * speed)
    mcc = MonteCarloCollisions(
        species_masses={"e": M_E},
        backgrounds=[NeutralBackground("gas", density, 0.0, HEAVY)],
        processes={"e": [CollisionProcess("elastic", "gas", constant(sigma))]},
        rng=_NonNumpyGenerator(5),
        bound_safety=1.0,
    )
    num = 200_000
    alive = xp.ones(num, dtype=bool)
    alive[: num // 2] = False
    result = mcc.collide(
        "e", _origin(num), beam(num, energy, M_E), _ones(num), dt, alive=alive
    )
    expected = (1.0 - math.exp(-0.1)) * num / 2
    assert result.diagnostics.counts["elastic:gas"] == pytest.approx(expected, rel=0.03)
    assert bool(xp.all(result.velocities[: num // 2, 0] == speed))


def test_only_alive_markers_collide() -> None:
    mcc = operator([CollisionProcess("elastic", "gas", constant(1.0e-18))], {"e": M_E})
    num = 1000
    velocities = beam(num, 10.0, M_E)
    alive = xp.zeros(num, dtype=bool)
    alive[::2] = True
    result = mcc.collide("e", _origin(num), velocities, _ones(num), dt=1.0, alive=alive)
    assert result.diagnostics.counts["elastic:gas"] == num // 2
    assert bool(xp.allclose(result.velocities[1::2], velocities[1::2]))


def test_in_place_updates_the_given_velocities() -> None:
    mcc = operator([CollisionProcess("elastic", "gas", constant(1.0e-18))], {"e": M_E})
    velocities = beam(100, 10.0, M_E)
    copy = mcc.collide("e", _origin(100), velocities, _ones(100), dt=1.0)
    assert copy.velocities is not velocities
    assert bool(xp.all(velocities[:, 1] == 0.0))
    in_place = mcc.collide(
        "e", _origin(100), velocities, _ones(100), dt=1.0, in_place=True
    )
    assert in_place.velocities is velocities
    assert not bool(xp.all(velocities[:, 1] == 0.0))


@pytest.mark.parametrize(
    ("species", "num", "dt", "density"),
    [
        ("e", 0, 1.0, 1e20),
        ("e", 10, 0.0, 1e20),
        ("other", 10, 1.0, 1e20),
        ("e", 10, 1.0, 0.0),
    ],
)
def test_nothing_happens_without_markers_time_processes_or_gas(
    species: str, num: int, dt: float, density: float
) -> None:
    mcc = operator(
        [CollisionProcess("elastic", "gas", constant(1.0e-18))],
        {"e": M_E, "other": M_E},
        density=density,
    )
    velocities = beam(num, 10.0, M_E)
    result = mcc.collide(species, _origin(num), velocities, _ones(num), dt)
    assert result.diagnostics.candidates == 0
    assert bool(xp.array_equal(result.velocities, velocities))
    assert not bool(xp.any(result.removed))


def test_tiny_probability_can_leave_no_candidates() -> None:
    mcc = operator([CollisionProcess("elastic", "gas", constant(1.0e-18))], {"e": M_E})
    result = mcc.collide("e", _origin(10), beam(10, 10.0, M_E), _ones(10), dt=1.0e-30)
    assert result.diagnostics.candidates == 0
    # not rounded to zero: nu dt = 1e20 * 1e-18 * v * dt
    expected = 1.0e2 * speed_for(10.0, M_E) * 1.0e-30
    assert expected < 1.0e-20
    assert result.diagnostics.collision_probability == pytest.approx(expected, abs=0.0)


def test_collisions_need_three_velocity_components() -> None:
    mcc = operator([CollisionProcess("elastic", "gas", constant(1.0e-18))], {"e": M_E})
    with pytest.raises(ValueError, match="three velocity components"):
        mcc.collide("e", _origin(4), xp.ones((4, 1)), _ones(4), dt=1.0)


def test_exceeding_the_frequency_bound_warns_once(monkeypatch) -> None:
    mcc = operator([CollisionProcess("elastic", "gas", constant(1.0e-18))], {"e": M_E})
    monkeypatch.setattr(mcc, "frequency_bound", lambda species, speed: 1.0e3)
    velocities = beam(1000, 10.0, M_E)
    with pytest.warns(RuntimeWarning, match="frequency bound"):
        result = mcc.collide("e", _origin(1000), velocities, _ones(1000), dt=1.0)
    assert result.diagnostics.bound_violations > 0
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        again = mcc.collide("e", _origin(1000), velocities, _ones(1000), dt=1.0)
    assert again.diagnostics.bound_violations > 0
    assert record == []


def test_operator_validates_its_definition() -> None:
    gas = [NeutralBackground("gas", 1.0e20, 0.025, M_HE)]
    elastic = CollisionProcess("elastic", "gas", constant(1.0e-19))
    with pytest.raises(KeyError, match="colliding species"):
        MonteCarloCollisions({}, gas, {"e": [elastic]})
    with pytest.raises(KeyError, match="unknown background"):
        MonteCarloCollisions(
            {"e": M_E}, gas, {"e": [CollisionProcess("elastic", "Ar", constant(1))]}
        )
    ionization = CollisionProcess(
        "ionization",
        "gas",
        constant(1e-20, 10.0),
        products={"electron": "e", "ion": "He+"},
    )
    with pytest.raises(KeyError, match="product"):
        MonteCarloCollisions({"e": M_E}, gas, {"e": [ionization]})
    with pytest.raises(ValueError, match="unique"):
        MonteCarloCollisions({"e": M_E}, gas, {"e": [elastic, elastic]})
    with pytest.raises(ValueError, match="> 0"):
        MonteCarloCollisions({"e": 0.0}, gas, {"e": [elastic]})
    with pytest.raises(ValueError, match="bound_safety"):
        MonteCarloCollisions({"e": M_E}, gas, {"e": [elastic]}, bound_safety=0.5)


def test_operator_properties() -> None:
    mcc = _two_process_operator()
    assert list(mcc.processes) == ["e"]
    assert [p.name for p in mcc.processes["e"]] == ["el", "exc"]
    assert list(mcc.backgrounds) == ["gas"]
    assert mcc.species_masses == {"e": M_E}
    assert mcc.rng is not None
    empty = MonteCarloCollisions({"e": M_E}, [], {"e": []})
    assert empty.frequency_bound("e", 1.0e6) == 0.0


# --------------------------------------------------------------------- #
# Marker sets
# --------------------------------------------------------------------- #
def test_collide_species_adds_products_and_removes_consumed_markers() -> None:
    electrons = ParticleArrays(
        xp.full((200, 1), 0.5), beam(200, 100.0, M_E), xp.full(200, 3.0)
    )
    ions = ParticleArrays.empty()
    mcc = MonteCarloCollisions(
        species_masses={"e": M_E, "He+": M_HE},
        backgrounds=[NeutralBackground("He", 1.0e20, 0.025, M_HE)],
        processes={
            "e": [
                CollisionProcess(
                    "ionization",
                    "He",
                    constant(1.0e-18, threshold=24.59),
                    products={"electron": "e", "ion": "He+"},
                    energy_frame="lab",
                )
            ]
        },
        seed=3,
        bound_safety=1.0,
    )
    diagnostics = mcc.collide_species({"e": electrons, "He+": ions}, dt=1.0)
    assert diagnostics["e"].counts["ionization:He"] == 200
    assert len(electrons) == 400
    assert len(ions) == 200
    assert bool(xp.allclose(ions.weights, 3.0))
    assert bool(xp.allclose(ions.positions, 0.5))


def test_collide_species_removes_attached_electrons() -> None:
    electrons = ParticleArrays(xp.zeros((50, 1)), beam(50, 2.0, M_E), xp.ones(50))
    negative_ions = ParticleArrays.empty()
    mcc = MonteCarloCollisions(
        species_masses={"e": M_E, "H-": M_P},
        backgrounds=[NeutralBackground("H2", 1.0e20, 0.0, 2 * M_P)],
        processes={
            "e": [
                CollisionProcess(
                    "attachment",
                    "H2",
                    constant(1.0e-18),
                    products={"negative_ion": "H-"},
                )
            ]
        },
        seed=0,
        bound_safety=1.0,
    )
    mcc.collide_species(
        {"e": electrons, "H-": negative_ions, "unused": electrons}, dt=1.0
    )
    assert len(electrons) == 0
    assert len(negative_ions) == 50
    assert mcc.collide_species({"H-": negative_ions}, dt=1.0) == {}


def test_collide_species_needs_the_product_species() -> None:
    electrons = ParticleArrays(xp.zeros((50, 1)), beam(50, 2.0, M_E), xp.ones(50))
    mcc = MonteCarloCollisions(
        species_masses={"e": M_E, "H-": M_P},
        backgrounds=[NeutralBackground("H2", 1.0e20, 0.0, 2 * M_P)],
        processes={
            "e": [
                CollisionProcess(
                    "attachment",
                    "H2",
                    constant(1.0e-18),
                    products={"negative_ion": "H-"},
                )
            ]
        },
        seed=0,
    )
    with pytest.raises(KeyError, match="H-"):
        mcc.collide_species({"e": electrons}, dt=1.0)


def test_collide_species_respects_an_alive_mask() -> None:
    class Markers(ParticleArrays):
        @property
        def alive(self):
            mask = xp.zeros(len(self), dtype=bool)
            mask[:10] = True
            return mask

    electrons = Markers(xp.zeros((100, 1)), beam(100, 10.0, M_E), xp.ones(100))
    mcc = operator([CollisionProcess("elastic", "gas", constant(1.0e-18))], {"e": M_E})
    diagnostics = mcc.collide_species({"e": electrons}, dt=1.0)
    assert diagnostics["e"].counts["elastic:gas"] == 10


def test_ionization_reports_the_consumed_neutrals() -> None:
    mcc = operator(
        [
            CollisionProcess(
                "ionization",
                "gas",
                constant(1.0e-18, threshold=24.59),
                products={"electron": "e", "ion": "ion"},
            )
        ],
        {"e": M_E, "ion": M_HE},
    )
    num = 200
    positions = xp.linspace(0.0, 1.0, num)[:, None]
    weights = xp.full(num, 3.0)
    result = mcc.collide("e", positions, beam(num, 100.0, M_E), weights, dt=1.0)

    (batch,) = result.consumed["gas"]
    (ion,) = result.created["ion"]
    assert bool(xp.allclose(batch.positions, ion.positions))
    assert bool(xp.allclose(batch.weights, ion.weights))
    assert bool(xp.allclose(batch.velocities, ion.velocities))
    assert float(xp.sum(batch.weights)) == pytest.approx(3.0 * num)


def test_charge_transfer_and_elastic_consume_no_neutrals() -> None:
    mcc = operator(
        [
            CollisionProcess(
                "charge_transfer", "gas", constant(1.0e-18), products={"ion": "ion"}
            ),
            CollisionProcess("elastic", "gas", constant(1.0e-18)),
        ],
        {"ion": M_HE},
        incident="ion",
    )
    num = 100
    result = mcc.collide("ion", _origin(num), beam(num, 10.0, M_HE), _ones(num), dt=1.0)
    assert result.diagnostics.real_collisions == num
    assert result.consumed == {}


def test_collide_species_collects_the_consumed_neutrals_per_background() -> None:
    mcc = MonteCarloCollisions(
        species_masses={"e": M_E, "ion": M_HE, "neg": M_HE},
        backgrounds=[
            NeutralBackground("gas", 1.0e20, 0.0, HEAVY),
            NeutralBackground("other", 1.0e20, 0.0, HEAVY),
        ],
        processes={
            "e": [
                CollisionProcess(
                    "ionization",
                    "gas",
                    constant(1.0e-18, threshold=24.59),
                    products={"electron": "e", "ion": "ion"},
                ),
                CollisionProcess(
                    "attachment",
                    "other",
                    constant(1.0e-18),
                    products={"negative_ion": "neg"},
                ),
            ]
        },
        seed=3,
        bound_safety=1.0,
    )
    num = 60
    sets = {
        "e": ParticleArrays(
            positions=xp.zeros((num, 1)),
            velocities=beam(num, 100.0, M_E),
            weights=xp.full(num, 2.0),
        ),
        "ion": ParticleArrays.empty(1),
        "neg": ParticleArrays.empty(1),
    }
    consumed: dict = {}
    mcc.collide_species(sets, dt=1.0, consumed=consumed)
    taken = {
        name: float(sum(float(xp.sum(b.weights)) for b in batches))
        for name, batches in consumed.items()
    }
    assert set(taken) <= {"gas", "other"}
    assert sum(taken.values()) == pytest.approx(2.0 * num)
    assert taken.get("gas", 0.0) == pytest.approx(2.0 * sets["ion"].weights.size)
    assert taken.get("other", 0.0) == pytest.approx(2.0 * sets["neg"].weights.size)


def test_collide_species_collects_untracked_products() -> None:
    # test electrons: the ions are recorded where they were born, not simulated
    electrons = ParticleArrays(
        xp.full((200, 1), 0.5), beam(200, 100.0, M_E), xp.full(200, 3.0)
    )
    mcc = MonteCarloCollisions(
        species_masses={"e": M_E, "He+": M_HE},
        backgrounds=[NeutralBackground("He", 1.0e20, 0.025, M_HE)],
        processes={
            "e": [
                CollisionProcess(
                    "ionization",
                    "He",
                    constant(1.0e-18, threshold=24.59),
                    products={"electron": "e", "ion": "He+"},
                    energy_frame="lab",
                )
            ]
        },
        seed=3,
        bound_safety=1.0,
    )
    with pytest.raises(KeyError, match="untracked"):
        mcc.collide_species({"e": electrons}, dt=1.0)
    electrons = ParticleArrays(
        xp.full((200, 1), 0.5), beam(200, 100.0, M_E), xp.full(200, 3.0)
    )
    untracked: dict = {}
    mcc.collide_species({"e": electrons}, dt=1.0, untracked=untracked)
    assert len(electrons) == 400  # the secondary electrons are simulated
    assert set(untracked) == {"He+"}
    ions = xp.concatenate([batch.positions for batch in untracked["He+"]])
    assert ions.shape == (200, 1)
    assert bool(xp.allclose(ions, 0.5))


def test_the_generators_are_all_the_operator_draws_from() -> None:
    """Two operators of other seeds collide alike once their generators have one state."""

    def build(seed):
        return operator(
            [CollisionProcess("elastic", "gas", constant(1.0e-19))],
            {"e": M_E},
            density=1.0e20,
            seed=seed,
        )

    first, second = build(1), build(2)
    velocities = beam(2000, 10.0, M_E)
    dt = 0.3 / (1.0e20 * 1.0e-19 * speed_for(10.0, M_E))
    first.collide("e", _origin(2000), velocities.copy(), _ones(2000), dt)
    assert len(second.generators) == 2 and second.generators[0] is second.rng
    owned = [value for name, value in vars(first).items() if name.endswith("_rng")]
    assert {id(g) for g in owned} == {id(g) for g in first.generators}
    if xp.is_gpu(velocities):
        pytest.skip("the state of a CuPy generator is cunumpy's")
    for mine, theirs in zip(second.generators, first.generators, strict=True):
        mine.bit_generator.state = theirs.bit_generator.state
    results = [
        mcc.collide("e", _origin(2000), velocities.copy(), _ones(2000), dt)
        for mcc in (first, second)
    ]
    counts = [result.diagnostics.counts for result in results]
    assert counts[0] == counts[1] and sum(counts[0].values()) > 0
    assert np.array_equal(results[0].velocities, results[1].velocities)
