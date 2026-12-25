"""Ion-impact ionization with the secondary electron's energy from Rudd's spectrum."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import (
    RUDD_H2,
    CollisionProcess,
    MonteCarloCollisions,
    NeutralBackground,
    RuddIonization,
)
from plasmacoll.boltzmann import solve_eedf
from plasmacoll.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, PROTON_MASS
from plasmacoll.reactions import Reaction

from ._helpers import constant

M_H2 = 2.0 * PROTON_MASS
BINDING = 15.43


def _speed(proton_energy: float) -> float:
    return float(np.sqrt(2.0 * proton_energy * ELEMENTARY_CHARGE / PROTON_MASS))


def _process(**kwargs) -> CollisionProcess:
    options = {
        "products": {"electron": "e", "ion": "H2+"},
        "energy_sharing": "rudd",
        "secondaries": RUDD_H2,
    }
    options.update(kwargs)
    return CollisionProcess(
        "ionization", "H2", constant(1.0e-20, threshold=BINDING), **options
    )


def _operator(process: CollisionProcess, species: str = "H+", seed: int = 3):
    return MonteCarloCollisions(
        species_masses={species: PROTON_MASS, "e": ELECTRON_MASS, "H2+": M_H2},
        backgrounds=[NeutralBackground("H2", 1.0e22, 0.0, M_H2)],
        processes={species: [process]},
        seed=seed,
    )


@pytest.mark.parametrize("proton_energy", [1.0e4, 1.0e5, 1.0e6])
def test_samples_follow_the_rudd_spectrum(proton_energy: float) -> None:
    num = 200_000
    uniform = xp.asarray((np.arange(num) + 0.5) / num)
    speed = xp.full(num, _speed(proton_energy))
    sampled = np.asarray(xp.to_numpy(RUDD_H2.sample(speed, uniform)))

    assert sampled.mean() == pytest.approx(RUDD_H2.mean_energy(proton_energy), rel=0.01)
    # the distribution function against the integral of the differential cross section
    for value in np.quantile(sampled, [0.1, 0.5, 0.9, 0.99]):
        s = np.linspace(0.0, np.log1p(value / BINDING), 4001)
        energy = np.expm1(s) * BINDING
        density = RUDD_H2.differential(energy, proton_energy) * BINDING * np.exp(s)
        below = np.sum(0.5 * (density[1:] + density[:-1]) * np.diff(s))
        expected = below / RUDD_H2.total(proton_energy)
        assert np.mean(sampled <= value) == pytest.approx(expected, abs=2.0e-3)


def test_only_the_speed_counts() -> None:
    speed = xp.full(100, _speed(1.0e5))
    uniform = xp.linspace(0.0, 0.999, 100)
    deuteron = RUDD_H2.with_projectile(2.0 * PROTON_MASS)
    assert bool(
        xp.all(deuteron.sample(speed, uniform) == RUDD_H2.sample(speed, uniform))
    )


@pytest.mark.parametrize("proton_energy", [1.0e4, 1.0e5, 1.0e6])
def test_the_projectile_loses_binding_and_electron_energy(proton_energy: float):
    num = 200_000
    mcc = _operator(_process())
    velocities = xp.zeros((num, 3))
    velocities[:, 2] = _speed(proton_energy)
    result = mcc.collide_now("H+", xp.zeros((num, 1)), velocities, xp.ones(num))

    def energy(mass, v):
        return 0.5 * mass * np.sum(np.asarray(xp.to_numpy(v)) ** 2, axis=1)

    (electron,) = result.created["e"]
    (ion,) = result.created["H2+"]
    w = energy(ELECTRON_MASS, electron.velocities) / ELEMENTARY_CHARGE
    projectile = energy(PROTON_MASS, result.velocities) / ELEMENTARY_CHARGE
    recoil = energy(M_H2, ion.velocities) / ELEMENTARY_CHARGE

    # the electron's energy is Rudd's, in the frame of the target
    assert w.mean() == pytest.approx(RUDD_H2.mean_energy(proton_energy), rel=0.02)
    lost = proton_energy - projectile
    np.testing.assert_allclose(
        proton_energy - projectile - recoil - w, BINDING, rtol=1e-6
    )
    np.testing.assert_allclose(lost, BINDING + w, rtol=0.0, atol=recoil.max() + 1e-6)
    # the ion takes about (I + W)^2 / (8 E)
    assert np.all(recoil < (BINDING + w) ** 2 / (4.0 * proton_energy))


def test_the_electron_energy_is_cut_at_the_energy_available() -> None:
    """Just above threshold, a light projectile cannot give what the spectrum asks."""
    num = 5_000
    mcc = _operator(_process())
    proton_energy = 1.6 * BINDING  # 2/3 of it, 1.07 I, is available
    velocities = xp.zeros((num, 3))
    velocities[:, 0] = _speed(proton_energy)
    # T = 13 meV is below the table: an error rather than a silent clamp
    with pytest.raises(ValueError, match="electron energy at the projectile's speed"):
        mcc.collide_now("H+", xp.zeros((num, 1)), velocities, xp.ones(num))

    # a projectile of the electron's mass is slow in energy and fast in speed
    speed = xp.full(num, _speed(1.0e5))
    sampled = RUDD_H2.sample(speed, xp.linspace(0.0, 0.9999, num))
    assert float(xp.max(sampled)) > 100.0
    light = MonteCarloCollisions(
        species_masses={"X": 20 * ELECTRON_MASS, "e": ELECTRON_MASS, "H2+": M_H2},
        backgrounds=[NeutralBackground("H2", 1.0e22, 0.0, M_H2)],
        processes={"X": [_process()]},
        seed=1,
    )
    velocities = xp.zeros((num, 3))
    velocities[:, 0] = float(
        np.sqrt(2.0 * 40.0 * ELEMENTARY_CHARGE / (20 * ELECTRON_MASS))
    )
    result = light.collide_now("X", xp.zeros((num, 1)), velocities, xp.ones(num))
    (electron,) = result.created["e"]
    w = 0.5 * ELECTRON_MASS * xp.sum(electron.velocities**2, axis=1) / ELEMENTARY_CHARGE
    residual = 40.0 - BINDING  # the neutral is much heavier than the projectile
    assert float(xp.max(w)) <= residual
    assert bool(xp.all(xp.isfinite(result.velocities)))


def test_the_species_is_collided_with_the_array_operations() -> None:
    assert _operator(_process()).kernel_plan("H+") is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"secondaries": None}, "needs secondaries"),
        ({"energy_sharing": "equal"}, "only for energy_sharing"),
        (
            {"secondaries": RuddIonization((*RUDD_H2.shells, *RUDD_H2.shells))},
            "needs secondaries with one shell",
        ),
    ],
)
def test_refused_definitions(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _process(**kwargs)


def test_refused_uses() -> None:
    with pytest.raises(ValueError, match="only for ionization"):
        CollisionProcess(
            "excitation",
            "H2",
            constant(1.0e-20, threshold=11.0),
            energy_sharing="rudd",
            secondaries=RUDD_H2,
        )
    with pytest.raises(ValueError, match="not electron impact"):
        _operator(_process(), species="e")
    with pytest.raises(ValueError, match="one shell"):
        RuddIonization((*RUDD_H2.shells, *RUDD_H2.shells)).sample(
            xp.ones(1), xp.ones(1)
        )
    with pytest.raises(ValueError, match="for ion impact"):
        solve_eedf([_process()], [NeutralBackground("H2", 1.0e22, 0.0, M_H2)], 10.0)
    with pytest.raises(ValueError, match="for ions on a gas"):
        Reaction(
            ("H+", "H2"),
            "ionization",
            constant(1.0e-20, threshold=BINDING),
            products={"electron": "e", "ion": "H2+"},
            energy_sharing="rudd",
        )
