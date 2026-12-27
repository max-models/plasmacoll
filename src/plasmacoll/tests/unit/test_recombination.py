"""Electron-ion recombination in the MCC: rates, three bodies, fragments and reports."""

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
)
from plasmacoll.background import DynamicProfile
from plasmacoll.constants import ATOMIC_MASS, ELEMENTARY_CHARGE
from plasmacoll.mcc import NewMarkers

from ._helpers import M_E

M_H = 1.00782503 * ATOMIC_MASS
M_H2 = 2.0 * M_H
ION_DENSITY = 1.0e18
SIGMA = 1.0e-19


def _operator(processes, backgrounds=None, masses=None, seed=5):
    backgrounds = backgrounds or [
        NeutralBackground("ions", ION_DENSITY, 0.1, M_H2),
        NeutralBackground("electrons", 2.0e18, 1.0, M_E),
    ]
    masses = {"e": M_E, "H": M_H, "H2": M_H2} | (masses or {})
    return MonteCarloCollisions(masses, backgrounds, {"e": processes}, seed=seed)


def _expected(operator, process, electrons, dt):
    speed = xp.sqrt(xp.sum(electrons.velocities**2, axis=1))
    return float(xp.sum(operator.process_frequency("e", process, speed))) * dt


@pytest.mark.parametrize(
    "kind", ["recombination", "dissociative_recombination", "three_body_recombination"]
)
def test_rate_matches_n_sigma_g(kind: str) -> None:
    """Counts of one step against the summed frequencies (cold, heavy targets)."""
    options = {"third_body": "electrons"} if kind == "three_body_recombination" else {}
    sigma = SIGMA * (1.0e-18 if kind == "three_body_recombination" else 1.0)
    process = CollisionProcess(kind, "ions", CrossSection.constant(sigma), **options)
    backgrounds = [
        NeutralBackground("ions", ION_DENSITY, 0.0, 1.0e10 * M_E),
        NeutralBackground("electrons", 2.0e18, 0.0, M_E),
    ]
    operator = _operator([process], backgrounds)
    electrons = ParticleArrays.maxwellian(200_000, M_E, 1.0, seed=1)
    dt = 1.0e-7
    expected = _expected(operator, process, electrons, dt)
    result = operator.collide(
        "e", electrons.positions, electrons.velocities, electrons.weights, dt
    )
    count = result.diagnostics.counts[process.name]
    assert expected > 500
    assert abs(count - expected) < 3.0 * math.sqrt(expected)
    assert int(xp.count_nonzero(result.removed)) == count
    (batch,) = result.recombined["ions"]
    assert len(batch.weights) == count


def test_three_body_rate_is_proportional_to_the_third_density() -> None:
    """Doubling the third body's density doubles the events, within statistics."""
    counts = []
    for density in (1.0e18, 2.0e18):
        process = CollisionProcess(
            "three_body_recombination",
            "ions",
            CrossSection.constant(1.0e-37),
            third_body="electrons",
        )
        backgrounds = [
            NeutralBackground("ions", ION_DENSITY, 0.0, M_H2),
            NeutralBackground("electrons", density, 0.0, M_E),
        ]
        operator = _operator([process], backgrounds, seed=7)
        electrons = ParticleArrays.maxwellian(400_000, M_E, 1.0, seed=2)
        counts.append(
            operator.collide(
                "e",
                electrons.positions,
                electrons.velocities,
                electrons.weights,
                1.0e-7,
            ).diagnostics.counts[process.name]
        )
    ratio = counts[1] / counts[0]
    assert counts[0] > 1000
    assert abs(ratio - 2.0) < 3.0 * 2.0 * math.sqrt(1.0 / counts[0] + 1.0 / counts[1])


def test_three_body_follows_a_dynamic_third_density() -> None:
    """The bound and the frequency scale with a third body's dynamic profile."""
    profile = DynamicProfile(lambda positions: 1.0 + 0.0 * positions[:, 0], 1.0)
    process = CollisionProcess(
        "three_body_recombination",
        "ions",
        CrossSection.constant(1.0e-37),
        third_body="electrons",
    )
    backgrounds = [
        NeutralBackground("ions", ION_DENSITY, 0.0, M_H2),
        NeutralBackground("electrons", 1.0e18, 0.0, M_E, profile=profile),
    ]
    operator = _operator([process], backgrounds)
    before = operator.frequency_bound("e", 1.0e6)
    profile.update(lambda positions: 3.0 + 0.0 * positions[:, 0], 3.0)
    assert operator.frequency_bound("e", 1.0e6) == pytest.approx(3.0 * before)
    frequency = operator.process_frequency("e", process, xp.asarray([1.0e6]), 1.0, 3.0)
    assert float(frequency[0]) == pytest.approx(ION_DENSITY * 3.0e18 * 1.0e-37 * 1.0e6)


def test_recombination_makes_the_neutral_at_the_ion_velocity() -> None:
    process = CollisionProcess(
        "recombination",
        "ions",
        CrossSection.constant(1.0e-15),
        products={"neutral": "H2"},
    )
    operator = _operator([process])
    electrons = ParticleArrays.maxwellian(20_000, M_E, 1.0, seed=3)
    result = operator.collide(
        "e", electrons.positions, electrons.velocities, electrons.weights, 1.0e-9
    )
    (neutrals,) = result.created["H2"]
    count = result.diagnostics.counts[process.name]
    assert len(neutrals.weights) == count > 0
    # the ions are at 0.1 eV: thermal, not electron speeds
    speeds = xp.to_numpy(xp.sqrt(xp.sum(neutrals.velocities**2, axis=1)))
    assert np.max(speeds) < 2.0e4


def test_dissociative_fragments_share_the_energy_back_to_back() -> None:
    """Their energy in their centre of mass is the relative energy + the release."""
    release = 2.5
    process = CollisionProcess(
        "dissociative_recombination",
        "ions",
        CrossSection.constant(1.0e-15),
        products={"fragment": "H", "partner_fragment": "H"},
        energy_release=release,
    )
    operator = _operator([process])
    electrons = ParticleArrays.maxwellian(400_000, M_E, 1.0, seed=4)
    # nu dt of about 0.01: at a large one fast electrons collide once at most
    result = operator.collide(
        "e", electrons.positions, electrons.velocities, electrons.weights, 2.0e-11
    )
    assert result.diagnostics.collision_probability < 0.1
    first, second = (xp.to_numpy(b.velocities) for b in result.created["H"])
    count = result.diagnostics.counts[process.name]
    assert len(first) == len(second) == count > 0
    centre = 0.5 * (first + second)  # about the ion velocity w
    relative = first - second
    energy = 0.5 * (M_H / 2.0) * np.sum(relative**2, axis=1) / ELEMENTARY_CHARGE
    # sigma constant: the collided electrons are flux-weighted, 2 T = 2 eV on average
    assert np.all(energy >= release * (1.0 - 1e-12))
    assert np.mean(energy) == pytest.approx(release + 2.0, rel=0.03)
    assert np.max(np.sqrt(np.sum(centre**2, axis=1))) < 2.0e4


M_D = 2.01410178 * ATOMIC_MASS


@pytest.mark.parametrize("release", [0.0, 2.5])
def test_dissociative_fragments_keep_momentum_and_energy(release: float) -> None:
    """HD+ -> H + D per event: m v + M w and the kinetic energy plus the release.

    Unequal fragments, so a swapped mass share shows; the neutral fragments carry the
    electron, m_H + m_D = M + m.
    """
    ion_mass = M_H + M_D - M_E
    process = CollisionProcess(
        "dissociative_recombination",
        "ions",
        CrossSection.constant(1.0e-15),
        products={"fragment": "H", "partner_fragment": "D"},
        energy_release=release,
    )
    operator = _operator(
        [process],
        [NeutralBackground("ions", ION_DENSITY, 0.1, ion_mass)],
        masses={"D": M_D},
    )
    electrons = ParticleArrays.maxwellian(20_000, M_E, 1.0, seed=4)
    incident = xp.to_numpy(electrons.velocities).copy()
    result = operator.collide(
        "e", electrons.positions, electrons.velocities, electrons.weights, 1.0e-9
    )
    v = incident[xp.to_numpy(result.removed)]
    (ions,) = result.recombined["ions"]
    w = xp.to_numpy(ions.velocities)
    v_h = xp.to_numpy(result.created["H"][0].velocities)
    v_d = xp.to_numpy(result.created["D"][0].velocities)
    assert len(v) == len(w) == len(v_h) == len(v_d) > 100
    before = M_E * v + ion_mass * w
    after = M_H * v_h + M_D * v_d
    scale = np.sum(np.abs(M_E * v) + np.abs(ion_mass * w), axis=1)[:, None]
    np.testing.assert_allclose((after - before) / scale, 0.0, atol=1e-12)
    kinetic = 0.5 * M_E * np.sum(v**2, axis=1) + 0.5 * ion_mass * np.sum(w**2, axis=1)
    gained = 0.5 * M_H * np.sum(v_h**2, axis=1) + 0.5 * M_D * np.sum(v_d**2, axis=1)
    np.testing.assert_allclose(
        gained, kinetic + release * ELEMENTARY_CHARGE, rtol=1e-12
    )


def test_one_fragment_recoils_against_the_rest_of_the_ion() -> None:
    process = CollisionProcess(
        "dissociative_recombination",
        "ions",
        CrossSection.constant(1.0e-15),
        products={"fragment": "H"},
        energy_release=4.0,
    )
    backgrounds = [
        NeutralBackground("ions", ION_DENSITY, 0.0, M_H2),
        NeutralBackground("electrons", 2.0e18, 1.0, M_E),
    ]
    operator = _operator([process], backgrounds)
    velocities = xp.zeros((1000, 3))
    result = operator.collide(
        "e", xp.zeros((1000, 1)), velocities + 1.0, xp.ones(1000), 1.0e-6
    )
    (fragments,) = result.created["H"]
    speed = xp.to_numpy(xp.sqrt(xp.sum(fragments.velocities**2, axis=1)))
    # the rest of the ion and the electron recoils: H takes m_2 / (m_1 + m_2) of
    # 4 eV (the electron energy is ~0)
    rest = M_H2 + M_E - M_H
    energy = 4.0 * ELEMENTARY_CHARGE * rest / (M_H + rest)
    expected = math.sqrt(2.0 * energy / M_H)
    assert np.allclose(speed, expected, rtol=1e-6)


def test_partner_fragment_alone_and_no_fragments() -> None:
    for products in ({"partner_fragment": "H"}, {}):
        process = CollisionProcess(
            "dissociative_recombination",
            "ions",
            CrossSection.constant(1.0e-15),
            products=products,
        )
        operator = _operator([process])
        electrons = ParticleArrays.maxwellian(5000, M_E, 1.0, seed=6)
        result = operator.collide(
            "e", electrons.positions, electrons.velocities, electrons.weights, 1.0e-9
        )
        made = sum(len(b.weights) for b in result.created.get("H", []))
        count = result.diagnostics.counts[process.name]
        assert made == (count if products else 0)
        assert int(xp.count_nonzero(result.removed)) == count


def test_fragment_heavier_than_the_ion_is_refused() -> None:
    process = CollisionProcess(
        "dissociative_recombination",
        "ions",
        CrossSection.constant(1.0e-15),
        products={"fragment": "big"},
    )
    operator = _operator([process], masses={"big": 3.0 * M_H2})
    electrons = ParticleArrays.maxwellian(5000, M_E, 1.0, seed=6)
    with pytest.raises(ValueError, match="positive masses"):
        operator.collide(
            "e", electrons.positions, electrons.velocities, electrons.weights, 1.0e-9
        )


def test_zero_ion_density_gives_no_events() -> None:
    process = CollisionProcess("recombination", "ions", CrossSection.constant(1e-15))
    operator = _operator(
        [process],
        [
            NeutralBackground("ions", 0.0, 0.1, M_H2),
            NeutralBackground("electrons", 1.0e18, 1.0, M_E),
        ],
    )
    electrons = ParticleArrays.maxwellian(5000, M_E, 1.0, seed=6)
    result = operator.collide(
        "e", electrons.positions, electrons.velocities, electrons.weights, 1.0e-9
    )
    assert result.diagnostics.counts == {}
    assert result.recombined == {}


def test_collide_species_collects_the_recombinations() -> None:
    process = CollisionProcess("recombination", "ions", CrossSection.constant(1e-15))
    operator = _operator([process])
    electrons = ParticleArrays.maxwellian(5000, M_E, 1.0, seed=6)
    recombined: dict[str, list[NewMarkers]] = {}
    diagnostics = operator.collide_species(
        {"e": electrons}, 1.0e-9, recombined=recombined
    )
    count = diagnostics["e"].counts["recombination:ions"]
    assert sum(len(b.weights) for b in recombined["ions"]) == count > 0
    assert len(electrons.weights) == 5000 - count


def test_definitions_are_checked() -> None:
    sigma = CrossSection.constant(1e-20)
    with pytest.raises(ValueError, match="third_body"):
        CollisionProcess("three_body_recombination", "ions", sigma)
    with pytest.raises(ValueError, match="third_body"):
        CollisionProcess("recombination", "ions", sigma, third_body="electrons")
    with pytest.raises(ValueError, match="energy_release"):
        CollisionProcess(
            "dissociative_recombination", "ions", sigma, energy_release=-1.0
        )
    with pytest.raises(ValueError, match="energy_release"):
        CollisionProcess(
            "dissociative_recombination", "ions", sigma, energy_release=math.inf
        )
    with pytest.raises(ValueError, match="only for dissociative"):
        CollisionProcess("recombination", "ions", sigma, energy_release=1.0)
    assert CollisionProcess(
        "dissociative_recombination", "ions", sigma, energy_release="3 eV"
    ).energy_release == pytest.approx(3.0)
    process = CollisionProcess(
        "three_body_recombination", "ions", sigma, third_body="nowhere"
    )
    with pytest.raises(KeyError, match="third body 'nowhere'"):
        _operator([process])
    assert process.is_recombination
    assert process.loss == 0.0
    assert not process.consumes_neutral
