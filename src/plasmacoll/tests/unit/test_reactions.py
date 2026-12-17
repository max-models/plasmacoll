"""Binary reactions between marker species: rates, pairs, conservation and kinematics."""

from __future__ import annotations

import math

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import make_rng
from plasmacoll.constants import ATOMIC_MASS, ELECTRON_MASS, ELEMENTARY_CHARGE
from plasmacoll.coulomb import CellMarkers
from plasmacoll.cross_sections import CrossSection
from plasmacoll.reactions import Reaction, react


def _joined(batches):
    """The velocities and weights of all batches of a species."""
    return (
        np.concatenate([xp.to_numpy(x.velocities) for x in batches]),
        np.concatenate([xp.to_numpy(x.weights) for x in batches]),
    )


M_H = 1.00782503 * ATOMIC_MASS
VOLUME = 1.0e-13
SIGMA = 1.0e-18


def _cells(velocities, weights, num_cells, mass):
    """Markers spread evenly over the cells, in cell order."""
    velocities = np.asarray(velocities, dtype=float)
    n = velocities.shape[1]
    keys = np.sort(np.arange(n) % num_cells)
    return CellMarkers.from_sorted(
        xp.asarray(velocities.copy()),
        xp.asarray(np.array(weights, dtype=float)),
        xp.asarray(keys),
        num_cells,
        mass,
        0.0,
    )


def _maxwellian(rng, n, mass, temperature, drift=0.0):
    scale = math.sqrt(temperature * ELEMENTARY_CHARGE / mass)
    velocities = rng.normal(0.0, scale, (3, n))
    velocities[0] += drift
    return velocities


def _expected_weight(a, b, sigma, dt, num_cells):
    """dt / V sum_ij w_i w_j sigma g_ij per cell, summed."""
    va, vb = xp.to_numpy(a.velocities), xp.to_numpy(b.velocities)
    wa, wb = xp.to_numpy(a.weights), xp.to_numpy(b.weights)
    ka, kb = xp.to_numpy(a.keys), xp.to_numpy(b.keys)
    total = 0.0
    for cell in range(num_cells):
        ia, ib = ka == cell, kb == cell
        g = np.linalg.norm(va[:, ia, None] - vb[:, None, ib], axis=0)
        total += float(np.sum(wa[ia, None] * wb[None, ib] * sigma * g))
    return total * dt / VOLUME


def _neutralization(**kwargs):
    options = {"products": {"a": "H", "b": "H"}} | kwargs
    return Reaction(
        ("H+", "H-"), "neutralization", CrossSection.constant(SIGMA), **options
    )


@pytest.mark.parametrize("unequal", [False, True])
def test_rate_is_n_a_n_b_sigma_g(unequal: bool) -> None:
    """The weight removed per step matches dt / V sum w_i w_j sigma g, within 3 sigma."""
    rng = np.random.default_rng(1)
    num_cells, n = 20, 4000
    removed, expected, events = 0.0, 0.0, 0
    for trial in range(40):
        wa = rng.uniform(0.2, 1.8, n) * 1e6 if unequal else np.full(n, 1e6)
        wb = rng.uniform(0.2, 1.8, n) * 1e6 if unequal else np.full(n, 1e6)
        a = _cells(_maxwellian(rng, n, M_H, 1.0), wa, num_cells, M_H)
        b = _cells(_maxwellian(rng, n, M_H, 1.0), wb, num_cells, M_H)
        expected += _expected_weight(a, b, SIGMA, 4.0e-10, num_cells)
        result = react(
            _neutralization(),
            a,
            b,
            4.0e-10,
            VOLUME,
            masses={"H": M_H},
            rng=make_rng(trial),
        )
        removed += float(np.sum(wa) - np.sum(xp.to_numpy(a.weights)))
        events += result.total
    mean_weight = removed / events
    # each event removes about the mean weight: the count is Poisson
    sigma = mean_weight * math.sqrt(events) * (1.3 if unequal else 1.0)
    assert events > 2000
    assert abs(removed - expected) < 3.0 * sigma


@pytest.mark.parametrize("unequal", [False, True])
def test_neutralization_removes_the_same_weight_from_both(unequal: bool) -> None:
    rng = np.random.default_rng(2)
    n = 3000
    wa = rng.uniform(0.5, 3.0, n) if unequal else np.ones(n)
    wb = rng.uniform(0.5, 3.0, n) if unequal else np.ones(n)
    a = _cells(_maxwellian(rng, n, M_H, 1.0), wa * 1e6, 5, M_H)
    b = _cells(_maxwellian(rng, n, M_H, 1.0), wb * 1e6, 5, M_H)
    result = react(
        _neutralization(), a, b, 2.0e-9, VOLUME, masses={"H": M_H}, rng=make_rng(3)
    )
    lost_a = np.sum(wa) * 1e6 - float(np.sum(xp.to_numpy(a.weights)))
    lost_b = np.sum(wb) * 1e6 - float(np.sum(xp.to_numpy(b.weights)))
    made = sum(float(np.sum(xp.to_numpy(x.weights))) for x in result.created["H"])
    assert result.total > 100
    assert lost_a == pytest.approx(lost_b, rel=1e-12)
    assert made == pytest.approx(lost_a + lost_b, rel=1e-12)
    removed = result.removed["H+"]
    rows = xp.to_numpy(removed.parents)
    assert rows.size > 50
    assert np.all(xp.to_numpy(a.weights)[rows] == 0.0)
    # the former weights of the removed markers are their full weights
    assert np.array_equal(xp.to_numpy(removed.weights), (wa * 1e6)[rows])
    assert np.array_equal(
        xp.to_numpy(removed.velocities), xp.to_numpy(a.velocities)[:, rows].T
    )
    # every other marker kept some weight
    kept = np.setdiff1d(np.arange(n), rows)
    assert np.all(xp.to_numpy(a.weights)[kept] > 0.0)
    assert result.bound_violations == 0


def _momentum_energy(cells_list, created, masses):
    momentum, energy = np.zeros(3), 0.0
    for cells in cells_list:
        v, w = xp.to_numpy(cells.velocities), xp.to_numpy(cells.weights)
        momentum += cells.mass * np.sum(w * v, axis=1)
        energy += 0.5 * cells.mass * np.sum(w * np.sum(v**2, axis=0))
    for species, batches in created.items():
        for x in batches:
            v, w = xp.to_numpy(x.velocities), xp.to_numpy(x.weights)
            momentum += masses[species] * np.sum(w[:, None] * v, axis=0)
            energy += 0.5 * masses[species] * np.sum(w * np.sum(v**2, axis=1))
    return momentum, energy


@pytest.mark.parametrize("kind", ["elastic", "charge_transfer"])
@pytest.mark.parametrize("unequal", [False, True])
def test_elastic_and_charge_transfer_conserve(kind: str, unequal: bool) -> None:
    rng = np.random.default_rng(4)
    n = 2000
    m_b = 4.0 * M_H if kind == "elastic" else M_H
    wa = rng.uniform(0.5, 2.0, n) if unequal else np.ones(n)
    wb = rng.uniform(0.5, 2.0, n) if unequal else np.ones(n)
    a = _cells(_maxwellian(rng, n, M_H, 2.0, drift=1e4), wa * 1e6, 4, M_H)
    b = _cells(_maxwellian(rng, n, m_b, 0.1), wb * 1e6, 4, m_b)
    masses = {"H+": M_H, "B": m_b}
    p0, e0 = _momentum_energy([a, b], {}, masses)
    reaction = Reaction(("H+", "B"), kind, CrossSection.constant(SIGMA))
    result = react(reaction, a, b, 1.0e-9, VOLUME, rng=make_rng(5))
    p1, e1 = _momentum_energy([a, b], result.created, masses)
    assert result.total > 100
    scale = np.linalg.norm(p0) + M_H * 1e4 * n * 1e6
    assert np.max(np.abs(p1 - p0)) <= 1e-12 * scale
    assert e1 == pytest.approx(e0, rel=1e-12)
    assert result.energy_change == pytest.approx(0.0, abs=1e-11 * e0)
    assert ("H+" in result.created) == unequal


def test_charge_transfer_gives_the_ion_the_neutral_velocity() -> None:
    n = 1000
    ions = np.zeros((3, n))
    ions[0] = 3.0e4
    a = _cells(ions, np.full(n, 1e6), 1, M_H)
    b = _cells(np.zeros((3, n)), np.full(n, 1e6), 1, M_H)
    reaction = Reaction(("H+", "H"), "charge_transfer", CrossSection.constant(SIGMA))
    result = react(reaction, a, b, 1.0e-10, VOLUME, rng=make_rng(6))
    va, vb = xp.to_numpy(a.velocities), xp.to_numpy(b.velocities)
    stopped = np.all(np.abs(va) < 1e-9, axis=0)
    started = np.abs(vb[0] - 3.0e4) < 1e-9
    # an ion can meet a second neutral that a first event set moving: rare at this dt
    assert np.count_nonzero(stopped) == np.count_nonzero(started) > 20
    assert result.total - np.count_nonzero(stopped) <= 0.1 * result.total


def test_detachment_electron_energy_is_relative_less_threshold() -> None:
    n = 500
    ions = np.zeros((3, n))
    ions[0] = 2.0e4
    a = _cells(ions, np.full(n, 1e6), 1, M_H)
    b = _cells(np.zeros((3, n)), np.full(n, 1e6), 1, 2 * M_H)
    reaction = Reaction(
        ("H-", "H2"),
        "detachment",
        CrossSection.constant(SIGMA),
        products={"electron": "e", "neutral": "H"},
        energy_loss=0.754,
    )
    result = react(
        reaction,
        a,
        b,
        1.0e-9,
        VOLUME,
        masses={"e": ELECTRON_MASS, "H": M_H},
        rng=make_rng(7),
    )
    electron_velocities, _ = _joined(result.created["e"])
    reduced = M_H * 2 * M_H / (3 * M_H)
    centre = np.array([2.0e4 * M_H / (3 * M_H), 0.0, 0.0])
    relative = 0.5 * reduced * (2.0e4) ** 2 / ELEMENTARY_CHARGE
    v = electron_velocities - centre
    energy = 0.5 * ELECTRON_MASS * np.sum(v**2, axis=1) / ELEMENTARY_CHARGE
    assert result.total > 20
    assert np.allclose(energy, relative - 0.754, rtol=1e-9, atol=0.0)
    assert np.all(xp.to_numpy(b.weights) == 1e6)  # the partner is not changed
    assert np.all(_joined(result.created["H"])[0][:, 0] == 2.0e4)


def test_electron_impact_ionization_of_neutral_markers() -> None:
    n = 2000
    rng = np.random.default_rng(8)
    # 30 eV: after an ionization both electrons are below the threshold
    electrons = _maxwellian(rng, n, ELECTRON_MASS, 1.0)
    electrons *= np.sqrt(2 * 30.0 * ELEMENTARY_CHARGE / ELECTRON_MASS) / np.linalg.norm(
        electrons, axis=0
    )
    a = _cells(electrons, np.full(n, 1e6), 1, ELECTRON_MASS)
    b = _cells(np.zeros((3, n)), np.full(n, 1e6), 1, 40 * ATOMIC_MASS)
    reaction = Reaction(
        ("e", "Ar"),
        "ionization",
        CrossSection(energy=[15.76, 100.0], sigma=[0.0, 3e-20], threshold=15.76),
        products={"electron": "e", "ion": "Ar+"},
        energy_frame="lab",
    )
    before = electrons.copy()
    result = react(
        reaction,
        a,
        b,
        2.0e-10,
        VOLUME,
        masses={"e": ELECTRON_MASS, "Ar+": 40 * ATOMIC_MASS},
        rng=make_rng(9),
    )
    after = xp.to_numpy(a.velocities)
    changed = np.any(after != before, axis=0)
    e_before = 0.5 * ELECTRON_MASS * np.sum(before[:, changed] ** 2, axis=0)
    e_after = 0.5 * ELECTRON_MASS * np.sum(after[:, changed] ** 2, axis=0)
    e_secondary = (
        0.5 * ELECTRON_MASS * np.sum(_joined(result.created["e"])[0] ** 2, axis=1)
    )
    assert result.total == np.count_nonzero(changed) > 20
    # the targets are at rest: primary + secondary = incident - threshold, equal shares
    assert np.allclose(
        (e_after + e_secondary) / ELEMENTARY_CHARGE,
        e_before / ELEMENTARY_CHARGE - 15.76,
        rtol=1e-12,
        atol=0.0,
    )
    assert np.allclose(e_after, e_secondary, rtol=1e-12, atol=0.0)
    lost = 2000 * 1e6 - float(np.sum(xp.to_numpy(b.weights)))
    assert lost == pytest.approx(result.total * 1e6)
    assert len(_joined(result.created["Ar+"])[1]) == result.total


def test_ion_impact_ionization_keeps_momentum() -> None:
    n = 500
    ions = np.zeros((3, n))
    ions[0] = 2.0e5
    a = _cells(ions, np.full(n, 1e6), 1, M_H)
    b = _cells(np.zeros((3, n)), np.full(n, 1e6), 1, 40 * ATOMIC_MASS)
    reaction = Reaction(
        ("H+", "Ar"),
        "ionization",
        CrossSection.constant(SIGMA),
        products={"electron": "e", "ion": "Ar+"},
        energy_loss=15.76,
    )
    result = react(
        reaction,
        a,
        b,
        4.0e-11,
        VOLUME,
        masses={"e": ELECTRON_MASS, "Ar+": 40 * ATOMIC_MASS},
        rng=make_rng(10),
    )
    va = xp.to_numpy(a.velocities)
    ion_velocities, _ = _joined(result.created["Ar+"])
    electron_velocities, _ = _joined(result.created["e"])
    changed = np.flatnonzero(va[0] != 2.0e5)
    m_ar = 40 * ATOMIC_MASS
    momentum = M_H * va[:, changed] + m_ar * ion_velocities.T
    assert result.total == len(changed) > 10
    # the two heavy particles keep the incident momentum, event by event
    incident = np.array([[M_H * 2.0e5], [0.0], [0.0]])
    assert np.max(np.abs(momentum - incident)) <= 1e-12 * M_H * 2.0e5
    # in the centre of mass: the heavy pair and the electron share E_cm - E_iz, the
    # electron half of it (equal sharing, as the Monte Carlo collisions)
    reduced = M_H * m_ar / (M_H + m_ar)
    centre = 2.0e5 * M_H / (M_H + m_ar)
    relative = va[:, changed] - ion_velocities.T
    heavy = 0.5 * reduced * np.sum(relative**2, axis=0) / ELEMENTARY_CHARGE
    u = electron_velocities.T - np.array([[centre], [0.0], [0.0]])
    electron = 0.5 * ELECTRON_MASS * np.sum(u**2, axis=0) / ELEMENTARY_CHARGE
    residual = 0.5 * reduced * 2.0e5**2 / ELEMENTARY_CHARGE - 15.76
    assert np.allclose(heavy, 0.5 * residual, rtol=1e-12, atol=0.0)
    assert np.allclose(electron, 0.5 * residual, rtol=1e-9, atol=0.0)


def test_recombination_makes_the_neutral_at_the_ion_velocity() -> None:
    n = 400
    rng = np.random.default_rng(11)
    a = _cells(
        _maxwellian(rng, n, ELECTRON_MASS, 0.1), np.full(n, 1e6), 1, ELECTRON_MASS
    )
    ions = np.zeros((3, n))
    ions[1] = 1.0e3
    b = _cells(ions, np.full(n, 1e6), 1, M_H)
    reaction = Reaction(
        ("e", "H+"),
        "recombination",
        CrossSection.constant(1e-16),
        products={"neutral": "H"},
    )
    result = react(reaction, a, b, 5.0e-12, VOLUME, masses={"H": M_H}, rng=make_rng(12))
    assert result.total > 10
    neutrals = _joined(result.created["H"])[0]
    assert np.all(neutrals == np.array([0.0, 1.0e3, 0.0]))
    assert len(xp.to_numpy(result.removed["e"].parents)) == result.total
    assert len(xp.to_numpy(result.removed["H+"].parents)) == result.total


def test_neutralization_with_released_energy_conserves_momentum() -> None:
    n = 1000
    rng = np.random.default_rng(13)
    a = _cells(_maxwellian(rng, n, M_H, 0.5), np.full(n, 1e6), 1, M_H)
    b = _cells(_maxwellian(rng, n, M_H, 0.5), np.full(n, 1e6), 1, M_H)
    va, vb = xp.to_numpy(a.velocities).copy(), xp.to_numpy(b.velocities).copy()
    result = react(
        _neutralization(energy_release=3.0),
        a,
        b,
        1.0e-9,
        VOLUME,
        masses={"H": M_H},
        rng=make_rng(14),
    )
    products, _ = _joined(result.created["H"])
    removed = xp.to_numpy(result.removed["H+"].parents)
    rows_b = xp.to_numpy(result.removed["H-"].parents)
    p_in = M_H * (np.sum(va[:, removed], axis=1) + np.sum(vb[:, rows_b], axis=1))
    p_out = M_H * np.sum(products, axis=0)
    assert result.total > 50
    assert np.max(np.abs(p_out - p_in)) <= 1e-12 * M_H * np.sum(np.abs(va))
    gain = 0.5 * M_H * np.sum(products**2) - 0.5 * M_H * (
        np.sum(va[:, removed] ** 2) + np.sum(vb[:, rows_b] ** 2)
    )
    assert gain / ELEMENTARY_CHARGE == pytest.approx(3.0 * result.total, rel=1e-9)


def test_elastic_of_a_species_with_itself_conserves() -> None:
    rng = np.random.default_rng(15)
    n = 1000
    gas = _cells(_maxwellian(rng, n, M_H, 1.0, drift=2e3), np.full(n, 1e6), 2, M_H)
    p0, e0 = _momentum_energy([gas], {}, {})
    reaction = Reaction(("H", "H"), "elastic", CrossSection.constant(SIGMA))
    result = react(reaction, gas, gas, 2.0e-9, VOLUME, rng=make_rng(16))
    p1, e1 = _momentum_energy([gas], {}, {})
    assert result.total > 50
    assert np.max(np.abs(p1 - p0)) <= 1e-12 * M_H * 2e3 * n * 1e6
    assert e1 == pytest.approx(e0, rel=1e-12)


def test_cells_with_one_species_have_no_events() -> None:
    rng = np.random.default_rng(17)
    va = _maxwellian(rng, 100, M_H, 1.0)
    a = CellMarkers.from_sorted(
        xp.asarray(va), xp.ones(100), xp.zeros(100, dtype=int), 2, M_H, 0.0
    )
    b = CellMarkers.from_sorted(
        xp.asarray(va), xp.ones(100), xp.ones(100, dtype=int), 2, M_H, 0.0
    )
    result = react(_neutralization(), a, b, 1.0, VOLUME, masses={"H": M_H})
    assert result.total == 0
    empty = _cells(np.zeros((3, 0)), np.zeros(0), 2, M_H)
    assert react(_neutralization(), a, empty, 1.0, VOLUME, masses={"H": M_H}).total == 0


def test_zero_weight_markers_never_react() -> None:
    rng = np.random.default_rng(18)
    a = _cells(_maxwellian(rng, 200, M_H, 1.0), np.zeros(200), 1, M_H)
    b = _cells(_maxwellian(rng, 200, M_H, 1.0), np.ones(200), 1, M_H)
    result = react(_neutralization(), a, b, 1.0, VOLUME, masses={"H": M_H})
    assert result.total == 0
    assert np.all(xp.to_numpy(b.weights) == 1.0)
    # markers that had no weight before are not listed as removed
    assert result.removed == {}


def test_below_threshold_nothing_reacts() -> None:
    n = 200
    a = _cells(np.full((3, n), 10.0), np.ones(n), 1, M_H)
    b = _cells(np.zeros((3, n)), np.ones(n), 1, M_H)
    reaction = Reaction(
        ("H-", "H"),
        "detachment",
        CrossSection(energy=[1.0, 10.0], sigma=[1e-19, 1e-19], threshold=1.0),
        products={"electron": "e"},
    )
    result = react(reaction, a, b, 1.0, VOLUME, masses={"e": ELECTRON_MASS})
    assert result.total == 0


def test_heavily_reacting_cells_share_markers_in_order() -> None:
    """Far more candidates than pairs: each pair of the cell is tested once.

    Every H+ then nearly always finds an H- (a miss has a probability of about 0.5 %
    over seeds: a capped cell tests each pair once per step); the seed is fixed.
    """
    n = 50
    rng = np.random.default_rng(19)
    a = _cells(_maxwellian(rng, n, M_H, 1.0), np.full(n, 1e6), 1, M_H)
    b = _cells(_maxwellian(rng, n, M_H, 1.0), np.full(n, 2e6), 1, M_H)
    result = react(
        _neutralization(), a, b, 1.0e-5, VOLUME, masses={"H": M_H}, rng=make_rng(0)
    )
    assert result.bound_violations == 1  # the cell tests each of its pairs once
    assert result.total == n  # every H+ meets an H- once
    assert np.all(xp.to_numpy(a.weights) == 0.0)
    assert float(np.sum(xp.to_numpy(b.weights))) == pytest.approx(n * 1e6)


def test_definitions_are_checked() -> None:
    sigma = CrossSection.constant(SIGMA)
    with pytest.raises(ValueError, match="Unknown reaction kind"):
        Reaction(("a", "b"), "fusion", sigma)
    with pytest.raises(ValueError, match="two different species"):
        Reaction(("a", "a"), "neutralization", sigma)
    with pytest.raises(ValueError, match="no product role"):
        Reaction(("a", "b"), "elastic", sigma, products={"ion": "x"})
    with pytest.raises(ValueError, match="needs product species"):
        Reaction(("a", "b"), "ionization", sigma, products={"ion": "x"})
    with pytest.raises(ValueError, match="energy_frame"):
        Reaction(("a", "b"), "elastic", sigma, energy_frame="target")
    with pytest.raises(ValueError, match="energy_loss"):
        Reaction(
            ("a", "b"),
            "ionization",
            sigma,
            products={"electron": "e", "ion": "i"},
            energy_loss=-1.0,
        )
    with pytest.raises(ValueError, match="energy_release"):
        Reaction(("a", "b"), "neutralization", sigma, energy_release=-1.0)
    with pytest.raises(ValueError, match="only for neutralization"):
        Reaction(("a", "b"), "recombination", sigma, energy_release=1.0)
    with pytest.raises(ValueError, match="two species"):
        Reaction(("a",), "elastic", sigma)
    assert Reaction(("a", "b"), "elastic", sigma).loss == 0.0
    assert Reaction(("a", "b"), "elastic", sigma).name == "elastic:a+b"


def test_calls_are_checked() -> None:
    rng = np.random.default_rng(20)
    a = _cells(_maxwellian(rng, 10, M_H, 1.0), np.ones(10), 1, M_H)
    b = _cells(_maxwellian(rng, 10, M_H, 1.0), np.ones(10), 2, M_H)
    with pytest.raises(ValueError, match="same cells"):
        react(_neutralization(), a, b, 1.0, VOLUME, masses={"H": M_H})
    with pytest.raises(ValueError, match="No mass"):
        react(
            _neutralization(),
            a,
            _cells(np.zeros((3, 2)), np.ones(2), 1, M_H),
            1.0,
            VOLUME,
        )
    flat = CellMarkers.from_sorted(
        xp.zeros((2, 10)), xp.ones(10), xp.zeros(10, dtype=int), 1, M_H, 0.0
    )
    with pytest.raises(ValueError, match="three velocity"):
        react(_neutralization(), flat, a, 1.0, VOLUME, masses={"H": M_H})
    with pytest.raises(ValueError, match="itself"):
        react(_neutralization(), a, a, 1.0, VOLUME, masses={"H": M_H})
    same = _cells(_maxwellian(rng, 10, M_H, 1.0), np.ones(10), 1, M_H)
    for dt in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="dt must be"):
            react(_neutralization(), a, same, dt, VOLUME, masses={"H": M_H})
    bad = _maxwellian(rng, 10, M_H, 1.0)
    bad[0, 3] = math.nan
    with pytest.raises(ValueError, match="finite"):
        react(
            _neutralization(),
            _cells(bad, np.ones(10), 1, M_H),
            same,
            1.0,
            VOLUME,
            masses={"H": M_H},
        )
    with pytest.raises(ValueError, match=">= 0"):
        react(
            _neutralization(),
            _cells(_maxwellian(rng, 10, M_H, 1.0), -np.ones(10), 1, M_H),
            same,
            1.0,
            VOLUME,
            masses={"H": M_H},
        )


def test_a_species_with_itself_reacts_at_half_the_pair_rate() -> None:
    """Events per step of (a, a): dt / V sum_{i<j} w sigma g, within 3 sigma."""
    rng = np.random.default_rng(21)
    num_cells, n = 10, 2000
    events, expected = 0, 0.0
    for trial in range(40):
        gas = _cells(_maxwellian(rng, n, M_H, 1.0), np.full(n, 1e6), num_cells, M_H)
        v, keys = xp.to_numpy(gas.velocities), xp.to_numpy(gas.keys)
        for cell in range(num_cells):
            rows = keys == cell
            g = np.linalg.norm(v[:, rows, None] - v[:, None, rows], axis=0)
            expected += 0.5 * float(np.sum(g)) * SIGMA * 1e6 * 1.0e-9 / VOLUME
        reaction = Reaction(("H", "H"), "elastic", CrossSection.constant(SIGMA))
        events += react(reaction, gas, gas, 1.0e-9, VOLUME, rng=make_rng(trial)).total
    assert expected > 1000
    assert abs(events - expected) < 3.0 * math.sqrt(expected)


def test_sparse_cells_round_the_candidates_up_at_random() -> None:
    """Under one candidate per cell: the rate still holds (rounded up at random)."""
    rng = np.random.default_rng(22)
    num_cells = 4000
    a = _cells(
        _maxwellian(rng, num_cells, M_H, 1.0), np.full(num_cells, 1e6), num_cells, M_H
    )
    b = _cells(
        _maxwellian(rng, num_cells, M_H, 1.0), np.full(num_cells, 1e6), num_cells, M_H
    )
    expected = _expected_weight(a, b, SIGMA, 1.0e-6, num_cells) / 1e6
    result = react(
        _neutralization(), a, b, 1.0e-6, VOLUME, masses={"H": M_H}, rng=make_rng(23)
    )
    assert expected > 200
    assert abs(result.total - expected) < 3.0 * math.sqrt(expected)


@pytest.mark.parametrize("incident", ["H-", "e", "H+"])
def test_no_event_below_the_threshold_whatever_the_cross_section(incident: str) -> None:
    """A cross section non-zero below energy_loss: no event, and the candidates counted."""
    n = 300
    rng = np.random.default_rng(24)
    if incident == "H-":
        mass, kind = M_H, "detachment"
        products = {"electron": "e"}
    elif incident == "e":
        mass, kind = ELECTRON_MASS, "ionization"
        products = {"electron": "e", "ion": "H+"}
    else:
        mass, kind = M_H, "ionization"
        products = {"electron": "e", "ion": "H+"}
    # 0.5 eV in the frame of the targets: below the 13.6 eV threshold
    velocities = _maxwellian(rng, n, mass, 1.0)
    velocities *= np.sqrt(2 * 0.5 * ELEMENTARY_CHARGE / mass) / np.linalg.norm(
        velocities, axis=0
    )
    a = _cells(velocities, np.full(n, 1e6), 1, mass)
    b = _cells(np.zeros((3, n)), np.full(n, 1e6), 1, M_H)
    reaction = Reaction(
        (incident, "H"),
        kind,
        CrossSection.constant(1e-16),
        products=products,
        energy_loss=13.6,
    )
    result = react(
        reaction,
        a,
        b,
        1.0e-9,
        VOLUME,
        masses={"e": ELECTRON_MASS, "H+": M_H},
        rng=make_rng(25),
    )
    assert result.total == 0
    assert result.below_threshold > 10
    assert result.created == {}
    assert np.all(xp.to_numpy(a.weights) == 1e6)
    assert np.all(xp.to_numpy(b.weights) == 1e6)


@pytest.mark.parametrize("sharing", ["uniform", "opal"])
def test_ionization_shares_the_energy_as_the_monte_carlo_collisions(
    sharing: str,
) -> None:
    """The secondary takes the fraction of the energy sharing: uniform or Opal."""
    n = 3000
    rng = np.random.default_rng(26)
    electrons = _maxwellian(rng, n, ELECTRON_MASS, 1.0)
    electrons *= np.sqrt(2 * 30.0 * ELEMENTARY_CHARGE / ELECTRON_MASS) / np.linalg.norm(
        electrons, axis=0
    )
    a = _cells(electrons, np.full(n, 1e6), 1, ELECTRON_MASS)
    b = _cells(np.zeros((3, n)), np.full(n, 1e6), 1, 40 * ATOMIC_MASS)
    reaction = Reaction(
        ("e", "Ar"),
        "ionization",
        CrossSection.constant(3e-20),
        products={"electron": "e", "ion": "Ar+"},
        energy_loss=15.76,
        energy_frame="lab",
        energy_sharing=sharing,
        sharing_energy=10.0 if sharing == "opal" else None,
    )
    result = react(
        reaction,
        a,
        b,
        2.0e-10,
        VOLUME,
        masses={"e": ELECTRON_MASS, "Ar+": 40 * ATOMIC_MASS},
        rng=make_rng(27),
    )
    secondary = (
        0.5
        * ELECTRON_MASS
        * np.sum(_joined(result.created["e"])[0] ** 2, axis=1)
        / ELEMENTARY_CHARGE
    )
    # 30 eV: no electron can ionize twice in a step
    fraction = secondary / (30.0 - 15.76)
    assert result.total > 200
    if sharing == "uniform":
        # uniform in [0, 1): mean 1/2, variance 1/12
        assert abs(np.mean(fraction) - 0.5) < 3.0 * math.sqrt(1 / 12 / fraction.size)
        assert np.max(fraction) > 0.9
    else:
        # Opal: at most half, with the median at w tan(arctan(E_r / 2w) / 2)
        assert np.max(fraction) <= 0.5 + 1e-12
        median = 10.0 * math.tan(0.5 * math.atan((30.0 - 15.76) / 20.0))
        assert np.median(secondary) == pytest.approx(median, rel=0.1)


def test_elastic_scattering_follows_the_model() -> None:
    """Vahedi-Surendra at 100 eV is forward-peaked; momentum and energy still kept."""
    n = 2000
    electrons = np.zeros((3, n))
    electrons[0] = math.sqrt(2 * 100.0 * ELEMENTARY_CHARGE / ELECTRON_MASS)
    a = _cells(electrons, np.full(n, 1e6), 1, ELECTRON_MASS)
    b = _cells(np.zeros((3, n)), np.full(n, 1e6), 1, 40 * ATOMIC_MASS)
    masses = {"e": ELECTRON_MASS, "Ar": 40 * ATOMIC_MASS}
    p0, e0 = _momentum_energy([a, b], {}, masses)
    cosines = {}
    for model in ("isotropic", "vahedi_surendra"):
        a = _cells(electrons, np.full(n, 1e6), 1, ELECTRON_MASS)
        b = _cells(np.zeros((3, n)), np.full(n, 1e6), 1, 40 * ATOMIC_MASS)
        reaction = Reaction(
            ("e", "Ar"),
            "elastic",
            CrossSection.constant(1e-19),
            energy_frame="lab",
            scattering=model,
        )
        result = react(reaction, a, b, 1.0e-11, VOLUME, rng=make_rng(28))
        p1, e1 = _momentum_energy([a, b], result.created, masses)
        assert np.max(np.abs(p1 - p0)) <= 1e-12 * np.linalg.norm(p0)
        assert e1 == pytest.approx(e0, rel=1e-12)
        v = xp.to_numpy(a.velocities)
        moved = v[0] != electrons[0]
        assert np.count_nonzero(moved) > 100
        cosines[model] = float(
            np.mean(v[0, moved] / np.linalg.norm(v[:, moved], axis=0))
        )
    assert abs(cosines["isotropic"]) < 0.1
    assert cosines["vahedi_surendra"] > 0.5


def test_scattering_and_sharing_are_checked() -> None:
    sigma = CrossSection.constant(SIGMA)
    with pytest.raises(ValueError, match="scattering must be one of"):
        Reaction(("a", "b"), "elastic", sigma, scattering="forward")
    with pytest.raises(ValueError, match="scattering is only for"):
        Reaction(("a", "b"), "charge_transfer", sigma, scattering="okhrimovskyy")
    with pytest.raises(ValueError, match="scattering is only for"):
        # ion impact: the products leave along the incident direction
        Reaction(
            ("H+", "Ar"),
            "ionization",
            sigma,
            products={"electron": "e", "ion": "Ar+"},
            scattering="okhrimovskyy",
        )
    with pytest.raises(ValueError, match="energy_sharing must be one of"):
        Reaction(
            ("e", "Ar"),
            "ionization",
            sigma,
            products={"electron": "e", "ion": "Ar+"},
            energy_sharing="half",
        )
    with pytest.raises(ValueError, match="only for ionization"):
        Reaction(("a", "b"), "elastic", sigma, energy_sharing="uniform")
    with pytest.raises(ValueError, match="needs sharing_energy"):
        Reaction(
            ("e", "Ar"),
            "ionization",
            sigma,
            products={"electron": "e", "ion": "Ar+"},
            energy_sharing="opal",
        )
    with pytest.raises(ValueError, match='only for energy_sharing="opal"'):
        Reaction(
            ("e", "Ar"),
            "ionization",
            sigma,
            products={"electron": "e", "ion": "Ar+"},
            sharing_energy=5.0,
        )
    electron_impact = Reaction(
        ("e", "Ar"),
        "ionization",
        sigma,
        products={"electron": "e", "ion": "Ar+"},
        scattering="okhrimovskyy",
    )
    assert electron_impact.electron_impact
