"""DSMC collisions against their exact rates, and their conservation laws.

Zero-dimensional cases: markers in a few cells of unit volume. With ``omega = 1``
(pseudo-Maxwell molecules, ``sigma g`` independent of ``g``) the relaxation rates of
isotropic (VHS) and VSS scattering are exact: the anisotropy ``T_x - T_perp`` decays at
``nu (1 - <P2(cos chi)>) / 2`` (``nu = n sigma g`` the collision rate of a marker;
``<P2> = 0`` for isotropic scattering, which makes it ``p / mu``), and the temperatures
of two species approach each other at ``2 m_a m_b / (m_a + m_b)^2 (nu_ab + nu_ba)``.
For other ``omega`` the anisotropy decays at ``p / mu`` of the first Chapman-Enskog
approximation, to about a percent.
"""

from __future__ import annotations

import math

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll.constants import ATOMIC_MASS, BOLTZMANN
from plasmacoll.coulomb import CellMarkers
from plasmacoll.dsmc import (
    ARGON,
    COPPER,
    Molecule,
    collide_inter,
    collide_intra,
    collision_rate_coefficient,
    mean_free_path,
    pair_parameters,
    thermal_conductivity,
    viscosity,
)

# NumPy markers: the CUDA versions of the kernels are checked against the Pyccel ones
# in test_dsmc_kernels.py
pytestmark = pytest.mark.skipif(
    xp.get_backend() == "cupy", reason="the DSMC physics tests use NumPy arrays"
)

DENSITY = 1.0e21
T0 = 300.0
#: Pseudo-Maxwell argon: the collision rate does not depend on the relative speed.
MAXWELL_AR = Molecule("Ar", ARGON.mass, ARGON.diameter, 1.0)
MAXWELL_CU = Molecule("Cu", COPPER.mass, COPPER.diameter, 1.0)


def _gas(velocities, cells, weight=None):
    """Markers spread evenly over ``cells`` cells of unit volume at ``DENSITY``."""
    num = velocities.shape[1]
    keys = np.repeat(np.arange(cells), num // cells)
    if weight is None:
        weight = DENSITY * cells / num
    weights = np.full(num, float(weight))
    return CellMarkers.from_sorted(velocities, weights, keys, cells, 1.0, 0.0)


def _maxwellian(rng, molecule, num, temperature=T0, scale=(1.0, 1.0, 1.0)):
    thermal = math.sqrt(BOLTZMANN * temperature / molecule.mass)
    return rng.normal(size=(3, num)) * thermal * np.asarray(scale)[:, None]


def _temperatures(velocities, mass):
    """The temperatures (K) of the three components."""
    centred = velocities - velocities.mean(axis=1, keepdims=True)
    return mass * np.mean(centred**2, axis=1) / BOLTZMANN


def _decay_rate(times, values):
    """The rate of ``values ~ exp(-rate t)`` by a least-squares fit of the logarithm."""
    return -np.polyfit(times, np.log(values), 1)[0]


def test_molecules_and_pairs():
    with pytest.raises(ValueError, match="omega"):
        Molecule("x", 1.0, 1.0, 0.3)
    with pytest.raises(ValueError, match="positive"):
        Molecule("x", 1.0, -1.0, 0.5)
    reduced, diameter, omega, alpha = pair_parameters(ARGON, COPPER)
    assert reduced == pytest.approx(
        ARGON.mass * COPPER.mass / (ARGON.mass + COPPER.mass)
    )
    assert diameter == pytest.approx(0.5 * (ARGON.diameter + COPPER.diameter))
    assert omega == pytest.approx(0.5 * (ARGON.omega + COPPER.omega))
    assert alpha == 1.0


def test_transport_coefficients_of_hard_spheres():
    """Hard spheres: the textbook mean free path, viscosity and conductivity."""
    sphere = Molecule("hs", 40.0 * ATOMIC_MASS, 4.0e-10, 0.5, reference_temperature=T0)
    d, m = sphere.diameter, sphere.mass
    assert mean_free_path(sphere, DENSITY, T0) == pytest.approx(
        1.0 / (math.sqrt(2.0) * math.pi * d**2 * DENSITY)
    )
    mu = 5.0 / 16.0 * math.sqrt(math.pi * m * BOLTZMANN * T0) / (math.pi * d**2)
    assert viscosity(sphere, T0) == pytest.approx(mu)
    assert viscosity(sphere, 4.0 * T0) == pytest.approx(2.0 * mu)
    assert thermal_conductivity(sphere, T0) == pytest.approx(3.75 * BOLTZMANN / m * mu)
    # VSS: the viscosity of isotropic scattering over 1 - <P2(cos chi)>
    alpha = 1.4
    assert viscosity(Molecule("vss", m, d, 0.5, alpha=alpha), T0) == pytest.approx(
        mu * (alpha + 1.0) * (alpha + 2.0) / (6.0 * alpha)
    )


def test_rate_coefficient_is_the_maxwellian_average_of_sigma_g():
    """``<sigma g>`` against a quadrature over the Maxwellian relative speeds."""
    reduced = pair_parameters(ARGON, COPPER)[0]
    temperature = 500.0
    from plasmacoll.metals import vhs_cross_section

    speeds = np.linspace(1.0, 2.0e4, 200001)
    a = reduced / (2.0 * BOLTZMANN * temperature)
    density = 4.0 * np.pi * (a / np.pi) ** 1.5 * speeds**2 * np.exp(-a * speeds**2)
    energy = 0.5 * reduced * speeds**2 / 1.602176634e-19
    _, diameter, omega, _ = pair_parameters(ARGON, COPPER)
    sigma = vhs_cross_section(energy, diameter, omega)
    expected = np.trapezoid(density * sigma * speeds, speeds)
    assert collision_rate_coefficient(ARGON, COPPER, temperature) == pytest.approx(
        expected, rel=1e-6
    )


def test_equal_weights_keep_momentum_and_energy_to_round_off():
    rng = np.random.default_rng(1)
    cells = 8
    ar = _maxwellian(rng, ARGON, 800, scale=(2.0, 1.0, 0.5))
    ar[0] += 300.0
    cu = _maxwellian(rng, COPPER, 400, temperature=3000.0)
    gas_ar, gas_cu = _gas(ar, cells), _gas(cu, cells, weight=DENSITY * cells / 800)

    def totals():
        momentum = ARGON.mass * ar.reshape(3, cells, -1).sum(axis=2) + (
            COPPER.mass * cu.reshape(3, cells, -1).sum(axis=2)
        )
        energy = ARGON.mass * (ar**2).reshape(3, cells, -1).sum(axis=(0, 2)) + (
            COPPER.mass * (cu**2).reshape(3, cells, -1).sum(axis=(0, 2))
        )
        return momentum, energy

    momentum, energy = totals()
    before = ar.copy()
    counts = collide_intra(gas_ar, ARGON, 2e-6, 1.0, rng=rng)
    counts_inter = collide_inter(gas_ar, gas_cu, ARGON, COPPER, 2e-6, 1.0, rng=rng)
    assert counts.sum() > 100 and counts_inter.sum() > 50
    assert not np.array_equal(ar, before)
    after_momentum, after_energy = totals()
    scale = ARGON.mass * 1000.0 * ar.shape[1] / cells
    np.testing.assert_allclose(after_momentum, momentum, rtol=0.0, atol=1e-12 * scale)
    np.testing.assert_allclose(after_energy, energy, rtol=1e-13)


def test_collision_rate_is_n_sigma_g():
    """The collisions per step are ``n^2 <sigma g> V dt / 2`` and ``n_a n_b <sigma g> V dt``."""
    rng = np.random.default_rng(2)
    cells, num = 50, 20000
    ar = _maxwellian(rng, ARGON, num)
    cu = _maxwellian(rng, COPPER, num // 2)
    gas_ar = _gas(ar, cells)
    gas_cu = _gas(cu, cells, weight=DENSITY * cells / num)  # n_Cu = n_Ar / 2
    dt, steps = 2e-8, 20
    intra = sum(
        int(collide_intra(gas_ar, ARGON, dt, 1.0, rng=rng).sum()) for _ in range(steps)
    )
    inter = sum(
        int(collide_inter(gas_ar, gas_cu, ARGON, COPPER, dt, 1.0, rng=rng).sum())
        for _ in range(steps)
    )
    volume = cells * 1.0
    expected_intra = 0.5 * DENSITY**2 * collision_rate_coefficient(ARGON, ARGON, T0)
    expected_inter = 0.5 * DENSITY**2 * collision_rate_coefficient(ARGON, COPPER, T0)
    weight = DENSITY * cells / num
    expected_intra *= volume * dt * steps / weight
    expected_inter *= volume * dt * steps / weight
    # each count is Poisson: four standard deviations
    assert abs(intra - expected_intra) < 4.0 * math.sqrt(expected_intra)
    assert abs(inter - expected_inter) < 4.0 * math.sqrt(expected_inter)


def _anisotropy_decay_rate(molecule, rate, seed):
    """The measured decay rate of ``T_x - T_perp`` from ``T_x = 1.6 T``, ``T_perp = 0.7 T``.

    200 000 markers in 100 cells, 20 steps of ``0.05 / rate``: the fit is good to about
    two percent (the fluctuations of the anisotropy of a finite gas).
    """
    rng = np.random.default_rng(seed)
    cells, num = 100, 200000
    scale = (math.sqrt(1.6), math.sqrt(0.7), math.sqrt(0.7))
    velocities = _maxwellian(rng, molecule, num, scale=scale)
    gas = _gas(velocities, cells)
    dt = 0.05 / rate
    times, anisotropy = [], []
    for step in range(21):
        temperature = _temperatures(velocities, molecule.mass)
        times.append(step * dt)
        anisotropy.append(temperature[0] - 0.5 * (temperature[1] + temperature[2]))
        collide_intra(gas, molecule, dt, 1.0, rng=rng)
    return _decay_rate(np.array(times), np.array(anisotropy))


@pytest.mark.parametrize("alpha", [1.0, 1.6])
def test_anisotropy_of_pseudo_maxwell_molecules_decays_at_the_exact_rate(alpha):
    molecule = Molecule("Ar", ARGON.mass, ARGON.diameter, 1.0, alpha=alpha)
    nu = DENSITY * collision_rate_coefficient(molecule, molecule, T0)
    # <P2(cos chi)> of cos chi = 2 R^(1/alpha) - 1
    mean_cos2 = 4.0 * alpha / (alpha + 2.0) - 4.0 * alpha / (alpha + 1.0) + 1.0
    rate = 0.5 * nu * (1.0 - 0.5 * (3.0 * mean_cos2 - 1.0))
    # which is p / mu of the VSS viscosity, exact for pseudo-Maxwell molecules
    mu = viscosity(molecule, T0)
    assert rate == pytest.approx(DENSITY * BOLTZMANN * T0 / mu, rel=1e-12)
    assert _anisotropy_decay_rate(molecule, rate, 3) == pytest.approx(rate, rel=0.03)


def test_anisotropy_of_vhs_argon_decays_at_p_over_mu():
    """Argon (omega = 0.81): the first Chapman-Enskog rate ``p / mu``."""
    rate = DENSITY * BOLTZMANN * T0 / viscosity(ARGON, T0)
    assert _anisotropy_decay_rate(ARGON, rate, 4) == pytest.approx(rate, rel=0.05)


@pytest.mark.parametrize("weight_ratio", [1.0, 4.0])
def test_two_species_exchange_energy_at_the_exact_rate(weight_ratio):
    """Pseudo-Maxwell Ar and Cu: ``T_Ar - T_Cu`` decays at the exact rate, any weights."""
    rng = np.random.default_rng(5)
    # the fitted rate scatters by 1.4 % from seed to seed at the weight ratio 4
    cells, num = 20, 160_000
    ar = _maxwellian(rng, MAXWELL_AR, num, temperature=600.0)
    cu = _maxwellian(rng, MAXWELL_CU, num, temperature=200.0)
    density_cu = 0.5 * DENSITY
    gas_ar = _gas(ar, cells)
    gas_cu = _gas(cu, cells, weight=density_cu * cells / num)
    if weight_ratio != 1.0:
        gas_cu = _gas(cu[:, : num // 4], cells, weight=density_cu * cells / (num // 4))
        cu = gas_cu.velocities
    sigma_g = collision_rate_coefficient(MAXWELL_AR, MAXWELL_CU, T0)
    ma, mb = MAXWELL_AR.mass, MAXWELL_CU.mass
    rate = 2.0 * ma * mb / (ma + mb) ** 2 * sigma_g * (DENSITY + density_cu)
    dt = 0.02 / rate
    times, difference = [], []
    for step in range(76):
        times.append(step * dt)
        difference.append(_temperatures(ar, ma).mean() - _temperatures(cu, mb).mean())
        collide_inter(gas_ar, gas_cu, MAXWELL_AR, MAXWELL_CU, dt, 1.0, rng=rng)
    measured = _decay_rate(np.array(times), np.array(difference))
    assert measured == pytest.approx(rate, rel=0.05)


def test_a_non_maxwellian_relaxes_to_a_maxwellian():
    """A shell of equal speeds becomes a Maxwellian: normal components, same energy."""
    rng = np.random.default_rng(6)
    cells, num = 20, 20000
    directions = rng.normal(size=(3, num))
    directions /= np.linalg.norm(directions, axis=0)
    speed = math.sqrt(3.0 * BOLTZMANN * T0 / ARGON.mass)
    velocities = speed * directions
    gas = _gas(velocities, cells)
    energy = np.sum(velocities**2)
    nu = DENSITY * collision_rate_coefficient(ARGON, ARGON, T0)

    def kurtosis():
        return np.mean(velocities**4) / np.mean(velocities**2) ** 2

    assert kurtosis() == pytest.approx(1.8, rel=0.02)  # 9/5 for a shell
    for _ in range(40):
        collide_intra(gas, ARGON, 0.25 / nu, 1.0, rng=rng)
    assert kurtosis() == pytest.approx(3.0, abs=0.06)
    assert np.sum(velocities**2) == pytest.approx(energy, rel=1e-12)


def test_reduce_scales_the_rates_to_the_global_density():
    """``reduce`` doubling the cell weights (two ranks with the same markers) doubles the rate."""
    rng = np.random.default_rng(7)
    cells, num = 10, 10000
    velocities = _maxwellian(rng, ARGON, num)
    keys = np.repeat(np.arange(cells), num // cells)
    weights = np.full(num, DENSITY * cells / num)

    def double(array):
        array *= 2.0

    shared = CellMarkers.from_sorted(
        velocities, weights, keys, cells, 1.0, 0.0, reduce=double
    )
    alone = CellMarkers.from_sorted(velocities.copy(), weights, keys, cells, 1.0, 0.0)
    dt = 1e-8
    # 2400 collisions or more each: the ratio scatters by 1.8 %
    counts_shared = sum(
        int(collide_intra(shared, ARGON, dt, 1.0, rng=rng).sum()) for _ in range(160)
    )
    counts_alone = sum(
        int(collide_intra(alone, ARGON, dt, 1.0, rng=rng).sum()) for _ in range(160)
    )
    assert counts_shared / counts_alone == pytest.approx(2.0, rel=0.08)


def test_checks_and_empty_cells():
    rng = np.random.default_rng(8)
    flat = CellMarkers.from_sorted(
        np.zeros((2, 4)), np.ones(4), np.zeros(4, dtype=np.int64), 1, 1.0, 0.0
    )
    with pytest.raises(ValueError, match="three"):
        collide_intra(flat, ARGON, 1e-6, 1.0, rng=rng)
    a = _gas(_maxwellian(rng, ARGON, 40), 2)
    b = _gas(_maxwellian(rng, ARGON, 40), 4)
    with pytest.raises(ValueError, match="same cells"):
        collide_inter(a, b, ARGON, ARGON, 1e-6, 1.0, rng=rng)
    # cells of fewer than two markers, or markers at rest, do not collide
    keys = np.array([1, 2, 2], dtype=np.int64)
    sparse = CellMarkers.from_sorted(np.zeros((3, 3)), np.ones(3), keys, 3, 1.0, 0.0)
    counts = collide_intra(sparse, ARGON, 1.0, 1.0)
    assert counts.tolist() == [0, 0, 0]
