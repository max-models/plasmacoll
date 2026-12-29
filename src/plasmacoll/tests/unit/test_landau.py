"""The metriplectic Landau collisions: conservation, entropy, and the NRL rates.

Markers in a few cells of unit volume, collided with `collide_intra` and
`collide_inter`. The regularised score makes the relaxation rates slower than the
NRL ones at a finite number of markers per cell: about 13 % at 10^3 markers with
Silverman's width (the coefficient itself agrees to 1 % with the exact score of a
bi-Maxwellian), so the rate tests allow 20 %.
"""

from __future__ import annotations

import warnings

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import landau
from plasmacoll.constants import (
    ELECTRON_MASS,
    ELEMENTARY_CHARGE,
    PROTON_MASS,
    VACUUM_PERMITTIVITY,
)
from plasmacoll.coulomb import CellMarkers, relaxation_rate
from plasmacoll.landau import (
    SELF_FLOOR,
    SELF_FRACTION,
    SILVERMAN,
    bandwidth,
    collide_inter,
    collide_intra,
    entropy,
    landau_coefficient,
    self_weights,
)

# NumPy markers: the CUDA versions of the kernels are checked against the Pyccel ones
# in test_landau_kernels.py
pytestmark = pytest.mark.skipif(
    xp.get_backend() == "cupy", reason="the Landau physics tests use NumPy arrays"
)

E = ELEMENTARY_CHARGE
DENSITY = 1.0e20
LOG = 10.0


def _cells(velocities, weights, counts, mass, charge, reduce=None):
    """The markers, in cell order, with ``counts`` markers per cell."""
    keys = np.repeat(np.arange(len(counts)), counts)
    return CellMarkers.from_sorted(
        velocities, weights, keys, len(counts), mass, charge, reduce=reduce
    )


def _maxwellian(rng, mass, temperature, count, drift=0.0):
    """``(3, count)`` velocities of a Maxwellian at ``temperature`` (eV)."""
    velocities = rng.normal(0.0, np.sqrt(temperature * E / mass), (3, count))
    velocities[0] += drift
    return velocities


def _per_cell(cells, values):
    """The sum of ``values`` (one per marker) in every cell."""
    return np.bincount(cells.keys, weights=values, minlength=cells.num_cells)


def _momentum(cells):
    """The momentum of every cell, ``(3, cells)``."""
    return np.stack(
        [
            _per_cell(cells, cells.mass * cells.weights * cells.velocities[d])
            for d in range(3)
        ]
    )


def _energy(cells):
    """The kinetic energy of every cell."""
    return _per_cell(
        cells, 0.5 * cells.mass * cells.weights * np.sum(cells.velocities**2, axis=0)
    )


def _temperature(velocities, mass):
    """The temperature (eV) of equal-weight markers about their mean velocity."""
    spread = velocities - np.mean(velocities, axis=1, keepdims=True)
    return mass * np.mean(np.sum(spread**2, axis=0)) / (3.0 * E)


def _isotropisation_rate(t_par, t_perp, mass):
    """The NRL isotropisation rate of a bi-Maxwellian of one species (SI, eV)."""
    anisotropy = t_perp / t_par - 1.0
    factor = (
        -3.0 + (anisotropy + 3.0) * np.arctan(np.sqrt(anisotropy)) / np.sqrt(anisotropy)
    ) / anisotropy**2
    return (
        E**4
        * DENSITY
        * LOG
        / (
            8.0
            * np.pi**1.5
            * VACUUM_PERMITTIVITY**2
            * np.sqrt(mass)
            * (t_par * E) ** 1.5
        )
        * factor
    )


#: Markers per cell: empty, single, a pair and larger counts.
COUNTS = np.array([0, 1, 2, 7, 40, 25])


def _electrons(seed, counts=COUNTS):
    """Anisotropic electrons of unequal weights in the cells of ``counts``."""
    rng = np.random.default_rng(seed)
    count = int(np.sum(counts))
    velocities = rng.normal(size=(3, count)) * np.array([[2e6], [1e6], [1e6]])
    weights = rng.uniform(0.5, 1.5, count) * 1e12
    return _cells(velocities, weights, counts, ELECTRON_MASS, -E)


def _nu(cells):
    """The NRL electron-electron rate of the cells of `_electrons` (1/s)."""
    temperature = float(np.max(cells.temperature()))
    density = float(np.max(cells.weight)) / 1e-6
    return relaxation_rate(
        -E, ELECTRON_MASS, temperature, -E, ELECTRON_MASS, density, temperature, LOG
    )


# Conservation and entropy ------------------------------------------------#


@pytest.mark.parametrize("scheme", ["discrete_gradient", "midpoint"])
def test_implicit_schemes_keep_momentum_and_energy_in_every_cell(scheme):
    """Unequal weights, empty and single-marker cells: both kept to the solver tolerance."""
    cells = _electrons(1)
    momentum, energy = _momentum(cells), _energy(cells)
    dt = 0.05 / _nu(cells)
    for _ in range(5):
        collide_intra(cells, dt, 1e-6, LOG, scheme=scheme, tolerance=1e-13)
    scale = np.max(np.abs(momentum))
    np.testing.assert_allclose(_momentum(cells), momentum, rtol=0, atol=1e-13 * scale)
    np.testing.assert_allclose(_energy(cells), energy, rtol=1e-12)
    # the collisions did something
    assert np.max(np.abs(cells.velocities - _electrons(1).velocities)) > 1e3


def test_explicit_step_keeps_momentum_and_energy_to_first_order():
    """Momentum to round-off; the energy error falls with dt."""
    errors = []
    for fraction in (0.02, 0.01):
        cells = _electrons(2)
        momentum, energy = _momentum(cells), _energy(cells)
        dt = fraction / _nu(cells)
        for _ in range(round(0.04 / fraction)):
            assert collide_intra(cells, dt, 1e-6, LOG, scheme="explicit") == 1
        scale = np.max(np.abs(momentum))
        np.testing.assert_allclose(
            _momentum(cells), momentum, rtol=0, atol=1e-13 * scale
        )
        errors.append(np.max(np.abs(_energy(cells)[2:] / energy[2:] - 1.0)))
    assert errors[1] < 0.7 * errors[0]


@pytest.mark.parametrize("self_weight", [None, 1.0])
def test_discrete_gradient_entropy_never_decreases(self_weight):
    """In every cell and every step, for a fixed Gaussian width and self weight."""
    cells = _electrons(3)
    dt = 0.02 / _nu(cells)
    width = 4e5
    previous = entropy(cells, width, self_weight)
    for _ in range(10):
        collide_intra(
            cells,
            dt,
            1e-6,
            LOG,
            width=width,
            self_weight=self_weight,
            tolerance=1e-13,
        )
        current = entropy(cells, width, self_weight)
        assert np.all(current - previous >= -1e-12 * np.abs(previous))
        previous = current


def test_inter_keeps_the_momentum_and_energy_of_both_species():
    """Electrons and protons: the exchange between the species is exact per cell."""
    rng = np.random.default_rng(4)
    counts_a, counts_b = np.array([3, 0, 30, 12]), np.array([5, 4, 0, 20])
    va = _maxwellian(rng, ELECTRON_MASS, 2.0, int(counts_a.sum()), drift=3e5)
    vb = _maxwellian(rng, PROTON_MASS, 4.0, int(counts_b.sum()))
    a = _cells(
        va, rng.uniform(0.5, 1.5, va.shape[1]) * 1e12, counts_a, ELECTRON_MASS, -E
    )
    b = _cells(vb, rng.uniform(0.5, 1.5, vb.shape[1]) * 1e12, counts_b, PROTON_MASS, E)
    momentum = _momentum(a) + _momentum(b)
    energy = _energy(a) + _energy(b)
    electrons_before = _energy(a).copy()
    for _ in range(5):
        collide_inter(a, b, 1e-11, 1e-6, LOG, tolerance=1e-13)
    scale = np.max(np.abs(_momentum(a)))
    np.testing.assert_allclose(
        _momentum(a) + _momentum(b), momentum, rtol=0, atol=1e-12 * scale
    )
    np.testing.assert_allclose(_energy(a) + _energy(b), energy, rtol=1e-12)
    # the species exchanged energy in the cells holding both
    assert np.all(np.abs(_energy(a)[[0, 3]] / electrons_before[[0, 3]] - 1.0) > 1e-6)
    np.testing.assert_array_equal(_energy(a)[1:3], electrons_before[1:3])


# Rates ---------------------------------------------------------------#


def test_coefficient_gives_the_nrl_isotropisation_rate_with_the_exact_score():
    """With the score of the bi-Maxwellian itself, the drift is the NRL rate to 1 %."""
    from plasmacoll.landau import _cell_coef, _drift

    rng = np.random.default_rng(1)
    count = 6000
    variances = np.array([[2.0], [2.0], [1.0]]) * E / PROTON_MASS
    velocities = rng.normal(size=(3, count)) * np.sqrt(variances)
    cells = _cells(velocities, np.full(count, DENSITY / count), [count], PROTON_MASS, E)
    coef = _cell_coef(cells, cells, 1.0, LOG, 0.01)
    score = -velocities / variances / PROTON_MASS
    acceleration = (
        -coef[0]
        / PROTON_MASS
        * _drift(cells, cells, velocities, velocities, score, score, np.zeros(1))
    )
    rate = PROTON_MASS / E * 2.0 * np.mean(velocities[2] * acceleration[2])
    assert rate == pytest.approx(
        2.0 * _isotropisation_rate(1.0, 2.0, PROTON_MASS), rel=0.02
    )


def test_bi_maxwellian_isotropises_near_the_nrl_rate():
    """``T_perp = 2 T_par`` with 10^3 markers per cell relaxes within 5 % of the NRL rate."""
    rng = np.random.default_rng(2)
    per_cell, num_cells, steps = 1000, 4, 20
    count = per_cell * num_cells
    velocities = np.empty((3, count))
    velocities[:2] = rng.normal(0.0, np.sqrt(2.0 * E / PROTON_MASS), (2, count))
    velocities[2] = rng.normal(0.0, np.sqrt(E / PROTON_MASS), count)
    cells = _cells(
        velocities,
        np.full(count, DENSITY * num_cells / count),
        [per_cell] * num_cells,
        PROTON_MASS,
        E,
    )
    start_par = PROTON_MASS * np.mean(velocities[2] ** 2) / E
    start_perp = PROTON_MASS * np.mean(velocities[:2] ** 2) / E
    theory_par, theory_perp = start_par, start_perp
    dt = 0.05 / _isotropisation_rate(1.0, 2.0, PROTON_MASS) / steps
    for _ in range(steps):
        change = (
            dt
            * _isotropisation_rate(theory_par, theory_perp, PROTON_MASS)
            * (theory_perp - theory_par)
        )
        theory_par, theory_perp = theory_par + 2 * change, theory_perp - change
        collide_intra(cells, dt, 1.0, LOG)
    par = PROTON_MASS * np.mean(velocities[2] ** 2) / E
    perp = PROTON_MASS * np.mean(velocities[:2] ** 2) / E
    ratio = np.log((perp - par) / (start_perp - start_par)) / np.log(
        (theory_perp - theory_par) / (start_perp - start_par)
    )
    assert 0.93 < ratio < 1.05


def test_coefficient_gives_the_nrl_exchange_rate_with_the_exact_score():
    """With the scores of the Maxwellians, a hot light and a cold heavy species exchange
    energy at the NRL rate to 3 %.
    """
    from plasmacoll.landau import _cell_coef, _drift

    rng = np.random.default_rng(5)
    count = 4000
    ma, mb, ta, tb = PROTON_MASS, 16 * PROTON_MASS, 2.0, 1.0
    va, vb = _maxwellian(rng, ma, ta, count), _maxwellian(rng, mb, tb, count)
    weights = np.full(count, DENSITY / count)
    a = _cells(va, weights, [count], ma, E)
    b = _cells(vb, weights, [count], mb, E)
    coef = _cell_coef(a, b, 1.0, LOG, 0.01)
    drift = _drift(a, b, va, vb, -va / (ta * E), -vb / (tb * E), np.zeros(1))
    heating = -coef[0] * np.sum(weights * np.sum(va * drift, axis=0))
    nu = relaxation_rate(E, ma, ta, E, mb, DENSITY, tb, LOG)
    assert heating == pytest.approx(-1.5 * DENSITY * E * nu * (ta - tb), rel=0.03)


def test_two_ion_species_exchange_energy_near_the_nrl_rate():
    """Protons at 2 eV and ions of 4 proton masses at 1 eV, the first 10 % of the relaxation.

    With the default self weights the exchange runs at about 0.9 of the NRL rate at 500
    markers per cell (0.63 with the full Gaussian sum). The NRL rate holds for
    Maxwellians: without collisions within each species the core of the hot species
    cools first and the exchange slows, and the binary collisions of
    `plasmacoll.coulomb` give 0.9 too.
    """
    rng = np.random.default_rng(5)
    per_cell, num_cells, steps = 500, 2, 10
    count = per_cell * num_cells
    ma, mb = PROTON_MASS, 4 * PROTON_MASS
    ta, tb = 2.0, 1.0
    va, vb = _maxwellian(rng, ma, ta, count), _maxwellian(rng, mb, tb, count)
    weights = np.full(count, DENSITY * num_cells / count)
    a = _cells(va, weights, [per_cell] * num_cells, ma, E)
    b = _cells(vb, weights, [per_cell] * num_cells, mb, E)
    start = _temperature(va, ma) - _temperature(vb, mb)
    nu = relaxation_rate(E, ma, ta, E, mb, DENSITY, tb, LOG) + relaxation_rate(
        E, mb, tb, E, ma, DENSITY, ta, LOG
    )
    dt = 0.1 / nu / steps
    for _ in range(steps):
        collide_inter(a, b, dt, 1.0, LOG)
    simulated = _temperature(va, ma) - _temperature(vb, mb)
    ratio = np.log(simulated / start) / -0.1
    assert 0.85 < ratio < 1.05


def test_a_maxwellian_stays_maxwellian():
    """An isotropic Maxwellian keeps its temperature per component."""
    rng = np.random.default_rng(6)
    count = 1500
    velocities = _maxwellian(rng, PROTON_MASS, 1.0, count)
    cells = _cells(velocities, np.full(count, DENSITY / count), [count], PROTON_MASS, E)
    before = PROTON_MASS * np.mean(velocities**2, axis=1) / E
    dt = 0.1 / relaxation_rate(E, PROTON_MASS, 1.0, E, PROTON_MASS, DENSITY, 1.0, LOG)
    for _ in range(5):
        collide_intra(cells, dt, 1.0, LOG)
    after = PROTON_MASS * np.mean(velocities**2, axis=1) / E
    np.testing.assert_allclose(after, before, rtol=0.03)


def test_reduce_scales_the_rates_to_the_weights_of_all_ranks():
    """Two identical ranks collide as one rank with twice the weights."""
    rng = np.random.default_rng(9)
    velocities = _maxwellian(rng, PROTON_MASS, 2.0, 400)
    velocities[0, :200] *= 1.5
    weights = np.full(400, 1e15)

    def double(array):
        array *= 2.0

    shared = _cells(velocities.copy(), weights, [200, 200], PROTON_MASS, E, double)
    alone = _cells(velocities.copy(), 2.0 * weights, [200, 200], PROTON_MASS, E)
    collide_intra(shared, 1e-9, 1.0, LOG)
    collide_intra(alone, 1e-9, 1.0, LOG)
    np.testing.assert_allclose(
        shared.velocities,
        alone.velocities,
        rtol=0,
        atol=1e-12 * np.max(np.abs(velocities)),
    )


# Options and errors ----------------------------------------------------#


def test_bandwidth_is_silverman_or_fixed():
    """Silverman's width from the spread and count of every cell, or one fixed width."""
    rng = np.random.default_rng(7)
    velocities = _maxwellian(rng, PROTON_MASS, 1.0, 500)
    cells = _cells(velocities, np.ones(500), [0, 500], PROTON_MASS, E)
    sigma = np.sqrt(np.mean(np.var(velocities, axis=1)))
    width = bandwidth(cells)
    assert width[1] == pytest.approx(SILVERMAN * sigma * 500 ** (-1 / 7), rel=1e-12)
    # the empty cell gets the floor
    floor = np.sqrt(0.01 * E / PROTON_MASS)
    assert width[0] == pytest.approx(SILVERMAN * floor)
    np.testing.assert_array_equal(bandwidth(cells, 3e4), [3e4, 3e4])


def test_self_weights_follow_the_density_of_the_others():
    """``fraction (N - 1) (eps^2 / (sigma^2 + eps^2))^(3/2)`` between the floor and 1."""
    rng = np.random.default_rng(8)
    velocities = _maxwellian(rng, PROTON_MASS, 1.0, 2501)
    cells = _cells(velocities, np.ones(2501), [1, 500, 2000], PROTON_MASS, E)
    alpha = self_weights(cells)
    sigma = np.sqrt(np.mean(np.var(velocities[:, 1:501], axis=1)))
    eps = SILVERMAN * sigma * 500 ** (-1 / 7)
    expected = SELF_FRACTION * 499 * (eps**2 / (sigma**2 + eps**2)) ** 1.5
    assert alpha[1] == pytest.approx(expected, rel=1e-12)
    assert alpha[0] == SELF_FLOOR
    assert alpha[1] < alpha[2] < 1.0
    np.testing.assert_array_equal(self_weights(cells, fraction=1.0), [SELF_FLOOR, 1, 1])
    # a fixed width enters the ratio, and a weight of 1 is the full Gaussian sum
    assert self_weights(cells, 10 * eps)[1] > alpha[1]
    full = entropy(cells, self_weight=1.0)
    assert np.all(entropy(cells) > full)


def test_landau_coefficient():
    """``q_a^2 q_b^2 lnL / (8 pi eps0^2)``."""
    value = landau_coefficient(E, 2 * E, 10.0)
    expected = 4 * E**4 * 10.0 / (8 * np.pi * VACUUM_PERMITTIVITY**2)
    assert value == pytest.approx(expected, rel=1e-14)


def test_computed_coulomb_logarithm_and_widths_per_species():
    """No Coulomb logarithm given: the NRL one per cell; a width pair for two species."""
    rng = np.random.default_rng(8)
    a = _cells(
        _maxwellian(rng, ELECTRON_MASS, 2.0, 20),
        np.full(20, 1e12),
        [20],
        ELECTRON_MASS,
        -E,
    )
    b = _cells(
        _maxwellian(rng, PROTON_MASS, 2.0, 20), np.full(20, 1e12), [20], PROTON_MASS, E
    )
    energy = _energy(a) + _energy(b)
    collide_inter(a, b, 1e-10, 1e-6, width=(2e5, 5e3), tolerance=1e-13)
    collide_intra(a, 1e-10, 1e-6)
    np.testing.assert_allclose(_energy(a) + _energy(b), energy, rtol=1e-11)


def test_errors_and_the_warning_of_a_step_that_does_not_converge():
    """Two velocity components, different cells, an unknown scheme; too large a dt."""
    cells = _electrons(10)
    two = CellMarkers.from_sorted(
        np.zeros((2, 3)), np.ones(3), np.zeros(3, dtype=np.int64), 1, ELECTRON_MASS, -E
    )
    with pytest.raises(ValueError, match="three velocity components"):
        collide_intra(two, 1e-9, 1.0, LOG)
    with pytest.raises(ValueError, match="same cells"):
        collide_inter(cells, two, 1e-9, 1.0, LOG)
    with pytest.raises(ValueError, match="scheme"):
        collide_intra(cells, 1e-9, 1.0, LOG, scheme="leapfrog")
    with pytest.warns(RuntimeWarning, match="did not converge"):
        collide_intra(cells, 3.0 / _nu(cells), 1e-6, LOG, max_iterations=3)


def test_a_light_beam_in_a_heavy_background_converges_and_slows_down():
    """Beam markers of 1e-6 the background weight: no round-off stall, the NRL drag.

    The drag of one sample scatters by about 15 %, so the mean of six is compared.
    """
    import math

    num_cells, background_count, beam_count, steps = 2, 1000, 600, 10
    speed = 2.0 * np.sqrt(2.0 * E / PROTON_MASS)
    erf = np.vectorize(math.erf)

    def slowing_rate(v):
        x = v**2 / (2.0 * E / PROTON_MASS)
        psi = erf(np.sqrt(x)) - 2.0 * np.sqrt(x / np.pi) * np.exp(-x)
        return (
            2.0
            * psi
            * E**4
            * LOG
            * DENSITY
            / (4.0 * np.pi * VACUUM_PERMITTIVITY**2 * PROTON_MASS**2 * v**3)
        )

    dt = 0.2 / slowing_rate(speed) / steps
    ratios = []
    for seed in range(11, 17):
        rng = np.random.default_rng(seed)
        background = _maxwellian(rng, PROTON_MASS, 1.0, background_count)
        beam = _maxwellian(rng, PROTON_MASS, 1.0, beam_count, drift=speed)
        w_background = np.full(background_count, DENSITY * num_cells / background_count)
        w_beam = np.full(beam_count, 1e-6 * DENSITY * num_cells / beam_count)
        counts_bg = [background_count // num_cells] * num_cells
        counts_beam = [beam_count // num_cells] * num_cells
        a = _cells(beam, w_beam, counts_beam, PROTON_MASS, E)
        b = _cells(background, w_background, counts_bg, PROTON_MASS, E)
        momentum = _momentum(a) + _momentum(b)
        expected = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for _ in range(steps):
                speeds = np.sqrt(np.sum(beam**2, axis=0))
                expected -= dt * np.mean(slowing_rate(speeds) * beam[0])
                assert collide_inter(a, b, dt, 1.0, LOG) < 30
        np.testing.assert_allclose(
            _momentum(a) + _momentum(b),
            momentum,
            rtol=0,
            atol=1e-12 * np.max(np.abs(momentum)),
        )
        ratios.append((np.mean(beam[0]) - speed) / expected)
    assert 0.9 < np.mean(ratios) < 1.1


def test_anderson_acceleration_converges_where_plain_iteration_does_not():
    """At nu dt = 0.2 plain iteration stalls; the accelerated one converges and keeps energy."""
    steps = {}
    for acceleration in (0, 10):
        cells = _electrons(12)
        energy = _energy(cells)
        dt = 0.2 / _nu(cells)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            steps[acceleration] = collide_intra(
                cells,
                dt,
                1e-6,
                LOG,
                acceleration=acceleration,
                tolerance=1e-12,
                halvings=0,
            )
        if acceleration:
            assert not caught
            np.testing.assert_allclose(_energy(cells), energy, rtol=1e-11)
        else:
            assert caught
    # the plain iteration stalls and stops early
    assert steps[0] < 50


def test_a_slow_electron_among_ions_is_resolved_by_half_steps():
    """A slow electron scatters off cold ions ~(v_th / v)^3 faster than the rest.

    At 1/50 of the thermal speed its step is too long for the fixed point; the
    halved steps converge and keep momentum and energy.
    """
    count, weight, volume = 250, 1.6e11, 4e-6
    argon = 39.948 * 1.66054e-27
    results = {}
    for halvings in (0, 6):
        rng = np.random.default_rng(13)
        electrons = _maxwellian(rng, ELECTRON_MASS, 4.0, count)
        electrons[:, 0] = [-13740.0, -856.0, 9025.0]
        ions = _maxwellian(rng, argon, 0.5, count)
        a = _cells(electrons, np.full(count, weight), [count], ELECTRON_MASS, -E)
        b = _cells(ions, np.full(count, weight), [count], argon, E)
        total = _energy(a) + _energy(b)
        momentum = _momentum(a) + _momentum(b)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results[halvings] = collide_inter(a, b, 3e-10, volume, halvings=halvings)
        if halvings:
            assert not caught
            np.testing.assert_allclose(_energy(a) + _energy(b), total, rtol=1e-11)
            np.testing.assert_allclose(
                _momentum(a) + _momentum(b),
                momentum,
                rtol=0,
                atol=1e-11 * np.max(np.abs(_momentum(a))),
            )
        else:
            assert caught
    assert results[6] > results[0]


def test_only_the_cells_that_do_not_converge_take_half_steps():
    """A slow electron in one cell: the other cell ends as if it collided alone."""
    count, weight, volume = 250, 1.6e11, 4e-6
    argon = 39.948 * 1.66054e-27
    rng = np.random.default_rng(13)
    electrons = _maxwellian(rng, ELECTRON_MASS, 4.0, 2 * count)
    electrons[:, count] = [-13740.0, -856.0, 9025.0]
    ions = _maxwellian(rng, argon, 0.5, 2 * count)

    def collide(cells):
        chosen = slice(0, count) if cells == [count] else slice(None)
        a = _cells(
            electrons[:, chosen].copy(),
            np.full(sum(cells), weight),
            cells,
            ELECTRON_MASS,
            -E,
        )
        b = _cells(ions[:, chosen].copy(), np.full(sum(cells), weight), cells, argon, E)
        evaluations = collide_inter(a, b, 3e-10, volume, coulomb_log=LOG)
        return a.velocities, evaluations

    both, evaluations = collide([count, count])
    alone, evaluations_alone = collide([count])
    # to the tolerance of the iteration, 1e-10 of the Gaussian width
    np.testing.assert_allclose(both[:, :count], alone, rtol=0, atol=1e-4)
    assert evaluations > evaluations_alone


def _hipims_cells(seed, counts_e, counts_i):
    """Electrons at 6/3/3 eV and Ar+ at 0.5 eV, 1e19 m^-3 at 250 markers in 4e-6 m^3."""
    argon, weight = 39.948 * 1.66054e-27, 1.6e11
    rng = np.random.default_rng(seed)
    electrons = rng.normal(size=(3, sum(counts_e))) * np.sqrt(
        np.array([[6.0], [3.0], [3.0]]) * E / ELECTRON_MASS
    )
    ions = _maxwellian(rng, argon, 0.5, sum(counts_i))
    return (
        _cells(electrons, np.full(sum(counts_e), weight), counts_e, ELECTRON_MASS, -E),
        _cells(ions, np.full(sum(counts_i), weight), counts_i, argon, E),
    )


@pytest.mark.parametrize("scheme", ["discrete_gradient", "midpoint"])
def test_the_blocks_save_evaluations_and_keep_the_solution(monkeypatch, scheme):
    """Preconditioned or not, the step ends at the same velocities (array operations)."""
    monkeypatch.setattr(landau, "_by_cell", lambda cells: False)
    results = []
    for blocks in (True, False):
        if not blocks:
            monkeypatch.setattr(
                landau._Blocks, "solve", lambda self, residual: residual
            )
        a, b = _hipims_cells(6, [250] * 4, [250] * 4)
        momentum, energy = _momentum(a) + _momentum(b), _energy(a) + _energy(b)
        evaluations = collide_inter(a, b, 1e-10, 4e-6, LOG, scheme=scheme)
        np.testing.assert_allclose(_energy(a) + _energy(b), energy, rtol=1e-13)
        np.testing.assert_allclose(
            _momentum(a) + _momentum(b),
            momentum,
            rtol=0,
            atol=1e-12 * np.max(np.abs(momentum)),
        )
        results.append((evaluations, a.velocities, b.velocities))
    (with_blocks, *preconditioned), (without, *plain) = results
    assert with_blocks <= without - 2
    for x, y, cells in zip(preconditioned, plain, (a, b), strict=True):
        width = np.max(bandwidth(cells))
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-8 * width)


def _inverse(blocks):
    """The inverted block of the first marker of the first species, ``(3, 3)``."""
    still = np.zeros((3, 1))
    return np.stack(
        [blocks.solve([axis[:, None], still])[0][:, 0] for axis in np.eye(3)], axis=1
    )


def test_the_blocks_are_the_derivative_of_the_drift_off_one_body():
    """Against finite differences of one electron's drift off one heavy marker."""
    a, b = _hipims_cells(2, [1], [1])
    a.velocities[:, 0] = [3e5, -1e5, 2e5]
    score = np.array([[2e-6], [1e-6], [-3e-6]])
    dt, coef = 1e-10, landau_coefficient(-E, E, LOG) / 4e-6

    def step(velocities):
        return landau._Step(
            [a, b],
            [(0, 1), (1, 0)],
            dt,
            "midpoint",
            np.full(1, coef * 250),
            [np.full(1, 4e5), np.full(1, 5e2)],
            [np.ones(1), np.ones(1)],
            0.1,
            [velocities, b.velocities.copy()],
            [],
        )

    start = a.velocities.copy()
    still = np.zeros((3, 1))
    matrix = np.eye(3)
    for d in range(3):
        kick = np.zeros((3, 1))
        kick[d] = 1.0
        ends = [
            step(start).move([start + sign * kick, b.velocities], [score, still])[0]
            for sign in (1.0, -1.0)
        ]
        # the middle of the step moves by half the change of its end
        matrix[:, d] -= 0.5 * (ends[0] - ends[1])[:, 0] / 2.0
    blocks = landau._Blocks(step(start), [start, b.velocities], [score, still])
    assert np.max(np.abs(matrix - np.eye(3))) > 0.01
    np.testing.assert_allclose(_inverse(blocks) @ matrix, np.eye(3), atol=1e-6)


@pytest.mark.parametrize("options", [{"tolerance": 1e-3}, {"max_iterations": 4}])
def test_momentum_is_kept_to_round_off_before_convergence(options):
    """The step returns an image of the map, which keeps momentum; the iterates do not."""
    a, b = _hipims_cells(6, [250] * 4, [250] * 4)
    before = _momentum(a) + _momentum(b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        collide_inter(a, b, 1e-10, 4e-6, LOG, halvings=0, **options)
    scale = ELECTRON_MASS * 1.6e11 * 250 * np.sqrt(4.0 * E / ELECTRON_MASS)
    change = np.max(np.abs(_momentum(a) + _momentum(b) - before))
    assert change < 1e-13 * scale


@pytest.mark.parametrize("weightless", [0, 1])
@pytest.mark.parametrize("scheme", landau.SCHEMES)
def test_weightless_markers_feel_the_others_and_do_not_act_on_them(scheme, weightless):
    """One cell where a species has no weight: test particles, without a warning."""
    pair = _hipims_cells(6, [40, 40], [40, 40])
    clean = _hipims_cells(6, [40, 40], [40, 40])
    pair[weightless].weights[40:] = 0.0
    before = [s.velocities.copy() for s in pair]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        collide_inter(*pair, 1e-10, 4e-6, LOG, scheme)
        collide_inter(*clean, 1e-10, 4e-6, LOG, scheme)
    other = 1 - weightless
    np.testing.assert_array_equal(pair[other].velocities[:, 40:], before[other][:, 40:])
    moved = pair[weightless].velocities[:, 40:] - before[weightless][:, 40:]
    assert np.all(np.isfinite(moved))
    assert np.any(moved != 0.0)
    for s, other in zip(pair, clean, strict=True):
        np.testing.assert_allclose(
            s.velocities[:, :40], other.velocities[:, :40], rtol=1e-9
        )


@pytest.mark.parametrize("coulomb_log", [LOG, None])
@pytest.mark.parametrize("scheme", landau.SCHEMES)
def test_a_species_without_markers_changes_nothing(scheme, coulomb_log):
    for counts_e, counts_i in ([20, 5], [0, 0]), ([0, 0], [20, 5]), ([0, 0], [0, 0]):
        a, b = _hipims_cells(3, counts_e, counts_i)
        before_a, before_b = a.velocities.copy(), b.velocities.copy()
        assert collide_inter(a, b, 1e-10, 4e-6, coulomb_log, scheme) == 0
        np.testing.assert_array_equal(a.velocities, before_a)
        np.testing.assert_array_equal(b.velocities, before_b)
    empty = _hipims_cells(3, [0, 0], [0, 0])[0]
    assert collide_intra(empty, 1e-10, 4e-6, coulomb_log, scheme) == 0


def test_a_nearly_singular_block_is_not_divided_by():
    """One electron with ever larger scores: the determinant passes through zero."""
    a, b = _hipims_cells(2, [1], [1])
    a.velocities[:, 0] = [3e5, -1e5, 2e5]
    score = np.array([[2e-6], [1e-6], [-3e-6]])
    coef = np.full(1, landau_coefficient(-E, E, LOG) / 4e-6 * 250)
    widths = [np.full(1, 4e5), np.full(1, 5e2)]
    skipped = 0
    for factor in np.linspace(-200.0, 200.0, 2001):
        step = landau._Step(
            [a, b],
            [(0, 1), (1, 0)],
            1e-10,
            "midpoint",
            coef,
            widths,
            [np.ones(1), np.ones(1)],
            0.1,
            [a.velocities, b.velocities],
            [],
        )
        velocities = [a.velocities, b.velocities]
        blocks = landau._Blocks(step, velocities, [factor * score, np.zeros((3, 1))])
        inverse = _inverse(blocks)
        if factor != 0.0 and np.array_equal(inverse, np.eye(3)):
            skipped += 1
        else:
            assert abs(np.linalg.det(inverse)) < 1.0 / landau.MIN_DETERMINANT
    assert 0 < skipped < 1000


@pytest.mark.parametrize("pairs_from", [0, 4, 5])
def test_converged_cells_leave_the_evaluations(monkeypatch, pairs_from):
    """The last evaluations cover fewer markers, and every cell ends as when alone.

    The pair kernels run always, on all four cells only, or never. The last cell is
    nearly weightless and converges at once, which leaves three.
    """
    monkeypatch.setattr(landau, "_by_cell", lambda cells: False)
    monkeypatch.setattr(landau, "_threads", lambda: pairs_from)
    monkeypatch.setattr(landau, "CELLS_PER_THREAD", 1)
    counts = [60, 60, 60, 60]
    a, b = _hipims_cells(6, counts, counts)
    for species in (a, b):
        species.weights[180:] *= 1e-6
    start_a, start_b = a.velocities.copy(), b.velocities.copy()
    sizes, drifts = [], landau._drifts

    def counted(species, *args):
        sizes.append(species[0].weights.shape[0])
        return drifts(species, *args)

    monkeypatch.setattr(landau, "_drifts", counted)
    collide_inter(a, b, 1e-10, 4e-6, LOG, width=(4e5, 5e2), halvings=0)
    assert sizes[0] == 240
    assert 0 < sizes[-1] < 240
    assert sizes == sorted(sizes, reverse=True)
    # with three cells, the kernels that evaluate every pair twice would run
    assert (180 in sizes) == (pairs_from != 4)
    for cell in range(4):
        own = slice(60 * cell, 60 * (cell + 1))
        one_a, one_b = _hipims_cells(6, [60], [60])
        one_a.velocities[...] = start_a[:, own]
        one_b.velocities[...] = start_b[:, own]
        one_a.weights[...] = a.weights[own]
        one_b.weights[...] = b.weights[own]
        collide_inter(one_a, one_b, 1e-10, 4e-6, LOG, width=(4e5, 5e2), halvings=0)
        np.testing.assert_allclose(
            a.velocities[:, own], one_a.velocities, rtol=0, atol=1e-8 * 4e5
        )


def test_cells_without_one_of_the_species_do_not_change():
    """Empty cells, one species only, and single markers among full cells."""
    counts_e, counts_i = [0, 30, 0, 1, 40, 1], [0, 0, 30, 1, 40, 30]
    a, b = _hipims_cells(4, counts_e, counts_i)
    before_a, before_b = a.velocities.copy(), b.velocities.copy()
    momentum, energy = _momentum(a) + _momentum(b), _energy(a) + _energy(b)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        collide_inter(a, b, 1e-10, 4e-6, LOG)
    np.testing.assert_array_equal(a.velocities[:, :30], before_a[:, :30])
    np.testing.assert_array_equal(b.velocities[:, :30], before_b[:, :30])
    assert np.any(a.velocities[:, 31:71] != before_a[:, 31:71])
    np.testing.assert_allclose(_energy(a) + _energy(b), energy, rtol=1e-12)
    np.testing.assert_allclose(
        _momentum(a) + _momentum(b),
        momentum,
        rtol=0,
        atol=1e-12 * np.max(np.abs(momentum)),
    )


def test_a_cell_that_is_not_a_number_takes_no_half_steps():
    electrons, ions = _hipims_cells(6, [40, 40], [40, 40])
    clean_e, clean_i = _hipims_cells(6, [40, 40], [40, 40])
    electrons.velocities[0, 3] = float("nan")
    args = (1e-10, 4e-6)
    clean = collide_inter(clean_e, clean_i, *args, coulomb_log=10.0)
    with pytest.warns(RuntimeWarning, match="last change inf"):
        evaluations = collide_inter(electrons, ions, *args, coulomb_log=10.0)
    # one stalled solve, not one per half step
    assert evaluations <= clean + landau.STALL + 1
    other = electrons.keys == 1
    np.testing.assert_allclose(
        xp.to_numpy(electrons.velocities[:, other]),
        xp.to_numpy(clean_e.velocities[:, other]),
        rtol=1e-9,
    )


@pytest.mark.parametrize("scheme", ["midpoint", "discrete_gradient"])
def test_an_implicit_step_needs_two_evaluations(scheme):
    cells = _electrons(1)
    with pytest.raises(ValueError, match="at least 2"):
        collide_intra(cells, 1e-10, 1e-6, scheme=scheme, max_iterations=1)


@pytest.mark.parametrize("inter", [False, True])
def test_the_pair_kernels_step_as_the_per_marker_kernels(monkeypatch, inter):
    """Sharing the cells among the threads, each pair once: the same step to round-off."""
    monkeypatch.setattr(landau, "_by_cell", lambda cells: False)
    results = []
    for cells_per_thread in (10**9, 0):
        monkeypatch.setattr(landau, "CELLS_PER_THREAD", cells_per_thread)
        rng = np.random.default_rng(3)
        counts = rng.integers(0, 30, 12)
        keys = np.repeat(np.arange(12), counts)
        n = int(counts.sum())
        electrons = CellMarkers.from_sorted(
            rng.normal(scale=1e6, size=(3, n)),
            rng.uniform(0.5, 1.5, n) * 1e14,
            keys,
            12,
            ELECTRON_MASS,
            -ELEMENTARY_CHARGE,
        )
        if inter:
            ions = CellMarkers.from_sorted(
                rng.normal(scale=2e4, size=(3, n)),
                rng.uniform(0.5, 1.5, n) * 1e14,
                keys,
                12,
                40 * PROTON_MASS,
                ELEMENTARY_CHARGE,
            )
            count = collide_inter(
                electrons, ions, dt=1e-12, cell_volume=1e-6, coulomb_log=10.0
            )
            results.append((count, electrons.velocities, ions.velocities))
        else:
            count = collide_intra(
                electrons, dt=1e-11, cell_volume=1e-6, coulomb_log=10.0
            )
            results.append((count, electrons.velocities))
    (count_a, *velocities_a), (count_b, *velocities_b) = results
    assert count_a == count_b
    for a, b in zip(velocities_a, velocities_b, strict=True):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-10 * np.max(np.abs(a)))


def _step_both_ways(monkeypatch, make, **options):
    """The evaluations, last changes and markers of a step: array operations, then by cell."""
    results = []
    for by_cell in (False, True):
        seen = []
        for name in ("_implicit", "_step_cells"):
            solver = getattr(landau, name)

            def recorded(*args, solver=solver, name=name, seen=seen):
                out = solver(*args)
                seen.append((name, out))
                return out

            monkeypatch.setattr(landau, name, recorded)
        monkeypatch.setattr(landau, "_by_cell", lambda cells, by_cell=by_cell: by_cell)
        species = make()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if len(species) == 1:
                most = collide_intra(*species, coulomb_log=LOG, **options)
            else:
                most = collide_inter(*species, coulomb_log=LOG, **options)
        monkeypatch.undo()
        name, (evaluations, changes) = seen[-1]
        assert name == ("_step_cells" if by_cell else "_implicit")
        assert most == np.max(evaluations)
        results.append((evaluations, changes, species))
    return results


def _assert_same_step(results, atol=1e-9):
    (count_a, change_a, species_a), (count_b, change_b, species_b) = results
    np.testing.assert_array_equal(count_a, count_b)
    np.testing.assert_array_equal(change_a == 0.0, change_b == 0.0)
    for a, b in zip(species_a, species_b, strict=True):
        widths = bandwidth(b)[b.keys]
        np.testing.assert_allclose(
            a.velocities / widths, b.velocities / widths, rtol=0, atol=atol
        )


def _full(species):
    """The fewest markers of a species in every cell; the kernel skips a cell without any."""
    return np.min([np.diff(s.cell_start) for s in species], axis=0)


@pytest.mark.parametrize("scheme", ["discrete_gradient", "midpoint"])
@pytest.mark.parametrize("acceleration", [0, 2, 10])
@pytest.mark.parametrize("inter", [False, True])
def test_the_step_by_cell_is_that_of_the_array_operations(
    monkeypatch, scheme, acceleration, inter
):
    """The same evaluations in every cell and the same velocities, far below the tolerance."""
    counts = [0, 30, 0, 1, 40, 2, 120]

    def make():
        if inter:
            return _hipims_cells(4, counts, [0, 0, 30, 1, 40, 30, 90])
        return (_electrons(4, counts),)

    results = _step_both_ways(
        monkeypatch,
        make,
        dt=1e-10 if inter else 3e-11,
        cell_volume=4e-6 if inter else 1e-6,
        scheme=scheme,
        acceleration=acceleration,
    )
    _assert_same_step(
        [(e * (n > 0), c, s) for (e, c, s) in results for n in [_full(s)]]
    )


def test_the_step_by_cell_halves_the_steps_of_the_array_operations(monkeypatch):
    """One slow electron: half steps in its cell only, and as many evaluations there."""

    def make():
        pair = _hipims_cells(13, [250, 60], [250, 60])
        pair[0].velocities[:, 0] = [-13740.0, -856.0, 9025.0]
        return pair

    results = _step_both_ways(monkeypatch, make, dt=3e-10, cell_volume=4e-6)
    single = _step_both_ways(monkeypatch, make, dt=3e-10, cell_volume=4e-6, halvings=0)
    for (evaluations, changes, _), (once, failed, _) in zip(
        results, single, strict=True
    ):
        assert np.all(changes == 0.0)
        assert failed[0] > 0.0
        assert failed[1] == 0.0
        assert evaluations[0] > once[0]
        assert evaluations[1] == once[1]
    # a stalling iteration amplifies round-off: its length may differ
    (count_a, _, species_a), (count_b, _, species_b) = results
    assert abs(count_a[0] - count_b[0]) <= 0.2 * count_a[0]
    for a, b in zip(species_a, species_b, strict=True):
        widths = bandwidth(b)[b.keys]
        np.testing.assert_allclose(
            a.velocities / widths, b.velocities / widths, rtol=0, atol=1e-8
        )


def test_the_step_by_cell_of_many_markers(monkeypatch):
    """Above about 1000 markers the Gaussians are evaluated again for the score."""
    results = _step_both_ways(
        monkeypatch,
        lambda: (_electrons(5, [1100, 20]),),
        dt=3e-12,
        cell_volume=1e-6,
    )
    _assert_same_step(results)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_the_step_by_cell_of_a_cell_that_is_not_a_number(monkeypatch, value):
    def make():
        pair = _hipims_cells(6, [40, 40], [40, 40])
        pair[0].velocities[0, 3] = value
        return pair

    results = _step_both_ways(monkeypatch, make, dt=1e-10, cell_volume=4e-6)
    for evaluations, changes, species in results:
        assert changes[0] == float("inf")
        assert changes[1] == 0.0
        assert evaluations[0] <= landau.STALL + 2
        assert np.all(np.isfinite(species[0].velocities[:, 40:]))


def test_few_cells_share_the_threads(monkeypatch):
    """A cell per two threads and more: cell by cell; fewer: the threads share the markers."""
    cells = _electrons(1, [5, 5])
    for threads, by_cell in ((1, True), (4, True), (5, False)):
        monkeypatch.setattr(landau, "_threads", lambda threads=threads: threads)
        assert landau._by_cell(cells) == by_cell
