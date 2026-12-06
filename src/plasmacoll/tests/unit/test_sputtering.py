"""The energies and directions of sputtered atoms, and the reflection of projectiles."""

import numpy as np
import pytest

from plasmacoll import (
    ReflectionYield,
    SputterEmission,
    reflection_yield,
    sputter_emission,
    surface_yield,
)
from plasmacoll.constants import ATOMIC_MASS, ELEMENTARY_CHARGE
from plasmacoll.sputtering import (
    directions_about_normals,
    max_transferred_energy,
    sample_cosine_power,
    sample_thompson,
    thompson_mean_energy,
    thompson_pdf,
)

U_CU = 3.49


def _integrate(function, upper: float) -> float:
    """Integrate over energies in [0, upper] by composite Gauss-Legendre quadrature.

    A finite range is split into geometrically growing intervals; an infinite one is mapped
    to x = E / (E + U_s) in [0, 1).
    """
    nodes, weights = np.polynomial.legendre.leggauss(40)
    if np.isfinite(upper):
        edges = np.concatenate([[0.0], np.geomspace(1e-6 * upper, upper, 80)])
        total = 0.0
        for low, high in zip(edges[:-1], edges[1:], strict=True):
            energy = 0.5 * (high - low) * nodes + 0.5 * (high + low)
            total += 0.5 * (high - low) * np.sum(weights * function(energy))
        return float(total)
    x = 0.5 * nodes + 0.5
    energy = U_CU * x / (1 - x)
    return float(0.5 * np.sum(weights * function(energy) * U_CU / (1 - x) ** 2))


def test_the_cutoff_is_the_head_on_transfer_less_the_binding() -> None:
    """Lambda = gamma E - U_s; equal masses transfer all the energy."""
    assert max_transferred_energy(500.0, 63.5, 63.5, U_CU) == pytest.approx(
        500.0 - U_CU
    )
    gamma = 4 * 39.948 * 63.546 / 103.494**2
    assert max_transferred_energy([100.0], 39.948, 63.546, U_CU)[0] == pytest.approx(
        gamma * 100.0 - U_CU
    )


@pytest.mark.parametrize("cutoff", [20.0, 400.0, np.inf])
def test_the_thompson_pdf_is_normalised(cutoff) -> None:
    """The density integrates to one, also without a cutoff."""
    total = _integrate(lambda e: thompson_pdf(e, U_CU, cutoff), cutoff)
    assert total == pytest.approx(1.0, rel=1e-6)
    assert thompson_pdf(-1.0, U_CU, cutoff) == 0.0
    if np.isfinite(cutoff):
        assert thompson_pdf(cutoff * 1.01, U_CU, cutoff) == 0.0
    # the spectrum peaks at U_s / 2
    energy = np.linspace(0.01, 10.0, 2000)
    peak = energy[np.argmax(thompson_pdf(energy, U_CU, cutoff))]
    assert peak == pytest.approx(U_CU / 2, rel=1e-2)


def test_the_thompson_pdf_vanishes_without_a_cutoff_above_zero() -> None:
    """An impact below the threshold (Lambda <= 0) emits nothing."""
    assert thompson_pdf(1.0, U_CU, -5.0) == 0.0
    assert sample_thompson(U_CU, np.array([-5.0, 0.0]), np.random.default_rng(0)) == (
        pytest.approx([0.0, 0.0])
    )


def test_the_analytic_mean_energy_matches_the_integral() -> None:
    """<E> of the cut spectrum against quadrature."""
    for cutoff in (10.0, 300.0, 3000.0):
        mean = _integrate(lambda e, c=cutoff: e * thompson_pdf(e, U_CU, c), cutoff)
        assert thompson_mean_energy(U_CU, cutoff) == pytest.approx(mean, rel=1e-8)


def test_the_samples_follow_the_spectrum() -> None:
    """Sample mean, median and cutoff of the Thompson energies."""
    rng = np.random.default_rng(1)
    cutoff = 300.0
    energy = sample_thompson(U_CU, cutoff, rng, 400_000)
    assert energy.max() <= cutoff and energy.min() >= 0.0
    mean = float(thompson_mean_energy(U_CU, cutoff))
    # the spectrum is heavy-tailed: compare with the standard error of the mean
    second = _integrate(lambda e: e**2 * thompson_pdf(e, U_CU, cutoff), cutoff)
    error = np.sqrt((second - mean**2) / energy.size)
    assert energy.mean() == pytest.approx(mean, abs=5 * error)
    # median of the cut spectrum: F(E) = F(Lambda) / 2
    f_cut = (cutoff / (cutoff + U_CU)) ** 2
    root = np.sqrt(f_cut / 2)
    assert np.median(energy) == pytest.approx(U_CU * root / (1 - root), rel=1e-2)
    # one cutoff per draw
    cutoffs = np.array([10.0, 1000.0] * 1000)
    drawn = sample_thompson(U_CU, cutoffs, rng)
    assert drawn.shape == cutoffs.shape and np.all(drawn <= cutoffs)


@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0, 3.0])
def test_the_cosine_power_law_has_its_moments(exponent) -> None:
    """<cos> = (n+1)/(n+2) and <cos^2> = (n+1)/(n+3)."""
    rng = np.random.default_rng(2)
    cosine = sample_cosine_power(exponent, rng, 200_000)
    assert np.all((cosine > 0.0) & (cosine <= 1.0))
    assert cosine.mean() == pytest.approx((exponent + 1) / (exponent + 2), abs=3e-3)
    assert (cosine**2).mean() == pytest.approx(
        (exponent + 1) / (exponent + 3), abs=3e-3
    )
    with pytest.raises(ValueError):
        sample_cosine_power(-1.0, rng, 1)


@pytest.mark.parametrize("nvel", [2, 3])
def test_the_directions_are_unit_vectors_at_the_polar_angles(nvel) -> None:
    """The cosine to the normal is kept, the azimuth is uniform."""
    rng = np.random.default_rng(3)
    count = 50_000
    normals = rng.normal(size=(nvel, count))
    normals /= np.linalg.norm(normals, axis=0)
    cosine = rng.random(count)
    directions = directions_about_normals(normals, cosine, rng, nvel)
    assert np.allclose(np.linalg.norm(directions, axis=0), 1.0)
    assert np.allclose(np.sum(directions * normals, axis=0), cosine)
    # about a fixed normal the tangential part averages out
    up = np.zeros((1, count)) + 1.0
    around = directions_about_normals(up, np.full(count, 0.5), rng, nvel)
    assert np.allclose(around[0], 0.5)
    assert np.abs(around[1:].mean(axis=1)).max() < 0.02


def test_a_sputter_emission_draws_the_velocities() -> None:
    """Speeds from the Thompson energies, directions about the normals."""
    emission = sputter_emission("Ar", "Cu")
    assert emission == SputterEmission(39.948, 63.546, 3.49)
    rng = np.random.default_rng(4)
    count = 200_000
    incident = np.full(count, 500.0)
    normals = np.zeros((1, count)) - 1.0  # a 1D domain, the surface at x_max
    velocity = emission.velocities(incident, normals, rng)
    assert velocity.shape == (3, count)
    energy = 0.5 * 63.546 * ATOMIC_MASS * np.sum(velocity**2, axis=0)
    energy /= ELEMENTARY_CHARGE
    assert energy.max() <= emission.max_energy(500.0)
    assert np.median(energy) == pytest.approx(
        np.median(emission.energies(incident, rng)), rel=2e-2
    )
    cosine = -velocity[0] / np.linalg.norm(velocity, axis=0)
    assert cosine.min() > 0.0
    assert cosine.mean() == pytest.approx(2 / 3, abs=3e-3)
    assert float(emission.mean_energy(500.0)) == pytest.approx(
        float(thompson_mean_energy(3.49, emission.max_energy(500.0)))
    )
    assert SputterEmission(**emission.to_dict()) == emission
    assert SputterEmission(39.948, 63.546, "3.49 eV").surface_binding_energy == 3.49


def test_a_sputter_emission_checks_its_parameters() -> None:
    """Masses, binding energy and exponent are checked; targets are looked up."""
    with pytest.raises(ValueError):
        SputterEmission(0.0, 63.5, 3.49)
    with pytest.raises(ValueError):
        SputterEmission(40.0, 63.5, 0.0)
    with pytest.raises(ValueError):
        SputterEmission(40.0, 63.5, 3.49, angular_exponent=-2.0)
    with pytest.raises(KeyError):
        sputter_emission("Ar", "W")


def test_the_reflection_falls_with_energy_and_mass_ratio() -> None:
    """R_N decreases with energy; argon reflects more from copper than from aluminium."""
    copper = reflection_yield("Ar", "Cu")
    energy = np.array([50.0, 500.0, 5.0e4])
    r = copper(energy)
    assert np.all(np.diff(r) < 0.0) and np.all((r > 0.0) & (r < 1.0))
    assert reflection_yield("Ar", "Al")(500.0) < copper(500.0)
    fraction = copper.mean_energy_fraction(energy)
    assert np.all((fraction > 0.0) & (fraction < 1.0))
    assert copper.energy_coefficient(500.0) == pytest.approx(
        copper.mean_energy_fraction(500.0) * copper(500.0)
    )
    assert surface_yield(copper.to_dict()) == copper
    silent = ReflectionYield(
        18, 39.948, 29, 63.546, (0.0, 1, 1, 1, 1, 1), copper.energy
    )
    assert silent.mean_energy_fraction(500.0) == 0.0
    with pytest.raises(ValueError):
        ReflectionYield(18, 39.948, 29, 63.546, (0.1, 1.0), copper.energy)
