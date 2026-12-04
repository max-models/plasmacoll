"""Unimolecular decay in flight: rates, survival, event times, marker steps, clusters."""

from __future__ import annotations

import astropy.units as u
import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import BMI_I, EMI_BF4, EMI_IM, Decay, IonicLiquid, ParticleArrays
from plasmacoll.mcc import make_rng


def test_cluster_names_and_masses():
    assert EMI_BF4.cluster(0) == "EMI+"
    assert EMI_BF4.cluster(1) == "(EMI-BF4)EMI+"
    assert EMI_BF4.cluster(2, polarity=-1) == "(EMI-BF4)2BF4-"
    assert EMI_BF4.cluster_mass(0) == pytest.approx(111.17)
    assert EMI_BF4.cluster_mass(1) == pytest.approx(309.15)
    assert EMI_BF4.cluster_mass(1, -1) == pytest.approx(284.79)
    assert EMI_IM.pair_mass == pytest.approx(391.32)
    assert BMI_I.cluster(0, -1) == "I-"
    with pytest.raises(ValueError):
        EMI_BF4.cluster(1, polarity=0)
    with pytest.raises(ValueError):
        EMI_BF4.cluster(-1)
    with pytest.raises(ValueError):
        EMI_BF4.fragmentation(0, lifetime=1e-6)
    with pytest.raises(ValueError):
        IonicLiquid("x", "C", "A", 0.0, 1.0)
    liquid = IonicLiquid("q", "C", "A", 100 * u.u, "50 u")
    assert liquid.anion_mass == 50.0


def test_fragmentation_channel():
    trimer = EMI_BF4.fragmentation(2, lifetime="2 us", polarity=-1)
    assert trimer.parent == "(EMI-BF4)2BF4-" and trimer.ion == "(EMI-BF4)BF4-"
    assert trimer.neutral == "EMI-BF4"
    assert trimer.neutral_mass == pytest.approx(EMI_BF4.pair_mass)
    assert trimer.lifetime == pytest.approx(2e-6)
    dimer = EMI_BF4.fragmentation(1, lifetime=1e-6)
    assert dimer.ion_energy_fraction == pytest.approx(111.17 / 309.15)
    parent, ion, neutral = dimer.masses_kg
    assert parent == pytest.approx(ion + neutral)
    assert dimer.name == "(EMI-BF4)EMI+ -> EMI+ + EMI-BF4"


def test_constructor_checks():
    with pytest.raises(ValueError):
        Decay("a", "b", "c", 100.0, 120.0, 1e-6)
    with pytest.raises(ValueError):
        Decay("a", "b", "c", 100.0, 50.0, 0.0)
    with pytest.raises(ValueError):
        Decay("a", "b", "c", 100.0, 50.0, 1e-6, barrier_lowering=-1.0)
    with pytest.raises(ValueError):
        Decay("a", "b", "c", 100.0, 50.0, 1e-6, temperature=0.0)


def test_rate_grows_with_the_field():
    decay = EMI_BF4.fragmentation(
        1, lifetime=1e-6, barrier_lowering="0.1 eV nm / V", temperature="0.1 eV"
    )
    assert decay.barrier_lowering == pytest.approx(1e-10)
    rates = xp.to_numpy(decay.rate(np.array([0.0, 1e9, -1e9])))
    np.testing.assert_allclose(rates, [1e6, 1e6 * np.e, 1e6 * np.e])
    steady = EMI_BF4.fragmentation(1, lifetime=1e-6)
    np.testing.assert_allclose(xp.to_numpy(steady.rate(np.array([0.0, 1e9]))), 1e6)
    survival = xp.to_numpy(decay.survival(np.array([1e-6, 2e-6]), 0.0))
    np.testing.assert_allclose(survival, np.exp([-1.0, -2.0]))
    depth = float(decay.depth(np.array([1e-7, 2e-7]), np.array([0.0, 1e9])))
    assert depth == pytest.approx(0.1 + 0.2 * np.e)


def test_event_times_constant_rate_are_exponential():
    decay = Decay("D", "M", "N", 300.0, 100.0, 1e-6)
    rng = np.random.default_rng(3)
    n = 20000
    times = np.broadcast_to(np.linspace(0.0, 20e-6, 41), (n, 41))
    uniform = 1.0 - rng.random(n)
    events = decay.event_times(times, np.zeros((n, 41)), uniform)
    np.testing.assert_allclose(events, -np.log(uniform) * 1e-6, rtol=1e-10, atol=0)
    beyond = decay.event_times(times[:1], np.zeros((1, 41)), np.array([1e-12]))
    assert np.isnan(beyond[0])
    assert decay.event_times(times[:1], np.zeros((1, 41)), np.array([1.0]))[0] == 0.0


def test_event_times_with_a_linear_rate():
    """A field ramping in time: the depth is quadratic in the time, solved exactly."""
    decay = Decay(
        "D", "M", "N", 300.0, 100.0, 1e-6, barrier_lowering=1e-10, temperature=0.1
    )
    times = np.linspace(0.0, 4e-6, 5)
    # a field whose rate grows linearly between the samples
    rate = 1e6 * (1.0 + times / 1e-6)
    field = np.log(rate * 1e-6) * 0.1 / 1e-10
    uniform = np.array([0.7, 0.2, 0.01])
    events = decay.event_times(
        np.broadcast_to(times, (3, 5)), np.broadcast_to(field, (3, 5)), uniform
    )
    # depth(t) = 1e6 t + 1e12 t^2 / 2 = -ln u
    goal = -np.log(uniform)
    expected = (-1e6 + np.sqrt(1e12 + 2e12 * goal)) / 1e12
    np.testing.assert_allclose(events, expected, rtol=1e-12)


def test_decay_markers_statistics_and_conservation():
    decay = EMI_BF4.fragmentation(1, lifetime=1e-6)
    n = 200_000
    rng = np.random.default_rng(1)
    velocities = rng.normal(0.0, 1e4, (n, 3)) + [3e4, 0.0, 0.0]
    parents = ParticleArrays(rng.random((n, 2)), velocities, np.full(n, 2.0))
    ions, neutrals = ParticleArrays.empty(2), ParticleArrays.empty(2)
    mass_parent, mass_ion, mass_neutral = decay.masses_kg
    momentum = mass_parent * np.sum(velocities * 2.0, axis=0)
    result = decay.decay_markers(parents, ions, neutrals, 0.3e-6, rng=make_rng(5))
    expected = n * (1.0 - np.exp(-0.3))
    assert abs(result.decayed - expected) < 5 * np.sqrt(expected)
    assert result.weight == pytest.approx(2.0 * result.decayed)
    assert len(parents) + len(ions) == n and len(neutrals) == len(ions)
    after = (
        mass_parent * np.sum(xp.to_numpy(parents.velocities) * 2.0, axis=0)
        + mass_ion * np.sum(xp.to_numpy(ions.velocities) * 2.0, axis=0)
        + mass_neutral * np.sum(xp.to_numpy(neutrals.velocities) * 2.0, axis=0)
    )
    np.testing.assert_allclose(after, momentum, rtol=1e-12)
    np.testing.assert_array_equal(
        xp.to_numpy(ions.positions), xp.to_numpy(neutrals.positions)
    )


def test_decay_markers_per_marker_field_and_no_neutrals():
    decay = Decay(
        "D", "M", "N", 300.0, 100.0, 1e-6, barrier_lowering=1e-10, temperature=0.1
    )
    n = 100_000
    parents = ParticleArrays(np.zeros((n, 1)), np.zeros((n, 3)), np.ones(n))
    ions = ParticleArrays.empty(1)
    # half the markers in a field that doubles the rate
    field = np.where(np.arange(n) < n // 2, 0.0, np.log(2.0) * 0.1 / 1e-10)
    result = decay.decay_markers(parents, ions, None, 0.2e-6, field, rng=make_rng(2))
    expected = n / 2 * ((1 - np.exp(-0.2)) + (1 - np.exp(-0.4)))
    assert abs(result.decayed - expected) < 5 * np.sqrt(expected)
    empty = ParticleArrays.empty(1)
    assert decay.decay_markers(empty, ions, None, 1e-6).decayed == 0
    tiny = ParticleArrays(np.zeros((3, 1)), np.zeros((3, 3)), np.ones(3))
    assert decay.decay_markers(tiny, ions, None, 1e-15, rng=make_rng(0)).decayed == 0
