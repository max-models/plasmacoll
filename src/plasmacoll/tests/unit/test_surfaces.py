"""The yields of particle-surface interactions."""

import astropy.units as u
import numpy as np
import pytest

from plasmacoll import (
    SPUTTER_TARGETS,
    BohdanskyYield,
    ConstantYield,
    PowerLawYield,
    TabulatedYield,
    VaughanYield,
    YamamuraAngularYield,
    YamamuraTawaraYield,
    potential_emission_yield,
    sputter_yield,
    surface_yield,
)
from plasmacoll.surfaces import (
    bohdansky_threshold,
    krc_nuclear_stopping,
    reduced_energy,
    thomas_fermi_nuclear_stopping,
    yamamura_threshold,
)


def test_a_constant_yield_has_the_shape_of_its_arguments() -> None:
    """One value at every energy and angle."""
    model = ConstantYield(0.25)
    assert np.allclose(model(np.array([1.0, 100.0, 1.0e4])), 0.25)
    assert model(np.ones((2, 3)), np.full((2, 3), 0.3)).shape == (2, 3)
    with pytest.raises(ValueError):
        ConstantYield(-0.1)


def test_a_table_interpolates_and_holds_its_end_values() -> None:
    """Linear between the points, the end values outside them."""
    model = TabulatedYield((10.0, 100.0), (0.0, 0.2))
    assert model(55.0) == pytest.approx(0.1)
    assert model(1.0) == pytest.approx(0.0)
    assert model(1.0e4) == pytest.approx(0.2)
    assert TabulatedYield("[0.01, 0.1] keV", (0.0, 0.2)).energy == (10.0, 100.0)
    with pytest.raises(ValueError):
        TabulatedYield((100.0, 10.0), (0.0, 0.2))
    with pytest.raises(ValueError):
        TabulatedYield((10.0, 100.0), (0.0, -0.2))


def test_vaughan_peaks_at_its_maximum_and_is_zero_below_threshold() -> None:
    """At normal incidence the yield is max_yield at energy_at_max, 0 below E_0."""
    model = VaughanYield(2.0, 300.0 * u.eV, threshold=12.5)
    energy = np.linspace(13.0, 3000.0, 4000)
    yields = model(energy)
    assert energy[np.argmax(yields)] == pytest.approx(300.0, rel=1e-2)
    assert model(300.0) == pytest.approx(2.0)
    assert model(np.array([0.0, 12.5])) == pytest.approx([0.0, 0.0])
    # continuous where the fit switches to its high-energy tail (v = 3.6)
    switch = 12.5 + 3.6 * (300.0 - 12.5)
    assert model(switch - 1e-6) == pytest.approx(model(switch + 1e-6), rel=1e-3)


def test_vaughan_rises_at_oblique_incidence() -> None:
    """Grazing electrons release more secondaries; smoothness 0 removes the effect."""
    model = VaughanYield(1.5, 400.0)
    assert model(400.0, 0.2) > model(400.0, 1.0)
    flat = VaughanYield(1.5, 400.0, smoothness=0.0)
    assert flat(400.0, 0.2) == pytest.approx(flat(400.0, 1.0))
    with pytest.raises(ValueError):
        VaughanYield(1.5, 400.0, threshold=500.0)


@pytest.mark.parametrize(
    "model",
    [
        ConstantYield(0.1),
        TabulatedYield((10.0, 100.0), (0.0, 0.2)),
        VaughanYield(2.2, 350.0, threshold=10.0, smoothness=2.0),
    ],
)
def test_the_configuration_file_form_reads_back(model) -> None:
    """``surface_yield(model.to_dict())`` is the same model."""
    assert surface_yield(model.to_dict()) == model


def test_surface_yield_reads_numbers_and_rejects_unknown_models() -> None:
    """A number is a constant yield; a yield passes through."""
    assert surface_yield(0.3) == ConstantYield(0.3)
    model = VaughanYield(1.0, 300.0)
    assert surface_yield(model) is model
    with pytest.raises(ValueError):
        surface_yield({"model": "magic"})
    with pytest.raises(TypeError):
        surface_yield("0.3")


# sputter yields


def test_the_reduced_energy_and_the_stoppings_have_their_limits() -> None:
    """Lindhard's eps is linear in E; both stoppings vanish at 0 and infinity."""
    eps = reduced_energy(np.array([100.0, 200.0]), 18, 39.948, 29, 63.546)
    assert eps[1] == pytest.approx(2.0 * eps[0])
    # the published value of the Ar-Cu prefactor: 0.03255 / (Z1 Z2 sqrt(..)) M2/(M1+M2)
    zz = np.sqrt(18 ** (2 / 3) + 29 ** (2 / 3))
    assert eps[0] == pytest.approx(
        100.0 * 0.03255 / (18 * 29 * zz) * 63.546 / 103.494, rel=1e-3
    )
    for stopping in (krc_nuclear_stopping, thomas_fermi_nuclear_stopping):
        values = stopping(np.array([1e-8, 0.3, 1e8]))
        assert values[0] < 1e-2 and values[2] < 1e-5 and values[1] > 0.2
    assert thomas_fermi_nuclear_stopping(0.0) == 0.0


def test_the_thresholds_follow_the_mass_ratio() -> None:
    """Bohdansky's and Yamamura's thresholds in both mass regimes."""
    assert bohdansky_threshold(39.948, 63.546, 3.49) == pytest.approx(
        8 * 3.49 * (39.948 / 63.546) ** 0.4
    )
    g = 4 * 1.0 * 63.5 / 64.5**2
    assert bohdansky_threshold(1.0, 63.5, 3.49) == pytest.approx(3.49 / (g * (1 - g)))
    g = 4 * 39.948 * 63.546 / 103.494**2
    assert yamamura_threshold(39.948, 63.546, 3.49) == pytest.approx(
        3.49 * (1 + 5.7 * 39.948 / 63.546) / g
    )
    assert yamamura_threshold(63.546, 63.546, 3.49) == pytest.approx(6.7 * 3.49)


def test_a_power_law_has_its_threshold() -> None:
    """Y = a E^b above the threshold, 0 below; checks its parameters."""
    model = PowerLawYield(0.1, 0.5, "20 eV")
    assert model.threshold == 20.0
    assert model(np.array([10.0, 400.0])) == pytest.approx([0.0, 2.0])
    with pytest.raises(ValueError):
        PowerLawYield(0.1, 0.0)


def test_bohdansky_is_anchored_and_zero_below_threshold() -> None:
    """The anchored Q gives the yield at the anchor energy."""
    model = BohdanskyYield.anchored(18, 39.948, 29, 63.546, 3.49, 500.0, 2.0)
    assert model(500.0) == pytest.approx(2.0)
    assert model(model.threshold) == 0.0
    assert model(300.0) < model(500.0) < model(1000.0)
    with pytest.raises(ValueError):
        BohdanskyYield.anchored(18, 39.948, 29, 63.546, 3.49, 1.0, 2.0)
    with pytest.raises(ValueError):
        BohdanskyYield(18, 39.948, 29, 63.546, 3.49, q=-1.0)
    with pytest.raises(ValueError):
        BohdanskyYield(18, 0.0, 29, 63.546, 3.49)
    with pytest.raises(ValueError):
        BohdanskyYield(18, 39.948, 29, 63.546, 0.0)


def test_yamamura_tawara_gives_the_size_of_measured_yields() -> None:
    """Ar+ at 500 eV: about 2 on Cu, 0.5 on Ti, 1 on Al (the placeholder data)."""
    expected = {"Cu": 2.0, "Ti": 0.51, "Al": 1.05, "Cr": 1.18}
    for target, value in expected.items():
        model = sputter_yield("Ar", target, angular=False)
        assert isinstance(model, YamamuraTawaraYield)
        assert model(500.0) == pytest.approx(value, rel=0.3)
        assert model.threshold is not None
        assert model(0.99 * model.threshold) == 0.0
    # a projectile heavier than the target uses the other branch of alpha
    heavy = YamamuraTawaraYield(29, 63.546, 13, 26.982, 3.39, 1.09, 2.17)
    assert heavy(500.0) > 0.0
    with pytest.raises(ValueError):
        YamamuraTawaraYield(18, 39.948, 29, 63.546, 3.49, s=0.0)


def test_the_angular_factor_peaks_at_theta_opt() -> None:
    """1 at normal incidence, largest at theta_opt, 0 at grazing incidence."""
    model = YamamuraAngularYield(ConstantYield(1.0), 2.0, 60.0 * u.deg)
    theta = np.linspace(0.0, np.pi / 2, 9001)
    factor = model(100.0, np.cos(theta))
    assert factor[0] == pytest.approx(1.0)
    assert np.rad2deg(theta[np.argmax(factor)]) == pytest.approx(60.0, abs=0.05)
    assert factor[-1] == pytest.approx(0.0, abs=1e-6)
    assert model(100.0, 0.0) == 0.0
    assert model(100.0, -0.5) == pytest.approx(model(100.0, 0.5))
    with pytest.raises(ValueError):
        YamamuraAngularYield(ConstantYield(1.0), 0.0, 60.0)
    with pytest.raises(ValueError):
        YamamuraAngularYield(ConstantYield(1.0), 2.0, 90.0)


def test_the_angular_yield_composes_with_any_energy_law() -> None:
    """The energy law at normal incidence times the angular factor."""
    law = sputter_yield("Cu", "Cu", law="bohdansky", angular=False)
    model = YamamuraAngularYield(law.to_dict(), 1.6, 60.0)
    assert model.energy_law == law
    energy, cosine = np.array([200.0, 500.0]), np.array([1.0, 0.5])
    assert model(energy, cosine) == pytest.approx(
        law(energy) * model.angular_factor(cosine)
    )


def test_sputter_yield_reads_the_tables() -> None:
    """Every pair of the table builds; unknown names are refused."""
    for target, material in SPUTTER_TARGETS.items():
        assert material.z > 0 and material.mass_u > 0.0
        for projectile in material.pairs:
            for law in ("yamamura_tawara", "bohdansky"):
                model = sputter_yield(projectile, target, law=law)
                assert model(500.0, 0.7) > model(500.0, 1.0) > 0.0
    built = surface_yield({"model": "sputter", "projectile": "Ar", "target": "Cu"})
    assert built == sputter_yield("Ar", "Cu")
    with pytest.raises(KeyError):
        sputter_yield("Ar", "W")
    with pytest.raises(KeyError):
        sputter_yield("Ti", "Cu")
    with pytest.raises(ValueError):
        sputter_yield("Ar", "Cu", law="magic")


@pytest.mark.parametrize(
    "model",
    [
        PowerLawYield(0.1, 0.5, 10.0),
        BohdanskyYield(18, 39.948, 29, 63.546, 3.49, 5.0),
        YamamuraTawaraYield(18, 39.948, 29, 63.546, 3.49, 1.3, 2.14),
        sputter_yield("Ar", "Ti"),
    ],
)
def test_the_sputter_yields_read_back(model) -> None:
    """``surface_yield(model.to_dict())`` is the same model."""
    assert surface_yield(model.to_dict()) == model


def test_potential_emission_needs_enough_ionization_energy() -> None:
    """Ar+ on Cu emits about 0.1, Cu+ on Cu nothing."""
    assert potential_emission_yield(15.76, 4.65) == pytest.approx(
        0.032 * (0.78 * 15.76 - 9.3)
    )
    assert potential_emission_yield(7.73, 4.65) == 0.0
