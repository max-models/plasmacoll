"""Excitation of H2 by protons, and the energy a beam loses in H2."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import hydrogen_beam_on_h2
from plasmacoll.constants import ATOMIC_MASS, ELECTRON_MASS
from plasmacoll.janev import JANEV_FITS
from plasmacoll.proton_excitation import (
    H2_SINGLET_ENERGIES,
    proton_h2_excitation,
    read_mccc,
)
from plasmacoll.secondaries import RUDD_H2

BOHR_AREA = 5.29177210903e-11**2
M_H2 = 2.01565 * ATOMIC_MASS


def write(folder, state: str, text: str | None = None, threshold: str = "2.5E+01"):
    """Write a file in the format of the MCCC database, with made-up numbers."""
    lines = (
        "# MCCC calculations of proton scattering on molecular hydrogen",
        f"# This file: p + H2(X1Sg,vi=0) -> p + H2({state}) "
        "(sum over all final vibrational levels)",
        "#",
        f"# Threshold: {threshold} eV",
        "#",
        "# Energy (eV)   CS (a_0^2)",
        "1.00000E+03   1.0E-01",
        "1.00000E+05   2.0E+00",
        "1.00000E+06   5.0E-01",
    )
    path = folder / f"MCCC-prot-H2-{state}_total.X1Sg_vi=0.txt"
    path.write_text("\n".join(lines) if text is None else text)
    return path


def test_mccc_file(tmp_path) -> None:
    path = write(tmp_path, "B1Su")
    excitation = read_mccc(path)
    sigma = excitation.cross_section
    assert excitation.state == "B1Su" and not excitation.estimate
    assert float(sigma(1.0e5)) == pytest.approx(2.0 * BOHR_AREA)
    assert sigma.threshold == 25.0 and float(sigma(24.9)) == 0.0
    # from zero at the threshold, not the first value held down to it
    assert float(sigma(512.5)) == pytest.approx(0.05 * BOHR_AREA, rel=1e-3)
    # the loss is the vertical energy (12.4 eV for B), not the lab threshold
    assert excitation.energy_loss == pytest.approx(12.46, abs=0.02)
    # never below the energy that the centre of mass needs for it
    low = read_mccc(write(tmp_path, "B1Su", threshold="1.0E+01")).cross_section
    assert low.threshold == pytest.approx(12.46 * 1.5, rel=0.01)


def test_mccc_other_files_are_refused(tmp_path) -> None:
    text = write(tmp_path, "C1Pu").read_text()
    for old, new, match in (
        ("p + H2(X1Sg", "p + D2(X1Sg", "not an MCCC file"),
        ("p + H2(X1Sg", "e + H2(X1Sg", "not an MCCC file"),
        ("H2(C1Pu)", "H2(b3Su)", "not an MCCC file"),
        ("sum over all final vibrational levels", "vf=0", "not summed"),
        ("# Threshold", "# Thr", "no threshold"),
        ("a_0^2", "cm^2", "not in a_0"),
    ):
        path = write(tmp_path, "C1Pu", text.replace(old, new))
        with pytest.raises(ValueError, match=match):
            read_mccc(path)


def test_mccc_folder_needs_every_state(tmp_path) -> None:
    for state in H2_SINGLET_ENERGIES:
        write(tmp_path, state)
    excitations = proton_h2_excitation(tmp_path)
    assert {e.state for e in excitations} == set(H2_SINGLET_ENERGIES)
    (tmp_path / "MCCC-prot-H2-J1Dg_total.X1Sg_vi=0.txt").unlink()
    with pytest.raises(ValueError, match="missing .*J1Dg"):
        proton_h2_excitation(tmp_path)


def test_the_estimate_is_the_electron_data_at_the_speed_after() -> None:
    by_state = {e.state: e for e in proton_h2_excitation()}
    assert len(by_state) == 10 and all(e.estimate for e in by_state.values())
    fit = JANEV_FITS["e_h2_singlet_B"]
    energy = 1.0e5
    electron = fit.threshold + (energy - fit.threshold) / 1836.15267
    assert float(by_state["B1Su"].cross_section(energy)) == pytest.approx(
        float(fit(electron)), rel=2e-3
    )
    # the sum against the total read off figure 8 of Plowman et al. (2026)
    for energy, expected in ((7.5e4, 1.15e-20), (1.0e6, 0.32e-20)):
        total = sum(float(e.cross_section(energy)) for e in by_state.values())
        assert total == pytest.approx(expected, rel=0.25)
    with pytest.raises(ValueError, match="max_energy"):
        proton_h2_excitation(max_energy=10.0)


#: The electronic stopping power of hydrogen for protons, MeV cm^2 / g (NIST
#: PSTAR, https://physics.nist.gov/PhysRefData/Star/Text/PSTAR.html).
PSTAR = {5.0e4: 3808.0, 1.0e5: 3487.0, 2.0e5: 2402.0, 4.0e5: 1384.0, 1.0e6: 676.4}


@pytest.mark.parametrize("energy", PSTAR)
def test_stopping_power_from_the_cross_sections(energy: float) -> None:
    """The energy lost in all reactions, at the equilibrium charge fractions."""
    reactions = hydrogen_beam_on_h2()
    sigma = reactions.transitions(energy).cross_sections["H2"]
    ionization = reactions.ionization(energy)["H2"]
    capture, loss = sigma[("+", "0")], sigma[("0", "+")]
    atoms = capture / (capture + loss)
    # an electron at the beam's speed, and the bindings of H2 and H
    along, molecule, atom = energy * ELECTRON_MASS / 1.6735e-27, 15.43, 13.6
    ejected = molecule + RUDD_H2.mean_energy(energy)
    excited = sum(
        e.energy_loss * float(e.cross_section(energy)) for e in proton_h2_excitation()
    )
    total = (1.0 - atoms) * (
        excited + ionization["+"] * ejected + capture * (molecule - atom + along)
    ) + atoms * (ionization["0"] * ejected + loss * (atom + along))
    # eV m^2 per molecule to MeV cm^2 / g
    assert total * 1e4 * 1e-6 / (M_H2 * 1e3) == pytest.approx(PSTAR[energy], rel=0.1)


def test_the_tables_are_on_the_backend() -> None:
    for excitation in proton_h2_excitation():
        assert isinstance(excitation.cross_section.sigma, xp.ndarray)
        assert np.all(xp.to_numpy(excitation.cross_section.sigma) >= 0.0)
