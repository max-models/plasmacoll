"""Proton collisions with atomic and molecular hydrogen in a negative hydrogen ion source.

The six processes that dominate the transport of protons in the driver and
expansion region of an RF-driven negative hydrogen ion source (the test-particle
model of Wünderlich et al.):

========  ==============================  =================  =============
key       reaction                        plasmacoll kind        energy frame
========  ==============================  =================  =============
mt_h      ``H+ + H  -> H+ + H``           ``elastic``        centre of mass
mt_h2     ``H+ + H2 -> H+ + H2``          ``elastic``        lab
cx_h      ``H+ + H  -> H  + H+``          ``backscatter``    lab
cx_h2     ``H+ + H2 -> H  + H2+``         ``charge_transfer``  lab
rot_h2    ``H+ + H2(J=0) -> H+ + H2(J=2)``  ``excitation``   lab
vib_h2    ``H+ + H2(v=0) -> H+ + H2(v>0)``  ``excitation``   lab
========  ==============================  =================  =============

"Lab" is the proton's energy in the rest frame of the target, as the cross
sections of the model are tabulated; momentum transfer with atoms uses the
centre-of-mass energy.

This module supplies the process definitions; the tables are inputs.
`proton_hydrogen_cross_sections` gives four of them from shipped, sourced data:

- ``mt_h2``: the momentum transfer of Krstić and Schultz (1998)
  (`plasmacoll.krstic_schultz`), 0.1 to 100 eV in the centre of mass;
- ``cx_h``: their H+ + H spin exchange up to 200 eV lab (100 eV in the centre
  of mass), the fit of Janev and Smith (1993) (`plasmacoll.charge_exchange`)
  above (within 5 % at the join);
- ``mt_h``: their H+ + H momentum transfer less twice the spin exchange, at
  least zero. The nuclei are indistinguishable, so their momentum transfer
  contains the charge exchange, whose backscatter carries twice its cross
  section; the momentum transfer of the set, ``mt_h + 2 cx_h``, is then
  theirs within 5 % (what is left in ``mt_h`` is within the volume's own
  separation error of up to 10 %);
- ``cx_h2``: the H+ + H2(v) fits of Janev, Reiter and Samm (2003), eqs. (144)
  to (147) (`plasmacoll.janev.proton_h2_charge_exchange_fit`), weighted with a
  vibrational population (the model uses 5000 K).

The rotational and vibrational excitation of H2 by protons (``rot_h2``,
``vib_h2``) stay inputs.
"""

from __future__ import annotations

from collections.abc import Mapping

import cunumpy as xp
import numpy as np

from plasmacoll.cross_sections import CrossSection
from plasmacoll.process import CollisionProcess
from plasmacoll.vibrational import VibrationalDistribution

__all__ = [
    "EXCHANGE_JOIN_EV",
    "H2_ROTATIONAL_EXCITATION_EV",
    "H2_VIBRATIONAL_EXCITATION_EV",
    "PROTON_HYDROGEN_PROCESS_KEYS",
    "proton_hydrogen_cross_sections",
    "proton_hydrogen_processes",
]

#: The keys of the cross sections `proton_hydrogen_processes` needs.
PROTON_HYDROGEN_PROCESS_KEYS = (
    "mt_h",
    "mt_h2",
    "cx_h",
    "cx_h2",
    "rot_h2",
    "vib_h2",
)

#: Energy of the H2 rotational transition J = 0 -> 2 in eV (6 B, B = 60.85 /cm).
H2_ROTATIONAL_EXCITATION_EV = 0.0453
#: Energy of the H2 vibrational transition v = 0 -> 1 in eV.
H2_VIBRATIONAL_EXCITATION_EV = 0.516


def proton_hydrogen_processes(
    cross_sections: Mapping[str, CrossSection],
    *,
    atom: str = "H",
    molecule: str = "H2",
    h2_ion: str | None = None,
    rotational_energy: float = H2_ROTATIONAL_EXCITATION_EV,
    vibrational_energy: float = H2_VIBRATIONAL_EXCITATION_EV,
) -> list[CollisionProcess]:
    """Return the six proton processes with the given cross sections.

    The excitation thresholds ``rotational_energy`` and ``vibrational_energy``
    override whatever threshold the tables carry; the other tables are used
    with threshold zero.

    Args:
        cross_sections: Tables (energies in eV, cross sections in m^2) for
            every key in `PROTON_HYDROGEN_PROCESS_KEYS`.
        atom: The name of the atomic hydrogen background.
        molecule: The name of the molecular hydrogen background.
        h2_ion: A species name such as ``"H2+"``: the charge exchange with H2
            then creates that ion with the molecule's velocity; otherwise it
            only removes the proton.
        rotational_energy: Threshold of the rotational excitation in eV (or a
            Quantity).
        vibrational_energy: Threshold of the vibrational excitation in eV (or
            a Quantity).

    Raises:
        KeyError: If a table is missing.
    """
    missing = set(PROTON_HYDROGEN_PROCESS_KEYS) - set(cross_sections)
    if missing:
        raise KeyError(f"Missing cross sections for {sorted(missing)}")

    def table(key: str, threshold: float = 0.0) -> CrossSection:
        return cross_sections[key].with_threshold(threshold)

    return [
        CollisionProcess(
            kind="elastic",
            background=atom,
            cross_section=table("mt_h"),
            name="mt_h",
            energy_frame="center_of_mass",
        ),
        CollisionProcess(
            kind="elastic",
            background=molecule,
            cross_section=table("mt_h2"),
            name="mt_h2",
            energy_frame="lab",
        ),
        CollisionProcess(
            kind="backscatter",
            background=atom,
            cross_section=table("cx_h"),
            name="cx_h",
            energy_frame="lab",
        ),
        CollisionProcess(
            kind="charge_transfer",
            background=molecule,
            cross_section=table("cx_h2"),
            name="cx_h2",
            energy_frame="lab",
            products={} if h2_ion is None else {"ion": h2_ion},
        ),
        CollisionProcess(
            kind="excitation",
            background=molecule,
            cross_section=table("rot_h2", rotational_energy),
            name="rot_h2",
            energy_frame="lab",
        ),
        CollisionProcess(
            kind="excitation",
            background=molecule,
            cross_section=table("vib_h2", vibrational_energy),
            name="vib_h2",
            energy_frame="lab",
        ),
    ]


#: Lab energy of H+ on H [eV] up to which ``cx_h`` is Krstić and Schultz's spin
#: exchange (100 eV in the centre of mass), Janev and Smith's fit above.
EXCHANGE_JOIN_EV = 200.0


def _momentum_transfer_less_exchange() -> CrossSection:
    """Krstić-Schultz H+ + H momentum transfer less twice the spin exchange, >= 0."""
    from plasmacoll.krstic_schultz import (
        BOHR_AREA,
        KRSTIC_SCHULTZ_ENERGIES,
        KRSTIC_SCHULTZ_TABLES,
    )

    total = np.asarray(KRSTIC_SCHULTZ_TABLES[("H", "momentum_transfer")])
    exchange = np.asarray(KRSTIC_SCHULTZ_TABLES[("H", "charge_exchange")])
    return CrossSection(
        energy=np.asarray(KRSTIC_SCHULTZ_ENERGIES),
        sigma=BOHR_AREA * np.maximum(total - 2.0 * exchange, 0.0),
        label=(
            "H+ + H momentum transfer less twice the spin exchange, E_cm: "
            "Krstić and Schultz (1998), p. 78"
        ),
    )


def _proton_hydrogen_exchange() -> CrossSection:
    """H+ + H -> H + H+ against the lab energy: Krstić-Schultz to 200 eV, Janev-Smith above."""
    from plasmacoll.charge_exchange import proton_hydrogen_charge_exchange
    from plasmacoll.krstic_schultz import krstic_schultz_cross_section

    low = krstic_schultz_cross_section("H", "charge_exchange", "lab")
    energy = np.geomspace(0.2, 2.0e6, 321)
    sigma = np.where(
        energy <= EXCHANGE_JOIN_EV,
        np.asarray(xp.to_numpy(xp.asarray(low(energy))), dtype=float),
        proton_hydrogen_charge_exchange(energy),
    )
    return CrossSection(
        energy=energy,
        sigma=sigma,
        label=(
            "H+ + H -> H + H+, E_lab: Krstić and Schultz (1998), p. 78, to 200 eV; "
            "Janev and Smith (1993) above"
        ),
    )


def proton_hydrogen_cross_sections(
    distribution: VibrationalDistribution | None = None,
) -> dict[str, CrossSection]:
    """Return the shipped tables of ``mt_h``, ``mt_h2``, ``cx_h`` and ``cx_h2``.

    In the energy frames of `proton_hydrogen_processes`; add ``rot_h2`` and
    ``vib_h2`` to pass them on.

    Args:
        distribution: The vibrational population of H2 for ``cx_h2`` (15
            levels); by default the 5000 K Boltzmann population of the model.

    Raises:
        ValueError: If the distribution does not have the 15 levels of H2(X).
    """
    from plasmacoll.janev import (
        PROTON_H2_CHARGE_EXCHANGE_MAX_LEVEL,
        proton_h2_charge_exchange_fit,
    )
    from plasmacoll.krstic_schultz import krstic_schultz_cross_section

    if distribution is None:
        distribution = VibrationalDistribution.h2_ground_state_from_kelvin(5000.0)
    levels = PROTON_H2_CHARGE_EXCHANGE_MAX_LEVEL + 1
    if distribution.num_levels != levels:
        raise ValueError(
            f"the distribution has {distribution.num_levels} levels, the fits "
            f"{levels} (v = 0..14)"
        )
    tables = [
        proton_h2_charge_exchange_fit(v).cross_section(1.0e5) for v in range(levels)
    ]
    return {
        "mt_h": _momentum_transfer_less_exchange(),
        "mt_h2": krstic_schultz_cross_section("H2", "momentum_transfer", "lab"),
        "cx_h": _proton_hydrogen_exchange(),
        "cx_h2": CrossSection.vibrational_mixture(
            tables,
            distribution.populations,
            label=(
                f"H+ + H2(v) -> H + H2+ at T_vib = {distribution.temperature_ev:.3g} eV: "
                "Janev, Reiter and Samm (2003), eqs. (144) to (147)"
            ),
        ),
    }
