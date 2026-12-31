"""The reactions of a fast hydrogen or deuterium beam with the gas of its beam line.

A negative-ion beam on its way through the accelerator and the neutralizer
meets the gas that leaks from the source: its ions are stripped (H- -> H, the
loss of the accelerator), the stripped neutrals ionized (H -> H+), the positive
ions neutralized by capture (H+ + H2 -> H + H2+), and every state ionizes the gas
(X + H2 -> X + H2+ + e), whose slow ions the accelerator's field sends back
towards the source (backstreaming). `BeamGasReactions` holds these
reactions with their cross sections against the projectile's energy and gives
them both as charge-state cross sections at one energy
(`BeamGasReactions.transitions`, for
`plasmacoll.charge_states.charge_state_fractions`) and as processes of
`plasmacoll.mcc.MonteCarloCollisions` (`BeamGasReactions.processes`,
``stripping`` and ``beam_ionization``), so that markers and fractions use the
same data. A gas profile along the beam is a
`plasmacoll.background.DensityProfile` of the gas background.

`hydrogen_beam_on_h2` assembles them for H2 gas from their sources:

=====================  ==================================================  ===============
reaction               cross section                                       status
=====================  ==================================================  ===============
H- -> H                Janev, Reiter and Samm (2003), eq. (159)            data
H- -> H+               Barnett (1990), p. F-10                             data
H -> H+                Barnett (1990), p. E-6                              data
H+ -> H (H2+ left)     Janev et al., eqs. (144), (145); above 130 keV/amu  data
                       Barnett (1990), p. A-28
H+ + H2 -> H2+ + e     Rudd et al. (1992)                                  data
H + H2 -> H2+ + e      Barnett (1990), p. D-4; above 400 keV/amu Rudd's    data to 400 keV
                       proton cross section, scaled to join it
H- + H2 -> H2+ + e     Rudd's proton cross section at the same speed       placeholder
=====================  ==================================================  ===============

Barnett's tables are in `plasmacoll.redbook`. Every reaction says where its
cross section comes from (`BeamGasReaction.source`) and whether it is a
stand-in (`BeamGasReaction.placeholder`).
A deuterium beam takes the hydrogen data at the same speed (half the energy),
as BBCNI (Hurlbatt et al., Plasma Phys. Control. Fusion 61, 105012, 2019) does
for D- with the H- data; the reactions' sources say so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import cunumpy as xp
import numpy as np
from methodcard import method
from plasma_params.units import convert_units, to_unit, unit_field

from plasmacoll.charge_states import (
    HYDROGEN_CHARGES,
    HYDROGEN_STATES,
    ChargeStateTransitions,
)
from plasmacoll.constants import ATOMIC_MASS, ELECTRON_MASS
from plasmacoll.cross_sections import CrossSection
from plasmacoll.janev import H_MINUS_BINDING_ENERGY, JANEV_FITS
from plasmacoll.process import CollisionProcess
from plasmacoll.redbook import REDBOOK_H2
from plasmacoll.secondaries import RUDD_H2

__all__ = [
    "BeamGasReaction",
    "BeamGasReactions",
    "hydrogen_beam_on_h2",
]

#: The energy in eV/amu above which the capture is Barnett's and not Janev's,
#: whose fit ends near 200 keV: the two cross there.
CAPTURE_SWITCH = 1.3e5
#: Width ``w`` in eV of the ejected electrons' energy distribution in H2: the
#: binding energy (15.43 eV), the scale of Rudd's spectrum.
H2_SHARING_ENERGY = 15.43
#: The energies in eV that free the electron of H(1s) and of H2.
H_BINDING, H2_BINDING = 13.6, 15.43
#: The masses in kg of the hydrogen and deuterium atoms (CODATA 2018).
_ATOM_MASS = {"H": 1.00782503207 * ATOMIC_MASS, "D": 2.01410177812 * ATOMIC_MASS}
#: The lab energy of a hydrogen projectile on H2 per energy in the centre of mass.
LAB_FACTOR = 1.5


@dataclass(frozen=True)
class BeamGasReaction:
    """One reaction of a beam state with a gas target.

    Attributes:
        start: The beam state before (``"-"``, ``"0"`` or ``"+"``).
        end: The state after, or None for the ionization of the target, which
            leaves the state unchanged.
        target: The target's name.
        cross_section: Against the projectile's energy in eV with the target at
            rest (the lab frame), for the beam's isotope.
        source: Where the cross section comes from.
        placeholder: Whether the cross section is a stand-in, not data.
    """

    start: str
    end: str | None
    target: str
    cross_section: CrossSection
    source: str
    placeholder: bool = False

    @property
    def is_ionization(self) -> bool:
        """Whether the reaction ionizes the target and keeps the beam's state."""
        return self.end is None

    @property
    def name(self) -> str:
        """``"<start>-><end>:<target>"``, or ``"<start>:ionization:<target>"``."""
        if self.end is None:
            return f"{self.start}:ionization:{self.target}"
        return f"{self.start}->{self.end}:{self.target}"


@dataclass(frozen=True)
class BeamGasReactions:
    """The reactions of a beam with its gas, as fractions and as Monte Carlo processes.

    Attributes:
        reactions: The reactions.
        states: The beam's charge states, in the order of the fractions.
        charges: The charge of every state in e.
        sharing_energy: The width ``w`` in eV of the energy of the electrons
            the ionization ejects (see ``beam_ionization`` in
            `plasmacoll.mcc`); also an astropy Quantity or a string such
            as ``"15.4 eV"``.
    """

    reactions: Sequence[BeamGasReaction]
    states: Sequence[str] = HYDROGEN_STATES
    charges: Mapping[str, int] = field(default_factory=lambda: dict(HYDROGEN_CHARGES))
    sharing_energy: float = unit_field("eV", H2_SHARING_ENERGY)

    def __post_init__(self) -> None:
        """Convert the sharing energy and validate the states of the reactions."""
        convert_units(self)
        object.__setattr__(self, "reactions", tuple(self.reactions))
        object.__setattr__(self, "states", tuple(self.states))
        object.__setattr__(self, "charges", dict(self.charges))
        missing = set(self.states) - set(self.charges)
        if missing:
            raise ValueError(f"no charge given for the state(s) {sorted(missing)}")
        for reaction in self.reactions:
            ends = (reaction.start,) + (() if reaction.end is None else (reaction.end,))
            if any(state not in self.states for state in ends):
                raise ValueError(f"{reaction.name}: unknown state")
            if reaction.end == reaction.start:
                raise ValueError(f"{reaction.name}: a transition changes the state")
        names = [reaction.name for reaction in self.reactions]
        if len(set(names)) != len(names):
            raise ValueError("every reaction may appear once")

    @property
    def targets(self) -> tuple[str, ...]:
        """The target names, in the order they first appear."""
        return tuple(dict.fromkeys(reaction.target for reaction in self.reactions))

    @property
    def placeholders(self) -> tuple[str, ...]:
        """The names of the reactions whose cross sections are placeholders."""
        return tuple(r.name for r in self.reactions if r.placeholder)

    def transitions(self, energy: float) -> ChargeStateTransitions:
        """Return the charge-changing cross sections at the projectile energy (eV)."""
        energy = to_unit(energy, "eV", "energy")
        table: dict[str, dict[tuple[str, str], float]] = {t: {} for t in self.targets}
        for reaction in self.reactions:
            if reaction.end is not None:
                sigma = float(xp.to_numpy(reaction.cross_section(energy)))
                table[reaction.target][(reaction.start, reaction.end)] = sigma
        return ChargeStateTransitions(table, self.states)

    def ionization(self, energy: float) -> dict[str, dict[str, float]]:
        """Return ``{target: {state: sigma}}`` (m^2) at the projectile energy (eV)."""
        energy = to_unit(energy, "eV", "energy")
        table: dict[str, dict[str, float]] = {t: {} for t in self.targets}
        for reaction in self.reactions:
            if reaction.end is None:
                sigma = float(xp.to_numpy(reaction.cross_section(energy)))
                table[reaction.target][reaction.start] = sigma
        return table

    def processes(
        self,
        species: Mapping[str, str],
        backgrounds: Mapping[str, str] | None = None,
        *,
        electron: str | None = None,
        ions: Mapping[str, str] | None = None,
    ) -> dict[str, list[CollisionProcess]]:
        """Return the processes of every state for the Monte Carlo collisions.

        A transition becomes a ``stripping`` process that moves the marker to
        the species of its end state, the ionization of a target a
        ``beam_ionization`` process that creates the target's ion; both look up
        their cross sections in the lab frame.

        Args:
            species: The species name of every state, e.g.
                ``{"-": "H-", "0": "H", "+": "H+"}``; states without a species
                are left out with their reactions.
            backgrounds: The background name of every target (the target name
                if missing).
            electron: The species of the released and ejected electrons; not
                tracked if None.
            ions: ``{target: species}``, the ion that a capture or an
                ionization leaves behind. The ionization of a target without one
                is left out; a capture on it leaves no ion.

        Returns:
            ``{species: [processes]}``, named as the reactions.
        """
        backgrounds = dict(backgrounds or {})
        ions = dict(ions or {})
        processes: dict[str, list[CollisionProcess]] = {}
        for reaction in self.reactions:
            if reaction.start not in species:
                continue
            background = backgrounds.get(reaction.target, reaction.target)
            products: dict[str, str] = {}
            end = reaction.end
            if end is None:
                if reaction.target not in ions:
                    continue
                products["ion"] = ions[reaction.target]
                if electron is not None:
                    products["electron"] = electron
                process = CollisionProcess(
                    "beam_ionization",
                    background,
                    reaction.cross_section,
                    name=reaction.name,
                    energy_frame="lab",
                    products=products,
                    sharing_energy=self.sharing_energy,
                )
            else:
                if end not in species:
                    continue
                change = int(self.charges[end]) - int(self.charges[reaction.start])
                products["projectile"] = species[end]
                if change > 0 and electron is not None:
                    products["electron"] = electron
                if change < 0 and reaction.target in ions:
                    products["ion"] = ions[reaction.target]
                process = CollisionProcess(
                    "stripping",
                    background,
                    reaction.cross_section,
                    name=reaction.name,
                    energy_frame="lab",
                    products=products,
                    charge_change=change,
                )
            processes.setdefault(species[reaction.start], []).append(process)
        return processes


@method(
    equations={
        "same_speed": r"\sigma_\mathrm{D}(E) = \sigma_\mathrm{H}\Big(E\,\frac{m_\mathrm{H}}{m_\mathrm{D}}\Big), \qquad E_\mathrm{th,D} = E_\mathrm{th,H}\,\frac{m_\mathrm{D}}{m_\mathrm{H}}",
        "ionization_by_protons": r"\sigma_\mathrm{iz}^{+}(E) = \sigma_\mathrm{Rudd}(T), \qquad T = \frac{m_e}{m_{\mathrm{H}^+}}\,E, \qquad \sigma_\mathrm{iz}^{-} = \sigma_\mathrm{Rudd}\ \text{at the same speed}",
        "ionization_by_atoms": r"\sigma_\mathrm{iz}^{0}(\epsilon) = \sigma_\mathrm{D4}(\epsilon) \ (\epsilon \le \epsilon_1), \qquad \sigma_\mathrm{iz}^{0}(\epsilon) = \sigma_\mathrm{D4}(\epsilon_1)\,\frac{\sigma_\mathrm{Rudd}(\epsilon)}{\sigma_\mathrm{Rudd}(\epsilon_1)} \ (\epsilon > \epsilon_1), \qquad \epsilon_1 = 400\ \mathrm{keV/amu}",
    },
    assumptions=(
        r"H$^-$ stripping from Janev eq. (159); H$^+$ capture from eqs. (144), (145), above 130 keV/amu, where the two cross, from Barnett's table A-28",
        r"stripping of H from Barnett's table E-6, double stripping of H$^-$ from F-10, ionization by H from D-4, all with 30 % accuracy; below the first point of a table its power law goes on, to zero below the lab energy $\tfrac32 I$ that frees the electrons ($I$ = 14.35, 13.6 and 15.43 eV)",
        r"a placeholder, labelled as such: the gas ionization by H$^-$",
        r"the three states share one table (their masses differ by electrons); 241 logarithmic energies from 1 eV to 2 MeV, the last value beyond",
    ),
    references=(
        "Janev, Reiter and Samm, Jül-4105 (2003), eqs. (144), (145), (159)",
        "[Barnett (ed.), Atomic Data for Fusion, Vol. 1, ORNL-6086/V1 (1990)](https://www.osti.gov/biblio/6570226)",
        "[Rudd, Kim, Madison and Gay, Rev. Mod. Phys. 64, 441 (1992)](https://doi.org/10.1103/RevModPhys.64.441)",
        "Hurlbatt et al., Plasma Phys. Control. Fusion 61, 105012 (2019)",
    ),
    components=(
        "plasmacoll.janev.HydrogenFit",
        "plasmacoll.redbook.RedbookTable.__call__",
        "plasmacoll.secondaries.RuddIonization",
    ),
)
def hydrogen_beam_on_h2(
    isotope: str = "H",
    max_energy: float = 2.0e6,
    target: str = "H2",
    num: int = 241,
) -> BeamGasReactions:
    """Return the reactions of a hydrogen or deuterium beam with H2 (or D2) gas.

    See the module docstring for the sources and the placeholder.

    Args:
        isotope: ``"H"`` or ``"D"``; a deuterium beam takes the hydrogen data at
            the same speed.
        max_energy: The largest projectile energy in eV of the tables; beyond
            it the last values hold. Also an astropy Quantity or a string such
            as ``"2 MeV"``.
        target: The name of the gas target.
        num: The number of table points per cross section.

    Returns:
        The reactions, with their cross sections against the projectile's lab
        energy.
    """
    if isotope not in _ATOM_MASS:
        raise ValueError(f"isotope must be 'H' or 'D', not {isotope!r}")
    max_energy = to_unit(max_energy, "eV", "max_energy")
    if max_energy <= 0.0:
        raise ValueError("max_energy must be > 0")
    # the hydrogen data at the energy of a hydrogen projectile of the same speed
    speed_ratio = _ATOM_MASS["H"] / _ATOM_MASS[isotope]
    flag = "" if isotope == "H" else "; hydrogen data at the same speed"
    energy = np.geomspace(1.0, max_energy, num)

    def tabulated(function, threshold: float, label: str) -> CrossSection:
        grid = (
            np.concatenate([[threshold / speed_ratio], energy]) if threshold else energy
        )
        grid = np.unique(grid[grid >= threshold / speed_ratio])
        return CrossSection.from_function(
            lambda e: function(e * speed_ratio),
            grid,
            threshold=threshold / speed_ratio,
            label=label,
        )

    detachment = JANEV_FITS["hminus_h2_detachment"]
    capture = JANEV_FITS["proton_h2_charge_exchange"]
    stripping = tabulated(detachment, detachment.threshold, detachment.label + flag)
    # the masses of the three states differ by electrons only: one speed, one table
    masses = {
        "-": _ATOM_MASS[isotope] + ELECTRON_MASS,
        "0": _ATOM_MASS[isotope],
        "+": _ATOM_MASS[isotope] - ELECTRON_MASS,
    }

    def rudd(state: str) -> CrossSection:
        model = RUDD_H2.with_projectile(masses[state])
        label = f"{RUDD_H2.label or 'Rudd ionization of H2'} by {state}"
        return CrossSection.from_function(
            lambda e: np.array([model.total(float(x)) for x in e]), energy, label=label
        )

    def barnett(key: str, binding: float) -> CrossSection:
        table = REDBOOK_H2[key]
        return tabulated(
            lambda e: table(e, _ATOM_MASS["H"]),
            binding * LAB_FACTOR,
            table.reaction + flag,
        )

    capture_table = REDBOOK_H2["capture"]
    atom_table = REDBOOK_H2["ionization_by_h"]

    def captured(e: np.ndarray) -> np.ndarray:
        """Janev's fit, and Barnett's table above the switch (hydrogen energies)."""
        above = e * ATOMIC_MASS / _ATOM_MASS["H"] > CAPTURE_SWITCH
        fitted = np.asarray(xp.to_numpy(capture(e)))
        return np.where(above, capture_table(e, _ATOM_MASS["H"]), fitted)

    def ionized_by_atoms(e: np.ndarray) -> np.ndarray:
        """Barnett's table, and Rudd's shape above its last point (hydrogen energies)."""
        mass = _ATOM_MASS["H"]
        last = atom_table.points[-1][0] * mass / ATOMIC_MASS
        model = RUDD_H2.with_projectile(mass)
        scale = float(atom_table(last, mass)) / model.total(last)
        tail = np.array([model.total(float(x)) if x > last else 0.0 for x in e])
        return np.where(e > last, scale * tail, atom_table(e, mass))

    by_atoms = tabulated(
        ionized_by_atoms, H2_BINDING * LAB_FACTOR, atom_table.reaction + flag
    )
    return BeamGasReactions(
        [
            BeamGasReaction("-", "0", target, stripping, detachment.label + flag),
            BeamGasReaction(
                "+", "0", target,
                tabulated(captured, capture.threshold, capture.label + flag),
                f"{capture.label}; above {CAPTURE_SWITCH:g} eV/amu "
                + capture_table.source + flag,
            ),
            BeamGasReaction("+", None, target, rudd("+"), "Rudd et al. (1992)" + flag),
            BeamGasReaction(
                "-", "+", target, barnett("double_stripping", H_MINUS_BINDING_ENERGY + H_BINDING),
                REDBOOK_H2["double_stripping"].source + "; a power law outside" + flag,
            ),
            BeamGasReaction(
                "0", "+", target, barnett("stripping", H_BINDING),
                REDBOOK_H2["stripping"].source + "; a power law outside" + flag,
            ),
            BeamGasReaction(
                "-", None, target, rudd("-"),
                "placeholder: Rudd's proton ionization at the same speed", True,
            ),
            BeamGasReaction(
                "0", None, target, by_atoms,
                atom_table.source + "; a power law below, Rudd's shape for protons above" + flag,
            ),
        ]
    )  # fmt: skip
