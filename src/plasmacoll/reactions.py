"""Binary reactions between two marker species, per cell, changing both markers at once.

The Monte Carlo collisions of `plasmacoll.mcc` collide markers with a background: a
plasma species as a target is a density, and the target markers do not change. Here both
partners are markers, sorted by cell as for the Coulomb and DSMC collisions
(`plasmacoll.coulomb.CellMarkers`), and every event changes both: mutual
neutralization removes the same weight from the positive and the negative ions,
recombination from the electrons and the ions, a charge transfer swaps the velocities of
an ion and a neutral marker, and an ionization consumes the neutral marker it ionizes.

Selection (no time counter, after Bird): in a cell of volume ``V`` with ``N_a`` and
``N_b`` markers, the step draws

    N_c = N_a N_b w_max (sigma g)_max dt / V        (N_a (N_a - 1) / 2 for a species with itself)

candidate pairs at random (rounded down or up at random), and a pair ``(i, j)`` reacts
with the probability ``max(w_i, w_j) sigma(E) g / ((sigma g)_max w_max)``, where ``w_max``
is the largest weight in the cell. An event acts on the weight ``w = min(w_i, w_j)`` of
both markers, so the physical rate is ``n_a n_b <sigma g>`` for any weights and the two
species lose the same weight event by event. A marker heavier than ``w`` is split: its
remainder keeps the old velocity and a new marker of weight ``w`` takes the new one. The
bound ``(sigma g)_max`` holds for every pair of the cell: the relative speeds are bounded by
the largest distances of the two species from the cell's mean velocity, and ``sigma g``
by its running maximum over speed.

Candidates that share a marker are tested and applied one after the other, each with the
weights and velocities the earlier ones left; a marker with no weight left takes no
further event. The rate is that of the state at the start of the step to O(nu dt).

MPI ranks that share cells react only their own markers; with ``reduce`` in
`plasmacoll.coulomb.CellMarkers.from_sorted`, ``dt / V`` is scaled by
``sqrt(W_a W_b / (w_a w_b))`` (global over local weights), as for the Coulomb collisions:
the rates are exact when every rank holds the same share of both species in a cell.

The arrays are processed on the host (NumPy); CuPy arrays are copied there and back.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from methodcard import method
from plasma_params.units import convert_units, unit_field

from plasmacoll._profiling import PROFILE_TAGS
from plasmacoll._types import Array
from plasmacoll.constants import ELEMENTARY_CHARGE
from plasmacoll.coulomb import CellMarkers, _rank_scale, _rng
from plasmacoll.cross_sections import CrossSection
from plasmacoll.mcc import (
    NewMarkers,
    _ionization_velocities,
    _scattered,
    _secondary_fraction,
    _unit,
)
from plasmacoll.process import ENERGY_SHARING, SCATTERING_MODELS

__all__ = [
    "REACTION_KINDS",
    "Reaction",
    "ReactionResult",
    "react",
]

#: The kinds `react` implements, with the product roles each takes.
REACTION_KINDS: dict[str, tuple[str, ...]] = {
    "elastic": (),
    "charge_transfer": (),
    "neutralization": ("a", "b"),
    "recombination": ("neutral",),
    "detachment": ("electron", "neutral"),
    "ionization": ("electron", "ion"),
}
#: The product roles a kind cannot do without.
_REQUIRED: dict[str, tuple[str, ...]] = {
    "detachment": ("electron",),
    "ionization": ("electron", "ion"),
}
#: The kinds that remove the weight ``w`` of species a, and of species b.
_REMOVES_A = ("neutralization", "recombination", "detachment")
_REMOVES_B = ("neutralization", "recombination", "ionization")
_SAFETY = 1.02
_BOUND_SAMPLES = 2048


@dataclass(frozen=True)
class Reaction:
    """One reaction of a marker of species ``a`` with a marker of species ``b``.

    Kinds and products (by role):

    - ``elastic``: the relative velocity turns in the centre of mass, isotropically
      or at the angle of the ``scattering`` model about its direction. ``a`` and ``b``
      may be the same species.
    - ``charge_transfer``: the relative velocity reverses without deflection; for
      equal masses (resonant: ``A+ + A -> A + A+``) the ion takes the neutral's
      velocity and the neutral the ion's. Species labels stay.
    - ``neutralization`` (``A+ + B- -> A + B``): both lose ``w``; optional products
      ``a`` and ``b`` made from each. With ``energy_release`` = 0 they keep the
      reactants' velocities; otherwise they leave back to back about the centre of
      mass with ``1/2 mu g^2 + energy_release`` (their masses must sum to the
      reactants').
    - ``recombination`` (``e + A+ -> A``): both lose ``w``; an optional ``neutral``
      at the ion's (``b``'s) velocity: the electron's momentum, O(m_e / M), is dropped.
    - ``detachment`` (``A- + B -> A + B + e``): ``a`` is the negative ion and loses
      ``w``; the ``electron`` leaves isotropically about the centre of mass with
      ``1/2 mu g^2 - energy_loss``; an optional ``neutral`` keeps ``a``'s velocity;
      the partner ``b`` is not changed.
    - ``ionization`` (``A + B -> A + B+ + e``): ``b`` is the neutral marker and loses
      ``w``, with the kinematics of the Monte Carlo collisions' ionization
      (`plasmacoll.mcc`). Electron impact (the ``electron`` product is species
      ``a``): the two electrons share ``1/2 m_a g^2 - energy_loss`` by
      ``energy_sharing`` about the neutral's velocity, in the directions of
      ``scattering``, and the ``ion`` starts at the neutral's velocity. Ion impact:
      the electron takes its share of ``1/2 mu g^2 - energy_loss`` isotropically
      from the centre of mass, and ``a`` and the ion separate along the incident
      direction with the rest.

    An event below the threshold of detachment or ionization (``1/2 mu g^2``, or
    ``1/2 m_a g^2`` for electron impact, less than ``energy_loss``) does not happen,
    whatever the cross section there; `react` counts it.

    Args:
        species: The names ``(a, b)`` of the two species.
        kind: One of `REACTION_KINDS`.
        cross_section: The cross section against the collision energy.
        products: Product species by role (see above).
        name: A name for the counts; ``"<kind>:<a>+<b>"`` if empty.
        energy_loss: Threshold energy in eV of detachment and ionization; the
            cross section's threshold if None.
        energy_release: Energy in eV the products of a neutralization share on top
            of the relative energy, >= 0.
        energy_frame: ``"center_of_mass"`` looks the cross section up at
            ``1/2 mu g^2``, ``"lab"`` at ``1/2 m_a g^2`` (``a``'s energy in ``b``'s
            frame).
        scattering: One of `plasmacoll.process.SCATTERING_MODELS`, for elastic
            reactions and electron-impact ionization.
        energy_sharing: One of `plasmacoll.process.ENERGY_SHARING`, for
            ionization.
        sharing_energy: The width in eV of the ``"opal"`` sharing.

    Raises:
        ValueError: For an unknown kind, frame or product role, a missing product,
            a negative energy, a species with itself in another kind than elastic,
            or a scattering model or energy sharing the kind does not use.
    """

    species: tuple[str, str]
    kind: str
    cross_section: CrossSection
    products: Mapping[str, str] = field(default_factory=dict)
    name: str = ""
    energy_loss: float | None = unit_field("eV", None)
    energy_release: float = unit_field("eV", 0.0)
    energy_frame: str = "center_of_mass"
    scattering: str = "isotropic"
    energy_sharing: str = "equal"
    sharing_energy: float | None = unit_field("eV", None)

    def __post_init__(self) -> None:
        """Convert the energies and check the definition."""
        convert_units(self)
        object.__setattr__(self, "species", tuple(self.species))
        object.__setattr__(self, "products", dict(self.products))
        if self.kind not in REACTION_KINDS:
            raise ValueError(
                f"Unknown reaction kind {self.kind!r}; expected one of "
                f"{tuple(REACTION_KINDS)}"
            )
        if len(self.species) != 2:
            raise ValueError("a reaction needs two species (a, b)")
        if self.species[0] == self.species[1] and self.kind != "elastic":
            raise ValueError(
                f"{self.kind} needs two different species; only elastic reactions "
                "pair a species with itself"
            )
        unknown = set(self.products) - set(REACTION_KINDS[self.kind])
        if unknown:
            raise ValueError(f"{self.kind} has no product role(s) {sorted(unknown)}")
        missing = set(_REQUIRED.get(self.kind, ())) - set(self.products)
        if missing:
            raise ValueError(f"{self.kind} needs product species for {sorted(missing)}")
        if self.energy_frame not in ("center_of_mass", "lab"):
            raise ValueError('energy_frame must be "center_of_mass" or "lab"')
        if self.energy_loss is not None and not 0.0 <= self.energy_loss < math.inf:
            raise ValueError("energy_loss must be finite and >= 0")
        if not 0.0 <= self.energy_release < math.inf:
            raise ValueError("energy_release must be finite and >= 0")
        if self.energy_release and self.kind != "neutralization":
            raise ValueError("energy_release is only for neutralization")
        if self.scattering not in SCATTERING_MODELS:
            raise ValueError(f"scattering must be one of {SCATTERING_MODELS}")
        if self.scattering != "isotropic" and not (
            self.kind == "elastic" or self.electron_impact
        ):
            raise ValueError(
                "scattering is only for elastic reactions and electron-impact ionization"
            )
        if self.energy_sharing not in ENERGY_SHARING:
            raise ValueError(f"energy_sharing must be one of {ENERGY_SHARING}")
        if self.energy_sharing == "rudd":
            raise ValueError(
                'energy_sharing="rudd" is for ions on a gas (MonteCarloCollisions)'
            )
        if self.kind != "ionization" and (
            self.energy_sharing != "equal" or self.sharing_energy is not None
        ):
            raise ValueError(
                "energy_sharing and sharing_energy are only for ionization"
            )
        if self.energy_sharing == "opal" and not (
            self.sharing_energy is not None and 0.0 < self.sharing_energy < math.inf
        ):
            raise ValueError('energy_sharing="opal" needs sharing_energy > 0')
        if self.sharing_energy is not None and self.energy_sharing != "opal":
            raise ValueError('sharing_energy is only for energy_sharing="opal"')
        if not self.name:
            object.__setattr__(
                self, "name", f"{self.kind}:{self.species[0]}+{self.species[1]}"
            )

    @property
    def electron_impact(self) -> bool:
        """Return whether this is an ionization by an electron (the electron product is ``a``)."""
        return (
            self.kind == "ionization" and self.products["electron"] == self.species[0]
        )

    @property
    def loss(self) -> float:
        """Return the threshold energy in eV of detachment and ionization, else 0."""
        if self.kind not in ("detachment", "ionization"):
            return 0.0
        if self.energy_loss is not None:
            return self.energy_loss
        return self.cross_section.threshold


@dataclass
class ReactionResult:
    """What one call of `react` did.

    Attributes:
        counts: Events per cell.
        created: New markers per species: the products, and the split-off parts of
            reactants heavier than the event weight (under their own species).
        removed: Per reactant species, the markers this call left without weight:
            their rows in cell order (``parents``), positions, velocities and the
            weights they had (the caller removes them; their weight is now zero).
            Markers that had no weight before the call are not listed.
        energy_change: The kinetic energy (J) added: the changed and created
            markers less the weight taken from the reactants.
        bound_violations: Candidates whose ``sigma g`` exceeded the bound, plus
            the cells that would have drawn more candidates than they have pairs
            (capped at the pairs: the time step is too long for the densities).
        below_threshold: Accepted candidates of detachment or ionization whose
            energy is below ``energy_loss`` (a cross section non-zero below its
            threshold): no event.
    """

    counts: Array
    created: dict[str, list[NewMarkers]] = field(default_factory=dict)
    removed: dict[str, NewMarkers] = field(default_factory=dict)
    energy_change: float = 0.0
    bound_violations: int = 0
    below_threshold: int = 0

    @property
    def total(self) -> int:
        """Return the number of events."""
        return int(np.sum(xp.to_numpy(self.counts)))


@dataclass
class _Side:
    """The host copy of one species' markers: velocities, weights, cells and mass."""

    v: np.ndarray
    w: np.ndarray
    keys: np.ndarray
    start: np.ndarray
    mass: float

    @staticmethod
    def of(cells: CellMarkers) -> _Side:
        return _Side(
            v=np.array(xp.to_numpy(cells.velocities), dtype=float),
            w=np.array(xp.to_numpy(cells.weights), dtype=float),
            keys=np.asarray(xp.to_numpy(cells.keys), dtype=np.int64),
            start=np.asarray(xp.to_numpy(cells.cell_start), dtype=np.int64),
            mass=float(cells.mass),
        )


def _energy_mass(reaction: Reaction, mass_a: float, reduced: float) -> float:
    return mass_a if reaction.energy_frame == "lab" else reduced


def _sigma_g(reaction: Reaction, speed: np.ndarray, energy_mass: float) -> np.ndarray:
    energy = 0.5 * energy_mass * speed**2 / ELEMENTARY_CHARGE
    sigma = np.asarray(
        xp.to_numpy(reaction.cross_section(xp.asarray(energy))), dtype=float
    )
    return sigma * speed


def _bound_table(
    reaction: Reaction, energy_mass: float
) -> tuple[np.ndarray, np.ndarray]:
    """The running maximum of ``sigma g`` over the speeds of the table and a log grid."""
    table = np.asarray(xp.to_numpy(reaction.cross_section.energy), dtype=float)
    points = np.concatenate([table, [reaction.cross_section.threshold * (1 + 1e-12)]])
    points = points[points > 0.0]
    speeds = np.sqrt(2.0 * points * ELEMENTARY_CHARGE / energy_mass)
    top = float(np.max(speeds)) if speeds.size else 1.0
    grid = np.unique(
        np.concatenate([np.geomspace(top * 1e-8, top, _BOUND_SAMPLES), speeds])
    )
    return grid, np.maximum.accumulate(_sigma_g(reaction, grid, energy_mass))


def _bound(
    reaction: Reaction,
    table: tuple[np.ndarray, np.ndarray],
    limit: np.ndarray,
    energy_mass: float,
) -> np.ndarray:
    """``(sigma g)_max`` for relative speeds up to ``limit``, per cell."""
    speeds, running = table
    index = np.searchsorted(speeds, limit, side="right") - 1
    tabulated = np.where(index >= 0, running[np.clip(index, 0, None)], 0.0)
    direct = _sigma_g(reaction, limit, energy_mass)
    return _SAFETY * np.maximum(tabulated, direct)


def _spread(
    velocities: np.ndarray, keys: np.ndarray, num_cells: int
) -> tuple[np.ndarray, np.ndarray]:
    """The largest distance of a marker from its cell's mean velocity, and the means."""
    counts = np.bincount(keys, minlength=num_cells)
    safe = np.where(counts > 0, counts, 1)
    mean = np.stack(
        [np.bincount(keys, weights=v, minlength=num_cells) / safe for v in velocities]
    )
    distance = np.sqrt(np.sum((velocities - mean[:, keys]) ** 2, axis=0))
    spread = np.zeros(num_cells)
    np.maximum.at(spread, keys, distance)
    return spread, mean


def _isotropic(rng: Any, num: int) -> np.ndarray:
    cos = 2.0 * np.asarray(xp.to_numpy(rng.random(num))) - 1.0
    phi = 2.0 * np.pi * np.asarray(xp.to_numpy(rng.random(num)))
    sin = np.sqrt(np.clip(1.0 - cos**2, 0.0, None))
    return np.stack([sin * np.cos(phi), sin * np.sin(phi), cos])


def _directions(
    reaction: Reaction, rng: Any, energy: np.ndarray, g: np.ndarray, speed: np.ndarray
) -> np.ndarray:
    """Unit vectors ``(3, N)`` of the ``scattering`` model about ``g`` at ``energy`` (J)."""
    incident = _unit(xp.asarray(g.T), xp.asarray(speed))
    scattered = _scattered(
        rng, reaction.scattering, xp.asarray(energy / ELEMENTARY_CHARGE), incident
    )
    return np.asarray(xp.to_numpy(scattered), dtype=float).T


def _available(
    reaction: Reaction, speed: np.ndarray, mass_a: float, reduced: float
) -> np.ndarray:
    """The energy (J) a detachment or ionization can spend: the relative, or ``a``'s."""
    mass = mass_a if reaction.electron_impact else reduced
    return 0.5 * mass * speed**2


def _uniform(rng: Any, num: int) -> np.ndarray:
    return np.asarray(xp.to_numpy(rng.random(num)), dtype=float)


def _all_pairs(
    a: _Side, b: _Side, same: bool, cells: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Every pair of the given cells: rows of ``a`` and of ``b``, once each."""
    firsts, seconds = [], []
    for cell in cells:
        rows_a = np.arange(int(a.start[cell]), int(a.start[cell + 1]))
        rows_b = np.arange(int(b.start[cell]), int(b.start[cell + 1]))
        grid_a, grid_b = np.meshgrid(rows_a, rows_b, indexing="ij")
        keep = grid_a < grid_b if same else np.ones(grid_a.shape, dtype=bool)
        firsts.append(grid_a[keep])
        seconds.append(grid_b[keep])
    return np.concatenate(firsts), np.concatenate(seconds)


def _candidates(
    a: _Side,
    b: _Side,
    same: bool,
    expected: np.ndarray,
    rng: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw the candidate pairs of every cell: rows of ``a`` and of ``b``."""
    count = np.floor(expected).astype(np.int64)
    count += (_uniform(rng, count.size) < expected - count).astype(np.int64)
    cells = np.repeat(np.arange(count.size), count)
    if cells.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    num_a = a.start[1:] - a.start[:-1]
    num_b = b.start[1:] - b.start[:-1]
    first = a.start[cells] + np.floor(_uniform(rng, cells.size) * num_a[cells]).astype(
        np.int64
    )
    if same:
        # the second marker among the other N - 1 of the cell
        offset = np.floor(_uniform(rng, cells.size) * (num_a[cells] - 1)).astype(
            np.int64
        )
        second = a.start[cells] + offset
        second = np.where(second >= first, second + 1, second)
    else:
        second = b.start[cells] + np.floor(
            _uniform(rng, cells.size) * num_b[cells]
        ).astype(np.int64)
    return first, second


def _rounds(first: np.ndarray, second: np.ndarray, same: bool) -> list[np.ndarray]:
    """Group the events into rounds in which no marker appears twice.

    Every marker takes its events in their order: an event goes into the round after
    the last one that holds either of its markers.
    """
    offset = 0 if same or first.size == 0 else int(np.max(first)) + 1
    last: dict[int, int] = {}
    rounds = np.empty(first.size, dtype=np.int64)
    for k, (i, j) in enumerate(
        zip(first.tolist(), (second + offset).tolist(), strict=True)
    ):
        r = max(last.get(i, -1), last.get(j, -1)) + 1
        rounds[k] = last[i] = last[j] = r
    order = np.argsort(rounds, kind="stable")
    top = int(np.max(rounds)) if rounds.size else -1
    bounds = np.searchsorted(rounds[order], np.arange(top + 2))
    return [order[bounds[r] : bounds[r + 1]] for r in range(bounds.size - 1)]


def _kinetic(mass: float, weights: np.ndarray, velocities: np.ndarray) -> float:
    return 0.5 * mass * float(np.sum(weights * np.sum(velocities**2, axis=0)))


def _apply(
    reaction: Reaction,
    ha: _Side,
    hb: _Side,
    i: np.ndarray,
    j: np.ndarray,
    weight: np.ndarray,
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    masses: Mapping[str, float],
    created: dict[str, list[NewMarkers]],
    rng: Any,
) -> None:
    """Apply one round of events (no marker twice) to the host arrays."""
    name_a, name_b = reaction.species
    mass_a, mass_b = ha.mass, hb.mass
    total = mass_a + mass_b
    va, vb = ha.v[:, i].copy(), hb.v[:, j].copy()
    centre = (mass_a * va + mass_b * vb) / total
    g = va - vb
    speed = np.sqrt(np.sum(g**2, axis=0))
    reduced = mass_a * mass_b / total
    num = i.size

    def add(species: str, positions: np.ndarray, velocities: np.ndarray) -> None:
        created.setdefault(species, []).append(
            NewMarkers(positions.copy(), velocities.T.copy(), weight.copy())
        )

    def change(side: _Side, rows: np.ndarray, name: str, pos, new) -> None:
        """Give the weight ``w`` of the markers ``rows`` the velocities ``new``."""
        whole = side.w[rows] <= weight
        side.v[:, rows[whole]] = new[:, whole]
        split = ~whole
        if np.any(split):
            side.w[rows[split]] -= weight[split]
            created.setdefault(name, []).append(
                NewMarkers(
                    pos[rows[split]].copy(),
                    new[:, split].T.copy(),
                    weight[split].copy(),
                )
            )

    def take(side: _Side, rows: np.ndarray) -> None:
        side.w[rows] = np.where(side.w[rows] <= weight, 0.0, side.w[rows] - weight)

    kind = reaction.kind
    if kind in ("elastic", "charge_transfer"):
        if kind == "elastic":
            energy = 0.5 * _energy_mass(reaction, mass_a, reduced) * speed**2
            g_new = speed * _directions(reaction, rng, energy, g, speed)
        else:
            g_new = -g
        change(ha, i, name_a, pos_a, centre + (mass_b / total) * g_new)
        change(hb, j, name_b, pos_b, centre - (mass_a / total) * g_new)
        return
    products = reaction.products
    if kind == "neutralization":
        if reaction.energy_release == 0.0:
            if "a" in products:
                add(products["a"], pos_a[i], va)
            if "b" in products:
                add(products["b"], pos_b[j], vb)
        else:
            m1 = masses[products["a"]] if "a" in products else mass_a
            m2 = masses[products["b"]] if "b" in products else mass_b
            energy = (
                0.5 * reduced * speed**2 + reaction.energy_release * ELEMENTARY_CHARGE
            )
            relative = np.sqrt(2.0 * energy * (m1 + m2) / (m1 * m2))
            direction = _isotropic(rng, num) * relative
            if "a" in products:
                add(products["a"], pos_a[i], centre + (m2 / (m1 + m2)) * direction)
            if "b" in products:
                add(products["b"], pos_b[j], centre - (m1 / (m1 + m2)) * direction)
    elif kind == "recombination":
        if "neutral" in products:
            add(products["neutral"], pos_b[j], vb)
    elif kind == "detachment":
        residual = np.clip(
            0.5 * reduced * speed**2 - reaction.loss * ELEMENTARY_CHARGE, 0.0, None
        )
        electron_mass = masses[products["electron"]]
        electron_speed = np.sqrt(2.0 * residual / electron_mass)
        add(
            products["electron"],
            pos_a[i],
            centre + electron_speed * _isotropic(rng, num),
        )
        if "neutral" in products:
            add(products["neutral"], pos_a[i], va)
    else:  # ionization of the neutral marker b by a
        incident_direction = _unit(xp.asarray(g.T), xp.asarray(speed))
        incident, ion, electron = (
            np.asarray(xp.to_numpy(x), dtype=float).T
            for x in _ionization_velocities(
                rng,
                electron_impact=reaction.electron_impact,
                mass=mass_a,
                neutral_mass=mass_b,
                electron_mass=masses[products["electron"]],
                speed=xp.asarray(speed),
                loss=reaction.loss * ELEMENTARY_CHARGE,
                center_of_mass=xp.asarray(centre.T),
                incident_direction=incident_direction,
                neutral_velocities=xp.asarray(vb.T),
                fraction=lambda residual: _secondary_fraction(
                    rng, reaction.energy_sharing, reaction.sharing_energy, residual
                ),
                directions=lambda energy_ev: _scattered(
                    rng, reaction.scattering, energy_ev, incident_direction
                ),
            )
        )
        change(ha, i, name_a, pos_a, incident)
        add(products["ion"], pos_b[j], ion)
        add(products["electron"], pos_b[j], electron)
    if kind in _REMOVES_A:
        take(ha, i)
    if kind in _REMOVES_B:
        take(hb, j)


@method(
    equations={
        "candidates": r"N_c = N_a N_b\, w_\mathrm{max} (\sigma g)_\mathrm{max} \frac{\Delta t}{V}, \qquad P = \frac{\max(w_i, w_j)\,\sigma(E)\, g}{(\sigma g)_\mathrm{max}\, w_\mathrm{max}}",
        "event_weight": r"w = \min(w_i, w_j), \qquad \langle \Delta W_a \rangle = \langle \Delta W_b \rangle = \frac{\Delta t}{V}\sum_{i,j} w_i w_j\, \sigma g_{ij}",
        "centre_of_mass": r"\mathbf V = \frac{m_a \mathbf v_a + m_b \mathbf v_b}{m_a + m_b}, \qquad \mathbf v_a' = \mathbf V + \frac{m_b}{m_a + m_b}\mathbf g', \quad \mathbf v_b' = \mathbf V - \frac{m_a}{m_a + m_b}\mathbf g'",
    },
    assumptions=(
        r"no-time-counter selection among the markers of a cell, with a bound of $\sigma g$ from the velocity spreads of the cell and the running maximum of $\sigma g$",
        r"an event acts on the smaller weight of the pair on both markers; a heavier marker is split, so weight, momentum and energy of elastic and charge-transfer events are kept exactly and the two species of a neutralization lose the same weight event by event",
        r"candidates sharing a marker are applied in order with the state the earlier ones left",
        r"the markers of a cell are uniformly mixed: the cell is smaller than the scale of the densities",
    ),
    references=(
        "Bird, Molecular Gas Dynamics and the Direct Simulation of Gas Flows (Oxford, 1994)",
    ),
)
@sp.profile("plasmacoll.react", tags=PROFILE_TAGS)
def react(
    reaction: Reaction,
    a: CellMarkers,
    b: CellMarkers,
    dt: float,
    cell_volume: Array | float,
    positions: tuple[Array, Array] | None = None,
    masses: Mapping[str, float] | None = None,
    rng: Any = None,
) -> ReactionResult:
    """React the markers of ``a`` with those of ``b`` in every cell, in place.

    Velocities and weights of ``a`` and ``b`` change in place (a removed marker keeps
    zero weight and is listed in `ReactionResult.removed`, with its row, position,
    velocity and former weight); products and split-off markers are returned.

    Args:
        reaction: The reaction.
        a: The markers of ``reaction.species[0]``, sorted by cell.
        b: The markers of ``reaction.species[1]``, sorted into the same cells; the
            same object as ``a`` for an elastic reaction of a species with itself.
        dt: The time step in s.
        cell_volume: The volume of a cell in m^3, or one per cell.
        positions: The positions ``(N, ndim)`` of the markers of ``a`` and of ``b``,
            in cell order, copied to the new markers; zeros of one dimension if None.
        masses: The mass in kg of every product species.
        rng: The generator of the random numbers (`plasmacoll.make_rng`).

    Returns:
        The events per cell, the new and the emptied markers, the energy change and
        the bound violations.

    Raises:
        ValueError: If the velocities do not have three components, the species are
            sorted into different cells, a product has no mass, ``dt`` is not finite
            and positive, or a velocity or weight is not finite (or a weight negative).
    """
    same = a is b
    for cells in (a, b):
        if cells.velocities.shape[0] != 3:
            raise ValueError("reactions need three velocity components")
    if a.num_cells != b.num_cells:
        raise ValueError("both species must be sorted into the same cells")
    if same and reaction.species[0] != reaction.species[1]:
        raise ValueError(
            "the same markers for a and b need a reaction of a species with itself"
        )
    if not 0.0 < float(dt) < math.inf:
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    masses = dict(masses or {})
    for product in reaction.products.values():
        if product not in masses:
            raise ValueError(f"No mass given for product {product!r}")
    rng = _rng(rng)
    num_cells = a.num_cells
    name_a, name_b = reaction.species
    ha = _Side.of(a)
    hb = ha if same else _Side.of(b)
    for side in (ha, hb):
        if not (np.all(np.isfinite(side.v)) and np.all(np.isfinite(side.w))):
            raise ValueError("velocities and weights must be finite")
        if np.any(side.w < 0.0):
            raise ValueError("weights must be >= 0")
    if positions is None:
        pos_a, pos_b = np.zeros((ha.w.size, 1)), np.zeros((hb.w.size, 1))
    else:
        pos_a, pos_b = (np.asarray(xp.to_numpy(p), dtype=float) for p in positions)
    mass_a, mass_b = ha.mass, hb.mass
    reduced = mass_a * mass_b / (mass_a + mass_b)
    energy_mass = _energy_mass(reaction, mass_a, reduced)
    result = ReactionResult(counts=xp.zeros(num_cells, dtype=xp.int64))

    num_a = ha.start[1:] - ha.start[:-1]
    num_b = hb.start[1:] - hb.start[:-1]
    pairs = num_a * (num_a - 1) / 2.0 if same else num_a * num_b.astype(float)
    if ha.w.size == 0 or hb.w.size == 0 or not np.any(pairs > 0):
        return result
    spread_a, mean_a = _spread(ha.v, ha.keys, num_cells)
    spread_b, mean_b = _spread(hb.v, hb.keys, num_cells)
    limit = spread_a + spread_b + np.sqrt(np.sum((mean_a - mean_b) ** 2, axis=0))
    sigma_g_max = _bound(
        reaction, _bound_table(reaction, energy_mass), limit, energy_mass
    )
    weight_max = np.zeros(num_cells)
    np.maximum.at(weight_max, ha.keys, ha.w)
    np.maximum.at(weight_max, hb.keys, hb.w)
    scale = np.asarray(
        xp.to_numpy(
            xp.asarray(dt / xp.asarray(cell_volume, dtype=float) * _rank_scale(a, b))
        ),
        dtype=float,
    ) * np.ones(num_cells)
    expected = pairs * weight_max * sigma_g_max * scale
    # more candidates than pairs would test some pairs twice: capped, and counted
    excess = expected > pairs
    result.bound_violations = int(np.count_nonzero(excess))
    expected = np.where(excess, 0.0, expected)
    first, second = _candidates(ha, hb, same, expected, rng)
    if np.any(excess):
        # every pair of a capped cell once, in a random order
        all_first, all_second = _all_pairs(ha, hb, same, np.flatnonzero(excess))
        first = np.concatenate([first, all_first])
        second = np.concatenate([second, all_second])
        order = np.argsort(_uniform(rng, first.size), kind="stable")
        first, second = first[order], second[order]
    if first.size == 0:
        return result

    uniforms = _uniform(rng, first.size)
    weights_before = (ha.w.copy(), hb.w.copy())
    before = _kinetic(mass_a, ha.w, ha.v) + (
        0.0 if same else _kinetic(mass_b, hb.w, hb.v)
    )
    counts = np.zeros(num_cells, dtype=np.int64)
    created: dict[str, list[NewMarkers]] = {}
    # the candidates of a round share no marker; each is tested with the state the
    # earlier rounds left
    for candidates in _rounds(first, second, same):
        i, j = first[candidates], second[candidates]
        relative = ha.v[:, i] - hb.v[:, j]
        speed = np.sqrt(np.sum(relative**2, axis=0))
        cell = ha.keys[i]
        sigma_g = _sigma_g(reaction, speed, energy_mass)
        ratio = np.where(sigma_g_max[cell] > 0.0, sigma_g / sigma_g_max[cell], 0.0)
        result.bound_violations += int(np.count_nonzero(ratio > 1.0 + 1e-9))
        heavier = np.maximum(ha.w[i], hb.w[j])
        weight = np.minimum(ha.w[i], hb.w[j])
        accept = (uniforms[candidates] * weight_max[cell] < ratio * heavier) & (
            weight > 0.0
        )
        if reaction.loss > 0.0:
            # a cross section non-zero below its threshold: no event, counted
            forbidden = (
                _available(reaction, speed, mass_a, reduced)
                < reaction.loss * ELEMENTARY_CHARGE
            )
            result.below_threshold += int(np.count_nonzero(accept & forbidden))
            accept &= ~forbidden
        i, j, weight = i[accept], j[accept], weight[accept]
        if i.size == 0:
            continue
        np.add.at(counts, ha.keys[i], 1)
        _apply(reaction, ha, hb, i, j, weight, pos_a, pos_b, masses, created, rng)

    after = _kinetic(mass_a, ha.w, ha.v) + (
        0.0 if same else _kinetic(mass_b, hb.w, hb.v)
    )
    for species, batches in created.items():
        mass = masses.get(species) or (mass_a if species == name_a else mass_b)
        after += sum(_kinetic(mass, x.weights, x.velocities.T) for x in batches)
    result.energy_change = after - before
    for data, cells, name, pos, start in (
        (ha, a, name_a, pos_a, weights_before[0]),
        (hb, b, name_b, pos_b, weights_before[1]),
    ):
        cells.velocities[...] = xp.asarray(data.v)
        cells.weights[...] = xp.asarray(data.w)
        rows = np.flatnonzero((start > 0.0) & (data.w <= 0.0))
        if rows.size:
            result.removed[name] = NewMarkers(
                xp.asarray(pos[rows]),
                xp.asarray(data.v[:, rows].T),
                xp.asarray(start[rows]),
                xp.asarray(rows),
            )
        if same:
            break
    result.counts = xp.asarray(counts)
    result.created = {
        species: [
            NewMarkers(
                xp.asarray(x.positions), xp.asarray(x.velocities), xp.asarray(x.weights)
            )
            for x in batches
        ]
        for species, batches in created.items()
    }
    return result
