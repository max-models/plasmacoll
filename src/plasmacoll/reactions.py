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

The candidates of a cell are drawn and tested by a compiled kernel
(``plasmacoll.kernels.react_collide``), the cells in parallel; CuPy arrays stay on the GPU.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from methodcard import method
from plasma_params.units import convert_units, unit_field

from plasmacoll._profiling import PROFILE_TAGS
from plasmacoll._types import Array
from plasmacoll.constants import ELEMENTARY_CHARGE
from plasmacoll.coulomb import CellMarkers, _rank_scale, _rng, _run
from plasmacoll.cross_sections import CrossSection
from plasmacoll.kernels.cell_extremes import kernel as _extremes_kernel
from plasmacoll.kernels.collision_math import SCATTERING, SHARING
from plasmacoll.kernels.react_collide import kernel as _react_kernel
from plasmacoll.kernels.react_collide.react_collide_numpy import KINDS
from plasmacoll.mcc import NewMarkers, draw_seed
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
#: Which of the three velocities that the kernel writes per event a product takes.
_PARTS: dict[str, dict[str, int]] = {
    "neutralization": {"a": 0, "b": 1},
    "recombination": {"neutral": 1},
    "detachment": {"electron": 2, "neutral": 0},
    "ionization": {"electron": 2, "ion": 1},
}
#: The number of the draw that rounds the candidates of a cell, beyond those of the kernel.
_ROUNDING = 2**62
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


class _Extremes(NamedTuple):
    """The mean velocity, the farthest marker from it and the largest weight per cell."""

    mean: Array
    spread: Array
    weight_max: Array


def _extremes(cells: CellMarkers) -> _Extremes:
    """Return the extremes of the cells; raise for markers that are not valid."""
    num_cells = cells.num_cells
    found = _Extremes(
        xp.zeros((3, num_cells)), xp.zeros(num_cells), xp.zeros(num_cells)
    )
    invalid = xp.zeros(num_cells, dtype=xp.int64)
    if num_cells == 0 or cells.weights.shape[0] == 0:
        return found
    outputs = [*found, invalid]
    _run(
        _extremes_kernel,
        outputs,
        cells.cell_start,
        cells.velocities,
        cells.weights,
        *outputs,
    )
    if xp.any(invalid == 1):
        raise ValueError("velocities and weights must be finite")
    if xp.any(invalid == 2):
        raise ValueError("weights must be >= 0")
    return found


class _Law(NamedTuple):
    """The arguments of the ``react_collide`` kernel for one reaction."""

    kind: int
    scattering: int
    sharing: int
    constants: list[float]


def _energy_mass(reaction: Reaction, mass_a: float, reduced: float) -> float:
    return mass_a if reaction.energy_frame == "lab" else reduced


def _law(
    reaction: Reaction, mass_a: float, mass_b: float, masses: Mapping[str, float]
) -> _Law:
    """Return the codes and the constants of ``reaction`` (``react_collide_numpy.py``)."""
    kind = reaction.kind
    if kind == "ionization":
        kind = "electron_ionization" if reaction.electron_impact else "ion_ionization"
    products = {
        _PARTS[reaction.kind][role]: masses[species]
        for role, species in reaction.products.items()
    }
    if reaction.kind in ("elastic", "charge_transfer"):
        products = {0: mass_a, 1: mass_b}
    elif reaction.kind == "ionization":
        products[0] = mass_a
    constants = [
        mass_a,
        mass_b,
        _energy_mass(reaction, mass_a, mass_a * mass_b / (mass_a + mass_b)),
        float(reaction.cross_section.threshold),
        reaction.loss * ELEMENTARY_CHARGE,
        reaction.energy_release * ELEMENTARY_CHARGE,
        float(reaction.sharing_energy or 0.0) * ELEMENTARY_CHARGE,
        masses[reaction.products["a"]] if "a" in reaction.products else mass_a,
        masses[reaction.products["b"]] if "b" in reaction.products else mass_b,
        *(products.get(part, 0.0) for part in range(3)),
    ]
    return _Law(
        KINDS[kind],
        SCATTERING[reaction.scattering],
        SHARING[reaction.energy_sharing],
        constants,
    )


def _sigma_g(reaction: Reaction, speed: Array, energy_mass: float) -> Array:
    energy = 0.5 * energy_mass * speed**2 / ELEMENTARY_CHARGE
    return reaction.cross_section(energy) * speed


def _bound_table(reaction: Reaction, energy_mass: float) -> tuple[Array, Array]:
    """The running maximum of ``sigma g`` over the speeds of the table and a log grid."""
    table = np.asarray(xp.to_numpy(reaction.cross_section.energy), dtype=float)
    points = np.concatenate([table, [reaction.cross_section.threshold * (1 + 1e-12)]])
    points = points[points > 0.0]
    speeds = np.sqrt(2.0 * points * ELEMENTARY_CHARGE / energy_mass)
    top = float(np.max(speeds)) if speeds.size else 1.0
    grid = np.unique(
        np.concatenate([np.geomspace(top * 1e-8, top, _BOUND_SAMPLES), speeds])
    )
    sigma_g = xp.to_numpy(_sigma_g(reaction, xp.asarray(grid), energy_mass))
    return xp.asarray(grid), xp.asarray(np.maximum.accumulate(sigma_g))


def _bound(
    reaction: Reaction,
    table: tuple[Array, Array],
    limit: Array,
    energy_mass: float,
) -> Array:
    """``(sigma g)_max`` for relative speeds up to ``limit``, per cell."""
    speeds, running = table
    index = xp.searchsorted(speeds, limit, side="right") - 1
    tabulated = xp.where(index >= 0, running[xp.clip(index, 0, None)], 0.0)
    direct = _sigma_g(reaction, limit, energy_mass)
    return _SAFETY * xp.maximum(tabulated, direct)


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
    seed = draw_seed(_rng(rng))
    num_cells = a.num_cells
    result = ReactionResult(counts=xp.zeros(num_cells, dtype=xp.int64))
    extremes_a = _extremes(a)
    extremes_b = extremes_a if same else _extremes(b)
    num_a = a.cell_start[1:] - a.cell_start[:-1]
    num_b = b.cell_start[1:] - b.cell_start[:-1]
    pairs = num_a * (num_a - 1) // 2 if same else num_a * num_b
    if num_cells == 0 or int(xp.max(pairs)) == 0:
        return result
    law = _law(reaction, float(a.mass), float(b.mass), masses)
    energy_mass = law.constants[2]
    limit = extremes_a.spread + extremes_b.spread
    limit = limit + xp.sqrt(xp.sum((extremes_a.mean - extremes_b.mean) ** 2, axis=0))
    sigma_g_max = _bound(
        reaction, _bound_table(reaction, energy_mass), limit, energy_mass
    )
    weight_max = xp.maximum(extremes_a.weight_max, extremes_b.weight_max)
    scale = dt / xp.asarray(cell_volume, dtype=float) * _rank_scale(a, b)
    expected = pairs * weight_max * sigma_g_max * scale
    # more candidates than pairs would test some pairs twice: every pair of such a cell
    # once in a random order, and counted
    every_pair = expected > pairs
    candidates = xp.floor(xp.where(every_pair, 0.0, expected)).astype(xp.int64)
    rounding = xp.rng.philox_uniform(seed, xp.arange(num_cells), _ROUNDING)
    candidates += rounding < expected - candidates
    candidates = xp.where(every_pair, pairs, candidates)
    offsets = xp.zeros(num_cells + 1, dtype=xp.int64)
    offsets[1:] = xp.cumsum(candidates)
    slots = int(offsets[-1])
    if slots == 0:
        return result
    violations, below = (xp.zeros(num_cells, dtype=xp.int64) for _ in range(2))
    energy_change = xp.zeros(num_cells)
    event_a, event_b, split = (xp.empty(slots, dtype=xp.int64) for _ in range(3))
    weight, new = xp.empty(slots), xp.empty((9, slots))
    before = [cells.weights.copy() for cells in ((a,) if same else (a, b))]
    outputs = [
        *(a.velocities, a.weights, b.velocities, b.weights),
        *(result.counts, violations, below, energy_change),
        *(event_a, event_b, split, weight, new),
    ]
    _run(
        _react_kernel,
        outputs,
        offsets,
        every_pair.astype(xp.int64),
        a.cell_start,
        b.cell_start,
        a.velocities,
        b.velocities,
        a.weights,
        b.weights,
        sigma_g_max,
        weight_max,
        xp.asarray(reaction.cross_section.energy, dtype=float),
        xp.asarray(reaction.cross_section.sigma, dtype=float),
        seed,
        law.kind,
        law.scattering,
        law.sharing,
        int(same),
        xp.asarray(law.constants),
        *outputs[4:],
    )
    result.bound_violations = int(xp.sum(violations) + xp.sum(every_pair))
    result.below_threshold = int(xp.sum(below))
    result.energy_change = float(xp.sum(energy_change))
    if positions is None:
        positions = (
            xp.zeros((a.weights.shape[0], 1)),
            xp.zeros((b.weights.shape[0], 1)),
        )
    pos_a, pos_b = (xp.asarray(p, dtype=float) for p in positions)
    events = xp.where(event_a >= 0)[0]
    rows = (event_a[events], event_b[events])
    weight, split, new = weight[events], split[events], new[:, events]

    def add(species: str, part: int, at: Array, rows: Array, which: Any = None) -> None:
        """Keep the markers of velocity ``part`` of the events, those ``which`` if given."""
        velocities, weights = new[3 * part : 3 * part + 3].T, weight
        if which is not None:
            which = xp.where(which)[0]
            rows, velocities, weights = rows[which], velocities[which], weights[which]
        if rows.shape[0]:
            result.created.setdefault(species, []).append(
                NewMarkers(at[rows], xp.ascontiguousarray(velocities), weights.copy())
            )

    name_a, name_b = reaction.species
    if reaction.kind in ("elastic", "charge_transfer", "ionization"):
        add(name_a, 0, pos_a, rows[0], split % 2 == 1)
    if reaction.kind in ("elastic", "charge_transfer"):
        add(name_b, 1, pos_b, rows[1], split >= 2)
    for role, species in reaction.products.items():
        part = _PARTS[reaction.kind][role]
        beside_a = role == "a" or reaction.kind == "detachment"
        add(species, part, *((pos_a, rows[0]) if beside_a else (pos_b, rows[1])))
    for name, cells, pos, start, kinds in zip(
        reaction.species,
        (a, b),
        (pos_a, pos_b),
        before,
        (_REMOVES_A, _REMOVES_B),
        strict=False,
    ):
        if reaction.kind not in kinds:
            continue
        gone = xp.where((start > 0.0) & (cells.weights <= 0.0))[0]
        if gone.shape[0]:
            result.removed[name] = NewMarkers(
                pos[gone], cells.velocities[:, gone].T, start[gone], gone
            )
    return result
