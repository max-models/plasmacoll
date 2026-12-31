"""Monte Carlo collisions of charged particles with prescribed neutral backgrounds.

The operator implements the null-collision method (Vahedi and Surendra,
Comput. Phys. Commun. 87, 179 (1995)). Once per time step each marker of a
species becomes a candidate with probability ``1 - exp(-nu_max dt)``, where ``nu_max``
bounds the species' total collision frequency. A second random number then turns the
candidate into a real collision, so that a marker of total frequency ``nu`` collides with
probability ``1 - exp(-nu dt)`` whatever the bound, with process ``k`` in the share
``nu_k / nu``, or into a null collision. A marker collides at most once per step, which
requires ``nu dt << 1``; the operator warns when the probability of a candidate
``1 - exp(-nu_max dt)`` exceeds ``max_collision_probability``.

All kinematics are evaluated in the centre-of-mass frame of the marker and a
neutral partner whose velocity is sampled from the background Maxwellian.
"Scattered" means isotropically, or with the angular distribution of the
process's ``scattering`` model about the incident direction:

``elastic``
    Scattering of the relative velocity.
``backscatter``
    Relative velocity reversed (charge exchange for symmetric ion-atom pairs:
    the ion leaves with the neutral's velocity, and an optional ``neutral``
    product with the ion's velocity).
``excitation``, ``dissociation``
    Scattering with the relative kinetic energy reduced by the threshold.
    Dissociation can create a ``fragment`` neutral with the neutral's velocity.
``ionization``, ``dissociative_ionization``
    ``e + A -> 2e + A+``. The residual energy ``E - E_iz`` is shared between
    the primary and the secondary electron (equally, with a uniformly
    distributed fraction, or from the Opal-Peterson-Beaty distribution), both
    scattered in the neutral's frame. The new ion (and fragment) starts with
    the neutral's velocity. If the incident species is not the product
    electron (ion impact, ``A+ + B -> A+ + B+ + e``), the secondary electron
    takes its share of the centre-of-mass energy and is emitted isotropically,
    and the incident ion keeps its direction with the remaining energy. With
    ``energy_sharing="rudd"`` the electron's energy comes from Rudd's spectrum
    at the relative speed and it is emitted about the neutral's velocity.
``attachment``, ``dissociative_attachment``
    ``e + A -> A-``. The electron is removed and a negative ion (and fragment)
    is created with the neutral's velocity.
``charge_transfer``
    ``A+ + B -> A + B+``. The incident ion becomes a fast neutral and is
    removed, or moved to the optional ``neutral`` product species. If an
    ``ion`` product species is given, the new ion ``B+`` is created with the
    neutral's velocity. Use ``backscatter`` instead for resonant charge
    exchange, where ion and neutral are the same species.
``detachment``
    ``A- + B -> A + B + e``. The negative ion is removed and an electron is
    emitted isotropically in the centre-of-mass frame carrying the residual
    energy ``E - E_th``. The neutral fragments are not tracked.
``stripping``
    A fast projectile changes charge state, ``H- + B -> H + B + e``,
    ``H + B -> H+ + B + e``, ``H- + B -> H+ + B + 2e`` or the capture
    ``H+ + B -> H + B+``. The incident marker moves to its ``projectile``
    product species at its own velocity: for a beam the momentum transfer and
    the binding energies are negligible. The released electrons (the optional
    ``electron`` product, one marker of ``charge_change`` times the weight)
    move at the projectile's velocity, so momentum is conserved exactly when
    the incident mass is the product's plus the electrons'. The optional
    ``ion`` product, the ionized target, starts with the neutral's velocity.
    `plasmacoll.charge_states.stripping_processes` builds these
    processes from a `plasmacoll.charge_states.ChargeStateTransitions`,
    so that the markers and the fractions use the same cross sections.
``beam_ionization``
    A fast projectile ionizes the target, ``X + B -> X + B+ + e``, and keeps its
    velocity (the energy it loses, the binding energy and the electron's, is
    negligible against a beam's). The ``ion`` product, the ionized target,
    starts with the neutral's velocity; the optional ``electron`` product is
    emitted isotropically from the neutral with an energy from the
    Opal-Peterson-Beaty distribution ``1 / (1 + (E_s / w)^2)`` of width
    ``w = sharing_energy``, cut at the binary-encounter maximum
    ``2 m_e g^2`` (four times the energy of an electron at the projectile's
    speed). This is the gas ionization of a beam line, whose slow ions the
    accelerator's field sends back (backstreaming); momentum is conserved up
    to the electron's and the ion's recoil, negligible for a beam.

Products take the position and weight of the incident marker, which conserves
charge and particle number marker by marker, so markers may have any weights.
A code with one fixed weight per species must give species that exchange
particles the same weight; `plasmacoll.population` splits and merges
markers to control their number.

The targets are Maxwellian backgrounds. A background with a
`plasmacoll.background.DynamicProfile` follows a density set before
every step, e.g. that of a tracked plasma species on a grid, which makes that
species a target in the test-particle sense: ``detachment`` of H- by the
electrons (``e + H- -> H + 2e``), or mutual neutralization ``H+ + H- -> H + H``
as two ``charge_transfer`` processes without products, H- on the H+ density
and H+ on the H- density, which remove both species at the rate
``n+ n- <sigma v>`` (pairs balance on average, not event by event). The target
species itself is not changed by the collision. Coulomb collisions are outside
the scope of this operator.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from methodcard import Rule, method
from plasma_params.units import to_unit

from plasmacoll._profiling import PROFILE_TAGS
from plasmacoll._types import Array
from plasmacoll.background import NeutralBackground, is_dynamic
from plasmacoll.constants import ELEMENTARY_CHARGE
from plasmacoll.cross_sections import CrossSection
from plasmacoll.kernels.collision_math import SCATTERING, SHARING
from plasmacoll.kernels.mcc_collide.mcc_collide_numpy import KINDS
from plasmacoll.markers import MarkerSet
from plasmacoll.process import SUPERELASTIC_FLOOR, CollisionProcess

__all__ = [
    "MCCDiagnostics",
    "MCCResult",
    "MonteCarloCollisions",
    "NewMarkers",
    "ScoreEvents",
    "ScoreRecord",
    "make_rng",
    "scattering_cosine",
]

#: How `MonteCarloCollisions` draws the candidates and their process.
SAMPLING = ("random", "stratified")

#: Hartree energy in eV, the energy unit of the Okhrimovskyy scattering formula.
_HARTREE_EV = 27.211386245988


class NewMarkers(NamedTuple):
    """Markers created by collisions, for one product species.

    ``parents`` are the rows of the incident markers the collisions happened to
    (None for the consumed neutrals).
    """

    positions: Array
    velocities: Array
    weights: Array
    parents: Array | None = None


class ScoreEvents(NamedTuple):
    """The changes of the scores of one species' markers in one collision step.

    ``indices`` are the rows of the markers whose score changed, ``values`` the
    changes, shape ``(num_scores, len(indices))``, one row per watched process
    (`MonteCarloCollisions.score_names`).
    """

    indices: Array
    values: Array


@dataclass
class ScoreRecord:
    """What `MonteCarloCollisions.collide_species` reports for the scores.

    Attributes:
        names: The watched processes, the rows of the score values.
        events: The score changes of every incident species that collided.
        births: Per product species, in the order its new markers were added:
            the incident species and the rows of the parents of each batch, so
            that the products can inherit the scores of their parents.
    """

    names: tuple[str, ...] = ()
    events: dict[str, ScoreEvents] = field(default_factory=dict)
    births: dict[str, list[tuple[str, Array]]] = field(default_factory=dict)


def _drawn(counts: np.ndarray, num_processes: int) -> int:
    """Return the candidates of the kernel's ``counts``: null, real and forced collisions."""
    return int(counts[: num_processes + 1].sum() + counts[num_processes + 3 :].sum())


class MCCDiagnostics:
    """Collision counters for one species and one time step.

    Attributes:
        candidates: Markers that drew a (real or null) collision.
        null_collisions: Candidates that drew the null collision.
        counts: Real collisions per process name (markers).
        weights: The physical events per process name: the summed weights of
            the markers counted in ``counts``. With markers of unequal weight
            this, not ``counts`` times a mean weight, is the number of
            collisions in the gas.
        bound_violations: Candidates whose real frequency exceeded ``nu_max``,
            which should be zero; otherwise the collision rate is too low.
        collision_probability: ``1 - exp(-nu_max dt)``, the probability of a
            (real or null) collision per marker and step, and the largest
            probability of a real one; it must be small, as a marker collides
            at most once per step.
        energy_change: The kinetic energy (J) the collisions added to the
            markers, with their weights: the change of the collided markers, plus
            the products, minus the removed markers (for an energy budget, which
            then need not sum over every marker).
        forced: Per boosted process name, the events that only made products
            (`plasmacoll.process.CollisionProcess.boost`); ``counts``
            and ``weights`` hold the events in which the incident marker
            collided, an unbiased estimate of the process's events.

    On the device the counters, event weights and energy change can be left in
    their arrays (`device_arrays`) and are read back together on the first access
    to one of the fields above.
    """

    def __init__(
        self,
        candidates: int = 0,
        null_collisions: int = 0,
        counts: dict[str, int] | None = None,
        weights: dict[str, float] | None = None,
        forced: dict[str, int] | None = None,
        bound_violations: int = 0,
        collision_probability: float = 0.0,
        energy_change: float = 0.0,
    ) -> None:
        """Initialize the counters (empty unless given)."""
        #: None until the device's counters are read, when the kernel draws the candidates
        self._candidates: int | None = int(candidates)
        self._null_collisions = int(null_collisions)
        self._counts = {} if counts is None else counts
        self._weights = {} if weights is None else weights
        self._forced = {} if forced is None else forced
        self._bound_violations = int(bound_violations)
        self._collision_probability = float(collision_probability)
        self._energy_change: Any = energy_change
        self._deferred: tuple[Any, ...] | None = None

    def _resolve(self) -> None:
        """Read the deferred device arrays back and fill the host fields."""
        pending = self._deferred
        if pending is None:
            return
        self._deferred = None
        names, counts, weight_sums, energy, warn = pending
        host_counts = np.asarray(xp.to_numpy(counts) if xp.is_gpu(counts) else counts)
        host_weights = np.asarray(
            xp.to_numpy(weight_sums) if xp.is_gpu(weight_sums) else weight_sums
        )
        host_energy = float(
            np.ravel(xp.to_numpy(energy) if xp.is_gpu(energy) else energy)[0]
        )
        num = len(names)
        self._counts = {
            name: int(host_counts[index]) for index, name in enumerate(names)
        }
        self._weights = {
            name: float(host_weights[index]) for index, name in enumerate(names)
        }
        self._forced = {
            name: int(host_counts[num + 3 + index])
            for index, name in enumerate(names)
            if int(host_counts[num + 3 + index])
        }
        self._null_collisions = int(host_counts[num])
        if self._candidates is None:
            self._candidates = _drawn(host_counts, num)
        violations = int(host_counts[num + 1])
        self._bound_violations = violations
        self._energy_change = host_energy
        if violations and warn is not None:
            warn(violations)

    def _set_deferred(
        self,
        names: Sequence[str],
        counts: Array,
        weight_sums: Array,
        energy: Any,
        warn: Callable[[int], None] | None = None,
    ) -> None:
        """Keep the device counters and read them on first access."""
        self._deferred = (tuple(names), counts, weight_sums, energy, warn)

    def device_arrays(
        self,
    ) -> tuple[tuple[str, ...], Array, Array, Any] | None:
        """Return the device counters without reading them back, or ``None``.

        Returns:
        -------
        names : tuple of str
            The process names, in the order of the arrays' rows.
        counts : array
            The real collisions of each process, on the device.
        weights : array
            The summed weights of each process's events, on the device.
        energy_change : array
            The kinetic energy change (J) on the device, a scalar array.

        ``None`` when the diagnostics are already on the host (host backend or
        after their first read).
        """
        if self._deferred is None:
            return None
        names, counts, weight_sums, energy, _ = self._deferred
        return names, counts[: len(names)], weight_sums, energy

    @property
    def candidates(self) -> int:
        """Markers that drew a (real or null) collision."""
        if self._candidates is None:
            self._resolve()
        return self._candidates or 0

    @candidates.setter
    def candidates(self, value: int) -> None:
        self._candidates = int(value)

    @property
    def null_collisions(self) -> int:
        """Candidates that drew the null collision."""
        self._resolve()
        return self._null_collisions

    @null_collisions.setter
    def null_collisions(self, value: int) -> None:
        self._resolve()
        self._null_collisions = int(value)

    @property
    def counts(self) -> dict[str, int]:
        """Real collisions per process name (markers)."""
        self._resolve()
        return self._counts

    @counts.setter
    def counts(self, value: dict[str, int]) -> None:
        self._resolve()
        self._counts = value

    @property
    def weights(self) -> dict[str, float]:
        """Physical events per process name (summed marker weights)."""
        self._resolve()
        return self._weights

    @weights.setter
    def weights(self, value: dict[str, float]) -> None:
        self._resolve()
        self._weights = value

    @property
    def forced(self) -> dict[str, int]:
        """Forced events per boosted process name."""
        self._resolve()
        return self._forced

    @forced.setter
    def forced(self, value: dict[str, int]) -> None:
        self._resolve()
        self._forced = value

    @property
    def bound_violations(self) -> int:
        """Candidates whose real frequency exceeded the bound."""
        self._resolve()
        return self._bound_violations

    @bound_violations.setter
    def bound_violations(self, value: int) -> None:
        self._resolve()
        self._bound_violations = int(value)

    @property
    def collision_probability(self) -> float:
        """Probability of a collision per marker and step."""
        return self._collision_probability

    @collision_probability.setter
    def collision_probability(self, value: float) -> None:
        self._collision_probability = float(value)

    @property
    def energy_change(self) -> float:
        """Kinetic energy (J) the collisions added to the markers."""
        self._resolve()
        value = self._energy_change
        return float(xp.to_numpy(value)) if xp.is_gpu(value) else float(value)

    @energy_change.setter
    def energy_change(self, value: Any) -> None:
        self._energy_change = value

    @property
    def real_collisions(self) -> int:
        """Return the number of real (non-null) collisions."""
        return sum(self.counts.values())

    def __repr__(self) -> str:
        """Show the counters, reading deferred device values first."""
        self._resolve()
        return (
            f"MCCDiagnostics(candidates={self._candidates}, "
            f"null_collisions={self._null_collisions}, counts={self._counts!r}, "
            f"weights={self._weights!r}, forced={self._forced!r}, "
            f"bound_violations={self._bound_violations}, "
            f"collision_probability={self._collision_probability}, "
            f"energy_change={self._energy_change!r})"
        )


@dataclass
class MCCResult:
    """Outcome of colliding one species' marker arrays.

    Attributes:
        velocities: The velocities after the step (the input array if in place).
        removed: Markers consumed by a collision (attachment, detachment, stripping,
            charge transfer and their dissociative variants).
        created: New markers per product species, one batch per process.
        diagnostics: The collision counters.
        consumed: The background particles removed by the collisions, per
            background name: one batch per consuming process
            (`plasmacoll.process.CollisionProcess.consumes_neutral`)
            with the positions of the events, the velocities the neutrals had
            and the weights (physical particles) taken from the gas. What a
            depleting gas model subtracts from its density.
        scores: The score changes of the markers, when the operator watches
            processes (``scores`` of `MonteCarloCollisions`), else None.
        excited: The excitations of processes with an ``upper_state``, per
            upper state: one batch per process with the positions of the
            events, the velocities of the sampled neutrals and the weights
            (excited particles made). What an excited-state density gains.
        deexcited: The superelastic collisions, per upper state, as
            ``excited``: what the excited-state density loses.
        recombined: The recombinations, per background (the ions), as
            ``excited``: the ions a model removes to keep the pairs.
    """

    velocities: Array
    removed: Array
    created: dict[str, list[NewMarkers]]
    diagnostics: MCCDiagnostics
    consumed: dict[str, list[NewMarkers]] = field(default_factory=dict)
    scores: ScoreEvents | None = None
    excited: dict[str, list[NewMarkers]] = field(default_factory=dict)
    deexcited: dict[str, list[NewMarkers]] = field(default_factory=dict)
    recombined: dict[str, list[NewMarkers]] = field(default_factory=dict)


def make_rng(seed: int | None = None, rank: int = 0) -> Any:
    """Return a ``Generator`` of the active backend for the stream ``(seed, rank)``.

    Different ``rank`` values give independent streams from the same seed, so
    that every MPI rank draws its own random numbers. Without a seed the
    stream is seeded from the operating system.
    """
    sequence = np.random.SeedSequence(entropy=seed, spawn_key=(int(rank),))
    if xp.get_backend() == "cupy":
        return xp.rng.get_rng(int(sequence.generate_state(1, dtype=np.uint64)[0]))
    return np.random.default_rng(sequence)


def draw_seed(rng: Any) -> int:
    """Return a 63-bit seed from ``rng``, for the random numbers of one kernel call.

    The compiled kernels draw their own numbers with a counter-based generator (Philox),
    so ``rng`` gives one number per call. That of CuPy waits for the device; a NumPy
    generator works for markers on the GPU too and does not.
    """
    return int(rng.integers(0, 2**63 - 1))


#: ``MCC_MAX_PROCESSES`` of ``mcc_collide_cuda.cu``: more run the array operations.
_MAX_CUDA_PROCESSES = 62


def _fake_cupy() -> bool:
    """Tell whether the arrays are those of the fake CuPy (no CUDA kernels)."""
    from cunumpy.kernel_testing import fake_cupy_active

    return fake_cupy_active()


def _component_rows(velocities: Array) -> tuple[list[Array], int, bool]:
    """Return the velocity components as contiguous arrays, their stride and if copied.

    Component ``k`` of marker ``i`` is element ``i * stride`` of array ``k``. Views of
    the storage where that is possible: rows of component-major storage, handed over as
    ``storage[:, :n].T`` (stride 1), and ``(N, 3)`` storage (stride 3, the three arrays
    overlap); other layouts are copied.
    """
    if velocities.flags.c_contiguous and velocities.shape[1] == 3:
        flat = velocities.reshape(-1)
        return [flat[axis:] for axis in range(3)], 3, False
    rows = velocities.T
    if all(rows[axis].flags.c_contiguous for axis in range(3)):
        return [rows[axis] for axis in range(3)], 1, False
    lib = np if isinstance(velocities, np.ndarray) else xp
    return [lib.ascontiguousarray(rows[axis]) for axis in range(3)], 1, True


@xp.kernels.fuse
def _squared_speeds(vx: Array, vy: Array, vz: Array) -> Array:
    """Return ``v^2`` of every marker, in one kernel on the device."""
    return vx * vx + vy * vy + vz * vz


def _max_squared_speed(velocities: Array) -> float:
    """Return the largest squared speed, by a compiled kernel on the host."""
    if velocities.shape[0] == 0:
        return 0.0
    if isinstance(velocities, np.ndarray):
        from plasmacoll.kernels.max_squared_speed import kernel

        rows, stride, _ = _component_rows(velocities)
        result = np.zeros(1)
        kernel(*rows, stride, result)
        return float(result[0])
    squares: Any = _squared_speeds(*(velocities[:, axis] for axis in range(3)))
    return float(xp.max(squares))


def _event_room(num_markers: int, probability: float) -> int:
    """Return the room for the events of a step whose candidates the kernel draws.

    Ten standard deviations above their mean number, and beside that a sixteenth of the
    markers, for those that are faster than in the last step.
    """
    mean = num_markers * probability
    room = mean + 10.0 * np.sqrt(mean) + max(4096, num_markers // 16)
    return min(num_markers, int(room))


def _joined(arrays: Sequence[Array]) -> Array:
    """Return the ``arrays`` one after the other; a single one as it is."""
    return arrays[0] if len(arrays) == 1 else xp.concatenate(arrays)


def _isotropic_directions(rng: Any, num: int) -> Array:
    """Return ``num`` unit vectors distributed uniformly on the sphere."""
    cos_theta = 1.0 - 2.0 * rng.random(num)
    sin_theta = xp.sqrt(xp.clip(1.0 - cos_theta**2, 0.0, None))
    phi = 2.0 * xp.pi * rng.random(num)
    return xp.stack(
        (sin_theta * xp.cos(phi), sin_theta * xp.sin(phi), cos_theta),
        axis=1,
    )


def _scattering_cosine_rules() -> dict:
    """The SymPy rules of `scattering_cosine` (for the tests)."""
    import sympy

    energy, uniform = sympy.symbols("energy uniform", positive=True)
    scaled = 4 * energy / sympy.Float(_HARTREE_EV)
    xi = scaled / (1 + scaled)

    def model(name: str):
        def call(uniform: float, energy: float = 1.0) -> float:
            cosine = scattering_cosine(
                name, xp.asarray([energy]), xp.asarray([uniform])
            )
            return float(xp.to_numpy(cosine)[0])

        return call

    ranges = {"energy": (0.1, 100.0), "uniform": (0.0, 1.0)}
    return {
        "isotropic": Rule(1 - 2 * uniform, model("isotropic"), ranges),
        "vahedi_surendra": Rule(
            (2 + energy - 2 * (1 + energy) ** uniform) / energy,
            model("vahedi_surendra"),
            ranges,
        ),
        "okhrimovskyy": Rule(
            1 - 2 * uniform * (1 - xi) / (1 + xi * (1 - 2 * uniform)),
            model("okhrimovskyy"),
            ranges,
        ),
    }


@method(
    equations={
        "isotropic": r"\cos\chi = 1 - 2R",
        "vahedi_surendra": r"\cos\chi = \frac{2 + E - 2(1 + E)^R}{E}, \qquad E \text{ in eV}",
        "okhrimovskyy": r"\cos\chi = 1 - \frac{2R(1 - \xi)}{1 + \xi(1 - 2R)}, \qquad \xi = \frac{4\epsilon}{1 + 4\epsilon}, \quad \epsilon = \frac{E}{27.211386\ \mathrm{eV}}",
    },
    assumptions=(
        r"each the inverse of the model's cumulative distribution in $\cos\chi$, $R$ uniform in $[0, 1)$",
        r"$E$ clipped at zero; Vahedi-Surendra isotropic below $10^{-6}$ eV; both anisotropic forms clipped to $[-1, 1]$",
        r"the scattering angle about the incident direction $\hat{\mathbf g}$, at the pre-collision lookup energy; the azimuth uniform",
    ),
    references=(
        "[Vahedi and Surendra, Comput. Phys. Commun. 87, 179 (1995)](https://doi.org/10.1016/0010-4655(94)00171-W)",
        "[Okhrimovskyy, Bogaerts and Gijbels, Phys. Rev. E 65, 037402 (2002)](https://doi.org/10.1103/PhysRevE.65.037402)",
    ),
    symbolic=lambda: _scattering_cosine_rules(),
)
def scattering_cosine(model: str, energy: Array, uniform: Array) -> Array:
    """Return the cosine of the scattering angle for incident ``energy`` (eV).

    ``uniform`` holds random numbers in [0, 1), one per collision, which the
    model's inverse cumulative distribution maps to ``cos(chi)``:

    ``isotropic``
        ``1 - 2 R``.
    ``vahedi_surendra``
        ``(2 + E - 2 (1 + E)^R) / E`` with ``E`` in eV (Vahedi and Surendra
        1995), isotropic as ``E -> 0`` and forward-peaked for ``E >> 1 eV``.
    ``okhrimovskyy``
        ``1 - 2 R (1 - xi) / (1 + xi (1 - 2 R))`` with ``xi = 4 e / (1 + 4 e)``
        and ``e`` the energy in Hartree (Okhrimovskyy et al. 2002).

    Raises:
        ValueError: For an unknown model.
    """
    energy = xp.clip(xp.asarray(energy, dtype=float), 0.0, None)
    if model == "isotropic":
        return 1.0 - 2.0 * uniform
    if model == "vahedi_surendra":
        small = energy < 1.0e-6
        safe = xp.where(small, 1.0, energy)
        cosine = (2.0 + safe - 2.0 * (1.0 + safe) ** uniform) / safe
        return xp.clip(xp.where(small, 1.0 - 2.0 * uniform, cosine), -1.0, 1.0)
    if model == "okhrimovskyy":
        scaled = 4.0 * energy / _HARTREE_EV
        xi = scaled / (1.0 + scaled)
        cosine = 1.0 - 2.0 * uniform * (1.0 - xi) / (1.0 + xi * (1.0 - 2.0 * uniform))
        return xp.clip(cosine, -1.0, 1.0)
    raise ValueError(f"Unknown scattering model {model!r}")


def _rotate(directions: Array, cos_chi: Array, phi: Array) -> Array:
    """Rotate unit vectors by polar angle ``chi`` and azimuth ``phi`` about themselves."""
    # A unit vector perpendicular to each direction: the cross product with the
    # coordinate axis the direction is least aligned with.
    use_y = xp.abs(directions[:, 0]) > 0.9
    axis = xp.zeros_like(directions)
    axis[:, 0] = xp.where(use_y, 0.0, 1.0)
    axis[:, 1] = xp.where(use_y, 1.0, 0.0)
    first = xp.cross(axis, directions)
    first = first / xp.linalg.norm(first, axis=1)[:, None]
    second = xp.cross(directions, first)
    sin_chi = xp.sqrt(xp.clip(1.0 - cos_chi**2, 0.0, None))
    return (
        cos_chi[:, None] * directions
        + (sin_chi * xp.cos(phi))[:, None] * first
        + (sin_chi * xp.sin(phi))[:, None] * second
    )


def _unit(vectors: Array, norms: Array) -> Array:
    """Return ``vectors / norms``, or the z axis where the norm is zero."""
    zero = norms <= 0.0
    units = vectors / xp.where(zero, 1.0, norms)[:, None]
    units[:, 2] = xp.where(zero, 1.0, units[:, 2])
    return units


def _scattered(rng: Any, model: str, energy_ev: Array, incident: Array) -> Array:
    """Unit vectors at the angle of ``model`` about ``incident`` (isotropic for that model)."""
    num = int(incident.shape[0])
    if model == "isotropic":
        return _isotropic_directions(rng, num)
    cos_chi = scattering_cosine(model, energy_ev, rng.random(num))
    phi = 2.0 * xp.pi * rng.random(num)
    return _rotate(incident, cos_chi, phi)


def _secondary_fraction(
    rng: Any, energy_sharing: str, sharing_energy: float | None, residual: Array
) -> Array:
    """Return the fraction of the residual energy (J) the secondary electron gets."""
    num = int(residual.shape[0])
    if energy_sharing == "equal":
        return xp.full(num, 0.5)
    if energy_sharing == "uniform":
        return rng.random(num)
    # Opal-Peterson-Beaty: the secondary energy E_s in [0, residual / 2] has
    # the density 1 / (1 + (E_s / w)^2), sampled by inverting its integral.
    width = float(sharing_energy or 0.0) * ELEMENTARY_CHARGE
    secondary = width * xp.tan(rng.random(num) * xp.arctan(residual / (2.0 * width)))
    return xp.where(
        residual > 0.0, secondary / xp.where(residual > 0.0, residual, 1.0), 0.0
    )


def _ionization_velocities(
    rng: Any,
    *,
    electron_impact: bool,
    mass: float,
    neutral_mass: float,
    electron_mass: float,
    speed: Array,
    loss: float,
    center_of_mass: Array,
    incident_direction: Array,
    neutral_velocities: Array,
    fraction: Any,
    directions: Any,
    secondaries: Any = None,
) -> tuple[Array, Array, Array]:
    """The velocities ``(N, 3)`` of the incident, the ion and the electron after ionization.

    Electron impact (``e + A -> 2e + A+``): the two electrons share ``E - E_iz``
    (``fraction`` of it to the secondary) about the neutral's velocity, in the
    ``directions`` of their energies (eV); the ion starts at the neutral's velocity.
    Ion impact (``A+ + B -> A+ + B+ + e``): the electron takes its share of
    ``E_cm - E_iz`` isotropically from the centre of mass; the incident and the
    ion separate along the incident direction with the rest. With ``secondaries``
    (a `RuddIonization`) the electron's energy is sampled from it, cut at
    ``E_cm - E_iz``, and the electron leaves about the neutral's velocity.
    ``loss`` is in J.
    """
    if electron_impact:
        residual = xp.clip(0.5 * mass * speed**2 - loss, 0.0, None)
        share = fraction(residual)
        primary_energy = (1.0 - share) * residual
        secondary_energy = share * residual
        incident = neutral_velocities + xp.sqrt(2.0 * primary_energy / mass)[
            :, None
        ] * directions(primary_energy / ELEMENTARY_CHARGE)
        electron = neutral_velocities + xp.sqrt(2.0 * secondary_energy / electron_mass)[
            :, None
        ] * directions(secondary_energy / ELEMENTARY_CHARGE)
        return incident, xp.array(neutral_velocities, copy=True), electron
    total_mass = mass + neutral_mass
    reduced_mass = mass * neutral_mass / total_mass
    residual = xp.clip(0.5 * reduced_mass * speed**2 - loss, 0.0, None)
    if secondaries is None:
        secondary_energy = fraction(residual) * residual
        frame = center_of_mass
    else:
        sampled = secondaries.sample(speed, rng.random(int(speed.shape[0])))
        secondary_energy = xp.minimum(sampled * ELEMENTARY_CHARGE, residual)
        frame = neutral_velocities
    new_relative = (
        xp.sqrt(2.0 * (residual - secondary_energy) / reduced_mass)[:, None]
        * incident_direction
    )
    incident = center_of_mass + (neutral_mass / total_mass) * new_relative
    ion = center_of_mass - (mass / total_mass) * new_relative
    electron = frame + xp.sqrt(2.0 * secondary_energy / electron_mass)[
        :, None
    ] * _isotropic_directions(rng, int(speed.shape[0]))
    return incident, ion, electron


def _geometric_candidates(
    rng: np.random.Generator, num: int, probability: float
) -> np.ndarray:
    """The indices below ``num`` of a Bernoulli(``probability``) draw, sorted.

    The gaps between successes of independent trials are geometric, so their
    running sums are the successes: O(successes) random numbers, not ``num``.
    """
    if num == 0 or probability <= 0.0:
        return np.empty(0, dtype=np.int64)
    if probability >= 1.0:
        return np.arange(num, dtype=np.int64)
    expected = num * probability
    size = int(expected + 6.0 * math.sqrt(expected) + 16)

    def gaps() -> np.ndarray:
        # one gap beyond the end is enough: a tiny probability would overflow the sum
        return np.cumsum(np.minimum(rng.geometric(probability, size), num + 1))

    positions = gaps() - 1
    while positions[-1] < num - 1:
        more = gaps() + positions[-1]
        positions = np.concatenate((positions, more))
    return positions[: int(np.searchsorted(positions, num))].astype(np.int64)


#: The golden ratio's fractional part: the step of the Kronecker sequence.
_GOLDEN_STEP = 0.6180339887498949


def _systematic_candidates(
    rng: np.random.Generator, num: int, probability: float
) -> np.ndarray:
    """The indices below ``num`` of a systematic sample of rate ``probability``, sorted.

    Marker ``i`` is taken when ``floor(u + (i + 1) P) > floor(u + i P)`` with one
    uniform ``u``: every marker with probability ``P``, as in an independent
    draw, but any run of ``n`` consecutive markers holds ``n P`` of them to
    within one.
    """
    if num == 0 or probability <= 0.0:
        return np.empty(0, dtype=np.int64)
    if probability >= 1.0:
        return np.arange(num, dtype=np.int64)
    offset = float(rng.random())
    count = int(math.floor(offset + num * probability))
    steps = np.arange(1, count + 1, dtype=float)
    positions = np.ceil((steps - offset) / probability).astype(np.int64) - 1
    return np.unique(np.clip(positions, 0, num - 1))


def _kronecker(rng: Any, num: int) -> Array:
    """``num`` numbers ``frac(u + j phi)``, each uniform in ``[0, 1)``, evenly spread.

    One uniform ``u`` shifts the Kronecker sequence of the golden ratio: every
    number is uniform, and any run of ``n`` of them holds ``n p`` in an interval of
    length ``p`` to within ``O(log n)``.
    """
    offset = float(rng.random())
    return (offset + _GOLDEN_STEP * xp.arange(num, dtype=float)) % 1.0


def _weight_sum(weights: Array, rows: Array) -> float:
    """Return the summed ``weights`` of the markers ``rows`` (the physical events)."""
    if rows.shape[0] == 0:
        return 0.0
    return float(xp.sum(xp.asarray(weights[rows], dtype=float)))


def _kinetic_energy(mass: float, weights: Array, velocities: Array) -> float:
    """Return ``sum w m v^2 / 2`` (J) of marker-major ``velocities``.

    On a device a device scalar, which the caller reads back when it needs the
    number (several of them in one transfer, not one wait each).
    """
    if velocities.shape[0] == 0:
        return 0.0
    module = xp.get_array_module(
        weights
    )  # its own sum: a device scalar stays on the device
    energy = 0.5 * mass * module.sum(weights * module.sum(velocities**2, axis=1))
    return energy if xp.is_gpu(energy) else float(energy)


#: The kinds whose collisions remove the incident marker.
_REMOVING_KINDS = (
    "attachment",
    "charge_transfer",
    "detachment",
    "dissociative_attachment",
    "dissociative_recombination",
    "recombination",
    "stripping",
    "three_body_recombination",
)


class MonteCarloCollisions:
    """Null-collision Monte Carlo collision operator for several species.

    Args:
        species_masses: The mass in kg of every species that collides or is
            produced by a collision; an astropy Quantity (``40 * u.u``), a
            string (``"40 u"``) or a number in kg.
        backgrounds: The neutral gases.
        processes: The processes of each incident species.
        seed: Seed of the random stream; from the operating system if None.
        rank: Index of this stream, e.g. the MPI rank, so that every rank draws
            independent random numbers from the same ``seed``.
        rng: A NumPy or CuPy ``Generator`` to use instead of ``seed`` and ``rank``.
        num_bound_samples: Speeds of the logarithmic grid the frequency bound
            is tabulated on, in addition to the speeds of the table points.
        bound_safety: Factor (>= 1) raising ``nu_max`` to cover frequency
            maxima that fall between the speeds of the bound grid; 1.0 is
            exact for piecewise constant cross sections.
        max_collision_probability: Warn (once) when the collision probability
            per step ``1 - exp(-nu_max dt)`` exceeds this, because markers that
            would collide more than once per step then lose collisions.
        sampling: ``"random"`` draws the candidates and their process
            independently. ``"stratified"`` takes every ``1/P``-th stored marker
            from a random offset and draws the processes of the candidates from a
            randomly shifted Kronecker sequence: every marker keeps its
            probabilities, but with the markers sorted by cell the collisions
            per cell stay within about one of their expectation instead of
            scattering binomially.
        scores: Names of the processes whose cross-section scale is a
            parameter of a sensitivity (see `collide` and `ScoreEvents`):
            each step reports, per marker, the derivative of the
            log-probability of what it drew with respect to each scale.
        score_headroom: Factor (> 1) on ``nu_max`` of the species with a
            watched process. The scores need null collisions: a marker whose
            frequency reaches the bound never draws one, and its score is then
            biased. With the factor 2 at least every second candidate of any
            marker is a null collision.
        superelastic_floor: The lower end, as a fraction of the energy gain,
            of the cross-section table of each superelastic process (see
            `plasmacoll.process.CollisionProcess.superelastic`).

    An excitation with an ``upper_state`` (a background of the operator: the
    excited particles) brings its inverse, a ``superelastic`` process on that
    background named ``"<name> (superelastic)"``, whose cross section follows
    by detailed balance; both report their events per state
    (`MCCResult.excited`, `MCCResult.deexcited`).

    Raises:
        KeyError: If a species, background or product has no definition.
    """

    def _with_superelastic(
        self, processes: Sequence[CollisionProcess], floor: float
    ) -> tuple[CollisionProcess, ...]:
        """Return ``processes`` with the inverse of every excitation with an upper state."""
        inverses = []
        for process in processes:
            if process.upper_state is None:
                continue
            if process.upper_state not in self._backgrounds:
                raise ValueError(
                    f"Process {process.name!r} names the upper state "
                    f"{process.upper_state!r}, which is not a background; "
                    f"backgrounds: {sorted(self._backgrounds)}"
                )
            inverses.append(process.superelastic(floor))
        return (*processes, *inverses)

    def _is_dynamic(self, background: str) -> bool:
        return is_dynamic(self._backgrounds[background].profile)

    # ------------------------------------------------------------------ #
    # Collision frequencies
    # ------------------------------------------------------------------ #
    def _reduced_mass(self, species: str, process: CollisionProcess) -> float:
        """Return the reduced mass of the incident and background particles."""
        mass = self._masses[species]
        neutral_mass = self._backgrounds[process.background].mass
        return mass * neutral_mass / (mass + neutral_mass)

    def _energy_mass(self, species: str, process: CollisionProcess) -> float:
        """Return the mass entering the cross-section lookup energy."""
        if process.energy_frame == "lab":
            return self._masses[species]
        return self._reduced_mass(species, process)

    def _speed_of(self, species: str, process: CollisionProcess, energy: Any) -> Any:
        """Return the relative speed (m/s) at lookup energy ``energy`` (eV)."""
        return np.sqrt(
            2.0 * energy * ELEMENTARY_CHARGE / self._energy_mass(species, process)
        )

    def _frequency_of(
        self,
        species: str,
        processes: Sequence[CollisionProcess],
        relative_speed: Array,
        density_factor: float | None,
    ) -> Array:
        """The summed frequency of ``processes`` (1/s) at relative speeds ``g``.

        The frequencies the processes are drawn with: a boosted process counts
        ``boost`` times, so the bound covers it. A third body with a dynamic
        profile counts at its reference density (scaled in `frequency_bound`),
        another at its largest.
        """
        total = xp.zeros_like(xp.asarray(relative_speed, dtype=float))
        for process in processes:
            third = process.third_body
            total = total + process.boost * self.process_frequency(
                species,
                process,
                relative_speed,
                density_factor,
                1.0 if third is not None and self._is_dynamic(third) else None,
            )
        return total

    def _running_frequency_bound(
        self,
        species: str,
        processes: Sequence[CollisionProcess],
        density_factor: float | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Tabulate the running maximum of the frequency of ``processes`` over speed.

        The frequency is evaluated on a dense logarithmic speed grid merged
        with the speeds of every table point and threshold, which resolves the
        local maxima of a piecewise-linear cross section times the speed.
        ``density_factor`` scales the reference densities (None: each
        background's largest). Returns host arrays ``(speeds, running_max,
        frequencies)``; ``frequencies`` is None unless every process has a
        tabulated `CrossSection`, whose frequency `frequency_bound` may then
        interpolate instead of evaluating.
        """
        cap = max(
            float(self._speed_of(species, p, p.cross_section.max_energy))
            for p in processes
        )
        grids = [np.geomspace(cap * 1e-8, cap, self._num_bound_samples)]
        for process in processes:
            energies = np.asarray(xp.to_numpy(process.cross_section.energy))
            grids.append(self._speed_of(species, process, energies))
            if process.cross_section.threshold > 0.0:
                threshold_speed = self._speed_of(
                    species, process, process.cross_section.threshold
                )
                grids.append(np.asarray([threshold_speed * (1.0 + 1e-12)]))
        speeds = np.unique(np.concatenate(grids))
        frequencies = xp.to_numpy(
            self._frequency_of(species, processes, xp.asarray(speeds), density_factor)
        )
        tabulated = all(type(p.cross_section) is CrossSection for p in processes)
        return (
            speeds,
            np.maximum.accumulate(frequencies),
            np.asarray(frequencies, dtype=float) if tabulated else None,
        )

    @sp.profile("plasmacoll.tabulate_bounds", tags=PROFILE_TAGS)
    def _tabulate_bounds(self) -> None:
        """Tabulate the collision-frequency bound of every species and background.

        Each background gets a table of its own, so that `collide` can
        bound the processes on a slow gas and on a fast background (such as
        electrons) at their own relative speeds. A background with a fixed
        profile is tabulated at its largest density; one with a
        `plasmacoll.background.DynamicProfile` at the reference
        density, scaled by the profile's current ``max_factor`` in
        `frequency_bound`, so the bound follows the profile without being
        tabulated again.
        """
        self._frequency_tables = {}
        self._kernel_plans: dict[str, _KernelPlan | None] = {}
        for species, processes in self._processes.items():
            groups: dict[tuple[str, str | None], list[CollisionProcess]] = {}
            for process in processes:
                key = (process.background, process.third_body)
                groups.setdefault(key, []).append(process)
            self._frequency_tables[species] = {
                key: (
                    group,
                    self._running_frequency_bound(
                        species, group, 1.0 if self._is_dynamic(key[0]) else None
                    ),
                )
                for key, group in groups.items()
            }

    def __init__(
        self,
        species_masses: Mapping[str, float],
        backgrounds: Sequence[NeutralBackground],
        processes: Mapping[str, Sequence[CollisionProcess]],
        seed: int | None = None,
        rank: int = 0,
        rng: Any = None,
        num_bound_samples: int = 4096,
        bound_safety: float = 1.02,
        max_collision_probability: float = 0.1,
        use_kernel: bool | None = None,
        sampling: str = "random",
        scores: Sequence[str] = (),
        score_headroom: float = 2.0,
        superelastic_floor: float = SUPERELASTIC_FLOOR,
    ) -> None:
        """Check the definitions and tabulate the collision-frequency bounds."""
        self._masses = to_unit(dict(species_masses), "kg", "species_masses")
        self._backgrounds = {bg.name: bg for bg in backgrounds}
        if len(self._backgrounds) != len(backgrounds):
            raise ValueError("background names must be unique")
        self._superelastic_floor = float(superelastic_floor)
        self._processes = {
            name: self._with_superelastic(procs, superelastic_floor)
            for name, procs in processes.items()
        }
        self._excited: dict[str, list[NewMarkers]] = {}
        self._deexcited: dict[str, list[NewMarkers]] = {}
        self._recombined: dict[str, list[NewMarkers]] = {}
        for name, mass in self._masses.items():
            if mass <= 0.0:
                raise ValueError(f"Mass of species {name!r} must be > 0")
        for species, procs in self._processes.items():
            if species not in self._masses:
                raise KeyError(f"No mass given for colliding species {species!r}")
            names = [process.name for process in procs]
            if len(set(names)) != len(names):
                raise ValueError(f"Process names of {species!r} are not unique")
            for process in procs:
                if (
                    process.third_body is not None
                    and process.third_body not in self._backgrounds
                ):
                    raise KeyError(
                        f"Process {process.name!r} uses unknown third body "
                        f"{process.third_body!r}"
                    )
                if process.background not in self._backgrounds:
                    raise KeyError(
                        f"Process {process.name!r} uses unknown background "
                        f"{process.background!r}"
                    )
                for product in process.products.values():
                    if product not in self._masses:
                        raise KeyError(f"No mass given for product {product!r}")
                if (
                    process.energy_sharing == "rudd"
                    and process.products["electron"] == species
                ):
                    raise ValueError(
                        f'Process {process.name!r}: energy_sharing="rudd" is for '
                        "ion impact, not electron impact"
                    )
        if bound_safety < 1.0:
            raise ValueError("bound_safety must be >= 1")
        if not 0.0 < max_collision_probability <= 1.0:
            raise ValueError("max_collision_probability must be in (0, 1]")
        if sampling not in SAMPLING:
            raise ValueError(f"sampling must be one of {SAMPLING}, got {sampling!r}")
        self._stratified = sampling == "stratified"
        self._score_names = tuple(scores)
        known = {p.name for procs in self._processes.values() for p in procs}
        unknown = set(self._score_names) - known
        if unknown or len(set(self._score_names)) != len(self._score_names):
            raise ValueError(
                f"scores must be distinct process names; unknown: {sorted(unknown)}"
            )
        if not score_headroom > 1.0:
            raise ValueError("score_headroom must be > 1")
        self._score_headroom = float(score_headroom)
        self._rng = make_rng(seed, rank) if rng is None else rng
        self._num_bound_samples = int(num_bound_samples)
        self._bound_safety = float(bound_safety)
        self._max_probability = float(max_collision_probability)
        if use_kernel is None:
            use_kernel = os.environ.get("PLASMACOLL_MCC_KERNEL", "1") != "0"
        self._use_kernel = bool(use_kernel)
        # the candidates of the device path come from the gaps drawn on the host
        self._candidate_rng = np.random.default_rng(
            np.random.SeedSequence(entropy=seed, spawn_key=(int(rank), 1))
        )
        # per species: the largest speed of its markers in the last step on the device,
        # or the device array with the bits of its square, not read yet
        self._last_speeds: dict[str, Any] = {}
        self._tabulate_bounds()
        self._warned_bound = False
        self._warned_probability = False

    def set_background(self, background: NeutralBackground) -> None:
        """Replace the background of the same name, e.g. after gas heating or depletion.

        The frequency bounds are tabulated again, so call this between steps
        rather than every step when the density changes little.

        Raises:
            KeyError: If no background has the name of ``background``.
        """
        if background.name not in self._backgrounds:
            raise KeyError(f"No background {background.name!r} to replace")
        self._backgrounds[background.name] = background
        self._tabulate_bounds()

    def set_cross_section(self, name: str, cross_section: CrossSection) -> None:
        """Replace the cross section of the process ``name``, e.g. as a population changes.

        The process keeps everything else; an ``energy_loss`` left at None
        follows the threshold of the new cross section. Its superelastic
        inverse, if it has an ``upper_state``, is built again by detailed
        balance, and the frequency bounds and the compiled-kernel arrays are
        tabulated again, as by `set_background`: call it between steps. A
        process of that name of every species changes.

        Args:
            name: The name of the process (`CollisionProcess.name`).
            cross_section: Its new cross section.

        Raises:
            KeyError: If no species has a process ``name``.
            ValueError: If ``name`` is a superelastic inverse, whose cross
                section follows from its excitation's.
        """
        found = False
        for species, processes in self._processes.items():
            if not any(process.name == name for process in processes):
                continue
            found = True
            inverses = {
                f"{process.name} (superelastic)"
                for process in processes
                if process.upper_state is not None
            }
            if name in inverses:
                raise ValueError(
                    f"{name!r} is the inverse of an excitation, whose cross section "
                    "it follows; set the excitation's instead"
                )
            new = {}
            for process in processes:
                if process.name == name:
                    changed = replace(process, cross_section=cross_section)
                    new[name] = changed
                    if changed.upper_state is not None:
                        inverse = changed.superelastic(self._superelastic_floor)
                        new[inverse.name] = inverse
            self._processes[species] = tuple(
                new.get(process.name, process) for process in processes
            )
        if not found:
            raise KeyError(f"No process {name!r} to replace")
        self._tabulate_bounds()

    @method(
        equations={
            "frequency": r"\nu_k(g, \mathbf x) = n_b f_b(\mathbf x)\,\sigma_k(E_k)\,g",
            "lookup_energy": r"E_k = \frac{m_k g^2}{2e}, \qquad m_k = \begin{cases} \mu = \dfrac{mM}{m + M} & \text{center of mass} \\ m & \text{lab} \end{cases}",
        },
        assumptions=(
            r"process $k$ on background $b$ of reference density $n_b$ and density profile $f_b$; $g$ the relative speed",
            r"without a density factor the largest the background reaches, $F_b$ = `max_factor`: the bound the null-collision method needs",
        ),
    )
    def process_frequency(
        self,
        species: str,
        process: CollisionProcess,
        relative_speed: Array,
        density_factor: Array | float | None = None,
        third_density_factor: Array | float | None = None,
    ) -> Array:
        """Return ``n sigma(E) g`` (1/s) for relative speeds ``g`` (m/s).

        ``density_factor`` scales the background's reference density, per
        marker or for all. Without it the largest density the background
        reaches is used, which is the upper bound the null-collision method
        needs. A process with a ``third_body`` is multiplied by that
        background's density, scaled by ``third_density_factor`` in the same
        way.
        """
        energy = (
            0.5
            * self._energy_mass(species, process)
            * relative_speed**2
            / ELEMENTARY_CHARGE
        )
        background = self._backgrounds[process.background]
        if density_factor is None:
            density_factor = background.max_density_factor
        density = background.density * density_factor
        if process.third_body is not None:
            third = self._backgrounds[process.third_body]
            if third_density_factor is None:
                third_density_factor = third.max_density_factor
            density = density * third.density * third_density_factor
        return density * process.cross_section(energy) * relative_speed

    def total_frequency(self, species: str, relative_speed: Array) -> Array:
        """Return the total collision frequency (1/s) at relative speeds ``g``."""
        total = xp.zeros_like(xp.asarray(relative_speed, dtype=float))
        for process in self._processes.get(species, ()):
            total = total + self.process_frequency(species, process, relative_speed)
        return total

    @method(
        equations={
            "bound": r"\nu_{\max} = s \sum_b F_b \max_{g \le g_{\max,b}} \sum_{k \in b} n_b\,\sigma_k(E_k)\,g",
            "table": r"\max_{g \le g_{\max,b}} \nu_b(g) \approx \max\Big(\max_{g_i \le g_{\max,b}} \nu_b(g_i),\ \nu_b(g_{\max,b})\Big)",
        },
        assumptions=(
            r"$s$ = `bound_safety` (1.02) covers the maxima of a piecewise-linear $\sigma$ times $g$ between grid speeds; 1 is exact for piecewise-constant cross sections",
            r"the running maximum is tabulated per species and background on 4096 (`num_bound_samples`) logarithmic speeds from $10^{-8}$ times the speed of the largest table energy, merged with the speeds of every table point and $g_\mathrm{th}(1 + 10^{-12})$ of every threshold",
            r"beyond the table every $\sigma$ is constant and $\nu \propto g$, which the direct evaluation at $g_{\max,b}$ covers",
            r"with tabulated cross sections $\nu_b(g_{\max,b})$ is interpolated linearly between the grid speeds (its error between them is the one $s$ covers) and extended as $\nu \propto g$ beyond the grid, exact there; other cross sections are evaluated",
            r"a sum of per-background bounds bounds the sum; a fixed profile is tabulated at its largest density, a `DynamicProfile` at the reference density and scaled by its current `max_factor` $F_b$",
        ),
        components=("plasmacoll.mcc.MonteCarloCollisions.process_frequency",),
    )
    def frequency_bound(
        self, species: str, max_relative_speed: float | Mapping[str, float]
    ) -> float:
        """Return ``nu_max`` (1/s) valid for relative speeds up to ``max_relative_speed``.

        The bound is the sum over backgrounds of the larger of the running
        maximum of the tabulated frequency over grid speeds up to the largest
        relative speed and the frequency at that speed itself, raised by
        ``bound_safety`` for maxima between grid points. Beyond the last table
        point every cross section is constant and the frequency grows linearly
        with speed, which the direct evaluation covers.

        Args:
            species: The incident species.
            max_relative_speed: The largest relative speed in m/s, one for all
                backgrounds or one per background name.
        """
        tables = self._frequency_tables.get(species)
        if not tables:
            return 0.0
        bound = 0.0
        # A sum of bounds bounds the sum.
        for key, (processes, (speeds, running_max, frequencies)) in tables.items():
            name, third = key
            limit = float(
                max_relative_speed[name]
                if isinstance(max_relative_speed, Mapping)
                else max_relative_speed
            )
            dynamic = self._is_dynamic(name)
            factor = self._backgrounds[name].max_density_factor if dynamic else 1.0
            if third is not None and self._is_dynamic(third):
                factor *= self._backgrounds[third].max_density_factor
            if factor <= 0.0:
                continue
            index = int(np.searchsorted(speeds, limit, side="right")) - 1
            tabulated = float(running_max[index]) if index >= 0 else 0.0
            if frequencies is None:
                direct = float(
                    self._frequency_of(
                        species,
                        processes,
                        xp.asarray([limit]),
                        1.0 if dynamic else None,
                    )[0]
                )
            elif index >= len(speeds) - 1:
                # beyond the last table point every sigma is constant: nu ~ g
                direct = float(frequencies[-1]) * limit / float(speeds[-1])
            elif index < 0:
                direct = float(frequencies[0])
            else:
                low, high = float(speeds[index]), float(speeds[index + 1])
                t = (limit - low) / (high - low)
                direct = (1.0 - t) * float(frequencies[index]) + t * float(
                    frequencies[index + 1]
                )
            bound += factor * max(tabulated, direct)
        return self._bound_safety * bound

    def _secondary_fraction(self, process: CollisionProcess, residual: Array) -> Array:
        """Return the fraction of the residual energy (J) the secondary electron gets."""
        return _secondary_fraction(
            self._rng, process.energy_sharing, process.sharing_energy, residual
        )

    # ------------------------------------------------------------------ #
    # Kinematics
    # ------------------------------------------------------------------ #
    def _fragment_masses(
        self, species: str, process: CollisionProcess
    ) -> tuple[float, float] | None:
        """The masses of the fragments of a recombination, None if none is tracked."""
        # the neutral fragments carry the electron's mass: m_1 + m_2 = M + m
        whole = self._backgrounds[process.background].mass + self._masses[species]
        products = process.products
        if "fragment" in products:
            first = self._masses[products["fragment"]]
            second = self._masses.get(products.get("partner_fragment", ""), 0.0)
            second = second or whole - first
        elif "partner_fragment" in products:
            second = self._masses[products["partner_fragment"]]
            first = whole - second
        else:
            return None
        if not (first > 0.0 and second > 0.0):
            raise ValueError(
                f"the fragments of {process.name!r} need positive masses that the "
                "ion's mass leaves room for"
            )
        return first, second

    def _dissociate(
        self,
        species: str,
        process: CollisionProcess,
        num: int,
        velocity: Array,
        neutral_velocities: Array,
        add_optional: Any,
    ) -> None:
        """Make the fragments of a dissociative recombination, back to back.

        The fragments keep the momentum ``m v + M w`` of the electron and the ion
        and their kinetic energy plus ``energy_release``: their centre of mass
        moves at ``V = (m v + M w) / (m_1 + m_2)``, and about it they share
        ``E = 1/2 m v^2 + 1/2 M w^2 + Q - 1/2 (m_1 + m_2) V^2`` back to back,
        isotropic; with ``m_1 + m_2 = M + m`` that is ``1/2 mu g^2 + Q``. A fragment
        without a species still takes its share of the momentum: its mass is the
        ion's and the electron's less the other fragment's. Fragment masses that
        leave a negative ``E`` (much lighter than ``M + m``) get ``E = 0``.
        """
        ion_mass = self._backgrounds[process.background].mass
        electron_mass = self._masses[species]
        fragments = self._fragment_masses(species, process)
        if fragments is None:
            return
        first, second = fragments
        total = first + second
        momentum = electron_mass * velocity + ion_mass * neutral_velocities
        centre = momentum / total
        energy = (
            0.5 * electron_mass * xp.sum(velocity**2, axis=1)
            + 0.5 * ion_mass * xp.sum(neutral_velocities**2, axis=1)
            + process.energy_release * ELEMENTARY_CHARGE
            - 0.5 * total * xp.sum(centre**2, axis=1)
        )
        energy = xp.maximum(energy, 0.0)
        relative = xp.sqrt(2.0 * energy * total / (first * second))
        direction = _isotropic_directions(self._rng, num) * relative[:, None]
        add_optional("fragment", centre + (second / total) * direction)
        add_optional("partner_fragment", centre - (first / total) * direction)

    def _collide_process(
        self,
        species: str,
        process: CollisionProcess,
        marker_indices: Array,
        positions: Array,
        velocities: Array,
        weights: Array,
        neutral_velocities: Array,
        removed: Array,
        created: dict[str, list[NewMarkers]],
        relative: Array,
        speed: Array,
        consumed: dict[str, list[NewMarkers]] | None = None,
        weight_scale: float = 1.0,
    ) -> None:
        """Apply the kinematics of one process to the selected markers.

        ``relative`` (incident - neutral) and ``speed`` (its norm) are already
        known from candidate selection, so they are passed in rather than
        recomputed. A process that consumes its neutral records the events in
        ``consumed`` under the background's name. The products and the consumed
        neutrals carry ``weight_scale`` times the weight of the incident marker
        (``1 / boost`` of a boosted process).
        """
        num = int(marker_indices.shape[0])

        def event_weights() -> Array:
            copied = xp.array(weights[marker_indices], copy=True)
            return copied if weight_scale == 1.0 else copied * weight_scale

        if consumed is not None and process.consumes_neutral:
            consumed.setdefault(process.background, []).append(
                NewMarkers(
                    xp.array(positions[marker_indices], copy=True),
                    xp.array(neutral_velocities, copy=True),
                    event_weights(),
                )
            )
        transitions: tuple[str, dict[str, list[NewMarkers]]] | None = None
        if process.is_recombination:
            transitions = (process.background, self._recombined)
        elif process.upper_state is not None:
            transitions = (process.upper_state, self._excited)
        elif process.kind == "superelastic":
            transitions = (process.background, self._deexcited)
        if transitions is not None:
            transitions[1].setdefault(transitions[0], []).append(
                NewMarkers(
                    xp.array(positions[marker_indices], copy=True),
                    xp.array(neutral_velocities, copy=True),
                    event_weights(),
                )
            )
        mass = self._masses[species]
        neutral_mass = self._backgrounds[process.background].mass
        total_mass = mass + neutral_mass
        reduced_mass = mass * neutral_mass / total_mass
        velocity = velocities[marker_indices]
        center_of_mass = (mass * velocity + neutral_mass * neutral_velocities) / (
            total_mass
        )
        loss = process.loss * ELEMENTARY_CHARGE
        incident_direction = _unit(relative, speed)
        kind = process.kind

        def add_product(role: str, product_velocities: Array) -> None:
            created.setdefault(process.products[role], []).append(
                NewMarkers(
                    xp.array(positions[marker_indices], copy=True),
                    product_velocities,
                    event_weights(),
                    xp.array(marker_indices, copy=True),
                )
            )

        def add_optional(role: str, product_velocities: Array) -> None:
            if role in process.products:
                add_product(role, xp.array(product_velocities, copy=True))

        def directions(energy_ev: Array) -> Array:
            """Scatter about the incident direction with the process's model."""
            return _scattered(
                self._rng, process.scattering, energy_ev, incident_direction
            )

        if kind in ("elastic", "excitation", "dissociation", "superelastic"):
            lookup_energy = (
                0.5 * self._energy_mass(species, process) * speed**2 / ELEMENTARY_CHARGE
            )
            speed_squared = speed**2 - 2.0 * loss / reduced_mass
            new_speed = xp.sqrt(xp.clip(speed_squared, 0.0, None))
            velocities[marker_indices] = center_of_mass + (
                neutral_mass / total_mass
            ) * new_speed[:, None] * directions(lookup_energy)
            add_optional("fragment", neutral_velocities)
        elif kind == "backscatter":
            velocities[marker_indices] = (
                center_of_mass - (neutral_mass / total_mass) * relative
            )
            add_optional("neutral", velocity)
        elif process.is_ionization:
            electron_impact = process.products["electron"] == species
            incident, ion, electron = _ionization_velocities(
                self._rng,
                electron_impact=electron_impact,
                mass=mass,
                neutral_mass=neutral_mass,
                electron_mass=self._masses[process.products["electron"]],
                speed=speed,
                loss=loss,
                center_of_mass=center_of_mass,
                incident_direction=incident_direction,
                neutral_velocities=neutral_velocities,
                fraction=lambda residual: self._secondary_fraction(process, residual),
                directions=directions,
                secondaries=process.secondaries,
            )
            velocities[marker_indices] = incident
            if electron_impact:
                add_product("electron", electron)
                add_product("ion", ion)
            else:
                add_product("ion", ion)
                add_product("electron", electron)
            add_optional("fragment", neutral_velocities)
        elif kind == "charge_transfer":
            removed[marker_indices] = True
            add_optional("ion", neutral_velocities)
            add_optional("neutral", velocity)
        elif kind == "beam_ionization":
            add_product("ion", xp.array(neutral_velocities, copy=True))
            if "electron" in process.products:
                electron_mass = self._masses[process.products["electron"]]
                width = float(process.sharing_energy or 0.0) * ELEMENTARY_CHARGE
                most = 2.0 * electron_mass * speed**2
                energy = width * xp.tan(self._rng.random(num) * xp.arctan(most / width))
                add_product(
                    "electron",
                    neutral_velocities
                    + xp.sqrt(2.0 * energy / electron_mass)[:, None]
                    * _isotropic_directions(self._rng, num),
                )
        elif kind == "stripping":
            removed[marker_indices] = True
            add_product("projectile", xp.array(velocity, copy=True))
            if "electron" in process.products:
                created.setdefault(process.products["electron"], []).append(
                    NewMarkers(
                        xp.array(positions[marker_indices], copy=True),
                        xp.array(velocity, copy=True),
                        process.charge_change * event_weights(),
                    )
                )
            add_optional("ion", neutral_velocities)
        elif kind == "dissociative_recombination":
            removed[marker_indices] = True
            self._dissociate(
                species, process, num, velocity, neutral_velocities, add_optional
            )
        elif process.is_recombination:
            removed[marker_indices] = True
            add_optional("neutral", neutral_velocities)
        elif kind in ("attachment", "dissociative_attachment"):
            removed[marker_indices] = True
            add_product("negative_ion", xp.array(neutral_velocities, copy=True))
            add_optional("fragment", neutral_velocities)
        else:  # detachment
            removed[marker_indices] = True
            electron_mass = self._masses[process.products["electron"]]
            residual = xp.clip(0.5 * reduced_mass * speed**2 - loss, 0.0, None)
            electron_speed = xp.sqrt(2.0 * residual / electron_mass)
            add_product(
                "electron",
                center_of_mass
                + electron_speed[:, None] * _isotropic_directions(self._rng, num),
            )

    @property
    def _host_rng(self) -> np.random.Generator:
        """The generator of the numbers drawn on the host, also for markers on a GPU."""
        if isinstance(self._rng, np.random.Generator):
            return self._rng
        return self._candidate_rng

    # ------------------------------------------------------------------ #
    # Collision step
    # ------------------------------------------------------------------ #
    def _select_candidates(
        self,
        num_markers: int,
        probability: float,
        alive: Array | None,
    ) -> Array:
        """Return the sorted indices of the markers that may collide this step.

        Each marker is a candidate independently with ``probability``. On
        NumPy the gaps between consecutive candidates are drawn instead, from
        the geometric distribution of ``probability``: the same independent
        draw per marker, at O(candidates) instead of one random number per
        marker. Other generators (CuPy) draw one number per marker. With
        ``sampling="stratified"`` the candidates are a systematic sample
        (`_systematic_candidates`), drawn on the host.
        """
        if self._stratified:
            candidates = xp.asarray(
                _systematic_candidates(self._host_rng, num_markers, probability)
            )
            if alive is not None:
                candidates = candidates[xp.asarray(alive, dtype=bool)[candidates]]
            return candidates
        if isinstance(self._rng, np.random.Generator):
            candidates = _geometric_candidates(self._rng, num_markers, probability)
            if alive is not None:
                candidates = candidates[np.asarray(alive, dtype=bool)[candidates]]
            return candidates
        candidate_mask = self._rng.random(num_markers) < probability
        if alive is not None:
            candidate_mask &= xp.asarray(alive, dtype=bool)
        return xp.where(candidate_mask)[0]

    @method(
        equations={
            "parameter": r"\sigma_k \to (1 + \theta_k)\,\sigma_k",
            "score": r"s_k = \frac{\partial}{\partial\theta_k}\ln P(\text{draw}) = \begin{cases} 1 + \nu_k\,h & \text{process } k \\ \nu_k\,h & \text{another process} \\ -\dfrac{\nu_k\,\Delta t}{1 - e^{-(\nu_{\max} - \nu)\Delta t}} & \text{null collision} \end{cases}",
            "shift": r"h = \frac{\Delta t}{e^{\nu\Delta t} - 1} - \frac{1}{\nu}, \qquad \nu = \sum_j\nu_j",
            "derivative": r"\frac{\partial}{\partial\theta_k}\Big\langle \sum_i w_i\,g_i \Big\rangle = \Big\langle \sum_i w_i\,g_i\,S_{k,i} \Big\rangle, \qquad S_{k,i} = \sum_{\text{draws of } i \text{ and its ancestors}} s_k",
        },
        assumptions=(
            r"a candidate, drawn with probability $P$, collides with process $k$ with probability $\frac{\nu_k}{\nu}(1 - e^{-\nu\Delta t})/P$, else the null collision; $\nu_{\max}$ and the candidates do not depend on $\theta$, so only candidates change a score",
            r"the mean of $s_k$ over the draws is zero. For $\nu_{\max}\Delta t \ll 1$, $h \to 0$ and the null term tends to $-\nu_k/(\nu_{\max} - \nu)$, with the variance per draw $\frac{\nu_k}{\nu_{\max}}\big(1 + \frac{\nu_k}{\nu_{\max} - \nu}\big)$. A marker whose frequency reaches the bound never draws the null collision and its score is biased, so `collide` raises $\nu_{\max}$ of a species with a watched process by `score_headroom` (2): twice the candidates, and the null term at most doubles the variance",
            r"the derivative is at fixed fields: a marker's own history and that of its ancestors, whose scores the products inherit (the caller's task, see `ScoreRecord`); the response of a self-consistent field is not in it",
            r"a boosted process enters with the frequency it is drawn with; with `collide_now` (no bound) there are no scores",
        ),
        references=(
            "Rief, Ann. Nucl. Energy 11, 455 (1984) (differential operator sampling)",
            "Glynn, Commun. ACM 33, 75 (1990) (likelihood ratio gradient estimation)",
        ),
    )
    def _score_events(
        self,
        processes: Sequence[CollisionProcess],
        candidates: Array,
        chosen: Array,
        frequencies: Sequence[Array],
        total: Array,
        nu_max: float,
        dt: float,
    ) -> ScoreEvents | None:
        """Return the score changes of the ``candidates`` for the watched processes.

        ``chosen`` is the index of the process each candidate drew (-1: the
        null collision), ``frequencies`` the frequency of each process at the
        candidates and ``total`` their sum. With the probability of a collision
        ``A = 1 - exp(-total dt)``, a real collision depends on a frequency through
        ``A`` and the share, a null collision through ``exp(-total dt)``.
        """
        if not self._score_names:
            return None
        index_of = {process.name: index for index, process in enumerate(processes)}
        if not set(self._score_names) & set(index_of):
            return None
        null = chosen < 0
        # d ln A / d nu_k - 1 / total for a real collision (exp overflows above 700)
        sum_or_one = xp.where(null, 1.0, total)
        expected = xp.clip(sum_or_one * dt, None, 700.0)
        shift = (expected / xp.expm1(expected) - 1.0) / sum_or_one
        room = xp.where(null, nu_max - total, 1.0)
        null_shift = dt / xp.expm1(-room * dt)
        values = xp.zeros((len(self._score_names), int(candidates.shape[0])))
        for row, name in enumerate(self._score_names):
            index = index_of.get(name)
            if index is None:
                continue
            change = frequencies[index] * xp.where(null, null_shift, shift)
            values[row] = xp.where(chosen == index, 1.0 + change, change)
        changed = xp.nonzero(xp.any(values != 0.0, axis=0))[0]
        return ScoreEvents(candidates[changed], values[:, changed])

    def _collide_candidates(
        self,
        species: str,
        positions: Array,
        velocities: Array,
        weights: Array,
        candidates: Array,
        nu_max: float | None,
        dt: float,
        removed: Array,
        created: dict[str, list[NewMarkers]],
        diagnostics: MCCDiagnostics,
        consumed: dict[str, list[NewMarkers]] | None = None,
    ) -> ScoreEvents | None:
        """Collide the ``candidates`` with a real or the null process.

        A candidate, drawn with probability ``1 - exp(-nu_max dt)``, collides so that
        every marker does with ``1 - exp(-nu dt)`` in a step, ``nu`` its total
        frequency, and draws the null collision otherwise; the process is drawn in
        proportion to its frequency. With ``nu_max=None`` every candidate collides
        with a real process and ``dt`` is not used. Returns the score changes of the
        candidates when processes of the species are watched (and there is a bound),
        else None.
        """
        processes = self._processes[species]
        num_candidates = int(candidates.shape[0])
        incident = velocities[candidates]

        # One relative velocity and speed per process, batched into a single
        # (num_processes, num_candidates, ...) pair of array operations rather
        # than a Python loop of small ones. Only the cross-section lookup (a
        # different table per process) runs once per process.
        backgrounds_used = list(
            dict.fromkeys(process.background for process in processes)
        )
        background_index = {name: index for index, name in enumerate(backgrounds_used)}
        candidate_positions = positions[candidates]
        neutral_stack = xp.stack(
            [
                self._backgrounds[name].sample_velocities(
                    self._rng, num_candidates, candidate_positions
                )
                for name in backgrounds_used
            ],
        )
        process_background = [
            background_index[process.background] for process in processes
        ]
        # Thinning: the bound uses each background's largest density, and a
        # marker's real frequency the density where it is.
        density_factors = [
            self._backgrounds[name].density_factor(candidate_positions)
            for name in backgrounds_used
        ]
        relative_stack = incident[None, :, :] - neutral_stack[process_background]
        speed_stack = xp.sqrt(xp.sum(relative_stack**2, axis=-1))

        # the frequencies the processes are drawn with: a boosted process
        # counts ``boost`` times
        third_factors = {
            name: self._backgrounds[name].density_factor(candidate_positions)
            for name in {p.third_body for p in processes if p.third_body is not None}
        }
        frequencies = [
            process.boost
            * self.process_frequency(
                species,
                process,
                speed_stack[index],
                density_factors[process_background[index]],
                third_factors.get(process.third_body or "", 1.0),
            )
            for index, process in enumerate(processes)
        ]
        total = xp.zeros(num_candidates)
        for frequency in frequencies:
            total = total + frequency
        uniform = (
            _kronecker(self._rng, num_candidates)
            if self._stratified
            else self._rng.random(num_candidates)
        )
        if nu_max is None:
            # Without a bound every candidate collides.
            real = xp.ones(num_candidates, dtype=bool)
            selection = uniform * total
        else:
            candidate = -float(np.expm1(-nu_max * dt))
            reach = uniform * candidate
            collision = -xp.expm1(-total * dt)
            real = reach < collision
            # a total above the bound: every candidate collides
            limit = xp.where(real, xp.minimum(collision, candidate), 1.0)
            selection = reach / limit * total
        # the process of a real collision, in proportion to its frequency
        cumulative = xp.zeros(num_candidates)
        chosen = xp.full(num_candidates, -1, dtype=int)
        for index, frequency in enumerate(frequencies):
            cumulative = cumulative + frequency
            chosen = xp.where(
                real & (chosen < 0) & (selection < cumulative), index, chosen
            )
        scores = None
        if nu_max is None:
            # Rounding can leave a draw just above the sum: the last process.
            chosen = xp.where(chosen < 0, len(processes) - 1, chosen)
            nu_max = xp.inf
        else:
            scores = self._score_events(
                processes, candidates, chosen, frequencies, total, nu_max, dt
            )
        violations = int(xp.count_nonzero(total > nu_max * (1.0 + 1e-9)))
        diagnostics.bound_violations = violations
        if violations and not self._warned_bound:
            warnings.warn(
                f"{violations} {species} marker(s) exceeded the null-collision "
                "frequency bound; collision rates are underestimated.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned_bound = True

        diagnostics.null_collisions = int(xp.count_nonzero(chosen < 0))
        for index, process in enumerate(processes):
            local = xp.where(chosen == index)[0]
            diagnostics.counts[process.name] = int(local.shape[0])
            diagnostics.weights[process.name] = _weight_sum(weights, candidates[local])
            if local.shape[0] == 0:
                continue

            def collide(local: Array, scale: float, process=process, index=index):
                with sp.region("plasmacoll.collide_process", tags=PROFILE_TAGS):
                    self._collide_process(
                        species=species,
                        process=process,
                        marker_indices=candidates[local],
                        positions=positions,
                        velocities=velocities,
                        weights=weights,
                        neutral_velocities=neutral_stack[process_background[index]][
                            local
                        ],
                        removed=removed,
                        created=created,
                        relative=relative_stack[index][local],
                        speed=speed_stack[index][local],
                        consumed=consumed,
                        weight_scale=scale,
                    )

            if process.boost == 1.0:
                collide(local, 1.0)
                continue
            # Forced collisions: every event makes products of weight w / boost;
            # the incident marker collides in one event out of ``boost`` and is
            # put back as it was in the others.
            real = self._rng.random(int(local.shape[0])) < 1.0 / process.boost
            forced = local[~real]
            local = local[real]
            diagnostics.counts[process.name] = int(local.shape[0])
            diagnostics.weights[process.name] = _weight_sum(weights, candidates[local])
            diagnostics.forced[process.name] = int(forced.shape[0])
            if forced.shape[0]:
                rows = candidates[forced]
                kept = xp.array(velocities[rows], copy=True)
                collide(forced, 1.0 / process.boost)
                velocities[rows] = kept
                removed[rows] = False
            if local.shape[0]:
                collide(local, 1.0 / process.boost)
        return scores

    def _products_energy(self, created: Mapping[str, list[NewMarkers]]) -> float:
        """Return the kinetic energy (J) of the markers the collisions created."""
        return sum(
            _kinetic_energy(self._masses[product], batch.weights, batch.velocities)
            for product, batches in created.items()
            for batch in batches
        )

    def _warn_bound(self, species: str, violations: int, stacklevel: int = 3) -> None:
        """Warn once that some candidates exceeded the collision frequency bound."""
        if violations and not self._warned_bound:
            warnings.warn(
                f"{violations} {species} marker(s) exceeded the null-collision "
                "frequency bound; collision rates are underestimated.",
                RuntimeWarning,
                stacklevel=stacklevel,
            )
            self._warned_bound = True

    def _apply_events(
        self,
        plan: _KernelPlan,
        positions: Array,
        weights: Array,
        counts: np.ndarray,
        events: tuple[Array, Array, Array],
        removed: Array,
        created: dict[str, list[NewMarkers]],
        consumed: dict[str, list[NewMarkers]],
    ) -> None:
        """Create the products and mark the removals of the recorded kernel events."""
        num = plan.num_processes
        forced = counts[num + 3 :]
        reports = {
            "consumed": consumed,
            "excited": self._excited,
            "deexcited": self._deexcited,
            "recombined": self._recombined,
        }
        parents, rows = events[0], events[2]
        # on the device one gather for all events, of which the batches are views:
        # every launch costs, however few the events
        shared = xp.is_gpu(parents) and parents.shape[0] > 0
        event_positions = positions[parents] if shared else None
        event_weights = weights[parents] if shared else None
        # the events are sorted by their process, the forced ones after all others
        recorded = np.array([record.recorded for record in plan.records])
        sizes = np.concatenate([counts[:num] * recorded, forced * recorded])
        starts = np.cumsum(sizes) - sizes
        for index, record in enumerate(plan.records):
            for code in (index + num, index):
                size, start = int(sizes[code]), int(starts[code])
                if size == 0:
                    continue
                batch = slice(start, start + size)
                markers = parents[batch]

                def new(
                    slot: int, factor: float, of: Array | None, batch=batch,
                    markers=markers, record=record,
                ) -> NewMarkers:  # fmt: skip
                    """The markers with velocity ``slot`` of the events of the batch."""
                    weight = (
                        weights[markers]
                        if event_weights is None
                        else event_weights[batch]
                    )
                    if factor != record.boost:
                        weight = weight * (factor / record.boost)
                    velocities = rows[3 * slot : 3 * slot + 3, batch].T
                    if event_positions is not None:
                        return NewMarkers(
                            event_positions[batch], velocities, weight, of
                        )
                    return NewMarkers(
                        positions[markers],
                        xp.array(velocities, dtype=float, order="C", copy=True),
                        weight,
                        of if of is None else xp.array(of, copy=True),
                    )

                for report, name in record.reports:
                    reports[report].setdefault(name, []).append(new(0, 1.0, None))
                for product, slot, factor, inherits in record.products:
                    created.setdefault(product, []).append(
                        new(slot, factor, markers if inherits else None)
                    )
                if record.removes and code == index:
                    removed[markers] = True

    def _finish_kernel(
        self,
        species: str,
        plan: _KernelPlan,
        positions: Array,
        weights: Array,
        counts: np.ndarray,
        weight_sums: np.ndarray,
        events: tuple[Array, Array, Array],
        energy_change: float,
        removed: Array,
        created: dict[str, list[NewMarkers]],
        diagnostics: MCCDiagnostics,
        consumed: dict[str, list[NewMarkers]],
    ) -> None:
        """The counters, the products and the reports of the events after the kernel ran."""
        num = plan.num_processes
        forced = counts[num + 3 :]
        for index, record in enumerate(plan.records):
            diagnostics.counts[record.name] = int(counts[index])
            diagnostics.weights[record.name] = float(weight_sums[index])
            if record.boost > 1.0 and counts[index] + forced[index]:
                diagnostics.forced[record.name] = int(forced[index])
        diagnostics.null_collisions = int(counts[num])
        diagnostics.candidates = _drawn(counts, num)
        violations = int(counts[num + 1])
        diagnostics.bound_violations = violations
        self._warn_bound(species, violations, stacklevel=3)
        self._apply_events(
            plan, positions, weights, counts, events, removed, created, consumed
        )
        if not xp.is_gpu(weights):  # the device's kernel counts the products too
            energy_change += self._products_energy(created)
        diagnostics.energy_change = energy_change

    def _is_uniform(self, plan: _KernelPlan) -> bool:
        """Whether the kernel can draw the candidates: no profiles, no stratified draw."""
        gases = [self._backgrounds[name] for name in plan.backgrounds]
        return not self._stratified and all(
            gas.profile is None and gas.temperature_profile is None for gas in gases
        )

    def _speed_limit(self, species: str, velocities: Array) -> float:
        """Return 1.05 times the largest speed (m/s) in the last step of ``species``.

        It is measured in the first step. The kernel collides faster markers with the right
        probability too, so an old limit costs work and changes no collision.
        """
        last = self._last_speeds.get(species)
        if last is None:
            square = _max_squared_speed(velocities)
        else:
            square = float(np.asarray(xp.to_numpy(last)).view(np.float64)[0])
        return 1.05 * float(np.sqrt(square))

    def _local_gas(
        self, plan: _KernelPlan, positions: Array, candidates: Array
    ) -> tuple[Array, Array]:
        """Return the factors of the density and the thermal speed at the ``candidates``.

        Each is ``(B, C)``, or ``(B, 0)`` when no background has that profile.
        """
        gases = [self._backgrounds[name] for name in plan.backgrounds]
        num = int(candidates.shape[0])
        dense = any(gas.profile is not None for gas in gases)
        warm = any(gas.temperature_profile is not None for gas in gases)
        density = xp.ones((len(gases), num if dense else 0))
        thermal = xp.ones((len(gases), num if warm else 0))
        if dense or warm:
            where = positions[candidates]
            for index, gas in enumerate(gases):
                if gas.profile is not None:
                    density[index] = gas.density_factor(where)
                if gas.temperature_profile is not None:
                    warmth = xp.clip(gas.temperature_profile(where), 0.0, None)
                    thermal[index] = xp.sqrt(warmth)
        return density, thermal

    @sp.profile("plasmacoll.collide_kernel", tags=PROFILE_TAGS)
    def _collide_kernel(
        self,
        species: str,
        plan: _KernelPlan,
        positions: Array,
        velocities: Array,
        weights: Array,
        candidates: Array | None,
        nu_max: float,
        dt: float,
        removed: Array,
        created: dict[str, list[NewMarkers]],
        diagnostics: MCCDiagnostics,
        consumed: dict[str, list[NewMarkers]],
        alive: Array | None = None,
        deferred: bool = False,
        speed_limit: float = -1.0,
    ) -> None:
        """Collide the ``candidates`` with the compiled kernel (see `kernel_plan`).

        On the device: one thread per candidate, dead ones skipped, and one readback
        (only the event counts when there are recorded events; with ``deferred`` the
        counters, weights and energy change stay on the device). With ``candidates`` None
        the kernel looks at every marker, and ``nu_max`` holds up to ``speed_limit``.
        """
        from plasmacoll.kernels.mcc_collide import kernel

        on_device = xp.is_gpu(velocities)
        lib: Any = xp if on_device else np
        num_processes = plan.num_processes
        if candidates is None:
            num = int(velocities.shape[0])
            gas = (xp.ones((len(plan.backgrounds), 0)),) * 2
            candidates = xp.zeros(0, dtype=np.int64)
            most = _event_room(num, -float(np.expm1(-nu_max * dt)))
        else:
            num = most = int(candidates.shape[0])
            gas = self._local_gas(plan, positions, candidates)
        rows, stride, copied = _component_rows(velocities)
        seed = draw_seed(self._host_rng)
        # the shift of the evenly spread process numbers (`_kronecker`); -1: independent
        stratum = float(self._host_rng.random()) if self._stratified else -1.0
        # collisions per process, null collisions, bound violations, recorded events,
        # forced events per process
        num_counts = 2 * num_processes + 3
        # one block of 8-byte numbers: one launch to clear it, one transfer to read it
        block = lib.zeros(num_counts + num_processes + 2)
        counts = block[:num_counts].view(np.int64)
        weight_sums = block[num_counts:-2]
        energy = block[-2:-1]
        largest_square = block[-1:].view(np.int64)
        recorded_any = any(record.recorded for record in plan.records)
        room = most if recorded_any else 0
        parents, codes = (lib.empty(room, dtype=np.int64) for _ in range(2))
        products = lib.empty((9, room))
        arguments = [
            *(*rows, stride),
            lib.ascontiguousarray(weights, dtype=float),
            lib.ascontiguousarray(candidates, dtype=np.int64),
            *(seed, stratum, *gas),
            *(float(nu_max), float(dt), float(self._masses[species])),
            *(plan.device_arguments() if on_device else plan.host_arguments()),
            *(counts, weight_sums, parents, codes, products, energy),
        ]
        if on_device:
            alive_bytes = (
                xp.zeros(0, dtype=xp.int8)
                if alive is None
                else xp.asarray(alive, dtype=bool).view(xp.int8)
            )
            kernel(
                *arguments,
                *(alive_bytes, plan.device_product_mass(), speed_limit, largest_square),
                n_threads=num,
            )
            host_counts = host_weight_sums = host_energy = None
            if recorded_any or not deferred:
                # everything the host needs in one transfer (a readback waits for the device)
                packed = xp.to_numpy(block)
                host_counts = packed[:num_counts].view(np.int64)
                host_weight_sums = packed[num_counts:-2]
                host_energy = float(packed[-2])
                largest_square = packed[-1:].view(np.int64)
            if speed_limit >= 0.0:
                self._last_speeds[species] = largest_square
        else:
            kernel(*arguments)
            host_counts = counts
            host_weight_sums = weight_sums
            host_energy = float(energy[0])
        if copied:
            for axis, row in enumerate(rows):
                velocities[:, axis] = row
        events: tuple[Array, Array, Array] = (parents, codes, products)
        if host_counts is not None:
            # the counter goes on when the arrays are full
            made = min(int(host_counts[num_processes + 2]), room)
            events = (parents[:made], codes[:made], products[:, :made])
            if made and (on_device or plan.mixes_events):
                # by process, then by marker (the device appends them in any order)
                order = (
                    xp.argsort(codes[:made] * int(velocities.shape[0]) + parents[:made])
                    if on_device
                    else np.argsort(codes[:made], kind="stable")
                )
                # the codes on the device are read no more: `_apply_events` has the counts
                events = (
                    events[0][order],
                    events[1] if on_device else events[1][order],
                    events[2][:, order],
                )
            if deferred and on_device:
                self._apply_events(
                    plan,
                    positions,
                    weights,
                    host_counts,
                    events,
                    removed,
                    created,
                    consumed,
                )
        if deferred and on_device:

            def warn(violations: int, species: str = species) -> None:
                self._warn_bound(species, violations, stacklevel=3)

            diagnostics._set_deferred(
                [record.name for record in plan.records],
                counts,
                weight_sums,
                energy[0],
                warn,
            )
            return
        assert host_counts is not None
        assert host_weight_sums is not None
        assert host_energy is not None
        self._finish_kernel(
            species,
            plan,
            positions,
            weights,
            host_counts,
            host_weight_sums,
            events,
            host_energy,
            removed,
            created,
            diagnostics,
            consumed,
        )

    @method(
        equations={
            "max_speed": r"g_{\max,b} = v_{\max} + |\mathbf u_b| + 8\sqrt{\frac{e\,T_b F_{T,b}}{M_b}}, \qquad v_{\max} = \max_i |\mathbf v_i|",
            "probability": r"P = 1 - e^{-\nu_{\max}\Delta t}",
            "collision": r"A = 1 - e^{-\nu\Delta t}, \quad \nu = \sum_j\nu_j: \qquad R\,P < A \ \Rightarrow\ \text{collision}, \qquad R\,P \ge A \ \Rightarrow\ \text{null collision}",
            "selection": r"\sum_{j<k}\nu_j \le \frac{R\,P}{A}\,\nu < \sum_{j\le k}\nu_j \ \Rightarrow\ \text{process } k",
            "rate": r"P(k) = \frac{\nu_k}{\nu}\big(1 - e^{-\nu\Delta t}\big)",
        },
        assumptions=(
            r"at most one collision per marker and step: a marker collides with the probability of at least one event in $\Delta t$, whatever $\nu_{\max}$, but never twice, so $\nu\Delta t \ll 1$; warns once when $P$ exceeds `max_collision_probability` (0.1)",
            r"with a NumPy generator the gaps between candidates are geometric$(P)$, the same independent draw per marker at O(candidates); other generators, and the kernel on a GPU, draw one number per marker",
            r"each candidate draws one neutral velocity $\mathbf w$ per background and $R$ uniform in $[0, 1)$; the real frequencies use the density factor where the marker is. The neutral is drawn once per step, so in a warm gas the probability is the mean of $1 - e^{-\nu\Delta t}$ over the partners",
            r"candidates whose total frequency exceeds $\nu_{\max}(1 + 10^{-9})$ are counted in `bound_violations` and warned about once: they always collide, but they are candidates with $P$ only, so their rate is too low",
            r"a boosted process enters with $B\,\nu_k$: its events and the rate of its species are those of the boosted frequencies, right to first order in $\nu\Delta t$",
            r"$F_{T,b}$ the largest temperature factor; eight thermal speeds leave about $10^{-15}$ per component for a faster neutral",
        ),
        references=(
            "[Vahedi and Surendra, Comput. Phys. Commun. 87, 179 (1995)](https://doi.org/10.1016/0010-4655(94)00171-W)",
            "Skullerud, J. Phys. D 1, 1567 (1968)",
        ),
        components=(
            "plasmacoll.mcc.MonteCarloCollisions.frequency_bound",
            "plasmacoll.mcc.MonteCarloCollisions.process_frequency",
            "plasmacoll.background.NeutralBackground.sample_velocities",
            "plasmacoll.process.CollisionProcess",
        ),
    )
    @sp.profile("plasmacoll.collide", tags=PROFILE_TAGS)
    def collide(
        self,
        species: str,
        positions: Array,
        velocities: Array,
        weights: Array,
        dt: float,
        alive: Array | None = None,
        in_place: bool = False,
        deferred: bool = False,
    ) -> MCCResult:
        """Collide one species' markers for one time step ``dt`` (s).

        Args:
            species: The incident species.
            positions: Marker positions, shape ``(N, ndim)``; read by density
                profiles and copied to products.
            velocities: Marker velocities in m/s, shape ``(N, 3)``.
            weights: Physical particles per marker, shape ``(N,)``; copied to
                products.
            dt: The time step in s.
            alive: Only rows flagged here can collide (all rows if None).
            in_place: Update the collided rows of ``velocities`` directly,
                which avoids copying the marker storage; otherwise the result
                holds a new array.
            deferred: Keep the collision counters, summed weights and energy
                change in their device arrays (see
                `MCCDiagnostics.device_arrays`) instead of reading them back;
                on the host backend the diagnostics are always on the host.

        Returns:
            The new velocities, the removed markers, the created markers per
            product species (with the rows of their parents), the collision
            counters, the neutrals consumed per background and, when processes
            of the species are watched, the score changes of its markers.

        Raises:
            ValueError: If ``velocities`` does not have three components, or ``dt``
                is negative or not finite.
        """
        if not 0.0 <= dt < np.inf:  # also a NaN
            raise ValueError(f"the time step must be finite and not negative, got {dt}")
        if not in_place:
            velocities = xp.array(velocities, dtype=float, copy=True)
        num_markers = int(velocities.shape[0])
        removed = xp.zeros(num_markers, dtype=bool)
        created: dict[str, list[NewMarkers]] = {}
        consumed: dict[str, list[NewMarkers]] = {}
        diagnostics = MCCDiagnostics()
        self._excited, self._deexcited, self._recombined = {}, {}, {}
        processes = self._processes.get(species, ())
        if num_markers == 0 or dt <= 0.0 or not processes:
            return MCCResult(velocities, removed, created, diagnostics)
        if velocities.ndim != 2 or velocities.shape[1] != 3:
            raise ValueError(
                "Monte Carlo collisions need three velocity components per marker, "
                f"got shape {tuple(velocities.shape)}"
            )

        on_device = xp.is_gpu(velocities) and not _fake_cupy()
        plan = (
            self.kernel_plan(species)
            if self._use_kernel and (on_device or isinstance(velocities, np.ndarray))
            else None
        )
        if on_device and plan is not None and plan.num_processes > _MAX_CUDA_PROCESSES:
            plan = None
        # on the device the kernel looks at every marker: with the speeds of the last step
        # there is nothing to wait for before the launch
        every_marker = on_device and plan is not None and self._is_uniform(plan)
        if every_marker:
            max_speed = self._speed_limit(species, velocities)
        else:
            # Dead rows only raise the bound, which keeps it valid.
            max_speed = float(np.sqrt(_max_squared_speed(velocities)))
        # The fastest partner of each background: flow plus eight thermal speeds.
        max_relative_speeds = {
            name: max_speed
            + background.drift_speed
            + 8.0 * background.max_thermal_speed
            for name, background in self._backgrounds.items()
        }
        nu_max = self.frequency_bound(species, max_relative_speeds)
        if nu_max <= 0.0 and not every_marker:  # markers may be faster than the limit
            return MCCResult(velocities, removed, created, diagnostics)
        if any(process.name in self._score_names for process in processes):
            # room for the null collisions the scores are read from
            nu_max *= self._score_headroom

        probability = -float(np.expm1(-nu_max * dt))
        diagnostics.collision_probability = probability
        if probability > self._max_probability and not self._warned_probability:
            warnings.warn(
                f"{species} collision probability per step {probability:.3g} exceeds "
                f"{self._max_probability:.3g} (nu_max dt = {nu_max * dt:.3g}); markers "
                "collide at most once per step, so collisions are lost. Reduce dt.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned_probability = True
        if every_marker:
            candidates = None
            diagnostics._candidates = None  # the kernel counts them
        elif plan is not None and on_device:
            # No compaction of the candidates (it would wait for the device): they
            # come from the gaps of a host generator, dead ones are skipped by the
            # kernel, which reads ``alive``.
            draw = _systematic_candidates if self._stratified else _geometric_candidates
            candidates = xp.asarray(draw(self._candidate_rng, num_markers, probability))
        else:
            candidates = self._select_candidates(num_markers, probability, alive)
            candidates = xp.asarray(candidates)
        if candidates is not None:
            diagnostics.candidates = int(candidates.shape[0])
            if diagnostics.candidates == 0:
                return MCCResult(velocities, removed, created, diagnostics)

        if plan is not None and (
            on_device or isinstance(self._rng, np.random.Generator)
        ):
            self._collide_kernel(
                species,
                plan,
                positions,
                velocities,
                weights,
                candidates,
                nu_max,
                dt,
                removed,
                created,
                diagnostics,
                consumed,
                alive,
                deferred,
                max_speed if every_marker else -1.0,
            )
            return MCCResult(
                velocities,
                removed,
                created,
                diagnostics,
                consumed,
                excited=self._excited,
                deexcited=self._deexcited,
                recombined=self._recombined,
            )

        mass = self._masses[species]
        candidate_weights = weights[candidates]
        before = _kinetic_energy(mass, candidate_weights, velocities[candidates])
        scores = self._collide_candidates(
            species,
            positions,
            velocities,
            weights,
            candidates,
            nu_max,
            dt,
            removed,
            created,
            diagnostics,
            consumed,
        )
        kept = xp.where(removed[candidates], 0.0, candidate_weights)
        diagnostics.energy_change = (
            _kinetic_energy(mass, kept, velocities[candidates])
            - before
            + self._products_energy(created)
        )
        return MCCResult(
            velocities,
            removed,
            created,
            diagnostics,
            consumed,
            scores,
            excited=self._excited,
            deexcited=self._deexcited,
            recombined=self._recombined,
        )

    def kernel_plan(self, species: str) -> _KernelPlan | None:
        """Return the arrays of the compiled collision step of ``species``, or None.

        The compiled kernel (``plasmacoll.kernels.mcc_collide``) covers every kind of
        process with a tabulated cross section (`CrossSection`). A species collides
        through the array operations of `collide` instead if one of its processes has
        another cross section or the ``"rudd"`` energy sharing, or is watched
        (``scores``).
        """
        if species not in self._kernel_plans:
            self._kernel_plans[species] = _KernelPlan.build(self, species)
        return self._kernel_plans[species]

    @sp.profile("plasmacoll.collide_species", tags=PROFILE_TAGS)
    def collide_species(
        self,
        species: Mapping[str, MarkerSet],
        dt: float | Mapping[str, float],
        incident: Iterable[str] | None = None,
        consumed: dict[str, list[NewMarkers]] | None = None,
        untracked: dict[str, list[NewMarkers]] | None = None,
        scores: ScoreRecord | None = None,
        excited: dict[str, list[NewMarkers]] | None = None,
        deexcited: dict[str, list[NewMarkers]] | None = None,
        recombined: dict[str, list[NewMarkers]] | None = None,
        deferred: bool = False,
    ) -> dict[str, MCCDiagnostics]:
        """Collide every species in ``species`` for one time step ``dt`` (s), in place.

        Velocities are updated in place, consumed markers removed and new ones
        added to their product species. New markers are added only after every
        species has collided, so products do not collide in the step that
        created them.

        Args:
            species: Marker sets by species name, e.g.
                `plasmacoll.markers.ParticleArrays`. Species without
                processes are only receivers of products.
            dt: The time step in s, or one per incident species (e.g. the
                cycle of a species pushed only every few steps).
            incident: The species that collide now (all with processes if
                None); the others in ``species`` only receive products.
            consumed: If given, the neutrals the collisions consumed are
                appended to it per background name (see
                `MCCResult.consumed`), for a gas model that depletes.
            untracked: If given, the products of species missing from
                ``species`` are appended to it per product species instead of
                raising: where and with which velocity they were born (e.g.
                the ions of test electrons, for an ionization map), without
                simulating them.
            scores: If given, it receives the score changes of every species
                that collided and, per product species, the parents of the new
                markers in the order they were added (`ScoreRecord`); the
                rows are those of the marker sets before the products were
                added.
            excited: If given, the excitations of every upper state are
                appended to it (see `MCCResult.excited`).
            deexcited: If given, the superelastic collisions of every upper
                state are appended to it (see `MCCResult.deexcited`).
            recombined: If given, the recombinations are appended to it per
                background (see `MCCResult.recombined`).
            deferred: Keep the diagnostics of every species in their device
                arrays where the kernel runs on the device (see
                `MCCDiagnostics.device_arrays`); host diagnostics are unchanged.

        Returns:
            The collision counters of every species that collided.

        Raises:
            KeyError: If a product species is missing from ``species`` and
                ``untracked`` is None.
        """
        diagnostics: dict[str, MCCDiagnostics] = {}
        pending: dict[str, list[NewMarkers]] = {}
        parents: dict[str, list[tuple[str, Array]]] = {}
        if scores is not None:
            scores.names = self._score_names
        colliding = None if incident is None else set(incident)
        for name in self._processes:
            if name not in species or (colliding is not None and name not in colliding):
                continue
            markers = species[name]
            result = self.collide(
                species=name,
                positions=markers.positions,
                velocities=markers.velocities,
                weights=markers.weights,
                dt=dt[name] if isinstance(dt, Mapping) else dt,
                alive=getattr(markers, "alive", None),
                in_place=True,
                deferred=deferred,
            )
            if any(
                process.kind in _REMOVING_KINDS
                for process in self._processes.get(name, ())
            ):
                markers.remove(result.removed)
            for product, batches in result.created.items():
                pending.setdefault(product, []).extend(batches)
                parents.setdefault(product, []).extend(
                    (name, batch.parents) for batch in batches
                )
            if scores is not None and result.scores is not None:
                scores.events[name] = result.scores
            for into, events in (
                (consumed, result.consumed),
                (excited, result.excited),
                (deexcited, result.deexcited),
                (recombined, result.recombined),
            ):
                if into is not None:
                    for key, batches in events.items():
                        into.setdefault(key, []).extend(batches)
            diagnostics[name] = result.diagnostics

        for product, batches in pending.items():
            if product not in species:
                if untracked is None:
                    raise KeyError(
                        f"Product species {product!r} is not simulated; pass "
                        "untracked={} to collect its products instead"
                    )
                untracked.setdefault(product, []).extend(batches)
                continue
            species[product].add(
                positions=_joined([batch.positions for batch in batches]),
                velocities=_joined([batch.velocities for batch in batches]),
                weights=_joined([batch.weights for batch in batches]),
            )
            if scores is not None:
                scores.births[product] = parents[product]
        return diagnostics

    @method(
        equations={
            "attenuation": r"\frac{1}{\lambda} = \sum_k n_k(\mathbf x)\,\sigma_k(E_k), \qquad E_k = \frac{m_k v^2}{2e}",
        },
        assumptions=(
            r"targets at rest: $g = |\mathbf v|$, their temperature and drift ignored, for markers much faster than the neutrals",
        ),
        components=("plasmacoll.mcc.MonteCarloCollisions.process_frequency",),
    )
    def attenuation(self, species: str, positions: Array, velocities: Array) -> Array:
        """Return ``sum_k n_k(x) sigma_k(E)`` (1/m), the inverse mean free path.

        For fast markers, such as a beam, whose speed is far above the
        neutrals': the targets are taken at rest. ``positions`` is ``(N, ndim)``
        and ``velocities`` ``(N, 3)``; the free path of a marker flying straight
        follows from integrating this along its path.
        """
        velocities = xp.asarray(velocities, dtype=float)
        speed = xp.sqrt(xp.sum(velocities**2, axis=-1))
        total = xp.zeros(velocities.shape[0])
        safe = xp.where(speed > 0.0, speed, 1.0)
        for process in self._processes.get(species, ()):
            factor = self._backgrounds[process.background].density_factor(positions)
            total = total + self.process_frequency(species, process, speed, factor)
        return xp.where(speed > 0.0, total / safe, 0.0)

    @method(
        equations={
            "choice": r"P(k) = \frac{\nu_k(g, \mathbf x)}{\sum_j \nu_j(g, \mathbf x)}",
        },
        assumptions=(
            r"every given marker collides with a real process (no null collision); a draw that rounding leaves above the sum goes to the last process",
            r"for event-driven transport: the free path is sampled from `attenuation` outside; raises where the attenuation is zero",
        ),
        components=(
            "plasmacoll.mcc.MonteCarloCollisions.attenuation",
            "plasmacoll.process.CollisionProcess",
        ),
    )
    @sp.profile("plasmacoll.collide_now", tags=PROFILE_TAGS)
    def collide_now(
        self,
        species: str,
        positions: Array,
        velocities: Array,
        weights: Array,
        indices: Array | None = None,
        in_place: bool = False,
    ) -> MCCResult:
        """Collide the markers ``indices`` (all if None) now, each with a real process.

        For event-driven transport, where a marker is moved to the point of its
        next collision (a free path sampled from `attenuation`) and then
        collides for certain. The process is drawn in proportion to its
        frequency at the marker's position; the kinematics are those of
        `collide`.

        Raises:
            ValueError: If ``velocities`` does not have three components, or a
                selected marker has no process with a nonzero frequency.
        """
        if not in_place:
            velocities = xp.array(velocities, dtype=float, copy=True)
        num_markers = int(velocities.shape[0])
        removed = xp.zeros(num_markers, dtype=bool)
        created: dict[str, list[NewMarkers]] = {}
        consumed: dict[str, list[NewMarkers]] = {}
        diagnostics = MCCDiagnostics()
        self._excited, self._deexcited, self._recombined = {}, {}, {}
        candidates = (
            xp.arange(num_markers)
            if indices is None
            else xp.asarray(indices, dtype=int)
        )
        if candidates.shape[0] == 0 or not self._processes.get(species):
            return MCCResult(velocities, removed, created, diagnostics)
        if any(process.boost != 1.0 for process in self._processes[species]):
            raise ValueError(
                "collide_now draws real collisions: it takes no boosted process"
            )
        if velocities.ndim != 2 or velocities.shape[1] != 3:
            raise ValueError(
                "Monte Carlo collisions need three velocity components per marker, "
                f"got shape {tuple(velocities.shape)}"
            )
        if bool(
            xp.any(
                self.attenuation(species, positions[candidates], velocities[candidates])
                <= 0.0
            )
        ):
            raise ValueError(f"a {species} marker has no collision where it is")
        diagnostics.candidates = int(candidates.shape[0])
        self._collide_candidates(
            species,
            positions,
            velocities,
            weights,
            candidates,
            None,
            0.0,
            removed,
            created,
            diagnostics,
            consumed,
        )
        return MCCResult(
            velocities,
            removed,
            created,
            diagnostics,
            consumed,
            excited=self._excited,
            deexcited=self._deexcited,
            recombined=self._recombined,
        )

    @property
    def processes(self) -> dict[str, tuple[CollisionProcess, ...]]:
        """Return the processes per incident species."""
        return dict(self._processes)

    @property
    def backgrounds(self) -> dict[str, NeutralBackground]:
        """Return the neutral backgrounds by name."""
        return dict(self._backgrounds)

    @property
    def score_names(self) -> tuple[str, ...]:
        """Return the watched processes, the rows of the score values."""
        return self._score_names

    @property
    def sampling(self) -> str:
        """Return how the candidates and their process are drawn (`SAMPLING`)."""
        return "stratified" if self._stratified else "random"

    @property
    def species_masses(self) -> dict[str, float]:
        """Return the mass in kg of every species, by name."""
        return dict(self._masses)

    @property
    def rng(self) -> Any:
        """Return the random generator of the operator."""
        return self._rng

    @property
    def generators(self) -> list[Any]:
        """Return every generator the operator draws from, to save and restore a run.

        The second is a NumPy one that draws the candidates and the seeds of the
        compiled kernel on the host for markers on a GPU.
        """
        return [self._rng, self._candidate_rng]


#: The kinematics (`KINDS` of ``mcc_collide_numpy.py``) of the kinds of processes that are
#: not named after it, but for ionization.
_KERNEL_KINDS = {
    "elastic": "scatter",
    "excitation": "scatter",
    "superelastic": "scatter",
    "dissociation": "scatter",
    "attachment": "transfer",
    "charge_transfer": "transfer",
    "dissociative_attachment": "transfer",
    "recombination": "transfer",
    "stripping": "transfer",
    "three_body_recombination": "transfer",
}
#: The velocity of an event that each product takes, by role: 0 the neutral's, 1 and 2 those
#: of the products of the kernel (``mcc_collide_numpy.py``), 1 else the incident marker's.
_KERNEL_SLOTS: dict[str, dict[str, int]] = {
    "ionization": {"electron": 1, "ion": 0, "fragment": 0},
    "ion_ionization": {"ion": 2, "electron": 1, "fragment": 0},
    "beam_ionization": {"ion": 0, "electron": 1},
    "detachment": {"electron": 1},
    "dissociative_recombination": {"fragment": 1, "partner_fragment": 2},
    "backscatter": {"neutral": 1},
    "scatter": {"fragment": 0},
}
_TRANSFER_SLOTS: dict[str, dict[str, int]] = {
    "attachment": {"negative_ion": 0},
    "charge_transfer": {"ion": 0, "neutral": 1},
    "dissociative_attachment": {"negative_ion": 0, "fragment": 0},
    "recombination": {"neutral": 0},
    "stripping": {"projectile": 1, "electron": 1, "ion": 0},
    "three_body_recombination": {"neutral": 0},
}


class _EventRecord(NamedTuple):
    """What becomes of the events of one process, see `_KernelPlan`."""

    name: str
    boost: float
    removes: bool
    #: ``(field of the result, name)`` of the reports of its neutrals
    reports: tuple[tuple[str, str], ...]
    #: ``(species, velocity slot, weight factor, whether it names the parents)``
    products: tuple[tuple[str, int, float, bool], ...]

    @property
    def recorded(self) -> bool:
        """Whether the kernel writes down the events."""
        return self.removes or bool(self.reports or self.products)


@dataclass
class _KernelPlan:
    """The per-process arrays of `MonteCarloCollisions` for the ``mcc_collide`` kernel."""

    records: tuple[_EventRecord, ...]
    arguments: tuple[Any, ...]
    backgrounds: tuple[str, ...]
    #: the mass (kg) that the products of each process move with, per velocity of an event
    #: and per physical particle of the incident marker, shape ``(P, 3)``
    product_mass: np.ndarray
    _device_product_mass: Array | None = None
    _device_arguments: tuple[Any, ...] | None = None
    _host_arguments: tuple[Any, ...] | None = None

    @property
    def num_processes(self) -> int:
        """The number of processes."""
        return len(self.records)

    @property
    def mixes_events(self) -> bool:
        """Whether the recorded events may be of more than one kind."""
        recorded = [record for record in self.records if record.recorded]
        return len(recorded) > 1 or any(record.boost > 1.0 for record in recorded)

    def device_product_mass(self) -> Array:
        """`product_mass` on the device, copied once."""
        if self._device_product_mass is None:
            self._device_product_mass = xp.asarray(self.product_mass)
        return self._device_product_mass

    def device_arguments(self) -> tuple[Any, ...]:
        """The per-process arrays on the device, copied once (tables stay there)."""
        if self._device_arguments is None:
            self._device_arguments = tuple(
                a if xp.is_gpu(a) else xp.asarray(a) for a in self.arguments
            )
        return self._device_arguments

    def host_arguments(self) -> tuple[Any, ...]:
        """The per-process arrays on the host, for markers that are NumPy arrays."""
        if self._host_arguments is None:
            self._host_arguments = tuple(
                np.asarray(xp.to_numpy(a)) if xp.is_gpu(a) else a
                for a in self.arguments
            )
        return self._host_arguments

    @staticmethod
    def _covers(collisions: MonteCarloCollisions, process: CollisionProcess) -> bool:
        """Whether the kernel can collide with ``process``."""
        return (
            type(process.cross_section) is CrossSection
            and process.name not in collisions._score_names
            and process.scattering in SCATTERING
            and (not process.is_ionization or process.energy_sharing in SHARING)
        )

    @staticmethod
    def _record(process: CollisionProcess, kind: str) -> _EventRecord:
        """What becomes of the events of ``process``, in the order of `_collide_process`."""
        reports = []
        if process.consumes_neutral:
            reports.append(("consumed", process.background))
        if process.is_recombination:
            reports.append(("recombined", process.background))
        elif process.upper_state is not None:
            reports.append(("excited", process.upper_state))
        elif process.kind == "superelastic":
            reports.append(("deexcited", process.background))
        slots = (
            _TRANSFER_SLOTS[process.kind] if kind == "transfer" else _KERNEL_SLOTS[kind]
        )
        products = []
        for role, slot in slots.items():
            if role not in process.products:
                continue
            released = process.kind == "stripping" and role == "electron"
            factor = float(process.charge_change) if released else 1.0
            products.append((process.products[role], slot, factor, not released))
        return _EventRecord(
            process.name,
            float(process.boost),
            process.kind in _REMOVING_KINDS,
            tuple(reports),
            tuple(products),
        )

    @classmethod
    def build(
        cls, collisions: MonteCarloCollisions, species: str
    ) -> _KernelPlan | None:
        """The plan of ``species``, or None where the kernel does not apply."""
        processes = collisions._processes.get(species, ())
        if not processes or not all(cls._covers(collisions, p) for p in processes):
            return None
        third_bodies = [p.third_body for p in processes if p.third_body is not None]
        backgrounds = list(
            dict.fromkeys([*(p.background for p in processes), *third_bodies])
        )
        gases = collisions._backgrounds
        kinds, records, densities, losses, masses, energies, sigmas = (
            [] for _ in range(7)
        )
        for process in processes:
            kind = _KERNEL_KINDS.get(process.kind, process.kind)
            loss = process.loss
            density = process.boost * gases[process.background].density
            if process.third_body is not None:
                density *= gases[process.third_body].density
            products = (0.0, 0.0)
            if process.is_ionization:
                own = process.products["electron"] == species
                kind = "ionization" if own else "ion_ionization"
            if "electron" in process.products:
                products = (collisions._masses[process.products["electron"]], 0.0)
            if kind == "dissociative_recombination":
                products = collisions._fragment_masses(species, process)
                loss = -process.energy_release
                if products is None:  # no fragment is tracked
                    kind, products = "transfer", (0.0, 0.0)
            kinds.append(KINDS[kind])
            named = "dissociative_recombination"
            records.append(
                cls._record(process, named if process.kind == named else kind)
            )
            densities.append(density)
            losses.append(loss * ELEMENTARY_CHARGE)
            masses.append(products)
            table = process.cross_section
            energies.append(table.energy)
            sigmas.append(table.sigma)
        # Keep the tables where they live: a device table is concatenated on the
        # device (no copy to the host to build the plan, and none back).
        modules = {xp.get_array_module(energy) for energy in energies}
        module: Any = next(iter(modules)) if len(modules) == 1 else None
        if module is None:
            energies = [np.asarray(xp.to_numpy(e), dtype=float) for e in energies]
            sigmas = [np.asarray(xp.to_numpy(s), dtype=float) for s in sigmas]
            module = np
        else:
            energies = [module.asarray(e, dtype=float) for e in energies]
            sigmas = [module.asarray(s, dtype=float) for s in sigmas]
        lengths = np.array([energy.shape[0] for energy in energies], dtype=np.int64)
        index_of = {name: index for index, name in enumerate(backgrounds)}
        gas = [gases[name] for name in backgrounds]

        def integers(values: Iterable[int]) -> np.ndarray:
            return np.array(list(values), dtype=np.int64)

        arguments = (
            np.array([g.mass for g in gas], dtype=float),
            np.array([g.thermal_speed for g in gas], dtype=float),
            np.array(
                [np.broadcast_to(np.asarray(g.drift, dtype=float), 3) for g in gas]
            ).reshape(len(gas), 3),
            integers(kinds),
            integers(SCATTERING[p.scattering] for p in processes),
            integers(index_of[p.background] for p in processes),
            integers(index_of.get(p.third_body or "", -1) for p in processes),
            np.array(densities, dtype=float),
            np.array([p.boost for p in processes], dtype=float),
            integers(record.recorded for record in records),
            integers(record.removes for record in records),
            np.array([collisions._energy_mass(species, p) for p in processes]),
            np.array(losses, dtype=float),
            np.array([p.cross_section.threshold for p in processes], dtype=float),
            integers(SHARING.get(p.energy_sharing, 0) for p in processes),
            np.array(
                [float(p.sharing_energy or 0.0) * ELEMENTARY_CHARGE for p in processes]
            ),
            np.array(masses, dtype=float).reshape(len(processes), 2),
            np.cumsum(lengths) - lengths,
            lengths,
            module.concatenate(energies),
            module.concatenate(sigmas),
        )
        moving = np.zeros((len(records), 3))
        for row, record in zip(moving, records, strict=True):
            for product, slot, factor, _ in record.products:
                row[slot] += collisions._masses[product] * (factor / record.boost)
        return cls(tuple(records), arguments, tuple(backgrounds), moving)
