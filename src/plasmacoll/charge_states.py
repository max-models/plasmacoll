"""Charge states of a fast beam passing through gas and plasma targets.

A fast beam of negative ions, neutrals and positive ions (``"-"``, ``"0"``,
``"+"``) changes charge state on its targets: single stripping ``- -> 0``,
double stripping ``- -> +``, ionization of the neutrals ``0 -> +``, electron
capture ``+ -> 0`` and ``0 -> -``. At a fixed beam energy each cross section
is a constant, and the fractions ``F`` obey

    dF / dz = sum_t n_t(z) M_t F,

with ``n_t`` the density of target ``t`` (gas molecules, atoms, plasma
electrons, plasma ions) and ``M_t`` its transition matrix: ``sigma_ij`` from
state ``i`` to ``j`` adds to ``M[j, i]`` and subtracts from ``M[i, i]``. In
terms of the line densities ``pi_t = int n_t dz`` the solution over a step
where the targets' density ratios are constant is the matrix exponential of
``sum_t delta pi_t M_t``, which `charge_state_fractions` takes step by
step along the path.

`stripping_processes` turns the same cross sections into ``stripping``
processes of `plasmacoll.mcc.MonteCarloCollisions`, one species per
state, so that markers that change state one event at a time follow the
fractions on average.

The cross sections are inputs, as everywhere in plasmacoll: the beam stripping
data of hydrogen and deuterium on H2 are in `plasmacoll.beam_gas`; other gases
are in the ORNL "Redbook" (Barnett 1990) and IAEA/ALADDIN.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import scope_profiler as sp
from methodcard import Rule, method
from plasma_params.units import to_array, to_unit

from plasmacoll._profiling import PROFILE_TAGS
from plasmacoll.cross_sections import CrossSection
from plasmacoll.process import CollisionProcess

__all__ = ["ChargeStateTransitions", "charge_state_fractions", "stripping_processes"]

#: The charge states of a hydrogen (or deuterium) beam.
HYDROGEN_STATES = ("-", "0", "+")
#: The charge (in e) of the hydrogen states.
HYDROGEN_CHARGES = {"-": -1, "0": 0, "+": 1}


def _expm(matrix: np.ndarray) -> np.ndarray:
    """Return ``exp(matrix)`` by scaling and squaring of a Taylor series.

    For the small matrices here (3 x 3) a degree-18 series after scaling the
    norm below 1/2 is accurate to round-off, also for defective matrices
    (equal cross sections), where an eigen-decomposition is not.
    """
    norm = float(np.max(np.sum(np.abs(matrix), axis=0)))
    squarings = max(0, int(np.ceil(np.log2(norm / 0.5)))) if norm > 0.5 else 0
    scaled = matrix / 2.0**squarings
    term = np.eye(matrix.shape[0])
    result = term.copy()
    for k in range(1, 19):
        term = term @ scaled / k
        result = result + term
    for _ in range(squarings):
        result = result @ result
    return result


@method(
    equations={
        "matrix": r"(\mathsf M_t)_{ji} \mathrel{+}= \sigma^t_{i \to j}, \qquad (\mathsf M_t)_{ii} \mathrel{-}= \sigma^t_{i \to j}, \qquad \frac{d\mathbf F}{d\pi_t} = \mathsf M_t \mathbf F",
        "conservation": r"\sum_j (\mathsf M_t)_{ji} = 0 \ \Rightarrow\ \sum_i F_i = \text{const}",
    },
    assumptions=(
        r"constant cross sections at one beam energy, in m$^2$, per target $t$; the states `-`, `0`, `+` by default",
    ),
)
@dataclass(frozen=True)
class ChargeStateTransitions:
    """The charge-changing cross sections of a beam, per target.

    The cross sections take astropy Quantities, strings such as ``"1e-16
    cm2"`` or plain numbers in m^2.

    Attributes:
        cross_sections: ``{target: {(from_state, to_state): sigma}}`` in m^2.
        states: The charge states, in the order of the fractions.
    """

    cross_sections: Mapping[str, Mapping[tuple[str, str], float]]
    states: Sequence[str] = field(default=HYDROGEN_STATES)

    def __post_init__(self) -> None:
        """Convert and validate the states and the cross sections."""
        object.__setattr__(
            self,
            "cross_sections",
            {
                target: to_unit(dict(table), "m^2", f"cross_sections[{target!r}]")
                for target, table in self.cross_sections.items()
            },
        )
        states = tuple(self.states)
        if len(set(states)) != len(states) or len(states) < 2:
            raise ValueError("states must be at least two distinct names")
        for target, table in self.cross_sections.items():
            for (start, end), sigma in table.items():
                if start not in states or end not in states or start == end:
                    raise ValueError(
                        f"target {target!r}: no transition {start!r} -> {end!r} "
                        f"between the states {states}"
                    )
                if sigma < 0.0:
                    raise ValueError(f"target {target!r}: cross sections must be >= 0")
        object.__setattr__(self, "states", states)

    @property
    def targets(self) -> tuple[str, ...]:
        """The target names."""
        return tuple(self.cross_sections)

    def matrix(self, target: str) -> np.ndarray:
        """Return ``M_t`` in m^2: ``dF/dpi_t = M_t F`` on the target alone."""
        index = {state: k for k, state in enumerate(self.states)}
        matrix = np.zeros((len(self.states), len(self.states)))
        for (start, end), sigma in self.cross_sections[target].items():
            matrix[index[end], index[start]] += sigma
            matrix[index[start], index[start]] -= sigma
        return matrix

    @method(
        equations={
            "equilibrium": r"\Big(\sum_t w_t \mathsf M_t\Big)\mathbf F_\infty = \lambda_\mathrm{min}\mathbf F_\infty, \qquad |\lambda_\mathrm{min}| \text{ smallest}, \qquad \sum_i F_{\infty,i} = 1",
        },
        assumptions=(
            r"a thick target: $w_t$ the targets' shares of the line density (equal by default); the eigenvalue is zero up to round-off",
        ),
    )
    def equilibrium(self, weights: Mapping[str, float] | None = None) -> np.ndarray:
        """Return the fractions after a thick target (the null vector of ``M``).

        ``weights`` are the targets' shares of the line density (all equal if
        ``None``); only their ratios matter.
        """
        weights = weights or {t: 1.0 for t in self.targets}
        total = sum(w * self.matrix(t) for t, w in weights.items())
        values, vectors = np.linalg.eig(total)
        vector = np.real(vectors[:, np.argmin(np.abs(values))])
        return vector / vector.sum()


def _fractions_rules() -> dict:
    """The SymPy rules of `charge_state_fractions` (for the tests).

    Single stripping ``s1``, double stripping ``s2`` and the stripping of the
    neutrals ``s3`` on one target, no capture, a pure negative-ion beam at the start.
    """
    import sympy

    s1, s2, s3, pi = sympy.symbols("s1 s2 s3 line_density", positive=True)

    def fraction(state: int):
        def call(s1, s2, line_density, s3=3.0e-21):
            table = {("-", "0"): s1, ("-", "+"): s2, ("0", "+"): s3}
            transitions = ChargeStateTransitions({"gas": table})
            path = {"gas": [0.0, line_density]}
            return charge_state_fractions(transitions, path)[-1, state]

        return call

    ranges = {
        "s1": (1.0e-20, 2.0e-20),
        "s2": (1.0e-22, 1.0e-21),
        "s3": (2.0e-21, 5.0e-21),
        "line_density": (1.0e19, 1.0e21),
    }
    neutral = s1 / (s1 + s2 - s3) * (sympy.exp(-s3 * pi) - sympy.exp(-(s1 + s2) * pi))
    return {
        "negative": Rule(sympy.exp(-(s1 + s2) * pi), fraction(0), ranges),
        "neutral": Rule(neutral, fraction(1), ranges),
    }


@method(
    equations={
        "rate_equations": r"\frac{d\mathbf F}{dz} = \sum_t n_t(z)\,\mathsf M_t\,\mathbf F, \qquad \pi_t = \int n_t\,dz",
        "step": r"\mathbf F_k = \exp\Big(\sum_t \Delta\pi_{t,k}\,\mathsf M_t\Big)\,\mathbf F_{k-1}",
        "expm": r"e^{\mathsf A} = \Big(\sum_{j=0}^{18} \frac{(2^{-s}\mathsf A)^j}{j!}\Big)^{2^s}, \qquad s = \Big\lceil \log_2 \frac{\|\mathsf A\|_1}{0.5} \Big\rceil",
        "negative": r"F_- = e^{-(s_1 + s_2)\pi}",
        "neutral": r"F_0 = \frac{s_1}{s_1 + s_2 - s_3}\Big(e^{-s_3\pi} - e^{-(s_1 + s_2)\pi}\Big)",
    },
    assumptions=(
        r"exact where the targets' density ratios are constant over a step; the line densities non-decreasing and at the same points for every target",
        r"the matrix exponential accurate to round-off, also for defective matrices (equal cross sections)",
        r"the closed forms: one target, single and double stripping $s_1$, $s_2$, stripping of the neutrals $s_3$, no capture, $F_-(0) = 1$",
    ),
    components=("plasmacoll.charge_states.ChargeStateTransitions",),
    symbolic=lambda: _fractions_rules(),
)
@sp.profile("plasmacoll.charge_state_fractions", tags=PROFILE_TAGS)
def charge_state_fractions(
    transitions: ChargeStateTransitions,
    line_density: Mapping[str, Sequence[float] | np.ndarray],
    initial: Sequence[float] | Mapping[str, float] | None = None,
) -> np.ndarray:
    """Return the fractions of every state at every point of a path.

    Args:
        transitions: The cross sections.
        line_density: ``{target: pi_t}``, the line density in m^-2 of each
            target accumulated from the start of the path, at the same points
            for every target (non-decreasing, starting at the first point);
            arrays or astropy Quantities.
            Targets missing from ``transitions`` are refused; targets of
            ``transitions`` missing here contribute nothing.
        initial: The fractions at the start, by state name or in the order of
            ``transitions.states``; all in the first state by default (a pure
            negative-ion beam).

    Returns:
        ``(points, states)`` fractions; each row sums to the initial sum.
    """
    if not line_density:
        raise ValueError("line_density needs at least one target")
    unknown = set(line_density) - set(transitions.targets)
    if unknown:
        raise ValueError(f"no cross sections for the target(s) {sorted(unknown)}")
    columns = {
        t: np.asarray(to_array(v, "m^-2", f"line_density[{t!r}]"), dtype=float)
        for t, v in line_density.items()
    }
    lengths = {c.shape for c in columns.values()}
    if len(lengths) != 1 or len(next(iter(lengths))) != 1:
        raise ValueError("every target needs a 1D line density at the same points")
    for target, column in columns.items():
        if np.any(np.diff(column) < 0.0):
            raise ValueError(f"the line density of {target!r} must be non-decreasing")
    states = transitions.states
    if initial is None:
        start = np.zeros(len(states))
        start[0] = 1.0
    elif isinstance(initial, Mapping):
        start = np.array([float(initial.get(s, 0.0)) for s in states])
    else:
        start = np.asarray(initial, dtype=float)
    matrices = {t: transitions.matrix(t) for t in columns}
    num = next(iter(columns.values())).size
    fractions = np.empty((num, len(states)))
    fractions[0] = start
    for k in range(1, num):
        step = sum(
            ((columns[t][k] - columns[t][k - 1]) * matrices[t] for t in columns),
            np.zeros((len(states), len(states))),
        )
        fractions[k] = _expm(step) @ fractions[k - 1]
    return fractions


@method(
    equations={
        "frequency": r"\nu = n\,\sigma\,g \approx n\,\sigma\,v \quad (v \gg v_\mathrm{target})",
        "charge_change": r"q = Z_\mathrm{to} - Z_\mathrm{from}",
    },
    assumptions=(
        r"one `stripping` process per transition and target, constant cross section, looked up in the lab frame",
        r"electrons released for $q > 0$, a target ion left behind for $q < 0$ (capture), each if a species is given",
    ),
    components=("plasmacoll.process.CollisionProcess",),
)
def stripping_processes(
    transitions: ChargeStateTransitions,
    species: Mapping[str, str],
    backgrounds: Mapping[str, str] | None = None,
    *,
    charges: Mapping[str, int] | None = None,
    electron: str | None = None,
    ions: Mapping[str, str] | None = None,
) -> dict[str, list[CollisionProcess]]:
    """Return the ``stripping`` processes of every state, for the Monte Carlo collisions.

    Every transition ``(from, to)`` on a target becomes a process of the
    species of ``from`` on the target's background that moves the marker to
    the species of ``to``, with the constant cross section of ``transitions``
    looked up in the lab frame. The Monte Carlo collision frequency
    ``n sigma g`` is then that of the fractions, ``n sigma v``, wherever the
    beam is much faster than the target particles.

    Args:
        transitions: The cross sections.
        species: The species name of every state, e.g.
            ``{"-": "H-", "0": "H", "+": "H+"}``; states without a species are
            left out with their transitions.
        backgrounds: The background name of every target (the target name if
            missing).
        charges: The charge of every state in e (those of ``"-"``, ``"0"`` and
            ``"+"`` by default).
        electron: The species of the released electrons; not tracked if None.
        ions: ``{target: species}``, the ion a capture leaves behind; not
            tracked for targets missing here.

    Returns:
        ``{species: [processes]}``, named ``"<from>-><to>:<target>"``.

    Raises:
        ValueError: If a state has no charge or two states the same charge.
    """
    charges = dict(HYDROGEN_CHARGES if charges is None else charges)
    backgrounds = dict(backgrounds or {})
    ions = dict(ions or {})
    missing = set(transitions.states) - set(charges)
    if missing:
        raise ValueError(f"no charge given for the state(s) {sorted(missing)}")
    processes: dict[str, list[CollisionProcess]] = {}
    for target, table in transitions.cross_sections.items():
        for (start, end), sigma in table.items():
            if start not in species or end not in species or sigma <= 0.0:
                continue
            change = int(charges[end]) - int(charges[start])
            if change == 0:
                raise ValueError(f"the states {start!r} and {end!r} have one charge")
            products = {"projectile": species[end]}
            if change > 0 and electron is not None:
                products["electron"] = electron
            if change < 0 and target in ions:
                products["ion"] = ions[target]
            processes.setdefault(species[start], []).append(
                CollisionProcess(
                    "stripping",
                    backgrounds.get(target, target),
                    CrossSection.constant(sigma, label=f"{start} -> {end} on {target}"),
                    name=f"{start}->{end}:{target}",
                    energy_frame="lab",
                    products=products,
                    charge_change=change,
                )
            )
    return processes
