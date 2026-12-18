"""Rate equations of vibrational populations: e-V, V-T, V-V, wall and loss.

The populations ``n_v`` of a vibrational ladder (by default H2(X), v = 0..14)
change by

- first-order transitions ``v -> u`` with a frequency ``nu_uv`` (s^-1): electron
  impact (e-V) with the electron density times a rate coefficient, vibration-
  translation exchange (V-T) with a collision partner, de-excitation on the wall;
- vibration-vibration exchange (V-V), ``H2(v) + H2(w) -> H2(v-1) + H2(w+1)``,
  bilinear in the populations;
- a removal frequency per level (dissociation, ionization, pumping) and a
  source per level (feed gas, recombination on the wall).

The inverses that the code builds itself (V-T and V-V at the gas temperature,
e-V at a Maxwellian electron temperature) follow from detailed balance with the
level energies, so a ladder without other processes relaxes to the Boltzmann
populations of that temperature. The rate data are inputs: the module ships
none. `landau_teller_rates` and `ssh_rates` scale one measured rate to every
level; they are scaling laws, not data.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import cunumpy as xp
import numpy as np
from methodcard import method
from plasma_params.units import to_unit

from plasmacoll.constants import ATOMIC_MASS, ELECTRON_MASS, ELEMENTARY_CHARGE
from plasmacoll.cross_sections import CrossSection
from plasmacoll.rates import rate_coefficient
from plasmacoll.vibrational import H2_GROUND_STATE_VIBRATIONAL_ENERGY_EV

__all__ = [
    "H2_MASS",
    "VibrationalKinetics",
    "eedf_electron_rates",
    "landau_teller_rates",
    "maxwellian_electron_rates",
    "ssh_rates",
]

#: The mass of H2 in kg.
H2_MASS = 2.01588 * ATOMIC_MASS

Transitions = Mapping[tuple[int, int], float]

#: populations (m^-3) below this count as converged in any case
_ABSOLUTE = 1.0e-200


def _host(values: Any) -> np.ndarray:
    """Return NumPy or CuPy ``values`` as a float array on the host."""
    host = np.asarray(xp.to_numpy(xp.asarray(values, dtype=float)), dtype=float)
    if not np.all(np.isfinite(host)):
        raise ValueError("the values must be finite (no NaN or inf)")
    return host


def _finite(value: float, name: str) -> float:
    """Return ``value`` as a float, refusing NaN and inf."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def _converged(step: np.ndarray, n: np.ndarray, rtol: float) -> bool:
    """Whether every component of a Newton step is within ``rtol`` of its own value.

    Per component, not against the total: the sparse levels of a ladder lie many
    orders below it.
    """
    return bool(np.all(np.abs(step) <= rtol * np.abs(n) + _ABSOLUTE))


def _solve(matrix: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Solve a Newton system, naming the cause of a singular one."""
    try:
        return np.linalg.solve(matrix, right)
    except np.linalg.LinAlgError:
        raise ValueError(
            "the rate equations are singular: some levels are connected to no "
            "other by any process (or, with a source, nothing removes molecules)"
        ) from None


def _check_level(level: Any, num_levels: int) -> None:
    if isinstance(level, (bool, np.bool_)) or not isinstance(level, (int, np.integer)):
        raise ValueError(f"level {level!r} is not an integer")
    if not 0 <= level < num_levels:
        raise ValueError(f"level {level} is not in 0..{num_levels - 1}")


def maxwellian_electron_rates(
    cross_sections: Mapping[tuple[int, int], CrossSection],
    temperature: float,
) -> dict[tuple[int, int], float]:
    """Return the e-V rate coefficients (m^3/s) of a Maxwellian at ``temperature`` (eV).

    ``cross_sections`` maps ``(lower, upper)`` levels to the excitation cross
    section. The inverses are not included: pass the same temperature as
    ``balance_temperature`` to `VibrationalKinetics.add_electron_impact`.
    """
    temperature = _finite(to_unit(temperature, "eV", "temperature"), "temperature")
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")
    return {
        key: float(rate_coefficient(sigma, temperature, ELECTRON_MASS))
        for key, sigma in cross_sections.items()
    }


def eedf_electron_rates(
    solution: Any, names: Mapping[tuple[int, int], str]
) -> dict[tuple[int, int], float]:
    """Return the e-V rate coefficients (m^3/s) of a `BoltzmannSolution`.

    ``names`` maps ``(lower, upper)`` to a process name of the solution. Its
    superelastic inverse ``"name (superelastic)"``, when the solution has it,
    becomes the rate of ``(upper, lower)``: the EEDF is not a Maxwellian, so the
    inverse is the solution's own and not a detailed-balance one.
    """
    rates: dict[tuple[int, int], float] = {}
    for (lower, upper), name in names.items():
        if name not in solution.rate_coefficients:
            raise KeyError(
                f"the solution has no process {name!r}; it has "
                f"{sorted(solution.rate_coefficients)}"
            )
        rates[lower, upper] = float(solution.rate_coefficients[name])
        inverse = f"{name} (superelastic)"
        if inverse in solution.rate_coefficients:
            rates[upper, lower] = float(solution.rate_coefficients[inverse])
    return rates


def landau_teller_rates(
    k10: float, num_levels: int = 15, anharmonicity: float = 0.0
) -> np.ndarray:
    """Return V-T rate coefficients ``k_{v -> v-1}`` (m^3/s) scaled from ``k_{1 -> 0}``.

    ``k_{v -> v-1} = v k10 exp(anharmonicity (v - 1))``: the Landau-Teller scaling
    of a harmonic oscillator, with an exponential correction for the
    anharmonicity (a fitted parameter). A scaling law, not data. The entry of
    ``v = 0`` is zero.
    """
    if k10 < 0.0:
        raise ValueError("k10 must be >= 0")
    v = np.arange(num_levels, dtype=float)
    return k10 * v * np.exp(anharmonicity * np.maximum(v - 1.0, 0.0))


def ssh_rates(
    k10_01: float, num_levels: int = 15, anharmonicity: float = 0.0
) -> np.ndarray:
    """Return V-V rate coefficients ``k[v, w]`` of ``(v, w) -> (v-1, w+1)`` in m^3/s.

    ``k[v, w] = v (w + 1) k10_01 exp(-anharmonicity |v - 1 - w|)``: the SSH
    scaling of a harmonic oscillator from ``k_{1,0 -> 0,1}``, with an exponential
    factor for the energy defect of an anharmonic one (a fitted parameter). A
    scaling law, not data. Rows ``v = 0`` and columns ``w = num_levels - 1`` are
    zero. The table holds both directions of every exchange; `add_vv` takes those
    with ``v - 1 >= w`` and builds their inverses by detailed balance.
    """
    if k10_01 < 0.0:
        raise ValueError("k10_01 must be >= 0")
    v = np.arange(num_levels, dtype=float)[:, None]
    w = np.arange(num_levels, dtype=float)[None, :]
    rates = k10_01 * v * (w + 1.0) * np.exp(-anharmonicity * np.abs(v - 1.0 - w))
    rates[:, -1] = 0.0
    return rates


@method(
    equations={
        "rates": r"\frac{dn_v}{dt} = \sum_u (\nu_{vu} n_u - \nu_{uv} n_v) - \nu^\mathrm{loss}_v n_v + S_v + \sum_{w} (R_{v+1,w-1} - R_{v,w} - R_{w,v} + R_{w+1,v-1})",
        "vv": r"R_{v,w} = k_{v,w} n_v n_w - k'_{v,w} n_{v-1} n_{w+1}, \quad k'_{v,w} = k_{v,w} e^{-(E_v - E_{v-1} - E_{w+1} + E_w)/T_g}",
        "balance": r"k_{u \to v} = k_{v \to u}\, e^{-(E_u - E_v)/T}",
        "wall": r"\nu^\mathrm{wall}_v = \gamma_v \frac{\bar c}{4} \frac{A}{V}, \quad \bar c = \sqrt{8 T_g / (\pi m)}",
        "steady": r"J \delta n = -F(n), \quad \textstyle\sum_v n_v = N \text{ replacing the row of the most populated level when there is neither loss nor source}; \text{backward Euler with a growing } \Delta t \text{ first where a Newton step turns a population negative}",
        "transient": r"n^{k+1} - n^k = \Delta t\, F(n^{k+1}) \text{ (backward Euler, Newton per step)}",
    },
    assumptions=(
        r"the rates are inputs; the inverses the code builds are detailed-balance ones with equal statistical weights of the levels",
        r"the V-V rates $k_{v,w}$ summed over ordered pairs $(v, w)$",
        r"wall de-excitation in the free-molecule limit (no diffusion time)",
        r"backward Euler is first order in time and L-stable, for the stiff ladder",
    ),
    references=(
        "Capitelli, Celiberto, Longo, Celiberto and Laricchiuta, Plasma Sources Sci. Technol. 9, 106 (2000)",
        "Gorse, Capitelli, Bacal, Bretagne and Lagana, Chem. Phys. 117, 177 (1987)",
    ),
    components=("plasmacoll.rates.rate_coefficient",),
)
class VibrationalKinetics:
    """The rate equations of a vibrational ladder.

    Build it level by level with the ``add_*`` methods (each returns the
    instance), then solve for the steady populations or integrate in time.
    Densities in m^-3, rate coefficients in m^3/s, frequencies in s^-1,
    temperatures in eV; the scalars also take astropy Quantities or strings
    (``"300 K"``, ``"1e17 cm^-3"``). The ladder is small, so it is solved on the
    host: NumPy or CuPy arrays in, NumPy arrays out.

    Args:
        gas_temperature: ``kT`` of the gas in eV: the temperature of the V-T and
            V-V inverses and of the molecules' speed on the wall.
        energies: The level energies in eV, ``v = 0, 1, ...``; H2(X) by default.
        mass: The molecule's mass in kg, for the wall flux.
    """

    def __init__(
        self,
        gas_temperature: float,
        energies: Sequence[float] = H2_GROUND_STATE_VIBRATIONAL_ENERGY_EV,
        mass: float = H2_MASS,
    ) -> None:
        """Start a ladder without any process."""
        gas_temperature = _finite(
            to_unit(gas_temperature, "eV", "gas_temperature"), "gas_temperature"
        )
        mass = _finite(to_unit(mass, "kg", "mass"), "mass")
        if gas_temperature <= 0.0:
            raise ValueError("gas_temperature must be > 0")
        levels = _host(to_unit(energies, "eV", "energies"))
        if levels.ndim != 1 or levels.size < 2 or np.any(np.diff(levels) <= 0.0):
            raise ValueError("energies must be at least two increasing levels")
        if mass <= 0.0:
            raise ValueError("mass must be > 0")
        self.gas_temperature = float(gas_temperature)
        self.energies = levels
        self.mass = float(mass)
        size = levels.size
        # frequencies[u, v]: v -> u in s^-1
        self.frequencies = np.zeros((size, size))
        self.losses = np.zeros(size)
        self.sources = np.zeros(size)
        # vv[v, w]: (v, w) -> (v - 1, w + 1) in m^3/s, and its inverse
        self.vv = np.zeros((size, size))
        self.vv_inverse = np.zeros((size, size))

    @property
    def num_levels(self) -> int:
        """Return the number of levels."""
        return self.energies.size

    def boltzmann(self, temperature: float, total: float = 1.0) -> np.ndarray:
        """Return the Boltzmann populations at ``temperature`` (eV) summing to ``total``."""
        temperature = _finite(to_unit(temperature, "eV", "temperature"), "temperature")
        total = _finite(to_unit(total, "m^-3", "total"), "total")
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0")
        weights = np.exp(-(self.energies - self.energies[0]) / temperature)
        return total * weights / weights.sum()

    def add_transitions(
        self,
        rates: Transitions,
        density: float = 1.0,
        balance_temperature: float | None = None,
    ) -> VibrationalKinetics:
        """Add first-order transitions ``(v, u): k`` of frequency ``density k``.

        With ``balance_temperature`` every transition also gets its inverse
        ``k_{u -> v} = k exp(-(E_v - E_u)/T)``.
        """
        density = _finite(to_unit(density, "m^-3", "density"), "density")
        if balance_temperature is not None:
            balance_temperature = _finite(
                to_unit(balance_temperature, "eV", "balance_temperature"),
                "balance_temperature",
            )
        if density < 0.0:
            raise ValueError("density must be >= 0")
        if balance_temperature is not None and balance_temperature <= 0.0:
            raise ValueError("balance_temperature must be > 0")
        checked = []
        # check every entry before adding any, so that a refused call changes nothing
        for (start, end), rate in rates.items():
            _check_level(start, self.num_levels)
            _check_level(end, self.num_levels)
            if start == end:
                raise ValueError(
                    f"transition {start} -> {end} does not change the level"
                )
            rate = _finite(rate, f"the rate of {start} -> {end}")
            if rate < 0.0:
                raise ValueError(f"the rate of {start} -> {end} is negative")
            checked.append((int(start), int(end), rate))
        for start, end, rate in checked:
            self.frequencies[end, start] += density * rate
            if balance_temperature is not None:
                gap = self.energies[start] - self.energies[end]
                self.frequencies[start, end] += (
                    density * rate * math.exp(-gap / balance_temperature)
                )
        return self

    def add_electron_impact(
        self,
        rates: Transitions,
        electron_density: float,
        balance_temperature: float | None = None,
    ) -> VibrationalKinetics:
        """Add e-V transitions ``(v, u): k`` with the electron density.

        From `maxwellian_electron_rates` pass its temperature as
        ``balance_temperature`` for the inverses; from `eedf_electron_rates`
        the inverses are among the rates and ``balance_temperature`` is None.
        """
        return self.add_transitions(rates, electron_density, balance_temperature)

    def add_vt(
        self, rates: Sequence[float], partner_density: float
    ) -> VibrationalKinetics:
        """Add V-T relaxation ``v -> v-1`` with ``rates[v]`` (m^3/s) on a partner.

        ``rates`` has one entry per level, the one of ``v = 0`` unused (as from
        `landau_teller_rates`). The excitations ``v-1 -> v`` follow from detailed
        balance at the gas temperature. Call it once per partner (H2, H).
        """
        values = _host(rates)
        if values.shape != (self.num_levels,):
            raise ValueError(
                f"rates must have {self.num_levels} entries, one per level"
            )
        return self.add_transitions(
            {(v, v - 1): float(values[v]) for v in range(1, self.num_levels)},
            partner_density,
            self.gas_temperature,
        )

    def add_vv(self, rates: np.ndarray) -> VibrationalKinetics:
        """Add V-V exchange ``(v, w) -> (v-1, w+1)`` with ``rates[v, w]`` (m^3/s).

        The exchange ``(v, w) -> (v-1, w+1)`` and its mirror ``(w+1, v-1) -> (w, v)``
        are one process, run forwards and backwards. The entries with
        ``v - 1 >= w`` (the quantum moves down the ladder or across a resonance) are
        the forward rates; the inverses follow from detailed balance at the gas
        temperature and the other entries, those of a full table as from
        `ssh_rates`, are not used.
        """
        values = _host(rates)
        size = self.num_levels
        if values.shape != (size, size):
            raise ValueError(f"rates must be a {size} x {size} matrix")
        if np.any(values < 0.0):
            raise ValueError("the V-V rates must be >= 0")
        values = values.copy()
        values[0, :] = 0.0
        values[:, -1] = 0.0
        # the mirror entries (v - 1 < w) are the inverses built below
        v, w = np.indices((size, size))
        values[v - 1 < w] = 0.0
        e = self.energies
        gap = np.zeros((size, size))
        gap[1:, :-1] = (e[1:] - e[:-1])[:, None] - (e[1:] - e[:-1])[None, :]
        self.vv += values
        self.vv_inverse += values * np.exp(-gap / self.gas_temperature)
        return self

    def add_wall(
        self,
        probability: float | Sequence[float],
        area_per_volume: float,
        to_ground: bool = False,
    ) -> VibrationalKinetics:
        """Add de-excitation on the wall, to ``v - 1`` or with ``to_ground`` to ``v = 0``.

        ``probability`` is per wall collision, one value or one per level (the
        one of ``v = 0`` unused); ``area_per_volume`` is ``A/V`` in m^-1.
        """
        gamma = np.broadcast_to(_host(probability), (self.num_levels,))
        area_per_volume = _finite(
            to_unit(area_per_volume, "m^-1", "area_per_volume"), "area_per_volume"
        )
        if np.any((gamma < 0.0) | (gamma > 1.0)):
            raise ValueError("probability must be in [0, 1]")
        if area_per_volume < 0.0:
            raise ValueError("area_per_volume must be >= 0")
        speed = math.sqrt(
            8.0 * self.gas_temperature * ELEMENTARY_CHARGE / (math.pi * self.mass)
        )
        frequency = gamma * speed / 4.0 * area_per_volume
        return self.add_transitions(
            {
                (v, 0 if to_ground else v - 1): float(frequency[v])
                for v in range(1, self.num_levels)
            }
        )

    def add_loss(self, frequencies: float | Sequence[float]) -> VibrationalKinetics:
        """Add a removal frequency (s^-1) per level: dissociation, ionization, pumping."""
        values = np.broadcast_to(
            _host(to_unit(frequencies, "s^-1", "frequencies")), (self.num_levels,)
        )
        if np.any(values < 0.0):
            raise ValueError("the loss frequencies must be >= 0")
        self.losses = self.losses + values
        return self

    def add_source(self, rates: float | Sequence[float]) -> VibrationalKinetics:
        """Add a source (m^-3 s^-1) per level, e.g. the feed gas into ``v = 0``."""
        values = np.broadcast_to(
            _host(to_unit(rates, "m^-3 s^-1", "rates")), (self.num_levels,)
        )
        if np.any(values < 0.0):
            raise ValueError("the sources must be >= 0")
        self.sources = self.sources + values
        return self

    def _linear(self) -> np.ndarray:
        """Return the matrix of the first-order transitions and the losses."""
        matrix = self.frequencies.copy()
        matrix[np.diag_indices_from(matrix)] = 0.0
        matrix[np.diag_indices_from(matrix)] = -matrix.sum(axis=0) - self.losses
        return matrix

    def _vv_terms(self, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the V-V rate of change and its Jacobian."""
        size = self.num_levels
        change = np.zeros(size)
        jacobian = np.zeros((size, size))
        v, w = np.nonzero(self.vv)
        if v.size == 0:
            return change, jacobian
        forward, inverse = self.vv[v, w], self.vv_inverse[v, w]
        net = forward * n[v] * n[w] - inverse * n[v - 1] * n[w + 1]
        # d net / d n at the four levels of each exchange
        derivatives = (
            (v, forward * n[w]),
            (w, forward * n[v]),
            (v - 1, -inverse * n[w + 1]),
            (w + 1, -inverse * n[v - 1]),
        )
        for target, sign in ((v, -1.0), (w, -1.0), (v - 1, 1.0), (w + 1, 1.0)):
            np.add.at(change, target, sign * net)
            for source, derivative in derivatives:
                np.add.at(jacobian, (target, source), sign * derivative)
        return change, jacobian

    def rate_of_change(self, populations: Sequence[float]) -> np.ndarray:
        """Return ``dn/dt`` in m^-3 s^-1 at ``populations`` (m^-3)."""
        n = _host(populations)
        return self._linear() @ n + self._vv_terms(n)[0] + self.sources

    def _residual(
        self, n: np.ndarray, linear: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        change, jacobian = self._vv_terms(n)
        return linear @ n + change + self.sources, linear + jacobian

    def _conserving(self) -> bool:
        return not (np.any(self.losses > 0.0) or np.any(self.sources > 0.0))

    def _implicit_step(
        self,
        n: np.ndarray,
        dt: float,
        linear: np.ndarray,
        rtol: float,
        max_iterations: int,
    ) -> np.ndarray | None:
        """Return the backward Euler step of ``dt`` from ``n``, None without convergence."""
        identity = np.eye(self.num_levels)
        guess = n.copy()
        for _ in range(max_iterations):
            change, jacobian = self._residual(guess, linear)
            step = _solve(identity - dt * jacobian, n + dt * change - guess)
            guess = guess + step
            if _converged(step, guess, rtol):
                return guess
        return None

    def _newton(
        self,
        n: np.ndarray,
        total: float | None,
        linear: np.ndarray,
        rtol: float,
        max_iterations: int,
    ) -> np.ndarray | None:
        """Return the steady state by Newton's method from ``n``, None if it fails.

        It fails when a step turns a population negative by more than ``rtol``
        of the total, or after ``max_iterations``.
        """
        for _ in range(max_iterations):
            residual, jacobian = self._residual(n, linear)
            if total is not None:
                # replace the balance of the most populated level, whose rounding
                # error the sum shares, not that of a sparse one it would swamp
                row = int(np.argmax(n))
                residual[row] = n.sum() - total
                jacobian[row, :] = 1.0
            step = _solve(jacobian, -residual)
            scale = max(n.sum(), np.finfo(float).tiny)
            if np.any(n + step < -rtol * scale):
                return None
            n = np.maximum(n + step, 0.0)
            if _converged(step, n, rtol):
                return n
        return None

    def steady_state(
        self,
        total_density: float | None = None,
        initial: Sequence[float] | None = None,
        rtol: float = 1.0e-12,
        max_iterations: int = 100,
    ) -> np.ndarray:
        """Return the steady populations (m^-3).

        Newton's method from ``initial``, the Boltzmann populations at the gas
        temperature by default. Where a Newton step overshoots below zero, it
        steps in time first (backward Euler with a growing step, which keeps
        the populations positive) and then takes Newton's method again.
        Without losses or sources the total is not set by the equations:
        ``total_density`` then replaces one of them, and ``initial`` is scaled
        to it.
        """
        conserving = self._conserving()
        if total_density is not None:
            total_density = _finite(
                to_unit(total_density, "m^-3", "total_density"), "total_density"
            )
        if conserving and total_density is None:
            raise ValueError("without losses and sources, total_density is needed")
        if not conserving and total_density is not None:
            raise ValueError(
                "with losses or sources the steady total follows from them: "
                "give no total_density"
            )
        if total_density is not None and total_density <= 0.0:
            raise ValueError("total_density must be > 0")
        if initial is not None:
            n = _host(initial).copy()
            if n.shape != (self.num_levels,) or np.any(n < 0.0):
                raise ValueError(
                    f"initial must have {self.num_levels} entries, none negative"
                )
        else:
            n = self.boltzmann(self.gas_temperature, total_density or 1.0)
        total = total_density if conserving else None
        if total is not None:
            if n.sum() <= 0.0:
                raise ValueError("initial must not be all zero")
            n = n * (total / n.sum())
        linear = self._linear()
        steady = self._newton(n, total, linear, rtol, max_iterations)
        if steady is not None:
            return steady
        # pseudo-transient continuation, from the fastest time scale on
        fastest = max(float(np.max(-np.diag(linear))), np.finfo(float).tiny)
        dt = 1.0e-3 / fastest
        for _ in range(max_iterations * 10):
            following = self._implicit_step(n, dt, linear, rtol, max_iterations)
            if following is None:
                dt /= 10.0
                continue
            n = np.maximum(following, 0.0)
            dt *= 4.0
            steady = self._newton(n, total, linear, rtol, max_iterations)
            if steady is not None:
                return steady
        raise RuntimeError(f"no steady state after {max_iterations} Newton iterations")

    def evolve(
        self,
        initial: Sequence[float],
        times: Sequence[float],
        rtol: float = 1.0e-12,
        max_iterations: int = 50,
    ) -> np.ndarray:
        """Return the populations (m^-3) at ``times`` (s), one row per time.

        Backward Euler between consecutive times, which start at 0 and
        increase, each step solved by Newton's method. Use logarithmically
        spaced times for a ladder whose rates span many orders.
        """
        t = _host(to_unit(times, "s", "times")).reshape(-1)
        if t.size == 0 or np.any(np.diff(np.concatenate([[0.0], t])) < 0.0):
            raise ValueError("times must be a non-empty increasing sequence from 0")
        n = _host(initial).copy()
        if n.shape != (self.num_levels,) or np.any(n < 0.0):
            raise ValueError(
                f"initial must have {self.num_levels} entries, none negative"
            )
        linear = self._linear()
        result = np.empty((t.size, self.num_levels))
        previous_time = 0.0
        for index, time in enumerate(t):
            following = self._implicit_step(
                n, time - previous_time, linear, rtol, max_iterations
            )
            if following is None:
                raise RuntimeError(f"no convergence in the step to t = {time}")
            n = result[index] = following
            previous_time = time
        return result
