"""Deterministic Coulomb collisions: a metriplectic particle Landau operator, per cell.

The markers of a cell move in velocity space under the Landau operator discretised as a
metriplectic (metric) bracket (Carrillo et al. 2020, Hirvijoki 2021). Each species is
smoothed with a Gaussian of width ``eps``, ``f(v) = sum_q w_q psi(v - v_q)``, and has the
discrete entropy ``S = -sum_p w_p ln f(v_p)``; its score ``G_p = -(1 / w_p) dS/dv_p``
tends to ``grad ln f``. A marker ``p`` of species ``a`` colliding with species ``b``
moves as

    dv_p/dt = -(c_ab / (m_a V)) sum_q w_q Q(v_p - v_q) (G_p / m_a - G_q / m_b),

with the Landau tensor ``Q(u) = (|u|^2 I - u u^T) / (|u|^2 + delta^2)^(3/2)``, ``c_ab =
q_a^2 q_b^2 lnL / (8 pi eps0^2)`` and ``V`` the cell volume. ``Q u = 0`` keeps the energy,
the symmetry of a pair the momentum, and ``Q >= 0`` makes the entropy grow, in every cell
and for any marker weights. The softening ``delta`` (a tenth of the Gaussian width by
default) bounds the pull between markers close in velocity, which would otherwise stiffen
the implicit step; it changes the rates by less than 0.1 %. The pair sums are direct, O(N^2) per cell.

Three time steps (``scheme``):

- ``"discrete_gradient"`` (default): the implicit midpoint rule with the Gonzalez
  discrete gradient of the entropy, solved by fixed-point iteration: number, momentum
  and energy to the solver tolerance and an entropy that never decreases. Second order.
- ``"midpoint"``: the implicit midpoint rule with the entropy gradient at the midpoint:
  the same conservation, the entropy growth only to the truncation error.
- ``"explicit"``: one forward Euler step; momentum exact, energy to the time-step error.

The input is that of the binary collisions of `plasmacoll.coulomb`: the markers of each
species sorted by cell (`CellMarkers.from_sorted`), and the same Coulomb logarithm
options. When MPI ranks share cells (``reduce``), each rank collides its own markers
with the rate of the whole plasma, as the binary collisions do.

The kernels are ``plasmacoll.kernels.landau_density``, ``landau_score`` and
``landau_drift`` (Pyccel, NumPy and CUDA versions, one thread per marker).

Example:
    >>> import numpy as np
    >>> from plasmacoll.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
    >>> rng = np.random.default_rng(1)
    >>> velocities = rng.normal(scale=1e6, size=(3, 100))
    >>> keys = np.repeat(np.arange(4), 25)  # four cells, sorted
    >>> electrons = CellMarkers.from_sorted(
    ...     velocities, np.full(100, 1e14), keys, 4, ELECTRON_MASS, -ELEMENTARY_CHARGE)
    >>> evaluations = collide_intra(electrons, dt=1e-10, cell_volume=1e-6, coulomb_log=10.0)

References:
    J. A. Carrillo, J. Hu, L. Wang and J. Wu, J. Comput. Phys. X 7, 100066 (2020).
    E. Hirvijoki, Phil. Trans. R. Soc. A 379, 20210056 (2021).
    M. Kraus and E. Hirvijoki, Phys. Plasmas 24, 102311 (2017).
    O. Gonzalez, J. Nonlinear Sci. 6, 449 (1996).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from methodcard import ConvergenceProblem, method

from plasmacoll._profiling import PROFILE_TAGS
from plasmacoll._types import Array
from plasmacoll.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, VACUUM_PERMITTIVITY
from plasmacoll.coulomb import CellMarkers, _cell_log, _rank_scale, _run
from plasmacoll.kernels.landau_density import kernel as _density_kernel
from plasmacoll.kernels.landau_drift import kernel as _drift_kernel
from plasmacoll.kernels.landau_score import kernel as _score_kernel

__all__ = [
    "SCHEMES",
    "SOFTENING",
    "bandwidth",
    "collide_inter",
    "collide_intra",
    "entropy",
    "landau_coefficient",
]

#: The time steps, the ``scheme`` argument.
SCHEMES = ("discrete_gradient", "midpoint", "explicit")

#: Changes (in Gaussian widths) below which a fixed-point iteration that stops
#: converging has reached the round-off of the velocities.
ROUND_OFF = 1e-9

#: The default softening length of the Landau tensor, in Gaussian widths: it bounds the
#: pull of a marker that comes close in velocity to another, which keeps the implicit
#: step from stiffening, and changes the rates by the fraction of pairs that close.
SOFTENING = 0.1

#: Silverman's factor of the Gaussian width in three dimensions, ``(4 / 5)^(1 / 7)``.
SILVERMAN = 0.8 ** (1.0 / 7.0)


def landau_coefficient(
    charge_a: float, charge_b: float, coulomb_log: Array | float
) -> Array | float:
    """Return ``c_ab = q_a^2 q_b^2 lnL / (8 pi eps0^2)`` of the Landau operator (SI).

    Args:
        charge_a: Charge of species ``a`` in C.
        charge_b: Charge of species ``b`` in C.
        coulomb_log: The Coulomb logarithm (a number or one per cell).

    Returns:
        The coefficient, in kg^2 m^6 s^-4.
    """
    return (
        (charge_a * charge_b) ** 2
        * coulomb_log
        / (8.0 * np.pi * VACUUM_PERMITTIVITY**2)
    )


def bandwidth(
    cells: CellMarkers,
    width: float | None = None,
    temperature_floor: float = 0.01,
) -> Array:
    """Return the width ``eps`` (m/s) of the Gaussian of every cell.

    By default Silverman's rule on the markers of the cell on this rank: ``eps =
    (4/5)^(1/7) sigma N^(-1/7)``, ``sigma`` the thermal speed of one component
    (at least that of ``temperature_floor``) and ``N`` the number of markers.

    Args:
        cells: The markers of the species, sorted by cell.
        width: A fixed width in m/s for every cell instead of Silverman's rule.
        temperature_floor: The lowest temperature (eV) of ``sigma``.

    Returns:
        The width of every cell, ``(cells,)``.
    """
    num_cells = cells.num_cells
    if width is not None:
        return xp.full(num_cells, float(width))
    keys, weights, velocities = cells.keys, cells.weights, cells.velocities
    weight = xp.bincount(keys, weights=weights, minlength=num_cells)
    safe = xp.where(weight > 0.0, weight, 1.0)
    variance = xp.zeros(num_cells)
    for d in range(3):
        mean = xp.bincount(keys, weights=weights * velocities[d], minlength=num_cells)
        square = xp.bincount(
            keys, weights=weights * velocities[d] ** 2, minlength=num_cells
        )
        variance += (square - mean**2 / safe) / safe
    floor = temperature_floor * ELEMENTARY_CHARGE / cells.mass
    sigma = xp.sqrt(xp.maximum(variance / 3.0, floor))
    counts = xp.maximum(cells.cell_start[1:] - cells.cell_start[:-1], 1)
    return SILVERMAN * sigma * counts.astype(float) ** (-1.0 / 7.0)


def _density(cells: CellMarkers, velocities: Array, inv_two_eps2: Array) -> Array:
    """Return the regularised density of every marker at ``velocities``."""
    density = xp.empty(cells.weights.shape[0])
    _run(
        _density_kernel,
        [density],
        cells.keys,
        cells.cell_start,
        velocities,
        cells.weights,
        inv_two_eps2,
        density,
    )
    return density


def _score(
    cells: CellMarkers, velocities: Array, inv_two_eps2: Array, density: Array
) -> Array:
    """Return the score ``G`` of every marker at ``velocities``, ``(3, N)``."""
    score = xp.empty((3, cells.weights.shape[0]))
    _run(
        _score_kernel,
        [score],
        cells.keys,
        cells.cell_start,
        velocities,
        cells.weights,
        inv_two_eps2,
        density,
        score,
    )
    return score


def _drift(
    a: CellMarkers,
    b: CellMarkers,
    velocities_a: Array,
    velocities_b: Array,
    score_a: Array,
    score_b: Array,
    softening2: Array,
) -> Array:
    """Return ``sum_q w_q Q(v_p - v_q) (g_p - g_q)`` over the markers of ``b``, ``(3, N_a)``."""
    drift = xp.empty((3, a.weights.shape[0]))
    _run(
        _drift_kernel,
        [drift],
        a.keys,
        b.cell_start,
        velocities_a,
        velocities_b,
        b.weights,
        score_a,
        score_b,
        softening2,
        drift,
    )
    return drift


def _entropy(cells: CellMarkers, density: Array) -> Array:
    """Return ``-sum_p w_p ln f(v_p)`` of every cell."""
    return -xp.bincount(
        cells.keys,
        weights=cells.weights * xp.log(density),
        minlength=cells.num_cells,
    )


def entropy(
    cells: CellMarkers,
    width: float | Array | None = None,
    temperature_floor: float = 0.01,
) -> Array:
    """Return the discrete entropy ``-sum_p w_p ln f(v_p)`` of every cell.

    ``f`` is the unnormalised Gaussian sum of the cell, so the entropy is defined up to
    a constant per cell; its changes are what the collisions make grow.

    Args:
        cells: The markers of the species, sorted by cell.
        width: The Gaussian width in m/s, one for all cells or one per cell (as
            returned by `bandwidth`); Silverman's rule by default.
        temperature_floor: The lowest temperature (eV) of Silverman's rule.

    Returns:
        The entropy of every cell, ``(cells,)``.
    """
    eps = (
        bandwidth(cells, None, temperature_floor)
        if width is None
        else xp.asarray(width, dtype=float) * xp.ones(cells.num_cells)
    )
    inv = 0.5 / eps**2
    return _entropy(cells, _density(cells, cells.velocities, inv))


def _gonzalez(
    species: Sequence[CellMarkers],
    start: list[Array],
    end: list[Array],
    score: list[Array],
    start_density: list[Array],
    inv: list[Array],
) -> list[Array]:
    """Return the scores with Gonzalez's correction: a discrete gradient of the entropy.

    ``S(end) - S(start) = sum_p dS_p . (end_p - start_p)`` exactly in every cell, with
    ``dS_p = -w_p G_p``: the midpoint gradient plus ``lambda w_p (end_p - start_p)``,
    one ``lambda`` per cell. The entropy change is summed per marker as ``-w_p
    ln(f_end / f_start)`` and the correction is weighted like the entropy, so markers
    of very different weights do not amplify each other's round-off.
    """
    num_cells = species[0].num_cells
    excess = xp.zeros(num_cells)
    norm = xp.zeros(num_cells)
    steps = []
    for s, v0, v1, g, f0, a in zip(
        species, start, end, score, start_density, inv, strict=True
    ):
        delta = v1 - v0
        steps.append(delta)
        change = -s.weights * xp.log(_density(s, v1, a) / f0)
        change = change + s.weights * xp.sum(g * delta, axis=0)
        excess = excess + xp.bincount(s.keys, weights=change, minlength=num_cells)
        norm = norm + xp.bincount(
            s.keys,
            weights=s.weights * xp.sum(delta * delta, axis=0),
            minlength=num_cells,
        )
    lam = xp.where(norm > 0.0, excess / xp.where(norm > 0.0, norm, 1.0), 0.0)
    return [
        g - lam[s.keys] * delta
        for s, g, delta in zip(species, score, steps, strict=True)
    ]


def _collide(
    species: Sequence[CellMarkers],
    pairs: Sequence[tuple[int, int]],
    coef: Array,
    dt: float,
    scheme: str,
    widths: Sequence[Array],
    softening: float,
    tolerance: float,
    max_iterations: int,
) -> int:
    """Move the markers of ``species`` by one step of the collisions of ``pairs``.

    ``pairs`` lists ``(i, j)``: species ``i`` collides with the markers of ``j`` with
    the per-cell coefficient ``coef`` (``c_ij`` over the cell volume). Returns the
    number of evaluations of the bracket.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    inv = [0.5 / width**2 for width in widths]
    soft = {
        (i, j): (softening * xp.minimum(widths[i], widths[j])) ** 2 for i, j in pairs
    }
    start = [s.velocities.copy() for s in species]

    def scores(velocities: list[Array]) -> tuple[list[Array], list[Array]]:
        densities = [
            _density(s, v, a) for s, v, a in zip(species, velocities, inv, strict=True)
        ]
        return densities, [
            _score(s, v, a, f)
            for s, v, a, f in zip(species, velocities, inv, densities, strict=True)
        ]

    def step(velocities: list[Array], score: list[Array]) -> list[Array]:
        """Return the start velocities moved by ``dt`` at the rate of ``velocities``."""
        scaled = [g / s.mass for g, s in zip(score, species, strict=True)]
        moved = [v.copy() for v in start]
        for i, j in pairs:
            a = species[i]
            drift = _drift(
                a,
                species[j],
                velocities[i],
                velocities[j],
                scaled[i],
                scaled[j],
                soft[i, j],
            )
            moved[i] -= (dt / a.mass) * coef[a.keys] * drift
        return moved

    if scheme == "explicit":
        new = step(start, scores(start)[1])
        for s, v in zip(species, new, strict=True):
            s.velocities[...] = v
        return 1

    start_density, start_score = scores(start)
    scale = [width[s.keys] for width, s in zip(widths, species, strict=True)]
    current = step(start, start_score)
    evaluations = 1
    converged = False
    change = previous = float("inf")
    while evaluations < max_iterations and not converged:
        middle = [0.5 * (v0 + v1) for v0, v1 in zip(start, current, strict=True)]
        score = scores(middle)[1]
        if scheme == "discrete_gradient":
            score = _gonzalez(species, start, current, score, start_density, inv)
        new = step(middle, score)
        evaluations += 1
        change = max(
            (float(xp.max(xp.abs(n - c) / s)) if s.shape[0] else 0.0)
            for n, c, s in zip(new, current, scale, strict=True)
        )
        current = new
        # a change that stops falling below ROUND_OFF is the round-off floor
        converged = change <= tolerance or ROUND_OFF > change >= 0.5 * previous
        previous = change
    if not converged:
        warnings.warn(
            f"the Landau step did not converge in {max_iterations} iterations"
            f" (last change {change:.3g} of the Gaussian width); reduce dt",
            RuntimeWarning,
            stacklevel=4,
        )
    for s, v in zip(species, current, strict=True):
        s.velocities[...] = v
    return evaluations


def _cell_coef(
    a: CellMarkers,
    b: CellMarkers,
    cell_volume: float,
    coulomb_log: float | None,
    temperature_floor: float,
) -> Array:
    """Return ``c_ab / V`` of every cell, scaled to the weights of all ranks."""
    log = _cell_log(a, b, coulomb_log, cell_volume, temperature_floor)
    coef = landau_coefficient(a.charge, b.charge, log) / cell_volume * _rank_scale(a, b)
    return xp.asarray(coef, dtype=float) * xp.ones(a.num_cells)


def _width(cells: CellMarkers, width: float | None, temperature_floor: float) -> Array:
    """Return the Gaussian width of every cell, checking the velocities."""
    if cells.velocities.shape[0] != 3:
        raise ValueError("Landau collisions need three velocity components")
    return bandwidth(cells, width, temperature_floor)


def _relaxation_problem() -> ConvergenceProblem:
    """An anisotropic electron cell, against the same steps with dt / 64; on the CPU."""
    rng = np.random.default_rng(3)
    count = 64
    velocities = rng.normal(size=(3, count)) * np.array([[2.0e6], [1.0e6], [1.0e6]])
    keys = np.zeros(count, dtype=np.int64)
    end = 2.0e-9

    def run(dt: float) -> np.ndarray:
        with xp.use_backend("numpy"):
            cells = CellMarkers.from_sorted(
                np.array(velocities),
                np.full(count, 1.0e12),
                keys,
                1,
                ELECTRON_MASS,
                -ELEMENTARY_CHARGE,
            )
            for _ in range(round(end / dt)):
                collide_intra(cells, dt, 1.0e-6, coulomb_log=10.0, tolerance=1e-13)
            return np.asarray(cells.velocities)

    reference = run(end / 64)

    def error(dt: float) -> float:
        return float(np.max(np.abs(run(dt) - reference)))

    return ConvergenceProblem(error, steps=[end / 4, end / 8, end / 16])


@method(
    equations={
        "drift": r"\frac{d\mathbf{v}_p}{dt} = -\frac{c_{ab}}{m_a V}\sum_{q\in b} w_q\, \mathsf{Q}(\mathbf{v}_p - \mathbf{v}_q)\left(\frac{\mathbf{G}_p}{m_a} - \frac{\mathbf{G}_q}{m_b}\right), \qquad \mathsf{Q}(\mathbf{u}) = \frac{|\mathbf{u}|^2\mathsf{I} - \mathbf{u}\mathbf{u}^\top}{(|\mathbf{u}|^2 + \delta^2)^{3/2}}, \qquad c_{ab} = \frac{q_a^2 q_b^2\ln\Lambda}{8\pi\varepsilon_0^2}",
        "entropy": r"S = -\sum_p w_p \ln f_\epsilon(\mathbf{v}_p), \qquad f_\epsilon(\mathbf{v}) = \sum_q w_q\, e^{-|\mathbf{v} - \mathbf{v}_q|^2/2\epsilon^2}, \qquad \mathbf{G}_p = -\frac{1}{w_p}\frac{\partial S}{\partial \mathbf{v}_p}",
        "step": r"\mathbf{v}^{n+1} = \mathbf{v}^n + \Delta t\, \mathbf{F}\!\left(\tfrac{1}{2}(\mathbf{v}^n + \mathbf{v}^{n+1}), \bar{\mathbf{G}}\right), \qquad \bar{\mathbf{G}}\cdot(\mathbf{v}^{n+1} - \mathbf{v}^n) = -(S^{n+1} - S^n)",
    },
    order=2,
    assumptions=(
        r"the markers of a cell collide with each other only; the Landau operator, non-relativistic, the Coulomb logarithm fixed or from the NRL formulas per cell",
        r"the distribution smoothed with a Gaussian of width $\epsilon$ (Silverman's rule per cell by default) for the entropy only",
        r"number, momentum and energy kept to the fixed-point tolerance and $S^{n+1} \ge S^n$ with the Gonzalez discrete gradient, for any marker weights",
        r"the Landau tensor softened over $\delta = 0.1\,\epsilon$ by default, which keeps $\mathsf{Q}\mathbf{u} = 0$ and $\mathsf{Q} \succeq 0$",
        r"direct pair sums, $O(N^2)$ per cell",
    ),
    references=(
        "J. A. Carrillo, J. Hu, L. Wang and J. Wu, J. Comput. Phys. X 7, 100066 (2020)",
        "E. Hirvijoki, Phil. Trans. R. Soc. A 379, 20210056 (2021)",
        "O. Gonzalez, J. Nonlinear Sci. 6, 449 (1996)",
    ),
    problem=_relaxation_problem,
)
@sp.profile("plasmacoll.landau_intra", tags=PROFILE_TAGS)
def collide_intra(
    cells: CellMarkers,
    dt: float,
    cell_volume: float,
    coulomb_log: float | None = None,
    scheme: str = "discrete_gradient",
    width: float | None = None,
    softening: float = SOFTENING,
    tolerance: float = 1e-10,
    max_iterations: int = 50,
    temperature_floor: float = 0.01,
) -> int:
    """Collide the markers of one species with each other by the Landau operator, in place.

    Args:
        cells: The markers of the species, sorted by cell.
        dt: The time step in s.
        cell_volume: The volume of a cell in m^3.
        coulomb_log: The Coulomb logarithm; None computes it per cell
            (`plasmacoll.coulomb.coulomb_logarithm`).
        scheme: The time step, one of `SCHEMES`.
        width: The Gaussian width of the entropy in m/s; Silverman's rule per cell
            by default (`bandwidth`).
        softening: The softening length of the Landau tensor, as a fraction of the
            Gaussian width (of the narrower species); 0 for the bare tensor.
        tolerance: The fixed-point iteration stops when no velocity changes by more
            than this fraction of its cell's Gaussian width, or when the change stops
            falling below `ROUND_OFF`.
        max_iterations: The most evaluations of the bracket; a `RuntimeWarning`
            if the iteration has not converged by then.
        temperature_floor: The lowest cell temperature (eV) of the Coulomb logarithm
            and of the Gaussian width.

    Returns:
        The number of evaluations of the bracket.

    Raises:
        ValueError: If the velocities do not have three components or ``scheme`` is
            unknown.
    """
    eps = _width(cells, width, temperature_floor)
    coef = _cell_coef(cells, cells, cell_volume, coulomb_log, temperature_floor)
    return _collide(
        [cells],
        [(0, 0)],
        coef,
        dt,
        scheme,
        [eps],
        softening,
        tolerance,
        max_iterations,
    )


@sp.profile("plasmacoll.landau_inter", tags=PROFILE_TAGS)
def collide_inter(
    a: CellMarkers,
    b: CellMarkers,
    dt: float,
    cell_volume: float,
    coulomb_log: float | None = None,
    scheme: str = "discrete_gradient",
    width: float | tuple[float, float] | None = None,
    softening: float = SOFTENING,
    tolerance: float = 1e-10,
    max_iterations: int = 50,
    temperature_floor: float = 0.01,
) -> int:
    """Collide the markers of species ``a`` with those of ``b`` by the Landau operator, in place.

    Both species move together in one step, so the momentum and energy they exchange
    are kept; each has its own Gaussian width.

    Args:
        a: The markers of the first species, sorted by cell.
        b: The markers of the second species, sorted into the same cells.
        dt: The time step in s.
        cell_volume: The volume of a cell in m^3.
        coulomb_log: The Coulomb logarithm; None computes it per cell
            (`plasmacoll.coulomb.coulomb_logarithm`).
        scheme: The time step, one of `SCHEMES`.
        width: The Gaussian widths in m/s, one for both species or a pair;
            Silverman's rule per cell by default (`bandwidth`).
        softening: The softening length of the Landau tensor, as a fraction of the
            Gaussian width (of the narrower species); 0 for the bare tensor.
        tolerance: The fixed-point iteration stops when no velocity changes by more
            than this fraction of its cell's Gaussian width, or when the change stops
            falling below `ROUND_OFF`.
        max_iterations: The most evaluations of the bracket; a `RuntimeWarning`
            if the iteration has not converged by then.
        temperature_floor: The lowest cell temperature (eV) of the Coulomb logarithm
            and of the Gaussian widths.

    Returns:
        The number of evaluations of the bracket.

    Raises:
        ValueError: If the velocities do not have three components, the species are
            sorted into different cells or ``scheme`` is unknown.
    """
    if a.num_cells != b.num_cells:
        raise ValueError("both species must be sorted into the same cells")
    width_a, width_b = width if isinstance(width, tuple) else (width, width)
    eps = [
        _width(a, width_a, temperature_floor),
        _width(b, width_b, temperature_floor),
    ]
    coef = _cell_coef(a, b, cell_volume, coulomb_log, temperature_floor)
    return _collide(
        [a, b],
        [(0, 1), (1, 0)],
        coef,
        dt,
        scheme,
        eps,
        softening,
        tolerance,
        max_iterations,
    )
