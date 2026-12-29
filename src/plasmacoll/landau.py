"""Deterministic Coulomb collisions: a metriplectic particle Landau operator, per cell.

The markers of a cell move in velocity space under the Landau operator discretised as a
metriplectic (metric) bracket (Carrillo et al. 2020, Hirvijoki 2021). Each species is
smoothed with a Gaussian of width ``eps``, ``f_p = alpha w_p + sum_{q != p} w_q psi(v_p -
v_q)``, and has the discrete entropy ``S = -sum_p w_p ln f_p``; its score ``G_p = -(1 /
w_p) dS/dv_p`` tends to ``grad ln f``. A marker's own Gaussian counts with a small
weight ``alpha`` (`self_weights`), which keeps the rates within 5 % of the NRL rates and
the equilibrium Maxwellian from about a hundred markers per cell; the full sum
(``alpha = 1``) is slow and light-tailed at a finite number of markers. A marker ``p`` of species ``a`` colliding with species ``b``
moves as

    dv_p/dt = -(c_ab / (m_a V)) sum_q w_q Q(v_p - v_q) (G_p / m_a - G_q / m_b),

with the Landau tensor ``Q(u) = (|u|^2 I - u u^T) / (|u|^2 + delta^2)^(3/2)``, ``c_ab =
q_a^2 q_b^2 lnL / (8 pi eps0^2)`` and ``V`` the cell volume. ``Q u = 0`` keeps the energy,
the symmetry of a pair the momentum, and ``Q >= 0`` makes the entropy grow, in every cell
and for any marker weights. The softening ``delta`` (a tenth of the Gaussian width by
default) bounds the pull between markers close in velocity, which would otherwise stiffen
the implicit step; it changes the rates by less than 0.1 %. The pair sums are direct, O(N^2) per cell.

On the CPU the implicit step runs in one C++ kernel (``landau_step``), solver loop included: a
thread takes a cell from its start to its converged end, evaluates each pair once, and keeps
the density and score of a species that has moved by less than the tolerance since they were
taken (cold ions settle before the electrons). With fewer than a cell per two threads, with the
safeguarded solver, on the GPU and without a C++ compiler the same iteration runs in array
operations on all cells at once, with kernels for the pair sums only: each pair once with at
least `CELLS_PER_THREAD` cells per thread, else one thread per marker and every pair twice.

Three time steps (``scheme``):

- ``"discrete_gradient"`` (default): the implicit midpoint rule with the Gonzalez
  discrete gradient of the entropy, solved by fixed-point iteration with Anderson's
  acceleration (the cells whose step does not converge take two half steps instead):
  number, momentum and energy to the solver tolerance and an entropy that never
  decreases. Second order. Between two species the residual of every marker is divided
  by its own 3 x 3 block of the Jacobian (`_Blocks`), and a cell that has converged
  leaves the iteration.
- ``"midpoint"``: the implicit midpoint rule with the entropy gradient at the midpoint:
  the same conservation, the entropy growth only to the truncation error.
- ``"explicit"``: one forward Euler step; momentum exact, energy to the time-step error.

The input is that of the binary collisions of `plasmacoll.coulomb`: the markers of each
species sorted by cell (`CellMarkers.from_sorted`), and the same Coulomb logarithm
options. When MPI ranks share cells (``reduce``), each rank collides its own markers
with the rate of the whole plasma, as the binary collisions do.

The kernels are ``plasmacoll.kernels.landau_step`` (C++, the whole implicit step; its NumPy
version is the array operations of this module), ``landau_density``, ``landau_score`` and
``landau_drift`` (C++, Pyccel, NumPy and CUDA versions, one thread per marker), and
``landau_density_pairs``, ``landau_score_pairs`` and ``landau_drift_pairs`` (C++, Pyccel and
NumPy, the threads sharing the cells, each pair once; the drifts of both species of a
pair from one evaluation).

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

import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from methodcard import ConvergenceProblem, method

from plasmacoll._profiling import PROFILE_TAGS
from plasmacoll._types import Array
from plasmacoll.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, VACUUM_PERMITTIVITY
from plasmacoll.coulomb import CellMarkers, _cell_log, _rank_scale, _run
from plasmacoll.kernels.landau_density import kernel as _density_kernel
from plasmacoll.kernels.landau_density_pairs import kernel as _density_pairs_kernel
from plasmacoll.kernels.landau_drift import kernel as _drift_kernel
from plasmacoll.kernels.landau_drift_pairs import kernel as _drift_pairs_kernel
from plasmacoll.kernels.landau_score import kernel as _score_kernel
from plasmacoll.kernels.landau_score_pairs import kernel as _score_pairs_kernel
from plasmacoll.kernels.landau_step import kernel as _step_kernel

__all__ = [
    "ACCELERATION",
    "CELLS_PER_THREAD",
    "HALVINGS",
    "SCHEMES",
    "SELF_FLOOR",
    "SELF_FRACTION",
    "SOFTENING",
    "bandwidth",
    "collide_inter",
    "collide_intra",
    "entropy",
    "landau_coefficient",
    "self_weights",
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

#: The default depth of Anderson's acceleration of the implicit step.
ACCELERATION = 10

#: The Anderson acceleration solver.
ANDERSON_SOLVERS = ("original", "safeguarded")

#: Default condition-number limit for the safeguarded Anderson solver.
ANDERSON_COND_MAX = 1e8

#: Default residual-growth factor above which a safeguarded Anderson step is rejected.
ANDERSON_GROWTH = 2.0

#: Default number of rejected safeguarded Anderson steps before a cell falls back to Picard.
ANDERSON_MAX_REJECTS = 5

#: The default number of times an implicit step that does not converge is halved.
HALVINGS = 6

#: Iterations without a new smallest change after which a fixed-point iteration is
#: taken to stall, and its cells take half steps.
STALL = 10

#: The smallest determinant of a marker's block that is inverted; the residual of a
#: marker below it is not preconditioned.
MIN_DETERMINANT = 0.1

#: Cells per OpenMP thread from which the CPU kernels share the cells among the
#: threads and evaluate each pair once, instead of one marker per thread.
CELLS_PER_THREAD = 2

#: Silverman's factor of the Gaussian width in three dimensions, ``(4 / 5)^(1 / 7)``.
SILVERMAN = 0.8 ** (1.0 / 7.0)

#: The default weight of a marker's own Gaussian in its density, as a fraction of the
#: density the others of a Maxwellian cell give at its centre (`self_weights`).
SELF_FRACTION = 0.005

#: The lowest default self weight: a marker alone in its cell keeps a density.
SELF_FLOOR = 0.01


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


def _spread(cells: CellMarkers, temperature_floor: float) -> tuple[Array, Array]:
    """Return the thermal speed of one component and the number of markers per cell."""
    num_cells = cells.num_cells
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
    return sigma, counts.astype(float)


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
    if width is not None:
        return xp.full(cells.num_cells, float(width))
    sigma, counts = _spread(cells, temperature_floor)
    return SILVERMAN * sigma * counts ** (-1.0 / 7.0)


def self_weights(
    cells: CellMarkers,
    width: float | Array | None = None,
    fraction: float = SELF_FRACTION,
    temperature_floor: float = 0.01,
) -> Array:
    """Return the weight of a marker's own Gaussian in its density, in every cell.

    The density of marker ``p`` is ``w_p alpha + sum_{q != p} w_q psi(v_p - v_q)``.
    The full Gaussian sum (``alpha = 1``) smooths the score of a marker by its own
    Gaussian: the rates come out too slow (0.66 of the NRL rate at 125 markers per
    cell, 0.89 at 2000) and the equilibrium has light tails. Leaving it out (``alpha
    = 0``) makes the rates too fast and the tails heavy. Here ``alpha`` is
    ``fraction`` of the density the other ``N - 1`` markers of a Maxwellian cell give at
    its centre, ``(N - 1) (eps^2 / (sigma^2 + eps^2))^(3/2)`` (at most 1): with the
    default fraction the rates are within 5 % of the NRL rate from 125 to 2000 markers
    per cell, and the equilibrium is Maxwellian (kurtosis 3.0). It is at least
    `SELF_FLOOR`, so that a marker alone in its cell keeps a density. The weight
    depends only on the number of markers and the temperature of the cell, which the
    collisions of one species keep.

    Args:
        cells: The markers of the species, sorted by cell.
        width: The Gaussian width in m/s, one for all cells or one per cell;
            Silverman's rule by default (`bandwidth`).
        fraction: The weight as a fraction of the density of the others.
        temperature_floor: The lowest temperature (eV) of ``sigma``.

    Returns:
        The weight ``alpha`` of every cell, ``(cells,)``.
    """
    sigma, counts = _spread(cells, temperature_floor)
    eps = (
        SILVERMAN * sigma * counts ** (-1.0 / 7.0)
        if width is None
        else xp.asarray(width, dtype=float) * xp.ones(cells.num_cells)
    )
    ratio = eps**2 / (sigma**2 + eps**2)
    return xp.clip(fraction * (counts - 1.0) * ratio**1.5, SELF_FLOOR, 1.0)


def _threads() -> int:
    """Return the OpenMP threads of the CPU kernels (``OMP_NUM_THREADS`` or the cores)."""
    given = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    return int(given) if given.isdigit() and int(given) > 0 else (os.cpu_count() or 1)


def _pairwise(cells: CellMarkers, num_cells: int | None = None) -> bool:
    """Return whether the pair kernels run: CPU arrays and enough cells for the threads.

    ``num_cells`` asks it for another number of cells than those of ``cells``.

    They evaluate each pair of a cell once, with the threads sharing the cells; with
    fewer cells, and on the GPU, one thread per marker evaluates every pair twice.
    """
    count = cells.num_cells if num_cells is None else num_cells
    return (
        isinstance(cells.velocities, np.ndarray)
        and count >= CELLS_PER_THREAD * _threads()
    )


def _density(
    cells: CellMarkers, velocities: Array, inv_two_eps2: Array, self_weight: Array
) -> Array:
    """Return the regularised density of every marker at ``velocities``.

    The marker's own Gaussian counts with ``self_weight`` (per cell) of its weight.
    """
    density = xp.empty(cells.weights.shape[0])
    if _pairwise(cells):
        _run(
            _density_pairs_kernel,
            [density],
            cells.cell_start,
            velocities,
            cells.weights,
            inv_two_eps2,
            density,
        )
    else:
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
    density = density - (1.0 - self_weight[cells.keys]) * cells.weights
    # a cell whose markers all have no weight: any density gives a score of 0
    return xp.where(density > 0.0, density, 1.0)


def _score(
    cells: CellMarkers, velocities: Array, inv_two_eps2: Array, density: Array
) -> Array:
    """Return the score ``G`` of every marker at ``velocities``, ``(3, N)``."""
    score = xp.empty((3, cells.weights.shape[0]))
    if _pairwise(cells):
        _run(
            _score_pairs_kernel,
            [score],
            cells.cell_start,
            velocities,
            cells.weights,
            inv_two_eps2,
            density,
            score,
        )
    else:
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


def _drifts(
    species: Sequence[CellMarkers],
    pairs: Sequence[tuple[int, int]],
    velocities: Sequence[Array],
    scaled: Sequence[Array],
    soft: dict[tuple[int, int], Array],
) -> dict[tuple[int, int], Array]:
    """Return the drift of every pair ``(i, j)`` of ``pairs``, ``(3, N_i)``.

    With the pair kernels (`_pairwise`), ``(i, j)`` and ``(j, i)`` come from one
    evaluation of each pair of markers.
    """
    out: dict[tuple[int, int], Array] = {}
    for i, j in pairs:
        if (i, j) in out:
            continue
        a, b = species[i], species[j]
        if _pairwise(a) and (i == j or (j, i) in pairs):
            drift_a = xp.empty((3, a.weights.shape[0]))
            drift_b = drift_a if i == j else xp.empty((3, b.weights.shape[0]))
            _run(
                _drift_pairs_kernel,
                [drift_a, drift_b],
                a.cell_start,
                b.cell_start,
                velocities[i],
                velocities[j],
                a.weights,
                b.weights,
                scaled[i],
                scaled[j],
                soft[i, j],
                int(i == j),
                drift_a,
                drift_b,
            )
            out[i, j] = drift_a
            out[j, i] = drift_b
        else:
            out[i, j] = _drift(
                a, b, velocities[i], velocities[j], scaled[i], scaled[j], soft[i, j]
            )
    return out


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
    self_weight: float | Array | None = None,
    temperature_floor: float = 0.01,
) -> Array:
    """Return the discrete entropy ``-sum_p w_p ln f(v_p)`` of every cell.

    ``f`` is the unnormalised Gaussian sum of the cell, so the entropy is defined up to
    a constant per cell; its changes are what the collisions make grow.

    Args:
        cells: The markers of the species, sorted by cell.
        width: The Gaussian width in m/s, one for all cells or one per cell (as
            returned by `bandwidth`); Silverman's rule by default.
        self_weight: The weight of a marker's own Gaussian in its density, one for
            all cells or one per cell; `self_weights` by default.
        temperature_floor: The lowest temperature (eV) of Silverman's rule.

    Returns:
        The entropy of every cell, ``(cells,)``.
    """
    eps = (
        bandwidth(cells, None, temperature_floor)
        if width is None
        else xp.asarray(width, dtype=float) * xp.ones(cells.num_cells)
    )
    alpha = (
        self_weights(cells, eps, temperature_floor=temperature_floor)
        if self_weight is None
        else xp.asarray(self_weight, dtype=float) * xp.ones(cells.num_cells)
    )
    inv = 0.5 / eps**2
    return _entropy(cells, _density(cells, cells.velocities, inv, alpha))


def _gonzalez(
    species: Sequence[CellMarkers],
    start: list[Array],
    end: list[Array],
    score: list[Array],
    start_density: list[Array],
    inv: list[Array],
    alphas: list[Array],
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
    for s, v0, v1, g, f0, a, alpha in zip(
        species, start, end, score, start_density, inv, alphas, strict=True
    ):
        delta = v1 - v0
        steps.append(delta)
        change = -s.weights * xp.log(_density(s, v1, a, alpha) / f0)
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


def _anderson(
    species: Sequence[CellMarkers],
    residual: list[Array],
    image: list[Array],
    history_f: list[list[Array]],
    history_g: list[list[Array]],
) -> tuple[list[Array], Array]:
    """Return the next iterate of Anderson's acceleration (type II), one mix per cell.

    ``residual`` is ``g(x) - x`` of the last iterate (scaled by the Gaussian widths) and
    ``image`` its ``g(x)``; ``history_f`` and ``history_g`` hold the differences of the
    last residuals and images. In every cell the coefficients ``gamma`` minimise
    ``|f - dF gamma|`` over the markers of all species there, and the iterate is
    ``g - dG gamma``. The second return value is a per-cell converged mask (always
    false; convergence is decided by the caller).
    """
    depth = len(history_f)
    num_cells = species[0].num_cells
    gram = xp.zeros((num_cells, depth, depth))
    rhs = xp.zeros((num_cells, depth))
    for k, s in enumerate(species):
        for i in range(depth):
            rhs[:, i] += xp.bincount(
                s.keys,
                weights=xp.sum(history_f[i][k] * residual[k], axis=0),
                minlength=num_cells,
            )
            for j in range(i, depth):
                value = xp.bincount(
                    s.keys,
                    weights=xp.sum(history_f[i][k] * history_f[j][k], axis=0),
                    minlength=num_cells,
                )
                gram[:, i, j] += value
                if j != i:
                    gram[:, j, i] += value
    # a small Tikhonov term keeps the cells whose history is (nearly) degenerate solvable
    trace = xp.trace(gram, axis1=1, axis2=2)
    regular = 1e-10 * trace + 1e-300
    gram = gram + regular[:, None, None] * xp.eye(depth)[None, :, :]
    gamma = xp.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
    mixed = []
    for k, s in enumerate(species):
        update = image[k].copy()
        for i in range(depth):
            update -= gamma[s.keys, i] * history_g[i][k]
        mixed.append(update)
    return mixed, xp.zeros(num_cells, dtype=bool)


def _anderson_safeguarded(
    species: Sequence[CellMarkers],
    residual: list[Array],
    image: list[Array],
    history_f: list[list[Array]],
    history_g: list[list[Array]],
    state: dict,
    tol: float,
    cond_max: float,
    growth: float,
    max_rejects: int,
) -> tuple[list[Array], Array]:
    """Return the next iterate of safeguarded Anderson's acceleration and the converged cells.

    The acceleration is of type II, with one mix per cell.

    ``residual`` is ``g(x) - x`` of the last iterate (scaled by the Gaussian widths) and
    ``image`` its ``g(x)``; ``history_f`` and ``history_g`` hold the differences of the
    last residuals and images, oldest first. In every cell the coefficients ``gamma``
    minimise ``|f - dF gamma|`` over the markers of all species there, and the iterate is
    ``g - dG gamma``.

    A cell has converged when its RMS residual is at most ``tol``. It uses only the newest
    differences for which the scaled Gram matrix has condition number below ``cond_max``.
    A mixed step whose RMS residual exceeds ``growth`` times the best one is rejected, and
    after ``max_rejects`` rejections the cell takes Picard steps only. Pass ``state={}`` for
    every new solve. The histories of restarted cells are zeroed in place.
    """
    depth = len(history_f)
    num_cells = species[0].num_cells

    # RMS residual of every cell
    total = xp.zeros(num_cells)
    count = xp.zeros(num_cells)
    for k, s in enumerate(species):
        total += xp.bincount(
            s.keys,
            weights=xp.sum(residual[k] * residual[k], axis=0),
            minlength=num_cells,
        )
        count += residual[k].shape[0] * xp.bincount(s.keys, minlength=num_cells)
    r = xp.sqrt(total / xp.maximum(count, 1))
    converged = r <= tol

    if not state:
        state["best"] = xp.full(num_cells, np.inf)
        state["best_g"] = [g.copy() for g in image]
        state["accelerated"] = xp.zeros(num_cells, dtype=bool)
        state["restarted"] = xp.zeros(num_cells, dtype=bool)
        state["n_rejects"] = xp.zeros(num_cells, dtype=int)

    # safeguard: reject a mixed step whose residual grew (also catches nan)
    reject = state["accelerated"] & ~converged & ~(r <= growth * state["best"])
    state["n_rejects"] += reject
    better = ~reject & (r < state["best"])
    state["best"] = xp.where(better, r, state["best"])
    for k, s in enumerate(species):
        state["best_g"][k] = xp.where(
            better[s.keys][None, :], image[k], state["best_g"][k]
        )

    # restart: forget every difference that involves a rejected iterate
    restart = reject | state["restarted"]
    for k, s in enumerate(species):
        for i in range(depth):
            history_f[i][k][:, restart[s.keys]] = 0.0
            history_g[i][k][:, restart[s.keys]] = 0.0
    state["restarted"] = reject

    gram = xp.zeros((num_cells, depth, depth))
    rhs = xp.zeros((num_cells, depth))
    for k, s in enumerate(species):
        for i in range(depth):
            rhs[:, i] += xp.bincount(
                s.keys,
                weights=xp.sum(history_f[i][k] * residual[k], axis=0),
                minlength=num_cells,
            )
            for j in range(i, depth):
                value = xp.bincount(
                    s.keys,
                    weights=xp.sum(history_f[i][k] * history_f[j][k], axis=0),
                    minlength=num_cells,
                )
                gram[:, i, j] += value
                if j != i:
                    gram[:, j, i] += value
    # scale the columns to unit length, so that small recent differences still count
    norm = xp.sqrt(xp.diagonal(gram, axis1=1, axis2=2))
    norm = xp.where(norm > 0, norm, 1.0)
    gram = gram / (norm[:, :, None] * norm[:, None, :])
    # adaptive depth: keep the newest differences that are well conditioned
    used = xp.zeros(num_cells, dtype=int)
    for m in range(1, depth + 1):
        eig = xp.linalg.eigvalsh(gram[:, depth - m :, depth - m :])
        used += eig[:, 0] * cond_max > eig[:, -1]
    used = xp.where(converged | reject | (state["n_rejects"] >= max_rejects), 0, used)
    state["accelerated"] = used > 0
    keep = xp.arange(depth)[None, :] >= depth - used[:, None]
    gram = xp.where(
        keep[:, :, None] & keep[:, None, :], gram, xp.eye(depth)[None, :, :]
    )
    rhs = xp.where(keep, rhs / norm, 0.0)
    gamma = xp.linalg.solve(gram, rhs[:, :, None])[:, :, 0] / norm
    mixed = []
    for k, s in enumerate(species):
        update = image[k].copy()
        for i in range(depth):
            update -= gamma[s.keys, i] * history_g[i][k]
        update = xp.where(reject[s.keys][None, :], state["best_g"][k], update)
        mixed.append(update)
    return mixed, converged


def _subset(cells: CellMarkers, chosen: Array) -> tuple[CellMarkers, Array]:
    """Return copies of the markers of the ``chosen`` cells, renumbered, and their indices."""
    index = xp.nonzero(chosen[cells.keys])[0]
    renumber = xp.cumsum(chosen.astype(xp.int64)) - 1
    subset = CellMarkers.from_sorted(
        cells.velocities[:, index].copy(),
        cells.weights[index],
        renumber[cells.keys[index]],
        int(xp.sum(chosen)),
        cells.mass,
        cells.charge,
    )
    return subset, index


@dataclass
class _Step:
    """One time step of the cells of ``species``: what its evaluations need.

    ``start`` and ``start_density`` are the velocities and densities at the start,
    ``inv`` is ``1 / (2 eps^2)`` and ``coef`` ``c_ab / V`` per cell, ``soft`` the
    softening length squared of every pair of species, per cell.
    """

    species: list[CellMarkers]
    pairs: Sequence[tuple[int, int]]
    dt: float
    scheme: str
    coef: Array
    widths: list[Array]
    alphas: list[Array]
    softening: float
    start: list[Array]
    start_density: list[Array]

    @property
    def num_cells(self) -> int:
        """Return the number of cells."""
        return self.species[0].num_cells

    @cached_property
    def inv(self) -> list[Array]:
        """Return ``1 / (2 eps^2)`` of every species, per cell."""
        return [0.5 / width**2 for width in self.widths]

    @cached_property
    def soft(self) -> dict[tuple[int, int], Array]:
        """Return the softening length squared of every pair of species, per cell."""
        return {
            (i, j): (self.softening * xp.minimum(self.widths[i], self.widths[j])) ** 2
            for i, j in self.pairs
        }

    @cached_property
    def scale(self) -> list[Array]:
        """Return the Gaussian width of the cell of every marker."""
        return [w[s.keys] for w, s in zip(self.widths, self.species, strict=True)]

    @cached_property
    def moments(self) -> list[tuple[Array, Array, Array]]:
        """Return the weight, mean velocity and squared spread of each species, per cell.

        The spread is that of the three components together.
        """
        out = []
        for s, v in zip(self.species, self.start, strict=True):

            def total(values: Array, keys: Array = s.keys) -> Array:
                return xp.bincount(keys, weights=values, minlength=self.num_cells)

            weight = total(s.weights)
            safe = xp.where(weight > 0.0, weight, 1.0)
            mean = xp.stack([total(s.weights * v[d]) / safe for d in range(3)])
            spread = total(s.weights * xp.sum((v - mean[:, s.keys]) ** 2, axis=0))
            out.append((weight, mean, spread / safe))
        return out

    def restrict(self, chosen: Array) -> tuple[_Step, list[Array]]:
        """Return the step of the ``chosen`` cells and the indices of their markers."""
        parts = [_subset(s, chosen) for s in self.species]
        index = [i for _, i in parts]
        step = _Step(
            [part for part, _ in parts],
            self.pairs,
            self.dt,
            self.scheme,
            self.coef[chosen],
            [width[chosen] for width in self.widths],
            [alpha[chosen] for alpha in self.alphas],
            self.softening,
            [v[:, i] for v, i in zip(self.start, index, strict=True)],
            [f[i] for f, i in zip(self.start_density, index, strict=True)],
        )
        return step, index

    def scores(self, velocities: list[Array]) -> tuple[list[Array], list[Array]]:
        """Return the densities and scores of every species at ``velocities``."""
        densities = [
            _density(s, v, a, alpha)
            for s, v, a, alpha in zip(
                self.species, velocities, self.inv, self.alphas, strict=True
            )
        ]
        return densities, [
            _score(s, v, a, f)
            for s, v, a, f in zip(
                self.species, velocities, self.inv, densities, strict=True
            )
        ]

    def move(self, velocities: list[Array], score: list[Array]) -> list[Array]:
        """Return ``start`` moved by ``dt`` at the rate of ``velocities``."""
        scaled = [g / s.mass for g, s in zip(score, self.species, strict=True)]
        moved = [v.copy() for v in self.start]
        drifts = _drifts(self.species, self.pairs, velocities, scaled, self.soft)
        for i, j in self.pairs:
            a = self.species[i]
            moved[i] -= (self.dt / a.mass) * self.coef[a.keys] * drifts[i, j]
        return moved

    def image(
        self, current: list[Array]
    ) -> tuple[list[Array], list[Array], list[Array]]:
        """Return the fixed-point map of ``current``, and the velocities and scores it used."""
        middle = [0.5 * (v0 + v1) for v0, v1 in zip(self.start, current, strict=True)]
        score = self.scores(middle)[1]
        if self.scheme == "discrete_gradient":
            score = _gonzalez(
                self.species,
                self.start,
                current,
                score,
                self.start_density,
                self.inv,
                self.alphas,
            )
        return self.move(middle, score), middle, score


def _dot(a: Array, b: Array) -> Array:
    """Return the scalar product of the vectors of every marker, ``(N,)``."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


class _Blocks:
    r"""The 3 x 3 block of every marker in the Jacobian of the fixed point, inverted.

    A marker much faster to scatter than the rest, such as a slow electron among ions,
    limits the convergence of the whole cell. Its drift off another species ``b`` is
    nearly that off one body of the weight ``W_b`` at the mean velocity of ``b``,
    ``F(v) = -K Q(v - u_b) g`` with ``g`` its score over its mass, whose derivative at
    a fixed ``g`` is known: no pair sums. Dividing the residual by ``1 - dt/2 dF/dv``
    solves that part of the step; the solution of the step does not change. The
    collisions within a species are left out (the marker is one of the many there).

    With ``u = v - u_b``, ``r^2`` its softened square and ``s = K dt / (2 r^3)`` the
    block is a multiple of the identity plus two outer products,

    ``(1 - s u.g) I + s (2 - 3 u^2 / r^2) g u^T + u (3 s u.g / r^2 u - s g)^T``,

    so Woodbury's identity inverts it with a few products per marker. A step has at
    most two species, so a marker has at most one other species.
    """

    def __init__(
        self, step: _Step, velocities: list[Array], score: list[Array]
    ) -> None:
        self.parts: list[tuple[Array, ...] | None] = [None] * len(step.species)
        for i, j in step.pairs:
            if i == j:
                continue
            a = step.species[i]
            g = score[i] / a.mass
            weight, mean, spread = step.moments[j]
            u = velocities[i] - mean[:, a.keys]
            uu, ug, gg = _dot(u, u), _dot(u, g), _dot(g, g)
            r2 = uu + (step.soft[i, j] + spread)[a.keys]
            r2 = xp.where(r2 > 0.0, r2, 1.0)  # at the mean of a single marker
            s = (0.5 * step.dt / a.mass * step.coef * weight)[a.keys] / (
                r2 * xp.sqrt(r2)
            )
            # the block is alpha I + g (c u)^T + u (d u - s g)^T
            alpha = 1.0 - s * ug
            c = s * (2.0 - 3.0 * uu / r2)
            d = 3.0 * s * ug / r2
            k00, k01 = alpha + c * ug, c * uu
            k10, k11 = d * ug - s * gg, alpha + d * uu - s * ug
            det = alpha * (k00 * k11 - k01 * k10)
            safe = xp.abs(det) > MIN_DETERMINANT
            inverse = xp.where(safe, 1.0 / xp.where(safe, det, 1.0), 0.0)
            self.parts[i] = (
                u,
                g,
                xp.where(safe, 1.0 / xp.where(safe, alpha, 1.0), 1.0),
                (k01 * d - k11 * c) * inverse,
                -k01 * s * inverse,
                (k10 * c - k00 * d) * inverse,
                k00 * s * inverse,
            )

    def solve(self, residual: list[Array]) -> list[Array]:
        """Return the residual of every species divided by its blocks."""
        out = []
        for part, f in zip(self.parts, residual, strict=True):
            if part is None:
                out.append(f)
                continue
            u, g, scale, g_u, g_g, u_u, u_g = part
            uf, gf = _dot(u, f), _dot(g, f)
            out.append(
                scale * f + g * (g_u * uf + g_g * gf) + u * (u_u * uf + u_g * gf)
            )
        return out


def _cell_max(species: Sequence[CellMarkers], values: Sequence[Array | None]) -> Array:
    """Return the largest value of the markers of every cell.

    0 for an empty cell, infinite for a cell with a value that is not a number.
    """
    out = xp.zeros(species[0].num_cells)
    for s, value in zip(species, values, strict=True):
        if value is not None:
            xp.maximum.at(out, s.keys, xp.where(xp.isnan(value), float("inf"), value))
    return out


def _iterate(
    step: _Step,
    current: list[Array],
    tolerance: float,
    max_iterations: int,
    acceleration: int,
    solver: str = "original",
    cond_max: float = ANDERSON_COND_MAX,
    growth: float = ANDERSON_GROWTH,
    max_rejects: int = ANDERSON_MAX_REJECTS,
) -> tuple[list[Array], Array, Array]:
    """Solve the step by fixed-point iteration from ``current``, every cell on its own.

    A cell is finished when it has converged or when its change has not fallen for
    `STALL` iterations: its velocities are taken then. The finished cells leave the
    evaluations, at once or, where fewer cells would need the kernels that evaluate
    every pair twice (`_pairwise`), when at most half of the cells are left. Returns the end velocities, the evaluations of every cell and its last change in
    Gaussian widths, 0 where the cell converged.
    """
    result = [v.copy() for v in current]
    failure = xp.zeros(step.num_cells)
    taken = xp.zeros(step.num_cells, dtype=xp.int64)
    cells = xp.arange(step.num_cells)
    index = [xp.arange(v.shape[1]) for v in current]
    previous = best = xp.full(step.num_cells, float("inf"))
    best_at = xp.zeros(step.num_cells, dtype=xp.int64)
    finished = xp.zeros(step.num_cells, dtype=bool)
    history_f: list[list[Array]] = []
    history_g: list[list[Array]] = []
    last: tuple[list[Array], list[Array]] | None = None
    evaluations = 0
    state: dict = {}
    solver_converged = xp.zeros(step.num_cells, dtype=bool)
    while not xp.all(finished):
        new, middle, score = step.image(current)
        evaluations += 1
        raw = [n - c for n, c in zip(new, current, strict=True)]
        # the residual of the fixed point, in Gaussian widths
        change = _cell_max(
            step.species,
            [
                xp.max(xp.abs(f), axis=0) / w if f.shape[1] else None
                for f, w in zip(raw, step.scale, strict=True)
            ],
        )
        converged = (
            (change <= tolerance)
            | ((change < ROUND_OFF) & (change >= 0.5 * previous))
            | solver_converged
        )
        best_at = xp.where(change < best, evaluations, best_at)
        best = xp.minimum(change, best)
        done = converged | (evaluations - best_at >= STALL)
        if evaluations >= max_iterations:
            done = xp.ones_like(done)
        done = done & ~finished
        if xp.any(done):
            taken[cells[done]] = evaluations
            failure[cells[done]] = xp.where(converged, 0.0, change)[done]
            # the image, not the iterate: only the map keeps momentum to round-off
            for r, i, s, n in zip(result, index, step.species, new, strict=True):
                chosen = done[s.keys]
                r[:, i[chosen]] = n[:, chosen]
            finished = finished | done
        left = int(xp.sum(~finished))
        if left == 0:
            break
        first = step.species[0]
        if left < step.num_cells and (
            2 * left <= step.num_cells or _pairwise(first, left) == _pairwise(first)
        ):
            stay = ~finished
            step, kept = step.restrict(stay)

            def keep(values: list[Array], kept: list[Array] = kept) -> list[Array]:
                return [v[:, i] for v, i in zip(values, kept, strict=True)]

            current, raw = keep(current), keep(raw)
            middle, score = keep(middle), keep(score)
            history_f = [keep(f) for f in history_f]
            history_g = [keep(g) for g in history_g]
            if last is not None:
                last = (keep(last[0]), keep(last[1]))
            index = [i[k] for i, k in zip(index, kept, strict=True)]
            cells, change, finished = cells[stay], change[stay], finished[stay]
            best, best_at = best[stay], best_at[stay]
            solver_converged = solver_converged[stay]
            # the safeguarded solver keeps per-cell state sized to the active cells
            state = {}
        update = _Blocks(step, middle, score).solve(raw)
        image = [c + f for c, f in zip(current, update, strict=True)]
        residual = [f / w for f, w in zip(update, step.scale, strict=True)]
        if last is not None and acceleration > 0:
            history_f.append([f - g for f, g in zip(residual, last[0], strict=True)])
            history_g.append([f - g for f, g in zip(image, last[1], strict=True)])
            history_f, history_g = history_f[-acceleration:], history_g[-acceleration:]
        previous = change
        last = (residual, image)
        if history_f:
            if solver == "safeguarded":
                current, solver_converged = _anderson_safeguarded(
                    step.species,
                    residual,
                    image,
                    history_f,
                    history_g,
                    state,
                    tolerance,
                    cond_max,
                    growth,
                    max_rejects,
                )
            else:
                current, solver_converged = _anderson(
                    step.species, residual, image, history_f, history_g
                )
        else:
            current = image
            solver_converged = xp.zeros(step.num_cells, dtype=bool)
    return result, taken, failure


def _implicit(
    species: Sequence[CellMarkers],
    pairs: Sequence[tuple[int, int]],
    coef: Array,
    dt: float,
    scheme: str,
    widths: Sequence[Array],
    alphas: Sequence[Array],
    softening: float,
    tolerance: float,
    max_iterations: int,
    acceleration: int,
    halvings: int,
    solver: str = "original",
    cond_max: float = ANDERSON_COND_MAX,
    growth: float = ANDERSON_GROWTH,
    max_rejects: int = ANDERSON_MAX_REJECTS,
) -> tuple[Array, Array]:
    """Move the markers by one implicit step; return the evaluations and last change per cell.

    The change is 0 where the step converged. The cells that do not converge (in
    ``max_iterations``, or when their change has not fallen for `STALL` iterations) are
    taken again from their start as two half steps, at most ``halvings`` times over;
    the other cells keep their converged velocities. A cell with velocities or rates
    that are not finite is not taken again; its change is infinite.
    """
    start = [s.velocities.copy() for s in species]
    step = _Step(
        list(species),
        pairs,
        dt,
        scheme,
        coef,
        list(widths),
        list(alphas),
        softening,
        start,
        [],
    )
    step.start_density, score = step.scores(start)
    moved = step.move(start, score)
    evaluations = xp.ones(step.num_cells, dtype=xp.int64)
    if scheme == "explicit":
        for s, v in zip(species, moved, strict=True):
            s.velocities[...] = v
        return evaluations, xp.zeros(step.num_cells)
    blocks = _Blocks(step, start, score)
    kick = blocks.solve([v - v0 for v, v0 in zip(moved, start, strict=True)])
    current = [v0 + d for v0, d in zip(start, kick, strict=True)]
    end, more, failure = _iterate(
        step,
        current,
        tolerance,
        max_iterations - 1,
        acceleration,
        solver,
        cond_max,
        growth,
        max_rejects,
    )
    evaluations = evaluations + more
    for s, v in zip(species, end, strict=True):
        s.velocities[...] = v
    if halvings == 0:
        return evaluations, failure
    # shorter steps do not help a cell whose rates are not numbers from the start
    lost = _cell_max(species, [1.0 * ~xp.all(xp.isfinite(v), axis=0) for v in moved])
    halved = (failure > 0.0) & (lost == 0.0)
    change = xp.where(lost > 0.0, float("inf"), 0.0)
    if not xp.any(halved):
        return evaluations, change
    # a marker too fast to resolve, e.g. a slow electron among ions: the cells that
    # did not converge take two half steps from their start
    parts = [_subset(s, halved) for s in species]
    for (part, i), v0 in zip(parts, start, strict=True):
        part.velocities[...] = v0[:, i]
    for _ in range(2):
        more, worst = _implicit(
            [part for part, _ in parts],
            pairs,
            coef[halved],
            0.5 * dt,
            scheme,
            [width[halved] for width in widths],
            [alpha[halved] for alpha in alphas],
            softening,
            tolerance,
            max_iterations,
            acceleration,
            halvings - 1,
            solver,
            cond_max,
            growth,
            max_rejects,
        )
        evaluations[halved] += more
        change[halved] = xp.maximum(change[halved], worst)
    for s, (part, i) in zip(species, parts, strict=True):
        s.velocities[:, i] = part.velocities
    return evaluations, change


def _by_cell(cells: CellMarkers) -> bool:
    """Return whether the implicit step runs cell by cell in the ``landau_step`` kernel.

    It does on CPU arrays, unless there are fewer than half as many cells as threads:
    then the threads share the markers of a cell (`_implicit`).
    """
    return (
        isinstance(cells.velocities, np.ndarray) and 2 * cells.num_cells >= _threads()
    )


def _step_cells(
    species: Sequence[CellMarkers],
    coef: Array,
    dt: float,
    scheme: str,
    widths: Sequence[Array],
    alphas: Sequence[Array],
    softening: float,
    tolerance: float,
    max_iterations: int,
    acceleration: int,
    halvings: int,
) -> tuple[Array, Array]:
    """Take the step of `_implicit` with the ``landau_step`` kernel, every cell on its own."""
    a, b = species[0], species[-1]
    changes = np.empty(a.num_cells)
    evaluations = np.empty(a.num_cells, dtype=np.int64)
    # one species: the arrays of the second are not read
    other = np.empty((3, 0)) if len(species) == 1 else b.velocities
    _run(
        _step_kernel,
        [a.velocities, other, changes, evaluations],
        a.cell_start,
        b.cell_start,
        a.velocities,
        other,
        a.weights,
        b.weights,
        np.array([s.mass for s in species], dtype=float),
        coef,
        np.stack(widths),
        np.stack(alphas),
        np.array([dt, softening, tolerance, ROUND_OFF, MIN_DETERMINANT], dtype=float),
        np.array(
            [
                scheme == "discrete_gradient",
                max_iterations,
                acceleration,
                halvings,
                STALL,
            ],
            dtype=np.int64,
        ),
        changes,
        evaluations,
    )
    return evaluations, changes


def _collide(
    species: Sequence[CellMarkers],
    pairs: Sequence[tuple[int, int]],
    coef: Array,
    dt: float,
    scheme: str,
    widths: Sequence[Array],
    alphas: Sequence[Array],
    softening: float,
    tolerance: float,
    max_iterations: int,
    acceleration: int,
    halvings: int,
    solver: str = "original",
    cond_max: float = ANDERSON_COND_MAX,
    growth: float = ANDERSON_GROWTH,
    max_rejects: int = ANDERSON_MAX_REJECTS,
) -> int:
    """Move the markers of ``species`` by one step of the collisions of ``pairs``.

    ``pairs`` lists ``(i, j)``: species ``i`` collides with the markers of ``j`` with
    the per-cell coefficient ``coef`` (``c_ij`` over the cell volume). Returns the
    most evaluations of the bracket in a cell. The implicit steps solve for the end
    velocities by fixed-point iteration, with Anderson's acceleration over the last
    ``acceleration`` iterates in every cell (none for 0); the cells that do not
    converge take two half steps instead, at most ``halvings`` times over.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    if solver not in ANDERSON_SOLVERS:
        raise ValueError(f"solver must be one of {ANDERSON_SOLVERS}, got {solver!r}")
    if scheme != "explicit" and max_iterations < 2:
        raise ValueError("an implicit step needs max_iterations of at least 2")
    if any(cells.weights.shape[0] == 0 for cells in species):
        return 0  # nothing to collide with, e.g. on a rank without markers
    if scheme != "explicit" and solver == "original" and _by_cell(species[0]):
        evaluations, changes = _step_cells(
            species,
            coef,
            dt,
            scheme,
            widths,
            alphas,
            softening,
            tolerance,
            max_iterations,
            acceleration,
            halvings,
        )
    else:
        evaluations, changes = _implicit(
            species,
            pairs,
            coef,
            dt,
            scheme,
            widths,
            alphas,
            softening,
            tolerance,
            max_iterations,
            acceleration,
            halvings,
            solver,
            cond_max,
            growth,
            max_rejects,
        )
    change = float(xp.max(changes))
    if change > 0.0:
        warnings.warn(
            f"the Landau step did not converge in {max_iterations} iterations"
            f" of steps of dt / {2**halvings}"
            f" (last change {change:.3g} of the Gaussian width); reduce dt",
            RuntimeWarning,
            stacklevel=4,
        )
    return int(xp.max(evaluations))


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


def _smoothing(
    cells: CellMarkers,
    width: float | None,
    self_weight: float | None,
    temperature_floor: float,
) -> tuple[Array, Array]:
    """Return the Gaussian width and self weight of every cell, checking the velocities."""
    if cells.velocities.shape[0] != 3:
        raise ValueError("Landau collisions need three velocity components")
    eps = bandwidth(cells, width, temperature_floor)
    if self_weight is not None:
        return eps, xp.full(cells.num_cells, float(self_weight))
    return eps, self_weights(cells, eps, temperature_floor=temperature_floor)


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
        "entropy": r"S = -\sum_p w_p \ln f_p, \qquad f_p = \alpha w_p + \sum_{q \ne p} w_q\, e^{-|\mathbf{v}_p - \mathbf{v}_q|^2/2\epsilon^2}, \qquad \mathbf{G}_p = -\frac{1}{w_p}\frac{\partial S}{\partial \mathbf{v}_p}",
        "step": r"\mathbf{v}^{n+1} = \mathbf{v}^n + \Delta t\, \mathbf{F}\!\left(\tfrac{1}{2}(\mathbf{v}^n + \mathbf{v}^{n+1}), \bar{\mathbf{G}}\right), \qquad \bar{\mathbf{G}}\cdot(\mathbf{v}^{n+1} - \mathbf{v}^n) = -(S^{n+1} - S^n)",
    },
    order=2,
    assumptions=(
        r"the markers of a cell collide with each other only; the Landau operator, non-relativistic, the Coulomb logarithm fixed or from the NRL formulas per cell",
        r"the distribution smoothed with a Gaussian of width $\epsilon$ (Silverman's rule per cell by default) for the entropy only, a marker's own Gaussian with the weight $\alpha$ of `self_weights`",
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
    self_weight: float | None = None,
    softening: float = SOFTENING,
    tolerance: float = 1e-10,
    max_iterations: int = 50,
    acceleration: int = ACCELERATION,
    halvings: int = HALVINGS,
    temperature_floor: float = 0.01,
    solver: str = "original",
    cond_max: float = ANDERSON_COND_MAX,
    growth: float = ANDERSON_GROWTH,
    max_rejects: int = ANDERSON_MAX_REJECTS,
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
        self_weight: The weight of a marker's own Gaussian in its density, 1 for
            the full Gaussian sum; `self_weights` per cell by default.
        softening: The softening length of the Landau tensor, as a fraction of the
            Gaussian width (of the narrower species); 0 for the bare tensor.
        tolerance: The fixed-point iteration stops when no velocity changes by more
            than this fraction of its cell's Gaussian width, or when the change stops
            falling below `ROUND_OFF`.
        max_iterations: The most evaluations of the bracket in one step, at least 2; a
            `RuntimeWarning` if the iteration has not converged by then in the
            shortest half step.
        acceleration: The depth of Anderson's acceleration of the fixed-point
            iteration (the iterates it mixes per cell); 0 for plain iteration.
        halvings: How many times the cells whose iteration does not converge
            take the step again as two half steps (a marker that collides much
            faster than the rest, such as a slow electron among ions); 0 for none.
        temperature_floor: The lowest cell temperature (eV) of the Coulomb logarithm
            and of the Gaussian width.
        solver: The Anderson acceleration solver, one of `ANDERSON_SOLVERS`.
            ``"original"`` is plain Anderson; ``"safeguarded"`` uses
            `_anderson_safeguarded` (adaptive depth, step rejection, Picard fallback).
        cond_max: Condition-number limit for the safeguarded solver.
        growth: Residual-growth factor above which a safeguarded step is rejected.
        max_rejects: Rejected safeguarded steps before a cell falls back to Picard.

    Returns:
        The evaluations of the bracket, half steps included, of the cell that took the
        most.

    Raises:
        ValueError: If the velocities do not have three components, ``scheme`` is
            unknown or ``max_iterations`` is below 2 for an implicit one.
    """
    eps, alpha = _smoothing(cells, width, self_weight, temperature_floor)
    coef = _cell_coef(cells, cells, cell_volume, coulomb_log, temperature_floor)
    return _collide(
        [cells],
        [(0, 0)],
        coef,
        dt,
        scheme,
        [eps],
        [alpha],
        softening,
        tolerance,
        max_iterations,
        acceleration,
        halvings,
        solver,
        cond_max,
        growth,
        max_rejects,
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
    self_weight: float | None = None,
    softening: float = SOFTENING,
    tolerance: float = 1e-10,
    max_iterations: int = 50,
    acceleration: int = ACCELERATION,
    halvings: int = HALVINGS,
    temperature_floor: float = 0.01,
    solver: str = "original",
    cond_max: float = ANDERSON_COND_MAX,
    growth: float = ANDERSON_GROWTH,
    max_rejects: int = ANDERSON_MAX_REJECTS,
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
        self_weight: The weight of a marker's own Gaussian in its density, 1 for
            the full Gaussian sum; `self_weights` per cell and species by default.
        softening: The softening length of the Landau tensor, as a fraction of the
            Gaussian width (of the narrower species); 0 for the bare tensor.
        tolerance: The fixed-point iteration stops when no velocity changes by more
            than this fraction of its cell's Gaussian width, or when the change stops
            falling below `ROUND_OFF`.
        max_iterations: The most evaluations of the bracket in one step, at least 2; a
            `RuntimeWarning` if the iteration has not converged by then in the
            shortest half step.
        acceleration: The depth of Anderson's acceleration of the fixed-point
            iteration (the iterates it mixes per cell); 0 for plain iteration.
        halvings: How many times the cells whose iteration does not converge
            take the step again as two half steps (a marker that collides much
            faster than the rest, such as a slow electron among ions); 0 for none.
        temperature_floor: The lowest cell temperature (eV) of the Coulomb logarithm
            and of the Gaussian widths.
        solver: The Anderson acceleration solver, one of `ANDERSON_SOLVERS`.
            ``"original"`` is plain Anderson; ``"safeguarded"`` uses
            `_anderson_safeguarded` (adaptive depth, step rejection, Picard fallback).
        cond_max: Condition-number limit for the safeguarded solver.
        growth: Residual-growth factor above which a safeguarded step is rejected.
        max_rejects: Rejected safeguarded steps before a cell falls back to Picard.

    Returns:
        The evaluations of the bracket, half steps included, of the cell that took the
        most.

    Raises:
        ValueError: If the velocities do not have three components, the species are
            sorted into different cells, ``scheme`` is unknown or ``max_iterations``
            is below 2 for an implicit one.
    """
    if a.num_cells != b.num_cells:
        raise ValueError("both species must be sorted into the same cells")
    width_a, width_b = width if isinstance(width, tuple) else (width, width)
    eps_a, alpha_a = _smoothing(a, width_a, self_weight, temperature_floor)
    eps_b, alpha_b = _smoothing(b, width_b, self_weight, temperature_floor)
    coef = _cell_coef(a, b, cell_volume, coulomb_log, temperature_floor)
    return _collide(
        [a, b],
        [(0, 1), (1, 0)],
        coef,
        dt,
        scheme,
        [eps_a, eps_b],
        [alpha_a, alpha_b],
        softening,
        tolerance,
        max_iterations,
        acceleration,
        halvings,
        solver,
        cond_max,
        growth,
        max_rejects,
    )
