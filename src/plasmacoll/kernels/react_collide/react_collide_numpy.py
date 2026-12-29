"""The reactions of the markers of two species, per cell.

The NumPy version of the ``react_collide`` kernel; ``react_collide_cpp.cpp`` and
``react_collide_cuda.cu`` are the C++ and CUDA versions with the same arguments. Those take
the candidates of a cell one after the other; here the candidates of all cells are grouped
into rounds that share no marker, which gives the same result.
"""

# mypy: ignore-errors

from collections.abc import Sequence
from typing import TypeVar

import cunumpy as xp
import numpy as np
from cunumpy.rng import philox4x32_10

from plasmacoll.constants import ELEMENTARY_CHARGE

#: The element type of the velocities, float32 or float64; the arithmetic is in float64.
S = TypeVar("S", "float32", "float64")  # noqa: F821 -- kernel types
#: The element type of the weights, likewise.
W = TypeVar("W", "float32", "float64")  # noqa: F821 -- kernel types

HARTREE_EV = 27.211386245988

#: The codes of the kinds, scattering models and energy sharings (``react_cell.cuh``).
KINDS = {
    "elastic": 0,
    "charge_transfer": 1,
    "neutralization": 2,
    "recombination": 3,
    "detachment": 4,
    "electron_ionization": 5,
    "ion_ionization": 6,
}
SCATTERING = {"isotropic": 0, "vahedi_surendra": 1, "okhrimovskyy": 2}
SHARING = {"equal": 0, "uniform": 1, "opal": 2}
#: The purposes of the random numbers of a candidate (``react_cell.cuh``).
CANDIDATE, ANGLE, SECOND_ANGLE, SHARE = range(4)


def _directions(
    model: str, energy_ev: np.ndarray, uniforms: Sequence[np.ndarray], g: np.ndarray
) -> np.ndarray:
    """Return unit vectors ``(3, N)`` at the angle of the model about ``g`` (isotropic: any)."""
    first, second = uniforms
    if model == "vahedi_surendra":
        small = energy_ev < 1.0e-6
        safe = np.where(small, 1.0, energy_ev)
        cosine = (2.0 + safe - 2.0 * (1.0 + safe) ** first) / safe
        cosine = np.where(small, 1.0 - 2.0 * first, cosine)
    elif model == "okhrimovskyy":
        scaled = 4.0 * energy_ev / HARTREE_EV
        xi = scaled / (1.0 + scaled)
        cosine = 1.0 - 2.0 * first * (1.0 - xi) / (1.0 + xi * (1.0 - 2.0 * first))
    else:
        cosine = 1.0 - 2.0 * first
    cosine = np.clip(cosine, -1.0, 1.0)
    sine = np.sqrt(1.0 - cosine**2)
    a, b = sine * np.cos(2.0 * np.pi * second), sine * np.sin(2.0 * np.pi * second)
    if model == "isotropic":
        return np.stack([a, b, cosine])
    # e1 = axis x g / |axis x g|, axis the coordinate axis least aligned with g
    axis = np.zeros_like(g)
    axis[0] = np.abs(g[0]) <= 0.9
    axis[1] = 1.0 - axis[0]
    e1 = np.cross(axis, g, axis=0)
    e1 /= np.linalg.norm(e1, axis=0)
    return cosine * g + a * e1 + b * np.cross(g, e1, axis=0)


def _secondary_fraction(
    sharing: str, width: float, residual: np.ndarray, uniform: np.ndarray
) -> np.ndarray:
    """Return the fraction of the energy ``residual`` that the secondary electron gets."""
    if sharing == "equal":
        return np.full(residual.shape, 0.5)
    if sharing == "uniform":
        return uniform
    safe = np.where(residual > 0.0, residual, 1.0)
    fraction = width * np.tan(uniform * np.arctan(safe / (2.0 * width))) / safe
    return np.where(residual > 0.0, fraction, 0.0)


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


def _words(seed: int, cell: np.ndarray, k: np.ndarray) -> list[np.ndarray]:
    """Return the first two words of 32 random bits of every candidate."""
    counter = 4 * k + CANDIDATE
    parts = (counter, counter >> 32, cell, cell >> 32)
    words = philox4x32_10(
        np.stack([part & 0xFFFFFFFF for part in parts], axis=-1),
        seed & 0xFFFFFFFF,
        seed >> 32,
    )
    return [words[:, n].astype(np.int64) for n in range(2)]


def _pairs(
    offsets, every_pair, start_a, start_b, same, seed, cell, k
) -> tuple[np.ndarray, np.ndarray]:
    """Return the markers of every candidate."""
    words = _words(seed, cell, k)
    count_a = (start_a[1:] - start_a[:-1])[cell]
    count_b = (start_b[1:] - start_b[:-1])[cell]
    first = (words[0] * count_a) >> 32
    if same:
        second = (words[1] * (count_a - 1)) >> 32
        second += second >= first
    else:
        second = (words[1] * count_b) >> 32
    first += start_a[cell]
    second += start_b[cell]
    for c in np.flatnonzero(every_pair):
        # every pair of the cell once, in a random order (Fisher-Yates)
        slots = slice(int(offsets[c]), int(offsets[c + 1]))
        rows_a = np.arange(int(start_a[c]), int(start_a[c + 1]))
        rows_b = np.arange(int(start_b[c]), int(start_b[c + 1]))
        grid_a, grid_b = np.meshgrid(rows_a, rows_b, indexing="ij")
        keep = grid_a < grid_b if same else np.ones(grid_a.shape, dtype=bool)
        order = np.arange(slots.stop - slots.start)
        left = order.size - order
        for n, step in enumerate(((words[0][slots] * left) >> 32).tolist()):
            order[n], order[n + step] = order[n + step], order[n]
        first[slots], second[slots] = grid_a[keep][order], grid_b[keep][order]
    return first, second


def react_collide(
    offsets: "int64[:]",
    every_pair: "int64[:]",
    start_a: "int64[:]",
    start_b: "int64[:]",
    velocities_a: "S[:,:]",
    velocities_b: "S[:,:]",
    weights_a: "W[:]",
    weights_b: "W[:]",
    sigma_g_max: "float[:]",
    weight_max: "float[:]",
    table_energy: "float[:]",
    table_sigmas: "float[:]",
    seed: int,
    kind: int,
    scattering: int,
    sharing: int,
    same: int,
    constants: "float[:]",
    counts: "int64[:]",
    violations: "int64[:]",
    below: "int64[:]",
    energy_change: "float[:]",
    event_a: "int64[:]",
    event_b: "int64[:]",
    event_split: "int64[:]",
    event_weight: "float[:]",
    event_velocity: "float[:,:]",
) -> None:
    """React the candidate pairs of every cell one after the other, in place.

    Cell ``c`` holds the markers ``start_a[c]`` to ``start_a[c + 1] - 1`` of species a and
    likewise of b (with ``same`` the arrays of b are those of a), and has ``offsets[c + 1]
    - offsets[c]`` candidates: random pairs, or with ``every_pair[c]`` every pair once in
    a random order, of which there must be as many. A candidate reacts with the
    probability ``max(w_a, w_b) sigma g / (sigma_g_max[c] weight_max[c])``, ``sigma`` from
    the table ``table_energy`` (eV), ``table_sigmas`` (m^2), with the weights and
    velocities that the earlier ones left. The random numbers are a function of ``seed``
    (new for every call), the cell and the candidate.

    ``kind``, ``scattering`` and ``sharing`` are the codes of `KINDS`, `SCATTERING` and
    `SHARING`. ``constants`` holds the masses of a and b and that of the lookup energy
    (kg), the threshold of the cross section (eV), the energy loss, the energy release and
    the width of the Opal sharing (J), the two masses that the products of a
    neutralization fly apart with, and the masses of the three velocities an event writes
    (0 for one without a product).

    Written per cell: the events ``counts``, the candidates above the bound
    ``violations``, those ``below`` the energy loss, and the ``energy_change`` (J). The
    events of cell ``c`` are in the slots from ``offsets[c]``: the markers ``event_a`` and
    ``event_b`` (-1 in the slots without an event), ``event_split`` (1 if a part of
    marker a was split off, plus 2 for b), the weight ``event_weight`` and three
    velocities ``event_velocity`` ``(9, slots)``: the new one of a (or its product), that
    of b (or its product), and that of the electron.
    """
    name = next(key for key, code in KINDS.items() if code == kind)
    model = next(key for key, code in SCATTERING.items() if code == scattering)
    share = next(key for key, code in SHARING.items() if code == sharing)
    mass_a, mass_b, energy_mass, threshold, loss, release, width = constants[:7]
    split_a, split_b, *product_mass = constants[7:]
    if same:
        velocities_b, weights_b = velocities_a, weights_a
    num_cells = every_pair.shape[0]
    total = mass_a + mass_b
    reduced = mass_a * mass_b / total
    cell = np.repeat(np.arange(num_cells), np.diff(offsets))
    k = np.arange(cell.size) - offsets[cell]
    first, second = _pairs(
        offsets, every_pair, start_a, start_b, bool(same), seed, cell, k
    )
    uniform = xp.rng.philox_uniform2(seed, cell, 4 * k + CANDIDATE)[1]
    reacted = np.zeros(cell.size, dtype=bool)
    split = np.zeros(cell.size, dtype=np.int64)
    weight = np.zeros(cell.size)
    new = np.zeros((9, cell.size))
    violations[...] = 0
    below[...] = 0
    energy_change[...] = 0.0

    def change(v, w, rows, taken, u) -> np.ndarray:
        """Give the weight ``taken`` of the markers the velocities ``u``; return the split ones."""
        whole = w[rows] <= taken
        v[:, rows[whole]] = u[:, whole]
        w[rows[~whole]] -= taken[~whole]
        return ~whole

    def take(w, rows, taken) -> None:
        w[rows] = np.where(w[rows] <= taken, 0.0, w[rows] - taken)

    for c in _rounds(first, second, bool(same)):
        i, j, home = first[c], second[c], cell[c]
        va = np.asarray(velocities_a[:, i], dtype=float)
        vb = np.asarray(velocities_b[:, j], dtype=float)
        wa = np.asarray(weights_a[i], dtype=float)
        wb = np.asarray(weights_b[j], dtype=float)
        speed = np.sqrt(np.sum((va - vb) ** 2, axis=0))
        lookup = 0.5 * energy_mass * speed**2 / ELEMENTARY_CHARGE
        sigma = np.interp(lookup, table_energy, table_sigmas)
        sigma_g = np.where(lookup < threshold, 0.0, sigma) * speed
        bound = sigma_g_max[home]
        ratio = np.where(bound > 0.0, sigma_g / np.where(bound > 0.0, bound, 1.0), 0.0)
        np.add.at(violations, home, ratio > 1.0 + 1e-9)
        taken = np.minimum(wa, wb)
        accept = (uniform[c] * weight_max[home] < ratio * np.maximum(wa, wb)) & (
            taken > 0.0
        )
        available = (
            0.5 * (mass_a if name == "electron_ionization" else reduced) * speed**2
        )
        if loss > 0.0:
            forbidden = accept & (available < loss)
            np.add.at(below, home, forbidden)
            accept &= ~forbidden
        c, i, j, home = c[accept], i[accept], j[accept], home[accept]
        va, vb, speed, lookup = (
            va[:, accept],
            vb[:, accept],
            speed[accept],
            lookup[accept],
        )
        taken, residual = taken[accept], np.maximum(available[accept] - loss, 0.0)
        if c.size == 0:
            continue
        g = va - vb
        centre = (mass_a / total) * va + (mass_b / total) * vb
        moving = speed > 0.0
        along = np.where(
            moving, g / np.where(moving, speed, 1.0), [[0.0], [0.0], [1.0]]
        )

        def numbers(purpose: int, home=home, k=k[c]) -> Sequence[np.ndarray]:
            return xp.rng.philox_uniform2(seed, home, 4 * k + purpose)

        u = [va, vb, np.zeros_like(va)]
        if name in ("elastic", "charge_transfer"):
            turned = (
                -g
                if name == "charge_transfer"
                else speed * _directions(model, lookup, numbers(ANGLE), along)
            )
            u[0] = centre + (mass_b / total) * turned
            u[1] = centre - (mass_a / total) * turned
            split[c] += change(velocities_a, weights_a, i, taken, u[0])
            split[c] += 2 * change(velocities_b, weights_b, j, taken, u[1])
        elif name == "neutralization":
            if release > 0.0:
                both = split_a + split_b
                energy = 0.5 * reduced * speed**2 + release
                apart = np.sqrt(2.0 * energy * both / (split_a * split_b))
                apart = apart * _directions("isotropic", lookup, numbers(ANGLE), along)
                u[0] = centre + (split_b / both) * apart
                u[1] = centre - (split_a / both) * apart
        elif name == "detachment":
            fast = np.sqrt(2.0 * residual / product_mass[2])
            u[2] = centre + fast * _directions(
                "isotropic", lookup, numbers(ANGLE), along
            )
        elif name != "recombination":
            fraction = _secondary_fraction(share, width, residual, numbers(SHARE)[0])
            secondary = fraction * residual
            primary = residual - secondary
            fast = np.sqrt(2.0 * secondary / product_mass[2])
            if name == "electron_ionization":
                u[0] = vb + np.sqrt(2.0 * primary / mass_a) * _directions(
                    model, primary / ELEMENTARY_CHARGE, numbers(ANGLE), along
                )
                u[2] = vb + fast * _directions(
                    model, secondary / ELEMENTARY_CHARGE, numbers(SECOND_ANGLE), along
                )
            else:
                apart = np.sqrt(2.0 * primary / reduced) * along
                u[0] = centre + (mass_b / total) * apart
                u[1] = centre - (mass_a / total) * apart
                u[2] = centre + fast * _directions(
                    "isotropic", lookup, numbers(ANGLE), along
                )
            split[c] += change(velocities_a, weights_a, i, taken, u[0])
        if name in ("neutralization", "recombination", "detachment"):
            take(weights_a, i, taken)
        if name not in ("elastic", "charge_transfer", "detachment"):
            take(weights_b, j, taken)
        gain = sum(
            mass * np.sum(x**2, axis=0) for mass, x in zip(product_mass, u, strict=True)
        )
        gain = gain - mass_a * np.sum(va**2, axis=0)
        if name != "detachment":
            gain = gain - mass_b * np.sum(vb**2, axis=0)
        np.add.at(energy_change, home, 0.5 * taken * gain)
        reacted[c] = True
        weight[c] = taken
        new[:, c] = np.concatenate(u)

    events = np.flatnonzero(reacted)
    counts[...] = np.bincount(cell[events], minlength=num_cells)
    before = np.cumsum(counts) - counts
    slots = offsets[cell[events]] + np.arange(events.size) - before[cell[events]]
    event_a[...] = -1
    event_a[slots], event_b[slots] = first[events], second[events]
    event_split[slots], event_weight[slots] = split[events], weight[events]
    event_velocity[:, slots] = new[:, events]
