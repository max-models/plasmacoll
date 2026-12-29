"""The null-collision Monte Carlo step of the candidates of one species.

The NumPy version of the ``mcc_collide`` kernel, run without a C++ compiler;
``mcc_collide_cpp.cpp`` is the C++ version with the same arguments.
`MonteCarloCollisions.collide` calls the kernel for tabulated cross sections
(`MonteCarloCollisions.kernel_plan`). The random numbers are a function of the seed and the
marker, the same in every version.
"""

# mypy: ignore-errors

from collections.abc import Sequence
from typing import TypeVar

import cunumpy as xp
import numpy as np

from plasmacoll.constants import ELEMENTARY_CHARGE
from plasmacoll.kernels.collision_math import (
    SCATTERING,
    SHARING,
    directions,
    secondary_fraction,
)

#: The element type of the velocity rows: float32 or float64 storage (the markers'
#: precision), the arithmetic in float64 for both.
S = TypeVar("S", "float32", "float64")  # noqa: F821 -- kernel types

#: The golden ratio's fractional part.
GOLDEN_STEP = 0.6180339887498949

#: The codes of the kinds of processes, by their kinematics (``mcc_event.cuh``).
KINDS = {
    "scatter": 0,
    "backscatter": 1,
    "ionization": 2,
    "ion_ionization": 3,
    "beam_ionization": 4,
    "detachment": 5,
    "dissociative_recombination": 6,
    "transfer": 7,
}
#: The counters of the random numbers of a marker (``mcc_event.cuh``).
PROCESS, ANGLE, SECOND_ANGLE, NEUTRAL = range(4)
FORCED = 2**40


def _event(
    kind: str,
    scattering: str,
    sharing: str,
    lookup_mass: float,
    loss: float,
    width: float,
    neutral_mass: float,
    first_mass: float,
    second_mass: float,
    mass: float,
    v: np.ndarray,
    w: np.ndarray,
    share: np.ndarray,
    uniforms: Sequence[Sequence[np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the velocities ``(3, N)`` of the markers and of the two products."""
    total_mass = mass + neutral_mass
    reduced_mass = mass * neutral_mass / total_mass
    relative = v - w
    squared = np.sum(relative**2, axis=0)
    g = np.sqrt(squared)
    center = (mass * v + neutral_mass * w) / total_mass
    axis = np.where(
        g > 0.0, relative / np.where(g > 0.0, g, 1.0), [[0.0], [0.0], [1.0]]
    )
    angle, second_angle = uniforms
    incident, first, second = v, v, w

    def isotropic() -> np.ndarray:
        return directions("isotropic", g, angle, axis)

    if kind == "scatter":
        energy = 0.5 * lookup_mass * squared / ELEMENTARY_CHARGE
        speed = np.sqrt(np.maximum(squared - 2.0 * loss / reduced_mass, 0.0))
        along = directions(scattering, energy, angle, axis)
        incident = center + neutral_mass / total_mass * speed * along
    elif kind == "backscatter":
        incident = center - neutral_mass / total_mass * relative
    elif kind == "ionization":
        residual = np.maximum(0.5 * mass * squared - loss, 0.0)
        part = secondary_fraction(sharing, width, residual, share)
        primary, secondary = (1.0 - part) * residual, part * residual
        incident = w + np.sqrt(2.0 * primary / mass) * directions(
            scattering, primary / ELEMENTARY_CHARGE, angle, axis
        )
        first = w + np.sqrt(2.0 * secondary / first_mass) * directions(
            scattering, secondary / ELEMENTARY_CHARGE, second_angle, axis
        )
    elif kind == "ion_ionization":
        residual = np.maximum(0.5 * reduced_mass * squared - loss, 0.0)
        secondary = residual * secondary_fraction(sharing, width, residual, share)
        apart = np.sqrt(2.0 * (residual - secondary) / reduced_mass) * axis
        incident = center + neutral_mass / total_mass * apart
        second = center - mass / total_mass * apart
        first = center + np.sqrt(2.0 * secondary / first_mass) * isotropic()
    elif kind == "beam_ionization":
        if first_mass > 0.0:
            most = 2.0 * first_mass * squared
            energy = width * np.tan(share * np.arctan(most / width))
            first = w + np.sqrt(2.0 * energy / first_mass) * isotropic()
    elif kind == "detachment":
        residual = np.maximum(0.5 * reduced_mass * squared - loss, 0.0)
        first = center + np.sqrt(2.0 * residual / first_mass) * isotropic()
    elif kind == "dissociative_recombination":
        whole = first_mass + second_mass
        middle = (mass * v + neutral_mass * w) / whole
        energy = (
            0.5 * mass * np.sum(v**2, axis=0)
            + 0.5 * neutral_mass * np.sum(w**2, axis=0)
            - loss
            - 0.5 * whole * np.sum(middle**2, axis=0)
        )
        energy = np.maximum(energy, 0.0)
        apart = np.sqrt(2.0 * energy * whole / (first_mass * second_mass)) * isotropic()
        first = middle + second_mass / whole * apart
        second = middle - first_mass / whole * apart
    return incident, first, second


def mcc_collide(
    vx_all: "S[:]",
    vy_all: "S[:]",
    vz_all: "S[:]",
    stride: int,
    weights: "float[:]",
    candidates: "int64[:]",
    seed: int,
    stratum: float,
    density_factor: "float[:,:]",
    thermal_factor: "float[:,:]",
    nu_max: float,
    dt: float,
    mass: float,
    background_mass: "float[:]",
    background_thermal: "float[:]",
    background_drift: "float[:,:]",
    kind: "int64[:]",
    scattering: "int64[:]",
    background: "int64[:]",
    third_body: "int64[:]",
    density: "float[:]",
    boost: "float[:]",
    recorded: "int64[:]",
    removes: "int64[:]",
    lookup_mass: "float[:]",
    loss: "float[:]",
    threshold: "float[:]",
    sharing: "int64[:]",
    sharing_width: "float[:]",
    product_mass: "float[:,:]",
    table_start: "int64[:]",
    table_length: "int64[:]",
    table_energy: "float[:]",
    table_sigmas: "float[:]",
    counts: "int64[:]",
    weight_sums: "float[:]",
    event_marker: "int64[:]",
    event_process: "int64[:]",
    event_velocity: "float[:,:]",
    energy_change: "float[:]",
) -> None:
    """Collide the ``candidates`` of one species with a real or the null process.

    The candidates were drawn with ``1 - exp(-nu_max dt)``. One whose frequencies sum to
    ``nu`` collides if its first uniform number, times that probability, is below
    ``1 - exp(-nu dt)``: so a marker collides with this probability in a step, whatever
    the bound. The process is drawn in proportion to its frequency.

    ``vx_all``, ``vy_all``, ``vz_all`` are the velocity components of the markers, updated in
    place: those of marker ``i`` are the elements ``i * stride`` (1 for component rows, 3 for
    markers stored as ``(N, 3)``, whose three arrays overlap). ``seed`` is that of the random
    numbers, new for every call: marker ``i`` uses the stream ``i`` of the counter-based
    generator (`cunumpy.rng.philox_uniform2`), with the counters 0 (the process and the energy
    sharing), 1 and 2 (the directions), from 3 (the velocities of the neutrals, normal number
    ``3 b + axis`` for background ``b``, two per counter) and ``2^40`` (forced events).
    With ``stratum`` in ``[0, 1)`` the process number of candidate ``c`` is
    ``frac(stratum + c phi)`` instead, ``phi`` the golden ratio's fractional part; -1 for
    independent ones.

    ``density_factor`` ``(B, C)`` is the factor of each background's density where the candidate
    is, or ``(B, 0)`` when every background is uniform, and ``thermal_factor`` likewise that of
    its thermal speed. ``B`` is the number of backgrounds, ``C`` that of the candidates.

    Per process: its ``kind`` (`KINDS`), ``scattering`` model, ``background``, ``third_body``
    (the background whose density factor enters too, or -1), ``density`` (that of the frequency:
    with those of the third body and the boost), ``boost``, whether its events are ``recorded``
    and whether it ``removes`` the marker, the mass of its lookup energy, its energy ``loss``
    (J, negative if gained), ``threshold`` (eV), energy ``sharing`` and its width (J), the
    masses ``product_mass`` ``(P, 2)`` of the products (0 for none), and its table in
    ``table_energy`` and ``table_sigmas``.

    ``counts`` gets the collisions per process, the null collisions, the bound violations, the
    number of recorded events and the forced events per process; ``weight_sums`` the summed
    ``weights`` of the markers that collided per process (the physical events). A recorded event
    writes its marker, its process (plus the number of processes if it is forced) and nine
    velocity components: that of the neutral, then of the electron (ionizations, detachment) or
    the first fragment (dissociative recombination), else the marker's before the collision,
    then of the ion (ionization by another species) or the second fragment.
    ``energy_change[0]`` gets the change of the markers' kinetic energy (J, with their weights),
    a removed one having none.
    """
    num_processes = kind.shape[0]
    rows = (vx_all, vy_all, vz_all)
    v = np.stack([row[candidates * stride] for row in rows]).astype(float)
    process, share = xp.rng.philox_uniform2(seed, candidates, PROCESS)
    if stratum >= 0.0:
        process = (stratum + GOLDEN_STEP * np.arange(candidates.shape[0])) % 1.0
    partner = np.empty((background_mass.shape[0], 3, candidates.shape[0]))
    for n in range(3 * background_mass.shape[0]):
        normal = xp.rng.philox_normal2(seed, candidates, NEUTRAL + n // 2)[n % 2]
        thermal = background_thermal[n // 3]
        if thermal_factor.shape[1] > 0:
            thermal = thermal * thermal_factor[n // 3]
        partner[n // 3, n % 3] = background_drift[n // 3, n % 3] + thermal * normal
    frequency = np.zeros((num_processes, candidates.shape[0]))
    for p in range(num_processes):
        speed = np.sqrt(np.sum((v - partner[background[p]]) ** 2, axis=0))
        energy = 0.5 * lookup_mass[p] * speed**2 / ELEMENTARY_CHARGE
        table = slice(table_start[p], table_start[p] + table_length[p])
        sigma = np.interp(energy, table_energy[table], table_sigmas[table])
        local = density[p]
        if density_factor.shape[1] > 0:
            local = local * density_factor[background[p]]
            if third_body[p] >= 0:
                local = local * density_factor[third_body[p]]
        frequency[p] = np.where(energy < threshold[p], 0.0, local * sigma * speed)
    cumulative = np.cumsum(frequency, axis=0)
    total = cumulative[-1]
    counts[num_processes + 1] += np.count_nonzero(total > nu_max * (1.0 + 1.0e-9))
    candidate = -np.expm1(-nu_max * dt)
    collision = -np.expm1(-total * dt)
    reach = process * candidate
    real = reach < collision
    # a total above the bound: every candidate collides
    limit = np.where(real, np.minimum(collision, candidate), 1.0)
    below = real & (reach / limit * total < cumulative)
    chosen = np.where(np.any(below, axis=0), np.argmax(below, axis=0), -1)
    counts[num_processes] += np.count_nonzero(chosen < 0)
    records = []
    for p in range(num_processes):
        c = np.flatnonzero(chosen == p)
        if c.size == 0:
            continue
        i, before, w = candidates[c], v[:, c], partner[background[p]][:, c]
        after, first, second = _event(
            list(KINDS)[kind[p]],
            list(SCATTERING)[scattering[p]],
            list(SHARING)[sharing[p]],
            lookup_mass[p],
            loss[p],
            sharing_width[p],
            background_mass[background[p]],
            *product_mass[p],
            mass,
            before,
            w,
            share[c],
            [xp.rng.philox_uniform2(seed, i, n) for n in (ANGLE, SECOND_ANGLE)],
        )
        # a forced event only makes products: the marker stays as it is
        forced = np.zeros(c.size, dtype=bool)
        if boost[p] > 1.0:
            forced = xp.rng.philox_uniform2(seed, i, FORCED)[0] * boost[p] >= 1.0
        if recorded[p]:
            code = np.where(forced, p + num_processes, p)
            records.append((c, i, code, np.concatenate([w, first, second])))
        counts[num_processes + 3 + p] += np.count_nonzero(forced)
        counts[p] += np.count_nonzero(~forced)
        i, before, after = i[~forced], before[:, ~forced], after[:, ~forced]
        weight_sums[p] += np.sum(weights[i])
        gained = 0.0 if removes[p] else np.sum(after**2, axis=0)
        gained = gained - np.sum(before**2, axis=0)
        energy_change[0] += 0.5 * mass * np.sum(weights[i] * gained)
        if not removes[p]:
            for row, new in zip(rows, after, strict=True):
                row[i * stride] = new
    if records:
        c, i, code, velocity = (
            np.concatenate(part, axis=-1) for part in zip(*records, strict=True)
        )
        order = np.argsort(c)
        event_marker[: c.size] = i[order]
        event_process[: c.size] = code[order]
        event_velocity[:, : c.size] = velocity[:, order]
        counts[num_processes + 2] += c.size
