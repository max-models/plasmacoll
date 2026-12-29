"""The implicit Landau step of every cell.

The NumPy version of the ``landau_step`` kernel: the array operations of
`plasmacoll.landau`, over all cells at once. ``landau_step_cpp.cpp`` is the C++ version with
the same arguments, which solves one cell after the other.
"""

# mypy: ignore-errors

from typing import TypeVar

import numpy as np

#: The element type of the velocities, float32 or float64; the arithmetic is in float64.
S = TypeVar("S", "float32", "float64")  # noqa: F821 -- kernel types
#: The element type of the weights, likewise.
W = TypeVar("W", "float32", "float64")  # noqa: F821 -- kernel types


def landau_step(
    start_a: "int64[:]",
    start_b: "int64[:]",
    velocities_a: "S[:,:]",
    velocities_b: "S[:,:]",
    weights_a: "W[:]",
    weights_b: "W[:]",
    coef: "float[:]",
    widths: "float[:,:]",
    alphas: "float[:,:]",
    constants: "float[:]",
    limits: "int64[:]",
    same: int,
    discrete_gradient: int,
    result: "float[:]",
) -> None:
    """Move the markers of two species, or of one with ``same``, by one implicit step.

    ``start_a`` and ``start_b`` hold the first marker of every cell and the number of markers,
    ``velocities_*`` the velocities ``(3, N)`` of the markers sorted by cell, changed in place.
    Per cell: ``coef`` is ``c_ab / V``, ``widths`` ``(2, C)`` the Gaussian widths of the
    species and ``alphas`` ``(2, C)`` their self weights. ``constants`` are the masses of the
    two species, the time step, the softening (in Gaussian widths), the tolerance, the
    round-off below which a change that stops falling has converged, and the smallest
    determinant of a block that is inverted. ``limits`` are the most evaluations of a step,
    the depth of the Anderson acceleration, how often a step is halved, and the iterations
    without a smaller change after which it stalls. With ``same`` the arrays of ``b`` are
    those of ``a``. ``discrete_gradient`` is 1 for that scheme, 0 for the midpoint one.

    ``result`` gets the number of evaluations, the largest of all cells for every step and
    half step, and the largest last change of a cell that did not converge (0: all did).
    """
    from plasmacoll import landau
    from plasmacoll.coulomb import CellMarkers

    if tuple(constants[5:7]) != (landau.ROUND_OFF, landau.MIN_DETERMINANT):
        raise ValueError(
            "the array operations take these limits from plasmacoll.landau"
        )
    count = 1 if same else 2
    parts = zip(
        (start_a, start_b)[:count],
        (velocities_a, velocities_b)[:count],
        (weights_a, weights_b)[:count],
        constants[:count],
        strict=True,
    )
    num_cells = coef.shape[0]
    species = [
        CellMarkers.from_sorted(
            velocities[:, : start[-1]],
            weights[: start[-1]],
            np.repeat(np.arange(num_cells), np.diff(start)),
            num_cells,
            float(mass),
            0.0,
        )
        for start, velocities, weights, mass in parts
    ]
    result[0], result[1] = landau._implicit(
        species,
        [(0, 0)] if same else [(0, 1), (1, 0)],
        coef,
        float(constants[2]),
        "discrete_gradient" if discrete_gradient else "midpoint",
        list(widths[:count]),
        list(alphas[:count]),
        float(constants[3]),
        float(constants[4]),
        *(int(limit) for limit in limits[:3]),
    )
