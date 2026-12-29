"""The implicit Landau step of every cell, half steps included.

The NumPy version of the ``landau_step`` kernel: the array operations of
:mod:`plasmacoll.landau`, all cells at once. ``landau_step_cpp.cpp`` is the C++ version with
the same arguments, one cell after the other.
"""

# mypy: ignore-errors

import numpy as np


def landau_step(
    start_a: "int64[:]",
    start_b: "int64[:]",
    velocities_a: "float[:,:]",
    velocities_b: "float[:,:]",
    weights_a: "float[:]",
    weights_b: "float[:]",
    masses: "float[:]",
    coef: "float[:]",
    widths: "float[:,:]",
    self_weights: "float[:,:]",
    numbers: "float[:]",
    limits: "int64[:]",
    changes: "float[:]",
    evaluations: "int64[:]",
) -> None:
    """Move the velocities ``(3, N)`` of one or two species by one implicit step.

    Cell ``c`` holds markers ``start_a[c]`` to ``start_a[c + 1] - 1`` of species ``a`` and
    likewise of ``b``. With one mass in ``masses`` the markers of ``a`` collide with each other
    and the arrays of ``b`` are not read, with two ``a`` collides with ``b``. ``coef`` is
    ``c_ab / V`` per cell; ``widths`` and ``self_weights`` are ``(species, cells)``.

    ``numbers`` holds ``dt``, the softening (in Gaussian widths), the tolerance,
    ``ROUND_OFF`` and ``MIN_DETERMINANT`` of :mod:`plasmacoll.landau`; ``limits`` whether the
    entropy gradient is Gonzalez's discrete one (1) or that at the midpoint (0), the most
    evaluations of a step, the depth of Anderson's acceleration, the most halvings and
    ``STALL``. Writes the last change of every cell in Gaussian widths (0 where the step
    converged, infinite where its rates are not numbers) and its evaluations.
    """
    # not at the top: plasmacoll.landau imports this kernel
    from plasmacoll.coulomb import CellMarkers
    from plasmacoll.landau import _implicit

    num_cells = start_a.shape[0] - 1
    species = [
        CellMarkers.from_sorted(
            velocities[:, : start[-1]],  # the rows may be longer than the markers used
            weights[: start[-1]],
            np.repeat(np.arange(num_cells), np.diff(start)),
            num_cells,
            mass,
            0.0,
        )
        for start, velocities, weights, mass in zip(
            (start_a, start_b),
            (velocities_a, velocities_b),
            (weights_a, weights_b),
            masses,
            strict=False,
        )
    ]
    dt, softening, tolerance = numbers[:3]
    discrete_gradient, max_iterations, acceleration, halvings = limits[:4]
    evaluations[...], changes[...] = _implicit(
        species,
        [(0, 0)] if len(species) == 1 else [(0, 1), (1, 0)],
        coef,
        dt,
        "discrete_gradient" if discrete_gradient else "midpoint",
        list(widths),
        list(self_weights),
        softening,
        tolerance,
        int(max_iterations),
        int(acceleration),
        int(halvings),
    )
