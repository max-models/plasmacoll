"""The random numbers of the kernels: the generator and the distributions they give."""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from plasmacoll import coulomb, dsmc
from plasmacoll.coulomb import CellMarkers
from plasmacoll.kernels.coulomb_collide_intra import kernel as INTRA
from plasmacoll.kernels.philox_pyccel import random_bits, to_uniform
from plasmacoll.mcc import draw_seed, make_rng


@pytest.mark.parametrize("seed", [0, 42, 2**63 - 2])
def test_the_generator_is_the_philox_of_cunumpy(seed) -> None:
    for cell in (0, 7, 2**40 + 3):
        for counter in (0, 5, 2**33 + 1):
            w0, w1, w2, w3 = random_bits(seed, cell, counter)
            expected = xp.rng.philox_uniform2(seed, cell, counter)
            assert to_uniform(w0, w1) == float(expected[0])
            assert to_uniform(w2, w3) == float(expected[1])


def test_seeds_repeat_with_the_generator() -> None:
    first, second = make_rng(3), make_rng(3)
    seeds = [draw_seed(first) for _ in range(5)]
    assert seeds == [draw_seed(second) for _ in range(5)]
    assert len(set(seeds)) == 5 and all(0 <= seed < 2**63 for seed in seeds)


@pytest.mark.parametrize("version", ["cpp", "pyccel"])
def test_every_permutation_of_a_cell_is_as_likely(version) -> None:
    """Four markers per cell: the 24 orders, each in a 24th of 240 000 cells."""
    cells = 240_000
    order = np.empty(4 * cells, dtype=np.int64)
    host: Any = INTRA.host_kernel
    assert host.kernel.get(version) is not None
    with xp.kernels.use_host_kernel_implementation(version):
        INTRA(
            np.zeros(cells), 4 * np.arange(cells + 1), np.zeros((3, 4 * cells)),
            np.ones(4 * cells), order, 99, 1.0, 1,
        )  # fmt: skip
    places = order.reshape(cells, 4) - 4 * np.arange(cells)[:, None]
    counts = np.unique(places @ np.array([64, 16, 4, 1]), return_counts=True)[1]
    assert counts.size == 24
    # chi squared of 23 degrees of freedom: mean 23, standard deviation 6.8
    assert np.sum((counts - 10_000.0) ** 2) / 10_000.0 < 60.0


def _cells(count: int, weights=None) -> CellMarkers:
    rng = np.random.default_rng(5)
    per_cell = 10
    keys = np.repeat(np.arange(count // per_cell), per_cell)
    weights = np.ones(count) if weights is None else weights
    velocities = rng.normal(size=(3, count)) * 1.0e3
    return CellMarkers.from_sorted(
        velocities, weights, keys, count // per_cell, 6.6e-26, 1.6e-19
    )


on_the_host = pytest.mark.skipif(
    xp.get_backend() == "cupy", reason="host kernels: NumPy arrays"
)


@on_the_host
@pytest.mark.parametrize("name", ["coulomb", "dsmc"])
def test_the_step_does_not_depend_on_the_threads(name) -> None:
    """The numbers belong to the cell: one or four threads, the same velocities."""
    molecule = dsmc.Molecule("Ar", 6.6e-26, 4.0e-10, 0.81)
    results = []
    # the first step loads the kernel, and with it the OpenMP that the limit applies to
    for threads in (None, 1, 4):
        cells = _cells(20_000, np.full(20_000, 1.0e12))
        start = cells.velocities.copy()
        rng = np.random.default_rng(1)
        with threadpool_limits(threads, user_api="openmp"):
            if name == "coulomb":
                coulomb.collide_intra(cells, 1.0e-6, 1.0e-6, rng=rng)
            else:
                dsmc.collide_intra(cells, molecule, 1.0e-6, 1.0e-6, rng=rng)
        assert not np.array_equal(cells.velocities, start)
        results.append(cells.velocities)
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[1], results[2])


@on_the_host
def test_two_steps_and_two_seeds_draw_different_numbers() -> None:
    molecule = dsmc.Molecule("Ar", 6.6e-26, 4.0e-10, 0.81)
    rng = np.random.default_rng(1)
    steps = []
    for generator in (rng, rng, np.random.default_rng(2)):
        cells = _cells(2_000, np.full(2_000, 1.0e12))
        dsmc.collide_intra(cells, molecule, 1.0e-6, 1.0e-6, rng=generator)
        steps.append(cells.velocities)
    assert not np.array_equal(steps[0], steps[1])
    assert not np.array_equal(steps[0], steps[2])
