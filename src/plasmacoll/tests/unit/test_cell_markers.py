"""The markers sorted by cell: their sums per cell, and views of a larger marker store."""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import coulomb, dsmc, landau
from plasmacoll.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from plasmacoll.coulomb import CellMarkers, _whole_rows
from plasmacoll.kernels.cell_sums import kernel as CELL_SUMS

#: Markers per cell: empty cells at both ends and inside, a single marker, larger counts.
COUNTS = np.array([0, 1, 5, 0, 40, 23, 2, 0])


def _markers(counts=COUNTS, room=0, seed=0):
    """Velocities ``(3, n + room)``, weights and keys of the ``n`` markers of ``counts``."""
    rng = np.random.default_rng(seed)
    count = int(counts.sum())
    velocities = rng.normal(size=(3, count + room)) * 1.0e6
    keys = np.repeat(np.arange(len(counts)), counts)
    return velocities, rng.uniform(0.5, 1.5, count) * 1.0e12, keys


@pytest.mark.parametrize("version", ["cpp", "numpy"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("rows", [1, 3, 5])
@pytest.mark.parametrize("scale", [1, 400])
def test_cell_sums_match_a_sum_per_cell(version, dtype, rows, scale) -> None:
    """Weights only, one and three components; serial and split over the threads."""
    counts = COUNTS * scale
    velocities, weights, _ = _markers(counts, room=3)
    velocities, weights = velocities.astype(dtype), weights.astype(dtype)
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    sums = np.full((rows, len(counts)), np.nan)
    host: Any = CELL_SUMS.host_kernel
    assert host.kernel.get(version) is not None
    with xp.kernels.use_host_kernel_implementation(version):
        CELL_SUMS(starts, velocities, weights, sums)
    for cell in range(len(counts)):
        part = slice(starts[cell], starts[cell + 1])
        w = weights[part].astype(float)
        v = velocities[: max(rows - 2, 0), part].astype(float)
        expected = [w.sum(), *(w * v).sum(axis=1), (w * v * v).sum()][:rows]
        # a momentum is a sum of both signs: absolute, on the scale of its terms
        np.testing.assert_allclose(
            sums[:, cell], expected, rtol=1e-12, atol=1e-12 * w.sum() * 1.0e6
        )


def test_the_moments_of_the_cells() -> None:
    velocities, weights, keys = _markers()
    cells = CellMarkers.from_sorted(
        xp.asarray(velocities), xp.asarray(weights), xp.asarray(keys),
        len(COUNTS), ELECTRON_MASS, -ELEMENTARY_CHARGE,
    )  # fmt: skip
    np.testing.assert_array_equal(np.diff(xp.to_numpy(cells.cell_start)), COUNTS)
    assert cells.cell_start.dtype == np.int64
    np.testing.assert_allclose(
        xp.to_numpy(cells.weight), np.bincount(keys, weights, len(COUNTS)), rtol=1e-13
    )
    v, w = velocities[:, keys == 4], weights[keys == 4]
    mean = np.average(v, axis=1, weights=w)
    spread = np.average(np.sum((v - mean[:, None]) ** 2, axis=0), weights=w)
    expected = ELECTRON_MASS * spread / (3.0 * ELEMENTARY_CHARGE)
    assert float(cells.temperature()[4]) == pytest.approx(expected, rel=1e-12)
    assert float(cells.temperature(floor=0.5)[0]) == 0.5  # an empty cell


@pytest.mark.parametrize("wrong", [-1, 8])
def test_a_key_outside_the_cells_is_refused(wrong) -> None:
    keys = np.sort(np.array([0, 3, wrong]))
    with pytest.raises(ValueError, match="0 .. 7"):
        CellMarkers.from_sorted(np.zeros((3, 3)), np.ones(3), keys, 8, 1.0, 1.0)


def test_no_markers_at_all() -> None:
    cells = CellMarkers.from_sorted(
        np.zeros((3, 0)), np.zeros(0), np.zeros(0, dtype=np.int64), 4, 1.0, 1.0
    )
    np.testing.assert_array_equal(cells.cell_start, np.zeros(5))
    np.testing.assert_array_equal(cells.moments, np.zeros((5, 4)))


def test_whole_rows_views_the_store_without_a_copy() -> None:
    store = np.arange(30.0).reshape(3, 10)
    for view in (store[:, :7], store[:, 2:9], store[:, :1]):
        rows = _whole_rows(view)
        assert rows.shape == store.shape and rows.flags.c_contiguous
        assert np.shares_memory(rows, view)
        np.testing.assert_array_equal(rows[:, : view.shape[1]][:, :1], view[:, :1])
    # not component rows of a store: left as they are
    for other in (store, store[:, ::2], store.T, np.asfortranarray(store), store[0]):
        assert _whole_rows(other) is other


def _step(name: str, velocities, weights, keys) -> None:
    """One step of an operator with random numbers of a fixed seed."""
    rng = np.random.default_rng(3)
    arguments = (keys, len(COUNTS), ELECTRON_MASS, -ELEMENTARY_CHARGE)
    cells = CellMarkers.from_sorted(velocities, weights, *arguments)
    if name == "coulomb":
        coulomb.collide_intra(cells, 1.0e-9, 1.0e-6, rng=rng)
    elif name == "dsmc":
        molecule = dsmc.Molecule("e", ELECTRON_MASS, 4.0e-10, 0.75)
        assert dsmc.collide_intra(cells, molecule, 1.0e-6, 1.0e-6, rng=rng).sum() > 0
    else:
        landau.collide_intra(cells, 1.0e-9, 1.0e-6)


@pytest.mark.skipif(xp.get_backend() == "cupy", reason="host kernels: NumPy arrays")
@pytest.mark.parametrize("version", ["cpp", "pyccel", "numpy"])
@pytest.mark.parametrize("name", ["coulomb", "dsmc", "landau"])
@pytest.mark.parametrize("layout", ["view", "columns"])
def test_markers_in_a_larger_store(name, version, layout) -> None:
    """A view of a store collides as a compact copy does, and the rest stays untouched."""
    store, weights, keys = _markers(room=11, seed=2)
    count = len(keys)
    compact = store[:, :count].copy()
    if layout == "columns":  # marker-major: no component rows, collided in a copy
        store = np.asfortranarray(store)
    before = store.copy()
    with xp.kernels.use_host_kernel_implementation(version):
        _step(name, store[:, :count], weights, keys)
        _step(name, compact, weights, keys)
    np.testing.assert_array_equal(store[:, :count], compact)
    np.testing.assert_array_equal(store[:, count:], before[:, count:])
    assert not np.array_equal(store, before)
