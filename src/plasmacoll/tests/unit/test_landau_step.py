"""The compiled implicit Landau step against the array operations of `plasmacoll.landau`."""

from __future__ import annotations

import warnings
from typing import Any

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import landau
from plasmacoll.constants import ELECTRON_MASS, PROTON_MASS
from plasmacoll.constants import ELEMENTARY_CHARGE as E
from plasmacoll.coulomb import CellMarkers
from plasmacoll.kernels.landau_step import kernel as STEP

pytestmark = pytest.mark.skipif(
    xp.get_backend() == "cupy", reason="host kernels: NumPy arrays"
)

#: Markers per cell of the electrons and the ions: also empty cells and single markers.
COUNTS_E = [0, 1, 2, 30, 50, 0, 7, 40]
COUNTS_I = [3, 1, 0, 20, 60, 0, 9, 40]
#: The Gaussian widths of the electrons and the ions.
WIDTHS = (4.0e5, 5.0e2)
#: A time step that most cells take whole, in s.
DT = 1.0e-10


def _species(seed, counts, mass, charge, temperature, dtype=float):
    rng = np.random.default_rng(seed)
    total = sum(counts)
    speed = np.sqrt(np.array([[2.0], [1.0], [1.0]]) * temperature * E / mass)
    return CellMarkers.from_sorted(
        (rng.normal(size=(3, total)) * speed).astype(dtype),
        (rng.uniform(0.5, 1.5, total) * 1.6e11).astype(dtype),
        np.repeat(np.arange(len(counts)), counts),
        len(counts),
        mass,
        charge,
    )


def _step(version, inter, dt=DT, change=None, dtype=float, **options) -> dict[str, Any]:
    """One step with a version of the kernel: the velocities, evaluations and warnings."""
    electrons = _species(6, COUNTS_E, ELECTRON_MASS, -E, 4.0, dtype)
    ions = _species(7, COUNTS_I, 40 * PROTON_MASS, E, 0.5, dtype)
    if change is not None:
        change(electrons, ions)
    called = []
    host: Any = STEP.host_kernel
    assert host.kernel.get(version) is not None
    with (
        warnings.catch_warnings(record=True) as caught,
        xp.kernels.use_host_kernel_implementation(version),
        pytest.MonkeyPatch.context() as patch,
    ):
        warnings.simplefilter("always")
        patch.setattr(landau, "_by_cell", lambda cells: True)
        # the array operations of the NumPy version keep to the pair kernels
        patch.setattr(landau, "CELLS_PER_THREAD", 0)
        original = landau._cell_by_cell
        patch.setattr(
            landau,
            "_cell_by_cell",
            lambda *args: called.append(original(*args)) or called[-1],
        )
        settings = {"coulomb_log": 10.0, **options}
        if inter:
            evaluations = landau.collide_inter(
                electrons, ions, dt, 4.0e-6, width=WIDTHS, **settings
            )
        else:
            evaluations = landau.collide_intra(
                electrons, dt, 4.0e-6, width=WIDTHS[0], **settings
            )
    assert len(called) == 1
    return {
        "velocities": (electrons.velocities, ions.velocities),
        "evaluations": evaluations,
        "change": called[0][1],
        "warned": len(caught),
    }


def _compare(got, want, tolerance=1.0e-8) -> None:
    """The same step, to a fraction of the Gaussian widths."""
    for name in ("evaluations", "warned"):
        assert got[name] == want[name], name
    assert got["change"] == pytest.approx(want["change"], rel=0.05)
    for a, b, width in zip(got["velocities"], want["velocities"], WIDTHS, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=tolerance * width)


@pytest.mark.parametrize("scheme", ["discrete_gradient", "midpoint"])
@pytest.mark.parametrize("inter", [False, True])
def test_the_compiled_step_is_that_of_the_array_operations(inter, scheme) -> None:
    """The same velocities, evaluations and convergence."""
    want = _step("numpy", inter, scheme=scheme)
    assert want["evaluations"] > 3
    assert want["warned"] == 0
    _compare(_step("cpp", inter, scheme=scheme), want)


@pytest.mark.parametrize(
    "options",
    [
        {"acceleration": 0},
        {"acceleration": 2},  # fewer than the iterations: the oldest are dropped
        {"tolerance": 1.0e-3},
        {"softening": 0.0},
        {"self_weight": 1.0},
    ],
)
def test_the_options_do_the_same(options) -> None:
    want = _step("numpy", True, **options)
    _compare(_step("cpp", True, **options), want, 1.0e-6)


@pytest.mark.parametrize("halvings", [0, 1, 6])
def test_the_cells_that_do_not_converge_take_the_same_half_steps(halvings) -> None:
    """A slow electron among the ions of one cell, a step that is too long for it."""

    def slow(electrons, ions) -> None:
        electrons.velocities[:, 40] = [-1.4e4, -9.0e2, 9.0e3]

    options = {"change": slow, "halvings": halvings, "max_iterations": 14}
    want = _step("numpy", True, dt=4 * DT, **options)
    got = _step("cpp", True, dt=4 * DT, **options)
    assert (want["evaluations"] > 14) == (halvings > 0)
    assert want["warned"] == (halvings < 6)
    if halvings == 6:
        _compare(got, want, 1.0e-6)
    else:
        # the iterates of a cell that does not converge differ by more than round-off
        assert got["warned"] == want["warned"]
        assert got["evaluations"] == pytest.approx(want["evaluations"], abs=2)


def test_a_cell_that_is_not_a_number_leaves_the_others_alone() -> None:
    def spoil(electrons, ions) -> None:
        electrons.velocities[0, 5] = float("nan")

    want = _step("numpy", True, change=spoil)
    got = _step("cpp", True, change=spoil)
    assert got["change"] == want["change"] == float("inf")
    assert got["evaluations"] == want["evaluations"]
    for a, b, width in zip(got["velocities"], want["velocities"], WIDTHS, strict=True):
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        assert np.isnan(a).any()
        np.testing.assert_allclose(a, b, rtol=0, atol=1.0e-8 * width)


@pytest.mark.parametrize("inter", [False, True])
def test_the_step_takes_float32_markers_and_longer_rows(inter) -> None:
    """The double step of the stored values, rounded; views of a larger store as they are."""
    double = _step("cpp", inter)
    single = _step("cpp", inter, dtype=np.float32)
    for a, b in zip(single["velocities"], double["velocities"], strict=True):
        assert a.dtype == np.float32
        scale = np.max(np.abs(b))
        np.testing.assert_allclose(a, b, rtol=0, atol=1.0e-5 * scale)
    stores = []

    def view(electrons, ions) -> None:
        for species in (electrons, ions):
            store = np.full((3, species.velocities.shape[1] + 5), 7.0)
            store[:, :-5] = species.velocities
            species.velocities = store[:, :-5]
            stores.append(store)

    viewed = _step("cpp", inter, change=view)
    for a, b, store in zip(
        viewed["velocities"], double["velocities"], stores, strict=True
    ):
        np.testing.assert_array_equal(a, b)
        assert np.all(store[:, -5:] == 7.0)


def test_the_step_of_more_markers_than_the_kept_gaussians() -> None:
    """Above about 1000 markers in a cell the score evaluates its Gaussians again."""
    ends = []
    for by_cell in (True, False):
        cells = _species(5, [1100, 20], ELECTRON_MASS, -E, 4.0)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(landau, "_by_cell", lambda cells, by_cell=by_cell: by_cell)
            evaluations = landau.collide_intra(cells, DT, 4.0e-6, 10.0, width=WIDTHS[0])
        ends.append((evaluations, cells.velocities))
    assert ends[0][0] == ends[1][0]
    np.testing.assert_allclose(ends[0][1], ends[1][1], rtol=0, atol=1e-8 * WIDTHS[0])


def test_more_threads_than_cells_share_the_markers(monkeypatch) -> None:
    cells = _species(1, [5, 5], ELECTRON_MASS, -E, 4.0)
    for threads, by_cell in ((1, True), (4, True), (5, False)):
        monkeypatch.setattr(landau, "_threads", lambda threads=threads: threads)
        assert landau._by_cell(cells) == by_cell
