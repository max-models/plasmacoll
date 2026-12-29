"""The kernels of the reactions: C++ against NumPy, and the CUDA arithmetic on the CPU."""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll.constants import ELEMENTARY_CHARGE
from plasmacoll.coulomb import CellMarkers
from plasmacoll.cross_sections import CrossSection
from plasmacoll.kernels.cell_extremes import kernel as EXTREMES
from plasmacoll.kernels.react_collide import kernel as REACT
from plasmacoll.kernels.react_collide.react_collide_numpy import KINDS
from plasmacoll.reactions import Reaction, react
from plasmacoll.tests.unit.test_coulomb_kernels import COMPILER, SEED, _run, _starts

#: Markers per cell: empty, single, a pair, a triplet, odd and even counts.
COUNTS_A = np.array([0, 1, 2, 3, 6, 9, 4, 5])
COUNTS_B = np.array([2, 0, 1, 5, 3, 9, 0, 4])
#: The cells that test every pair once.
EVERY = np.array([0, 0, 1, 0, 0, 1, 0, 0])
ENERGY = np.array([0.1, 1.0, 3.0, 20.0])
SIGMAS = np.array([1.0, 3.0, 2.0, 0.5])
E = ELEMENTARY_CHARGE
#: The masses of a, b and the electron, in units that make 1 eV a square speed of 2 / mass.
MASS_A, MASS_B, LIGHT = 1.5 * E, 2.0 * E, 0.1 * E
OUTPUTS = (
    *("va", "vb", "wa", "wb", "counts", "violations", "below", "energy_change"),
    *("event_a", "event_b", "event_split", "event_weight", "event_velocity"),
)


def _case(same: bool, dtype) -> dict[str, Any]:
    rng = np.random.default_rng(3)
    na, nb = int(COUNTS_A.sum()), int(COUNTS_B.sum())
    cells = COUNTS_A.size
    pairs = COUNTS_A * (COUNTS_A - 1) // 2 if same else COUNTS_A * COUNTS_B
    candidates = np.where(EVERY == 1, pairs, 7 * (pairs > 0))
    offsets = _starts(candidates)
    slots = int(offsets[-1])
    return {
        "offsets": offsets,
        "every_pair": EVERY,
        "start_a": _starts(COUNTS_A),
        "start_b": _starts(COUNTS_A if same else COUNTS_B),
        "va": 2.0 * rng.normal(size=(3, na)).astype(dtype),
        "vb": 2.0 * rng.normal(size=(3, nb)).astype(dtype),
        "wa": rng.uniform(0.5, 1.5, na).astype(dtype),
        "wb": rng.uniform(0.5, 1.5, nb).astype(dtype),
        # the bound of some cells is too low: counted
        "sigma_g_max": np.where(np.arange(cells) == 4, 3.0, 9.0),
        "weight_max": np.full(cells, 1.5),
        "table_energy": ENERGY,
        "table_sigmas": SIGMAS,
        "counts": np.zeros(cells, dtype=np.int64),
        "violations": np.zeros(cells, dtype=np.int64),
        "below": np.zeros(cells, dtype=np.int64),
        "energy_change": np.zeros(cells),
        "event_a": np.zeros(slots, dtype=np.int64),
        "event_b": np.zeros(slots, dtype=np.int64),
        "event_split": np.zeros(slots, dtype=np.int64),
        "event_weight": np.zeros(slots),
        "event_velocity": np.zeros((9, slots)),
    }


def _law(kind: str) -> tuple[int, int, int, np.ndarray]:
    """The codes and the constants of a reaction of ``kind``."""
    loss = (
        1.2 * E
        if kind in ("detachment", "electron_ionization", "ion_ionization")
        else 0.0
    )
    release = 0.7 * E if kind == "neutralization" else 0.0
    products = {
        "elastic": (MASS_A, MASS_B, 0.0),
        "charge_transfer": (MASS_A, MASS_B, 0.0),
        "neutralization": (MASS_A, MASS_B, 0.0),
        "recombination": (0.0, MASS_B, 0.0),
        "detachment": (MASS_A, 0.0, LIGHT),
        "electron_ionization": (MASS_A, MASS_B, MASS_A),
        "ion_ionization": (MASS_A, MASS_B, LIGHT),
    }[kind]
    scattering = {"elastic": 1, "electron_ionization": 2}.get(kind, 0)
    sharing = {"electron_ionization": 2, "ion_ionization": 1}.get(kind, 0)
    constants = np.array(
        [MASS_A, MASS_B, MASS_A, 0.2, loss, release, 0.8 * E, MASS_A, MASS_B, *products]
    )
    return KINDS[kind], scattering, sharing, constants


def _versions(kind: str, same: bool, dtype, implementation: str) -> dict[str, Any]:
    case = _case(same, dtype)
    code, scattering, sharing, constants = _law(kind)
    before, after = list(case.values())[:12], list(case.values())[12:]
    with xp.kernels.use_host_kernel_implementation(implementation):
        REACT(
            *before, SEED, code, scattering, sharing, int(same), constants, *after
        )  # fmt: skip
    return case


def _check(got: dict[str, Any], want: dict[str, Any], tolerance: float) -> None:
    used = want["event_a"] >= 0
    for name in OUTPUTS:
        a, b = got[name], want[name]
        if name.startswith("event") and name != "event_a":
            a, b = a[..., used], b[..., used]
        scale = E if name == "energy_change" else 1.0
        np.testing.assert_allclose(
            a / scale, b / scale, rtol=tolerance, atol=10 * tolerance, err_msg=name
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kind", [*KINDS, "same"])
def test_the_versions_react_alike(tmp_path, kind, dtype) -> None:
    host: Any = REACT.host_kernel
    assert host.kernel.get("cpp") is not None
    same, kind = kind == "same", "elastic" if kind == "same" else kind
    tolerance = 1e-12 if dtype == np.float64 else 3e-6
    plain = _versions(kind, same, dtype, "numpy")
    assert plain["counts"].sum() > 15
    assert plain["violations"][4] > 0
    assert (plain["below"].sum() > 0) == (_law(kind)[3][4] > 0.0)
    _check(_versions(kind, same, dtype, "cpp"), plain, tolerance)
    if COMPILER is None:
        return
    code, scattering, sharing, constants = _law(kind)
    case = _case(same, dtype)
    names = list(case)
    arrays = {**case, "constants": constants}
    views = {name: np.ndim(array) for name, array in arrays.items()}
    listed = [f"{name}_view" for name in names[:12]]
    listed += [str(x) for x in (SEED, code, scattering, sharing, int(same))]
    listed += ["constants_view", *(f"{name}_view" for name in names[12:])]
    call = (COUNTS_A.size, f"react_collide({', '.join(listed)})")
    results = _run(tmp_path, REACT.cuda_kernel, arrays, views, call, list(OUTPUTS))
    _check(dict(zip(OUTPUTS, results, strict=True)), plain, tolerance)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_versions_find_the_same_extremes(tmp_path, dtype) -> None:
    case = _case(False, dtype)
    case["wa"][8] = -1.0  # in the cell of six
    cells = COUNTS_A.size
    expected = None
    out: dict[str, Any] = {}
    for version in ("numpy", "cpp"):
        out = {
            "mean": np.zeros((3, cells)),
            "spread": np.zeros(cells),
            "weight_max": np.zeros(cells),
            "invalid": np.zeros(cells, dtype=np.int64),
        }
        with xp.kernels.use_host_kernel_implementation(version):
            EXTREMES(case["start_a"], case["va"], case["wa"], *out.values())
        expected = expected or out
        for name, array in out.items():
            np.testing.assert_allclose(array, expected[name], rtol=1e-13)
        assert out["invalid"].tolist() == [0, 0, 0, 0, 2, 0, 0, 0]
    if COMPILER is None:
        return
    arrays = {key: case[key] for key in ("start_a", "va", "wa")}
    arrays |= {name: np.zeros_like(array) for name, array in out.items()}
    views = {name: np.ndim(array) for name, array in arrays.items()}
    call = (cells, f"cell_extremes({', '.join(f'{name}_view' for name in arrays)})")
    results = _run(tmp_path, EXTREMES.cuda_kernel, arrays, views, call, list(out))
    for result, array in zip(results, out.values(), strict=True):
        np.testing.assert_allclose(result, array, rtol=1e-13)


def _gas(rng, count: int, cells: int) -> CellMarkers:
    return CellMarkers.from_sorted(
        xp.asarray(rng.normal(size=(3, count)) * 1.0e4),
        xp.asarray(rng.uniform(0.5, 1.5, count) * 1.0e6),
        xp.asarray(np.sort(np.arange(count) % cells)),
        cells,
        1.7e-27,
        0.0,
    )


def test_the_numpy_version_gives_the_same_step() -> None:
    """The whole of ``react`` with the C++ and with the NumPy version of the kernels."""
    if xp.get_backend() == "cupy":
        pytest.skip("host kernels: NumPy arrays")
    reaction = Reaction(
        ("A+", "B-"),
        "neutralization",
        CrossSection.constant(1.0e-18),
        products={"a": "A", "b": "B"},
    )
    results = []
    for version in ("cpp", "numpy"):
        rng = np.random.default_rng(8)
        a, b = _gas(rng, 3000, 40), _gas(rng, 3000, 40)
        with xp.kernels.use_host_kernel_implementation(version):
            result = react(
                reaction, a, b, 3.0e-9, 1.0e-13, masses={"A": 1.7e-27, "B": 1.7e-27},
                rng=np.random.default_rng(9),
            )  # fmt: skip
        results.append((a.weights, b.weights, result))
    (wa, wb, first), (wa2, wb2, second) = results
    assert first.total == second.total > 150
    np.testing.assert_allclose(wa, wa2, rtol=1e-12)
    np.testing.assert_allclose(wb, wb2, rtol=1e-12)
    for name in ("A", "B"):
        for x, y in zip(first.created[name], second.created[name], strict=True):
            np.testing.assert_allclose(x.velocities, y.velocities, rtol=1e-12)
    assert first.energy_change == pytest.approx(second.energy_change, rel=1e-12)
