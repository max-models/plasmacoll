"""The DSMC kernels: C++ and Pyccel against NumPy, and the CUDA arithmetic on the CPU.

As for the Coulomb kernels (`test_coulomb_kernels`): the NumPy versions run the Pyccel
source as Python, and the CUDA versions are compiled as C++ and run one thread (cell)
after the other.
"""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll.kernels.dsmc_collide_inter import kernel as INTER
from plasmacoll.kernels.dsmc_collide_intra import kernel as INTRA
from plasmacoll.kernels.dsmc_count import kernel as COUNT
from plasmacoll.tests.unit.test_coulomb_kernels import (
    COMPILER,
    _run,
    _single,
    _starts,
)

#: Markers per cell: empty, single, a pair, a triplet, odd and even counts.
COUNTS_A = np.array([0, 1, 2, 3, 6, 9, 4])
COUNTS_B = np.array([2, 0, 1, 5, 3, 9, 0])
#: ``sigma g = 1.0 g^0.4``, VSS ``alpha`` 1.4.
SIGMA_COEF, EXPONENT, ALPHA = 1.0, 0.4, 1.4


def _case(seed):
    rng = np.random.default_rng(seed)
    na, nb = int(COUNTS_A.sum()), int(COUNTS_B.sum())
    return {
        "start_a": _starts(COUNTS_A),
        "start_b": _starts(COUNTS_B),
        "va": rng.normal(size=(3, na)),
        "vb": rng.normal(size=(3, nb)),
        "wa": rng.uniform(0.5, 1.5, na),
        "wb": rng.uniform(0.5, 1.5, nb),
        "scale": rng.uniform(0.5, 3.0, len(COUNTS_A)),
        "rounding": rng.random(len(COUNTS_A)),
        "rng": rng,
    }


def _count(case, same, implementation):
    cells = len(COUNTS_A)
    out = {
        "sigma_g_max": np.zeros(cells),
        "weight_max": np.zeros(cells),
        "candidates": np.zeros(cells, dtype=np.int64),
    }
    other = "a" if same else "b"
    with xp.kernels.use_host_kernel_implementation(implementation):
        COUNT(
            case["start_a"],
            case[f"start_{other}"],
            case["va"],
            case[f"v{other}"],
            case["wa"],
            case[f"w{other}"],
            case["scale"],
            case["rounding"],
            out["sigma_g_max"],
            out["weight_max"],
            out["candidates"],
            SIGMA_COEF,
            EXPONENT,
            int(same),
        )
    return out


def _uniforms(case, counted):
    offsets = _starts(counted["candidates"])
    uniforms = np.random.default_rng(11).random((6, int(offsets[-1])))
    return offsets, uniforms


def _intra(case, counted, implementation):
    offsets, uniforms = _uniforms(case, counted)
    velocities = case["va"].copy()
    bound = counted["sigma_g_max"].copy()
    collisions = np.zeros(len(COUNTS_A), dtype=np.int64)
    with xp.kernels.use_host_kernel_implementation(implementation):
        INTRA(
            offsets,
            case["start_a"],
            velocities,
            case["wa"],
            bound,
            counted["weight_max"],
            uniforms,
            collisions,
            1.5,
            SIGMA_COEF,
            EXPONENT,
            ALPHA,
        )
    return velocities, bound, collisions


def _inter(case, counted, implementation):
    offsets, uniforms = _uniforms(case, counted)
    va, vb = case["va"].copy(), case["vb"].copy()
    bound = counted["sigma_g_max"].copy()
    collisions = np.zeros(len(COUNTS_A), dtype=np.int64)
    with xp.kernels.use_host_kernel_implementation(implementation):
        INTER(
            offsets,
            case["start_a"],
            case["start_b"],
            va,
            vb,
            case["wa"],
            case["wb"],
            bound,
            counted["weight_max"],
            uniforms,
            collisions,
            1.0,
            3.0,
            SIGMA_COEF,
            EXPONENT,
            ALPHA,
        )
    return va, vb, bound, collisions


@pytest.mark.parametrize("version", ["cpp", "pyccel"])
@pytest.mark.parametrize("same", [True, False])
def test_compiled_dsmc_kernels_match_numpy(same, version):
    case = _case(1)
    for kernel in (COUNT, INTRA, INTER):
        host: Any = kernel.host_kernel
        assert host.kernel.get(version) is not None
    compiled, plain = _count(case, same, version), _count(case, same, "numpy")
    for name in compiled:
        np.testing.assert_allclose(compiled[name], plain[name], rtol=1e-13)
    collide = _intra if same else _inter
    for a, b in zip(
        collide(case, compiled, version), collide(case, compiled, "numpy"), strict=True
    ):
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("version", ["cpp", "pyccel"])
def test_count_bounds_every_pair_of_a_cell(version):
    case = _case(2)
    counted = _count(case, True, version)
    starts = case["start_a"]
    for cell, count in enumerate(COUNTS_A):
        part = slice(starts[cell], starts[cell + 1])
        if count < 2:
            assert counted["candidates"][cell] == 0
            assert counted["sigma_g_max"][cell] == 0.0
            continue
        v = case["va"][:, part]
        g = np.linalg.norm(v[:, :, None] - v[:, None, :], axis=0)
        assert SIGMA_COEF * g.max() ** EXPONENT <= counted["sigma_g_max"][cell]
        assert counted["weight_max"][cell] == case["wa"][part].max()
        expected = (
            0.5
            * count
            * (count - 1)
            * counted["sigma_g_max"][cell]
            * counted["weight_max"][cell]
            * case["scale"][cell]
        )
        assert counted["candidates"][cell] in (int(expected), int(expected) + 1)


@pytest.mark.parametrize("version", ["cpp", "pyccel"])
@pytest.mark.parametrize("same", [True, False])
def test_dsmc_kernels_take_float32_markers(same, version):
    """float32 velocities and weights: the float64 step, rounded to float32."""
    single = _single(_case(4))
    markers = {key: single[key].astype(float) for key in ("va", "vb", "wa", "wb")}
    double = {**single, **markers}
    counted, expected = (_count(case, same, version) for case in (single, double))
    for name in counted:
        np.testing.assert_allclose(counted[name], expected[name], rtol=1e-13)
    collide = _intra if same else _inter
    results = collide(single, counted, version)
    assert results[0].dtype == np.float32
    assert int(results[-1].sum()) > 0
    for got, want in zip(results, collide(double, expected, version), strict=True):
        np.testing.assert_allclose(got, want, rtol=2e-6, atol=2e-6)


@pytest.mark.skipif(COMPILER is None, reason="no C++ compiler")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("same", [True, False])
def test_dsmc_kernels_cuda_arithmetic_matches_cpu(tmp_path, same, dtype):
    case = _case(3) if dtype == np.float64 else _single(_case(3))
    tolerance = 1e-12 if dtype == np.float64 else 2e-6
    cells = len(COUNTS_A)
    expected = _count(case, same, "pyccel")
    other = "a" if same else "b"
    arrays = {
        "start_a": case["start_a"],
        "start_b": case[f"start_{other}"],
        "va": case["va"].copy(),
        "vb": case[f"v{other}"].copy(),
        "wa": case["wa"],
        "wb": case[f"w{other}"],
        "scale": case["scale"],
        "rounding": case["rounding"],
        "sigma_g_max": np.zeros(cells),
        "weight_max": np.zeros(cells),
        "candidates": np.zeros(cells, dtype=np.int64),
    }
    views = {name: (2 if name in ("va", "vb") else 1) for name in arrays}
    call = (
        cells,
        "dsmc_count(start_a_view, start_b_view, va_view, vb_view, wa_view, wb_view, "
        "scale_view, rounding_view, sigma_g_max_view, weight_max_view, "
        f"candidates_view, {SIGMA_COEF}, {EXPONENT}, {int(same)})",
    )
    results = _run(
        tmp_path,
        COUNT.cuda_kernel,
        arrays,
        views,
        call,
        ["sigma_g_max", "weight_max", "candidates"],
    )
    for result, name in zip(
        results, ["sigma_g_max", "weight_max", "candidates"], strict=True
    ):
        np.testing.assert_allclose(result, expected[name], rtol=1e-12)

    offsets, uniforms = _uniforms(case, expected)
    arrays = {
        "offsets": offsets,
        "start_a": case["start_a"],
        "start_b": case["start_b"],
        "va": case["va"].copy(),
        "vb": case["vb"].copy(),
        "wa": case["wa"],
        "wb": case["wb"],
        "bound": expected["sigma_g_max"].copy(),
        "weight_max": expected["weight_max"],
        "uniforms": uniforms,
        "collisions": np.zeros(cells, dtype=np.int64),
    }
    views = {name: (2 if name in ("va", "vb", "uniforms") else 1) for name in arrays}
    (tmp_path / "collide").mkdir()
    if same:
        call = (
            cells,
            "dsmc_collide_intra(offsets_view, start_a_view, va_view, wa_view, "
            "bound_view, weight_max_view, uniforms_view, collisions_view, 1.5, "
            f"{SIGMA_COEF}, {EXPONENT}, {ALPHA})",
        )
        names = ["va", "bound", "collisions"]
        reference = _intra(case, expected, "pyccel")
        kernel = INTRA
    else:
        call = (
            cells,
            "dsmc_collide_inter(offsets_view, start_a_view, start_b_view, va_view, "
            "vb_view, wa_view, wb_view, bound_view, weight_max_view, uniforms_view, "
            f"collisions_view, 1.0, 3.0, {SIGMA_COEF}, {EXPONENT}, {ALPHA})",
        )
        names = ["va", "vb", "bound", "collisions"]
        reference = _inter(case, expected, "pyccel")
        kernel = INTER
    results = _run(tmp_path / "collide", kernel.cuda_kernel, arrays, views, call, names)
    assert int(reference[-1].sum()) > 0
    for result, ref in zip(results, reference, strict=True):
        np.testing.assert_allclose(result, ref, rtol=tolerance, atol=tolerance)
