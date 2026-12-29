"""The Landau kernels: C++ and Pyccel against NumPy, and the CUDA arithmetic on the CPU.

The NumPy versions run the Pyccel source as Python, so all versions agree to round-off.
The CUDA versions are compiled as C++ and run one thread (marker) after the other, with
the stubs of test_coulomb_kernels.py.
"""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll.kernels.landau_density import kernel as DENSITY
from plasmacoll.kernels.landau_density_pairs import kernel as DENSITY_PAIRS
from plasmacoll.kernels.landau_drift import kernel as DRIFT
from plasmacoll.kernels.landau_drift_pairs import kernel as DRIFT_PAIRS
from plasmacoll.kernels.landau_score import kernel as SCORE
from plasmacoll.kernels.landau_score_pairs import kernel as SCORE_PAIRS
from plasmacoll.tests.unit.test_coulomb_kernels import COMPILER, _run, _starts

#: Markers per cell of the two species: empty, single, pairs and larger counts.
COUNTS_A = np.array([0, 1, 2, 3, 6, 9, 4])
COUNTS_B = np.array([2, 0, 1, 5, 3, 9, 0])


def _case(seed):
    rng = np.random.default_rng(seed)
    na, nb = int(COUNTS_A.sum()), int(COUNTS_B.sum())
    va = rng.normal(size=(3, na))
    # two markers at the same velocity: their pair adds nothing to the drift
    va[:, 5] = va[:, 4]
    return {
        "keys_a": np.repeat(np.arange(len(COUNTS_A)), COUNTS_A).astype(np.int64),
        "start_a": _starts(COUNTS_A),
        "start_b": _starts(COUNTS_B),
        "va": va,
        "vb": rng.normal(size=(3, nb)),
        "wa": rng.uniform(0.5, 1.5, na),
        "wb": rng.uniform(0.5, 1.5, nb),
        "inv": rng.uniform(0.2, 2.0, len(COUNTS_A)),
        "ga": rng.normal(size=(3, na)),
        "gb": rng.normal(size=(3, nb)),
        # softened in some cells, the bare tensor in the others
        "soft": np.where(np.arange(len(COUNTS_A)) % 2 == 0, 0.0, 0.05),
    }


def _kernels(case, implementation):
    """The density, score and drift of species ``a`` (with itself and with ``b``)."""
    na = case["va"].shape[1]
    density = np.empty(na)
    score = np.empty((3, na))
    intra = np.empty((3, na))
    inter = np.empty((3, na))
    with xp.kernels.use_host_kernel_implementation(implementation):
        DENSITY(
            case["keys_a"],
            case["start_a"],
            case["va"],
            case["wa"],
            case["inv"],
            density,
        )
        SCORE(
            case["keys_a"],
            case["start_a"],
            case["va"],
            case["wa"],
            case["inv"],
            density,
            score,
        )
        DRIFT(
            case["keys_a"],
            case["start_a"],
            case["va"],
            case["va"],
            case["wa"],
            case["ga"],
            case["ga"],
            case["soft"],
            intra,
        )
        DRIFT(
            case["keys_a"],
            case["start_b"],
            case["va"],
            case["vb"],
            case["wb"],
            case["ga"],
            case["gb"],
            case["soft"],
            inter,
        )
    return density, score, intra, inter


@pytest.mark.parametrize("version", ["cpp", "pyccel"])
def test_compiled_landau_kernels_match_numpy(version):
    """The compiled and NumPy versions give the same densities, scores and drifts."""
    case = _case(1)
    for kernel in (DENSITY, SCORE, DRIFT):
        host: Any = kernel.host_kernel
        assert host.kernel.get(version) is not None
    for compiled, plain in zip(
        _kernels(case, version), _kernels(case, "numpy"), strict=True
    ):
        np.testing.assert_allclose(compiled, plain, rtol=1e-13, atol=1e-13)


def _pair_kernels(case, implementation):
    """The pair kernels: density, score, intra drift, and the drifts of a by b and b by a."""
    na, nb = case["va"].shape[1], case["vb"].shape[1]
    density = np.empty(na)
    score = np.empty((3, na))
    intra = np.empty((3, na))
    inter_a = np.empty((3, na))
    inter_b = np.empty((3, nb))
    with xp.kernels.use_host_kernel_implementation(implementation):
        DENSITY_PAIRS(case["start_a"], case["va"], case["wa"], case["inv"], density)
        SCORE_PAIRS(
            case["start_a"], case["va"], case["wa"], case["inv"], density, score
        )
        DRIFT_PAIRS(
            case["start_a"],
            case["start_a"],
            case["va"],
            case["va"],
            case["wa"],
            case["wa"],
            case["ga"],
            case["ga"],
            case["soft"],
            1,
            intra,
            intra,
        )
        DRIFT_PAIRS(
            case["start_a"],
            case["start_b"],
            case["va"],
            case["vb"],
            case["wa"],
            case["wb"],
            case["ga"],
            case["gb"],
            case["soft"],
            0,
            inter_a,
            inter_b,
        )
    return density, score, intra, inter_a, inter_b


@pytest.mark.parametrize("implementation", ["cpp", "pyccel", "numpy"])
def test_pair_kernels_match_the_per_marker_kernels(implementation):
    """Each pair once gives the sums of one thread per marker, empty cells included."""
    case = _case(4)
    expected = _kernels(case, "pyccel")
    for kernel in (DENSITY_PAIRS, SCORE_PAIRS, DRIFT_PAIRS):
        host: Any = kernel.host_kernel
        assert host.kernel.get(implementation) is not None
    got = _pair_kernels(case, implementation)
    keys_b = np.repeat(np.arange(len(COUNTS_B)), COUNTS_B).astype(np.int64)
    inter_b = np.empty_like(case["vb"])
    with xp.kernels.use_host_kernel_implementation("pyccel"):
        DRIFT(
            keys_b,
            case["start_a"],
            case["vb"],
            case["va"],
            case["wa"],
            case["gb"],
            case["ga"],
            case["soft"],
            inter_b,
        )
    for value, reference in zip(got, (*expected, inter_b), strict=True):
        scale = np.max(np.abs(reference))
        np.testing.assert_allclose(value, reference, rtol=1e-12, atol=1e-13 * scale)


def test_drift_is_antisymmetric_in_a_cell_and_orthogonal_to_the_velocities():
    """``sum_p w_p D_p = 0`` and ``sum_p w_p v_p . D_p = 0`` per cell with equal scores."""
    case = _case(2)
    _, score, intra, _ = _kernels(case, "pyccel")
    with xp.kernels.use_host_kernel_implementation("pyccel"):
        DRIFT(
            case["keys_a"],
            case["start_a"],
            case["va"],
            case["va"],
            case["wa"],
            score,
            score,
            case["soft"],
            intra,
        )
    keys, w = case["keys_a"], case["wa"]
    for d in range(3):
        momentum = np.bincount(keys, weights=w * intra[d], minlength=len(COUNTS_A))
        np.testing.assert_allclose(momentum, 0.0, atol=1e-12)
    energy = np.bincount(
        keys, weights=w * np.sum(case["va"] * intra, axis=0), minlength=len(COUNTS_A)
    )
    np.testing.assert_allclose(energy, 0.0, atol=1e-12)


@pytest.mark.skipif(COMPILER is None, reason="no C++ compiler")
def test_landau_kernels_cuda_arithmetic_matches_cpu(tmp_path):
    """The CUDA versions, run one marker after the other, match the Pyccel versions."""
    case = _case(3)
    na = case["va"].shape[1]
    expected = _kernels(case, "pyccel")
    arrays = {
        "keys_a": case["keys_a"],
        "start_a": case["start_a"],
        "start_b": case["start_b"],
        "va": case["va"],
        "vb": case["vb"],
        "wa": case["wa"],
        "wb": case["wb"],
        "inv": case["inv"],
        "ga": case["ga"],
        "gb": case["gb"],
        "soft": case["soft"],
        "density": expected[0].copy(),
        "out1": np.zeros(na),
        "out3": np.zeros((3, na)),
    }
    views = {
        "keys_a": 1,
        "start_a": 1,
        "start_b": 1,
        "va": 2,
        "vb": 2,
        "wa": 1,
        "wb": 1,
        "inv": 1,
        "ga": 2,
        "gb": 2,
        "soft": 1,
        "density": 1,
        "out1": 1,
        "out3": 2,
    }
    calls = {
        "density": (
            DENSITY,
            "landau_density(keys_a_view, start_a_view, va_view, wa_view, inv_view, "
            "out1_view)",
            "out1",
            expected[0],
        ),
        "score": (
            SCORE,
            "landau_score(keys_a_view, start_a_view, va_view, wa_view, inv_view, "
            "density_view, out3_view)",
            "out3",
            expected[1],
        ),
        "intra": (
            DRIFT,
            "landau_drift(keys_a_view, start_a_view, va_view, va_view, wa_view, "
            "ga_view, ga_view, soft_view, out3_view)",
            "out3",
            expected[2],
        ),
        "inter": (
            DRIFT,
            "landau_drift(keys_a_view, start_b_view, va_view, vb_view, wb_view, "
            "ga_view, gb_view, soft_view, out3_view)",
            "out3",
            expected[3],
        ),
    }
    for name, (kernel, call, output, reference) in calls.items():
        folder = tmp_path / name
        folder.mkdir()
        (result,) = _run(
            folder, kernel.cuda_kernel, arrays, views, (na, call), [output]
        )
        np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("version", ["cpp", "pyccel"])
def test_landau_kernels_far_pairs_and_a_not_a_number(version):
    """A Gaussian that underflows is 0, and a NaN velocity stays one in every sum."""
    starts = np.array([0, 3, 6], dtype=np.int64)
    velocities = np.zeros((3, 6))
    velocities[0] = [0.0, 1.0, 100.0, 0.0, 1.0, np.nan]
    density = np.empty(6)
    drift = np.empty((3, 6))
    ones, cells = np.ones(6), np.ones(2)
    score = np.arange(18.0).reshape(3, 6)
    with xp.kernels.use_host_kernel_implementation(version):
        DENSITY_PAIRS(starts, velocities, ones, cells, density)
        DRIFT_PAIRS(
            starts, starts, velocities, velocities, ones, ones, score, score,
            0.0 * cells, 1, drift, drift,
        )  # fmt: skip
    near = 1.0 + np.exp(-1.0)
    np.testing.assert_allclose(density[:3], [near, near, 1.0], rtol=1e-14)
    assert np.all(np.isfinite(drift[:, :3]))
    if version == "cpp":  # Pyccel's build assumes finite numbers
        assert np.all(np.isnan(density[3:]))
        assert np.all(np.isnan(drift[:, 3:]))
