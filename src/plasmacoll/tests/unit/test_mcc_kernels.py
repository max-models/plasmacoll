"""The compiled kernels of the Monte Carlo collisions against their NumPy versions.

The cross sections are synthetic, not physical data.
"""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
import pytest
from cunumpy.kernel_testing import emulate_cuda_kernel, emulation_compiler

from plasmacoll import CollisionProcess, CrossSection, MonteCarloCollisions
from plasmacoll.background import FunctionProfile, NeutralBackground, Profile
from plasmacoll.kernels.max_squared_speed import kernel as MAX_SQUARED_SPEED
from plasmacoll.kernels.mcc_collide import kernel as MCC_COLLIDE
from plasmacoll.mcc import _geometric_candidates
from plasmacoll.tests.unit._helpers import M_E, M_HE

#: The density and thermal factors of two backgrounds without a profile.
UNIFORM_GAS = np.empty((2, 0))
#: A seed that fills all 63 bits.
SEED = 2**63 - 12345678901


def _operator(scattering: str, sharing: str) -> MonteCarloCollisions:
    """Every kind and model the kernel covers, on two drifting backgrounds."""
    elastic = CrossSection([0.0, 10.0, 100.0], [6.0e-20, 4.0e-20, 1.0e-20])
    return MonteCarloCollisions(
        species_masses={"e": M_E, "ion": M_HE},
        backgrounds=[
            NeutralBackground("A", 1.0e21, 0.025, M_HE, drift=(100.0, 0.0, 0.0)),
            NeutralBackground("B", 5.0e20, 0.05, M_HE),
        ],
        processes={
            "e": [
                CollisionProcess("elastic", "A", elastic, scattering=scattering),
                CollisionProcess(
                    "excitation", "B", CrossSection([20.0, 100.0], [1.0e-21, 2.0e-21], 20.0),
                    energy_loss=20.0, scattering=scattering,
                ),
                CollisionProcess(
                    "ionization", "A", CrossSection([24.6, 100.0], [0.0, 3.0e-21], 24.6),
                    energy_loss=24.6, products={"electron": "e", "ion": "ion"},
                    energy_sharing=sharing, sharing_energy=10.0, scattering=scattering,
                ),
                CollisionProcess("backscatter", "B", elastic),
            ],
        },
        seed=0,
    )  # fmt: skip


@pytest.mark.parametrize("scattering", ["isotropic", "vahedi_surendra", "okhrimovskyy"])
@pytest.mark.parametrize("sharing", ["equal", "uniform", "opal"])
def test_compiled_mcc_kernel_matches_numpy(scattering: str, sharing: str) -> None:
    """The C++ and the NumPy version give the same step."""
    mcc = _operator(scattering, sharing)
    plan = mcc.kernel_plan("e")
    assert plan is not None
    rng = np.random.default_rng(1)
    num, num_candidates = 500, 200
    start = rng.standard_normal((3, num)) * 3.0e6
    weights = rng.uniform(0.5, 1.5, num)
    candidates = np.sort(rng.choice(num, num_candidates, replace=False)).astype(
        np.int64
    )
    fastest = float(np.sqrt(np.max(np.sum(start**2, axis=0)))) + 1.0e5
    nu_max = mcc.frequency_bound("e", fastest)
    dt = 0.7 / nu_max
    outputs = {}
    for implementation in ("cpp", "numpy"):
        velocities = start.copy()
        counts = np.zeros(plan.num_processes + 3, dtype=np.int64)
        weight_sums = np.zeros(plan.num_processes)
        parents = np.empty(num_candidates, dtype=np.int64)
        electrons = np.empty((3, num_candidates))
        ions = np.empty((3, num_candidates))
        energy = np.zeros(1)
        with xp.kernels.use_host_kernel_implementation(implementation):
            MCC_COLLIDE(
                velocities[0], velocities[1], velocities[2], weights, candidates,
                SEED, -1.0, UNIFORM_GAS, UNIFORM_GAS, nu_max, dt, M_E, *plan.arguments,
                counts, weight_sums, parents, electrons, ions, energy,
            )  # fmt: skip
        made = counts[-1]
        outputs[implementation] = (
            velocities,
            counts,
            weight_sums,
            parents[:made],
            electrons[:, :made],
            ions[:, :made],
            energy,
        )
    for compiled, python in zip(outputs["cpp"], outputs["numpy"], strict=True):
        np.testing.assert_allclose(compiled, python, rtol=1.0e-12, atol=0.0)
    counts = outputs["cpp"][1]
    assert counts[:4].min() > 0  # every process happened
    assert outputs["cpp"][2].min() > 0  # their weights summed
    assert counts[-2] == 0  # no bound violation under the operator's bound


def _run_versions(
    mcc, start, weights, alive, candidates, stratum, density, thermal, nu_max, dt
):
    """The step of the NumPy, the C++ and the emulated CUDA kernel, products by parent."""
    plan = mcc.kernel_plan("e")
    assert plan is not None
    outputs = {}
    for name in ("numpy", "cpp", "cuda"):
        rows = start.copy()
        # the CUDA kernel skips the dead candidates, the others do not get them
        columns = slice(None) if name == "cuda" else alive[candidates]
        chosen = candidates[columns]
        counts = np.zeros(plan.num_processes + 3, dtype=np.int64)
        weight_sums = np.zeros(plan.num_processes)
        parents = np.empty(chosen.size, dtype=np.int64)
        electrons, ions = np.empty((3, chosen.size)), np.empty((3, chosen.size))
        energy = np.zeros(1)
        arguments = (
            rows[0], rows[1], rows[2], weights, chosen,
            SEED, stratum,
            np.ascontiguousarray(density[:, columns]) if density.size else density,
            np.ascontiguousarray(thermal[:, columns]) if thermal.size else thermal,
            nu_max, dt, M_E, *plan.arguments,
            counts, weight_sums, parents, electrons, ions, energy,
        )  # fmt: skip
        if name == "cuda":
            if emulation_compiler() is None:
                continue
            device: Any = MCC_COLLIDE.cuda_kernel
            emulate_cuda_kernel(
                device.instantiate(Real=start.dtype.type),
                *arguments,
                alive.view(np.int8),
                n_threads=chosen.size,
            )
        else:
            host: Any = MCC_COLLIDE.host_kernel
            assert host.kernel.get(name) is not None
            with xp.kernels.use_host_kernel_implementation(name):
                MCC_COLLIDE(*arguments)
        made = counts[-1]
        order = np.argsort(parents[:made])
        outputs[name] = (
            rows, counts, weight_sums, parents[:made][order],
            electrons[:, :made][:, order], ions[:, :made][:, order], energy,
        )  # fmt: skip
    return outputs


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("bound", [0.01, 0.7, 30.0])
@pytest.mark.parametrize("profiled", ["", "density", "thermal", "both"])
@pytest.mark.parametrize("stratum", [-1.0, 0.3])
def test_the_versions_agree(dtype, bound, profiled, stratum) -> None:
    """C++, NumPy and the emulated CUDA kernel, with dead, slow and too fast markers."""
    mcc = _operator("vahedi_surendra", "opal")
    rng = np.random.default_rng(8)
    num, num_candidates = 1000, 600
    start = (rng.standard_normal((3, num)) * 3.0e6).astype(dtype)
    start[:, ::7] = 0.0  # below every threshold but that of the elastic processes
    # the stratum goes by the place among the candidates, which the dead ones change
    alive = (rng.random(num) < 0.8) | (stratum >= 0.0)
    candidates = np.sort(rng.choice(num, num_candidates, replace=False))
    # a third of the markers lie above this bound, some of them far above it
    nu_max = 0.6 * mcc.frequency_bound("e", 4.0e6)
    factors = rng.uniform(0.3, 1.0, (2, num_candidates))
    outputs = _run_versions(
        mcc,
        start,
        rng.uniform(0.5, 1.5, num),
        alive,
        candidates.astype(np.int64),
        stratum,
        factors if profiled in ("density", "both") else UNIFORM_GAS,
        factors[::-1] if profiled in ("thermal", "both") else UNIFORM_GAS,
        nu_max,
        bound / nu_max,
    )
    reference = outputs["numpy"]
    assert reference[1][:4].min() > 0  # every process
    assert reference[1][-2] > 100  # bound violations
    if bound < 1.0:
        assert reference[1][-3] > 0  # null collisions
    for values_of in outputs.values():
        for values, expected in zip(values_of, reference, strict=True):
            scale = np.abs(expected).max(initial=0.0)
            tolerance = 1.0e-6 if values.dtype == np.float32 else 1.0e-11
            np.testing.assert_allclose(values, expected, rtol=0, atol=tolerance * scale)


def test_the_gaps_of_a_tiny_probability_do_not_overflow() -> None:
    rng = np.random.default_rng(0)
    for probability in (1.0e-300, 1.0e-20, 1.0e-18, 1.0e-12):
        for _ in range(200):
            assert _geometric_candidates(rng, 1000, probability).size == 0


@pytest.mark.parametrize("count", [1, 1001, 50001])
def test_max_squared_speed_kernel_matches_numpy(count) -> None:
    """Serial and (above 20 000 markers) split over the threads: the same maximum."""
    rng = np.random.default_rng(2)
    rows = rng.standard_normal((3, count))
    rows[:, count // 3] *= 10.0  # the fastest marker inside a chunk, not at its end
    values = []
    for implementation in ("cpp", "pyccel", "numpy"):
        host: Any = MAX_SQUARED_SPEED.host_kernel
        assert host.kernel.get(implementation) is not None
        result = np.zeros(1)
        with xp.kernels.use_host_kernel_implementation(implementation):
            MAX_SQUARED_SPEED(rows[0], rows[1], rows[2], result)
        values.append(float(result[0]))
    expected = float(np.max(np.sum(rows**2, axis=0)))
    assert values == pytest.approx([expected] * 3, rel=1.0e-14)


def test_mcc_kernel_takes_float32_velocities() -> None:
    """float32 velocity rows (the markers' precision): the float64 step, rounded to float32.

    Every load is converted to float64, so the step differs from the float64 one by the
    rounding of the stored velocities only.
    """
    mcc = _operator("vahedi_surendra", "uniform")
    plan = mcc.kernel_plan("e")
    assert plan is not None
    rng = np.random.default_rng(4)
    num, num_candidates = 500, 200
    start = (rng.standard_normal((3, num)) * 3.0e6).astype(np.float32)
    weights = rng.uniform(0.5, 1.5, num)
    candidates = np.sort(rng.choice(num, num_candidates, replace=False)).astype(
        np.int64
    )
    nu_max = mcc.frequency_bound(
        "e", float(np.sqrt(np.max(np.sum(start**2.0, axis=0)))) + 1e5
    )
    dt = 0.7 / nu_max
    results = {}
    for dtype in (np.float32, np.float64):
        velocities = start.astype(dtype)
        counts = np.zeros(plan.num_processes + 3, dtype=np.int64)
        weight_sums = np.zeros(plan.num_processes)
        parents = np.empty(num_candidates, dtype=np.int64)
        electrons, ions = np.empty((3, num_candidates)), np.empty((3, num_candidates))
        energy = np.zeros(1)
        MCC_COLLIDE(
            velocities[0], velocities[1], velocities[2], weights, candidates,
            SEED, -1.0, UNIFORM_GAS, UNIFORM_GAS, nu_max, dt, M_E, *plan.arguments,
            counts, weight_sums, parents, electrons, ions, energy,
        )  # fmt: skip
        made = counts[-1]
        results[dtype] = (velocities, counts, electrons[:, :made], energy, weight_sums)
    single, double = results[np.float32], results[np.float64]
    assert single[0].dtype == np.float32
    np.testing.assert_allclose(single[0], double[0].astype(np.float32), rtol=1e-6)
    np.testing.assert_array_equal(single[1], double[1])
    np.testing.assert_allclose(single[2], double[2], rtol=1e-12)
    np.testing.assert_allclose(single[3], double[3], rtol=1e-6)
    np.testing.assert_array_equal(single[4], double[4])
    largest = np.zeros(1)
    MAX_SQUARED_SPEED(start[0], start[1], start[2], largest)
    assert largest[0] == pytest.approx(
        float(np.max(np.sum(start.astype(float) ** 2, axis=0)))
    )


def test_geometric_candidates_are_bernoulli_draws() -> None:
    """Every marker is a candidate with the same probability, independently."""
    rng = np.random.default_rng(3)
    num, probability, draws = 1000, 0.05, 4000
    hits = np.zeros(num)
    sizes = []
    for _ in range(draws):
        candidates = _geometric_candidates(rng, num, probability)
        assert np.all(np.diff(candidates) > 0)
        assert candidates.size == 0 or (candidates[0] >= 0 and candidates[-1] < num)
        hits[candidates] += 1
        sizes.append(candidates.size)
    # per marker: binomial(draws, p), mean 200 and standard deviation 13.8
    assert abs(hits.mean() - draws * probability) < 1.0
    assert np.all(np.abs(hits - draws * probability) < 6.0 * 13.8)
    # the count per draw: binomial(num, p), variance num p (1 - p)
    assert np.var(sizes) == pytest.approx(
        num * probability * (1 - probability), rel=0.1
    )
    assert _geometric_candidates(rng, num, 1.0).size == num
    assert _geometric_candidates(rng, num, 0.0).size == 0


def test_the_kernel_plan_leaves_the_other_cases_to_the_array_operations() -> None:
    """Products the kernel does not make and other kinds: no plan; profiles have one."""
    elastic = CrossSection([0.0, 100.0], [1.0e-20, 1.0e-20])

    class Step(Profile):
        max_factor = 1.0

        def __call__(self, positions):
            return xp.ones(positions.shape[0])

    def plan(process, background=None):
        background = background or NeutralBackground("gas", 1.0e20, 0.025, M_HE)
        return MonteCarloCollisions(
            species_masses={"e": M_E, "ion": M_HE, "neg": M_HE},
            backgrounds=[background],
            processes={"e": [process]},
        ).kernel_plan("e")

    assert plan(CollisionProcess("elastic", "gas", elastic)) is not None
    assert (
        plan(
            CollisionProcess("elastic", "gas", elastic),
            NeutralBackground(
                "gas", 1.0e20, 0.025, M_HE, profile=Step(), temperature_profile=Step()
            ),
        )
        is not None
    )
    assert (
        plan(
            CollisionProcess(
                "attachment", "gas", elastic, products={"negative_ion": "neg"}
            )
        )
        is None
    )


@pytest.mark.parametrize(("num", "expected"), [(62, True), (63, False)])
def test_more_processes_than_the_cuda_kernel_holds(monkeypatch, num, expected) -> None:
    """On the device they run the array operations: the kernel counts 62 at most."""
    mcc = MonteCarloCollisions(
        species_masses={"e": M_E},
        backgrounds=[NeutralBackground("gas", 1.0e20, 0.0, M_HE)],
        processes={
            "e": [
                CollisionProcess(
                    "elastic", "gas", CrossSection.constant(1e-21), f"elastic {k}"
                )
                for k in range(num)
            ]
        },
        seed=1,
    )
    called = []
    monkeypatch.setattr("plasmacoll.mcc.xp.is_gpu", lambda array: True)
    monkeypatch.setattr("plasmacoll.mcc._fake_cupy", lambda: False)
    monkeypatch.setattr(mcc, "_collide_kernel", lambda *args: called.append(args))
    velocities = xp.ones((100, 3)) * 1.0e6
    result = mcc.collide("e", xp.zeros((100, 1)), velocities, xp.ones(100), 1.0e-6)
    assert bool(called) == expected
    assert (result.diagnostics.real_collisions > 0) != expected


@pytest.mark.parametrize("use_kernel", [True, False])
def test_profiles_give_the_local_rate_and_temperature(use_kernel: bool) -> None:
    """Elastic collisions at rest in a gas: the rate and the energy of each half of the box.

    The left half has a quarter of the density and the full temperature, the right half the
    full density and a quarter of the temperature. A second background without profiles never
    collides: the factors must go to the right one.
    """
    count = 400_000
    gas = NeutralBackground(
        "gas", 1.0e20, 1.0, M_HE,
        profile=FunctionProfile(lambda x: xp.where(x[:, 0] < 0.5, 0.25, 1.0), 1.0),
        temperature_profile=FunctionProfile(
            lambda x: xp.where(x[:, 0] < 0.5, 1.0, 0.25), 1.0
        ),
    )  # fmt: skip
    mcc = MonteCarloCollisions(
        species_masses={"ion": M_HE},
        backgrounds=[NeutralBackground("other", 1.0e20, 1.0, M_HE), gas],
        processes={
            "ion": [
                CollisionProcess(
                    "elastic", "other", CrossSection.constant(0.0), "none"
                ),
                CollisionProcess("backscatter", "gas", CrossSection.constant(1.0e-19)),
            ]
        },
        seed=5,
        use_kernel=use_kernel,
        max_collision_probability=1.0,
    )
    assert (mcc.kernel_plan("ion") is not None) or not use_kernel
    positions = xp.linspace(0.0, 1.0, count, endpoint=False)[:, None]
    result = mcc.collide("ion", positions, xp.zeros((count, 3)), xp.ones(count), 2.0e-6)
    # a marker at rest takes the velocity of its partner
    speed2 = np.sum(xp.to_numpy(result.velocities) ** 2, axis=1).reshape(2, -1)
    hits = np.count_nonzero(speed2, axis=1)
    # the rate n <g>: a quarter of the density at twice the speed on the left
    assert hits[0] / hits[1] == pytest.approx(0.5, rel=0.05)
    assert hits.min() > 3000
    # <g^2> of the partners that collide, with the rate as weight: 4 v_th^2
    energy = speed2.sum(axis=1) / hits / (4.0 * gas.thermal_speed**2)
    assert energy == pytest.approx([1.0, 0.25], rel=0.05)
