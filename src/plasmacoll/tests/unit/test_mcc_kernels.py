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
from plasmacoll.process import PROCESS_KINDS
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


class _Step:
    """The outputs of one call of the kernel, the events by marker."""

    def __init__(
        self, plan, name, start, weights, alive, chosen, gas, nu_max, dt, **options
    ):
        stride, stratum = options.get("stride", 1), options.get("stratum", -1.0)
        size, num = chosen.size, plan.num_processes
        if stride == 3:
            flat = np.ascontiguousarray(start.T).reshape(-1)
            rows = [flat[axis:] for axis in range(3)]
        else:
            flat = start.copy()
            rows = list(flat)
        self.counts = np.zeros(2 * num + 3, dtype=np.int64)
        self.weight_sums, self.energy = np.zeros(num), np.zeros(1)
        self.largest_square = np.zeros(1, dtype=np.int64)
        room = options.get("room", size)
        markers, codes = np.empty(room, dtype=np.int64), np.empty(room, dtype=np.int64)
        velocities = np.empty((9, room))
        arguments = (
            *rows, stride, weights, chosen, SEED, stratum, *gas, nu_max, dt, M_E,
            *plan.host_arguments(), self.counts, self.weight_sums, markers, codes, velocities,
            self.energy,
        )  # fmt: skip
        if name == "cuda":
            device: Any = MCC_COLLIDE.cuda_kernel
            emulate_cuda_kernel(
                device.instantiate(Real=start.dtype.type),
                *arguments,
                alive.view(np.int8),
                plan.product_mass,
                options.get("speed_limit", -1.0),
                self.largest_square,
                n_threads=size,
            )
        else:
            host: Any = MCC_COLLIDE.host_kernel
            assert host.kernel.get(name) is not None
            with xp.kernels.use_host_kernel_implementation(name):
                MCC_COLLIDE(*arguments)
        made = min(self.counts[num + 2], room)
        if name != "cuda" and made:
            # the CUDA version counts the energy of the products as well
            squares = (velocities[:, :made].reshape(3, 3, made) ** 2).sum(axis=1)
            moving = plan.product_mass[codes[:made] % num].T
            carried = np.where(moving > 0.0, moving * squares, 0.0).sum(axis=0)
            self.energy += 0.5 * np.sum(weights[markers[:made]] * carried)
        order = np.argsort(markers[:made])
        self.start = start
        self.velocities = flat.reshape(-1, 3).T if stride == 3 else flat
        self.markers, self.codes = markers[order], codes[order]
        self.events = velocities[:, order]

    def compare(self, other, tolerance, single=1.0e-6) -> None:
        """Assert that two steps agree."""
        for name in ("counts", "markers", "codes"):
            np.testing.assert_array_equal(getattr(self, name), getattr(other, name))
        for name in ("velocities", "weight_sums", "events", "energy"):
            values, expected = getattr(self, name), getattr(other, name)
            atol = np.abs(expected).max(initial=0.0) * tolerance
            if values.dtype == np.float32:
                atol *= single / tolerance
            np.testing.assert_allclose(
                values, expected, rtol=0, atol=atol, err_msg=name
            )


#: The versions that run here.
VERSIONS = ("numpy", "cpp", *(("cuda",) if emulation_compiler() is not None else ()))


def _collided(mcc, num=500, num_candidates=200, bound=0.7, dtype=float, **options):
    """The step of every version for random markers."""
    plan = mcc.kernel_plan("e")
    assert plan is not None
    rng = np.random.default_rng(1)
    start = (rng.standard_normal((3, num)) * 3.0e6).astype(dtype)
    candidates = np.sort(rng.choice(num, num_candidates, replace=False))
    fastest = float(np.sqrt(np.max(np.sum(start.astype(float) ** 2, axis=0)))) + 1.0e5
    nu_max = mcc.frequency_bound("e", fastest)
    gas = (np.empty((len(plan.backgrounds), 0)),) * 2
    return {
        name: _Step(
            plan, name, start, np.linspace(0.5, 1.5, num),
            np.ones(num, dtype=bool), candidates, options.pop("gas", gas), nu_max,
            bound / nu_max, **options,
        )
        for name in VERSIONS
    }  # fmt: skip


@pytest.mark.parametrize("scattering", ["isotropic", "vahedi_surendra", "okhrimovskyy"])
@pytest.mark.parametrize("sharing", ["equal", "uniform", "opal"])
def test_compiled_mcc_kernel_matches_numpy(scattering: str, sharing: str) -> None:
    """The versions give the same step."""
    steps = _collided(_operator(scattering, sharing))
    counts = steps["cpp"].counts
    assert counts[:4].min() > 0  # every process happened
    assert steps["cpp"].weight_sums.min() > 0  # their weights summed
    assert counts[5] == 0  # no bound violation under the operator's bound
    assert counts[6] == counts[2]  # the ionizations are recorded
    for step in steps.values():
        step.compare(steps["numpy"], 1.0e-12)


#: Every kind: its products and what else it needs.
KIND_OPTIONS: dict[str, dict[str, Any]] = {
    "elastic": {},
    "backscatter": {"products": {"neutral": "atom"}},
    "excitation": {"energy_loss": 5.0, "upper_state": "B"},
    "superelastic": {"energy_loss": 5.0},
    "dissociation": {"energy_loss": 5.0, "products": {"fragment": "atom"}},
    "ionization": {"energy_loss": 9.0, "products": {"electron": "e", "ion": "ion"}},
    "dissociative_ionization": {
        "energy_loss": 9.0,
        "products": {"electron": "light", "ion": "ion", "fragment": "atom"},
        "energy_sharing": "opal",
        "sharing_energy": 6.0,
    },
    "attachment": {"products": {"negative_ion": "ion"}},
    "dissociative_attachment": {"products": {"negative_ion": "ion", "fragment": "atom"}},
    "charge_transfer": {"products": {"ion": "ion", "neutral": "atom"}},
    "detachment": {"energy_loss": 0.8, "products": {"electron": "light"}},
    "stripping": {
        "products": {"projectile": "atom", "electron": "light", "ion": "ion"},
        "charge_change": 2,
    },
    "beam_ionization": {
        "products": {"ion": "ion", "electron": "light"}, "sharing_energy": 7.0
    },
    "recombination": {"products": {"neutral": "atom"}},
    "dissociative_recombination": {
        "products": {"fragment": "atom", "partner_fragment": "ion"}, "energy_release": 3.0
    },
    "three_body_recombination": {"products": {"neutral": "atom"}, "third_body": "B"},
}  # fmt: skip


def _operator_of(kind: str, boost: float = 1.0, **options: Any) -> MonteCarloCollisions:
    """Two processes, the second of ``kind``, with a species of its own mass per product."""
    sigma = 3.0e-20 / (1.0e20 if kind == "three_body_recombination" else 1.0)
    settings = {"scattering": "vahedi_surendra", **KIND_OPTIONS[kind]}
    return MonteCarloCollisions(
        species_masses={"e": M_E, "light": 0.5 * M_E, "ion": M_HE, "atom": 0.4 * M_HE},
        backgrounds=[
            NeutralBackground("A", 1.0e20, 2.0, M_HE, drift=(1.0e4, 0.0, -2.0e4)),
            NeutralBackground("B", 1.0e20, 1.0, 0.7 * M_HE),
        ],
        processes={
            "e": [
                CollisionProcess("elastic", "B", CrossSection.constant(1.0e-20)),
                CollisionProcess(
                    kind, "A", CrossSection.constant(sigma), name="it", boost=boost,
                    **settings,
                ),
            ],
        },
        seed=0,
        max_collision_probability=1.0,
        **options,
    )  # fmt: skip


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", PROCESS_KINDS)
def test_the_versions_agree_for_every_kind(kind, dtype) -> None:
    """Every kind, unboosted for (N, 3) markers and boosted for component rows."""
    products = "products" in KIND_OPTIONS[kind]
    for boost, stride in ((1.0, 3), (3.0 if products else 1.0, 1)):
        mcc = _operator_of(kind, boost)
        steps = _collided(mcc, dtype=dtype, bound=2.0, stride=stride)
        reference = steps["numpy"]
        num = reference.weight_sums.size  # three with the inverse of an excitation
        real, forced = reference.counts[1], reference.counts[num + 4]
        assert real > 10
        assert (forced > 10) == (boost > 1.0)
        recorded = (
            0 if kind == "elastic" else real + forced + (num == 3) * reference.counts[2]
        )
        assert reference.counts[num + 2] == recorded
        for step in steps.values():
            step.compare(reference, 1.0e-12)


@pytest.mark.parametrize("kind", PROCESS_KINDS)
@pytest.mark.parametrize("boost", [1.0, 3.0])
def test_the_kernel_gives_the_statistics_of_the_array_operations(kind, boost) -> None:
    """The rates, and the weight, momentum and energy of all that a step makes."""
    if boost > 1.0 and "products" not in KIND_OPTIONS[kind]:
        pytest.skip("boosted processes have products")
    count = 60_000
    rng = np.random.default_rng(7)
    start = rng.standard_normal((count, 3)) * 1.5e6 + [1.0e6, 0.0, 0.0]
    weights = rng.uniform(0.5, 1.5, count)
    seen = []
    for use_kernel in (True, False):
        mcc = _operator_of(kind, boost, use_kernel=use_kernel)
        result = mcc.collide(
            "e", xp.zeros((count, 1)), xp.asarray(start), xp.asarray(weights), 3.0e-8
        )
        made = result.diagnostics
        moments = {
            "count": [made.counts["it"], made.counts["it"]],
            "forced": [made.forced.get("it", 0)] * 2,
            "removed": [int(xp.count_nonzero(result.removed))] * 2,
        }
        kept = xp.to_numpy(weights * ~xp.to_numpy(result.removed))
        new = xp.to_numpy(result.velocities)
        batches = {"incident": [(kept, new)]}
        for name in ("created", "consumed", "excited", "deexcited", "recombined"):
            for species, made_of in getattr(result, name).items():
                batches[f"{name} {species}"] = [
                    (xp.to_numpy(m.weights), xp.to_numpy(m.velocities)) for m in made_of
                ]
        energies = 0.0
        for name, batch in batches.items():
            w = np.concatenate([part[0] for part in batch])
            v = np.concatenate([part[1] for part in batch])
            for label, values in (
                ("weight", w),
                ("momentum", w * v[:, 0]),
                ("energy", w * np.sum(v**2, axis=1)),
            ):
                moments[f"{name} {label}"] = [np.sum(values), np.sum(values**2)]
            species = name.split()[-1]
            if name == "incident" or name.startswith("created"):
                mass = mcc.species_masses["e" if name == "incident" else species]
                energies += 0.5 * mass * np.sum(w * np.sum(v**2, axis=1))
        # the energy change is that of all the markers
        energies -= 0.5 * M_E * np.sum(weights * np.sum(start**2, axis=1))
        scale = 0.5 * M_E * np.sum(weights * np.sum(start**2, axis=1))
        assert made.energy_change == pytest.approx(
            energies, abs=1.0e-9 * scale, rel=1e-6
        )
        seen.append(moments)
    kernel, arrays = seen
    assert kernel.keys() == arrays.keys()
    for name, (value, variance) in kernel.items():
        spread = np.sqrt(variance + arrays[name][1])
        assert abs(value - arrays[name][0]) <= 4.5 * spread, name


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("bound", [0.01, 0.7, 30.0])
@pytest.mark.parametrize("profiled", ["", "density", "thermal", "both"])
@pytest.mark.parametrize("stratum", [-1.0, 0.3])
def test_the_versions_agree(dtype, bound, profiled, stratum) -> None:
    """C++, NumPy and the emulated CUDA kernel, with dead, slow and too fast markers."""
    mcc = _operator("vahedi_surendra", "opal")
    plan = mcc.kernel_plan("e")
    assert plan is not None
    rng = np.random.default_rng(8)
    num, num_candidates = 1000, 600
    start = (rng.standard_normal((3, num)) * 3.0e6).astype(dtype)
    start[:, ::7] = 0.0  # below every threshold but that of the elastic processes
    # the stratum goes by the place among the candidates, which the dead ones change
    alive = (rng.random(num) < 0.8) | (stratum >= 0.0)
    candidates = np.sort(rng.choice(num, num_candidates, replace=False))
    weights = rng.uniform(0.5, 1.5, num)
    # a third of the markers lie above this bound, some of them far above it
    nu_max = 0.6 * mcc.frequency_bound("e", 4.0e6)
    factors = rng.uniform(0.3, 1.0, (2, num_candidates))
    gas = (
        factors if profiled in ("density", "both") else UNIFORM_GAS,
        factors[::-1].copy() if profiled in ("thermal", "both") else UNIFORM_GAS,
    )
    steps = {}
    for name in VERSIONS:
        # the CUDA kernel skips the dead candidates, the others do not get them
        columns = slice(None) if name == "cuda" else alive[candidates]
        local = [np.ascontiguousarray(g[:, columns]) if g.size else g for g in gas]
        steps[name] = _Step(
            plan, name, start, weights, alive, candidates[columns], local, nu_max,
            bound / nu_max, stratum=stratum,
        )  # fmt: skip
    reference = steps["numpy"]
    assert reference.counts[:4].min() > 0  # every process
    assert reference.counts[5] > 100  # bound violations
    if bound < 1.0:
        assert reference.counts[4] > 0  # null collisions
    for step in steps.values():
        step.compare(reference, 1.0e-11)


@pytest.mark.skipif("cuda" not in VERSIONS, reason="no C++ compiler")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("quantile", [0.0, 0.5, 1.0])
def test_the_speed_limit_changes_no_collision(dtype, quantile) -> None:
    """The kernel that draws the candidates itself collides as if all markers were candidates.

    So a limit from an earlier step, which none, half or all of the markers exceed, is exact.
    """
    mcc = _operator("vahedi_surendra", "opal")
    plan = mcc.kernel_plan("e")
    assert plan is not None
    rng = np.random.default_rng(12)
    num = 3000
    start = (rng.standard_normal((3, num)) * 3.0e6).astype(dtype)
    start[:, ::7] = 0.0
    alive = rng.random(num) < 0.8
    weights = rng.uniform(0.5, 1.5, num)
    squares = np.sum(start.astype(float) ** 2, axis=0)
    limit = np.sqrt(np.quantile(squares, quantile))
    fastest = 8.0 * max(b.max_thermal_speed for b in mcc._backgrounds.values())
    dt = 0.7 / mcc.frequency_bound("e", np.sqrt(squares.max()) + fastest)
    everyone = np.arange(num)
    expected = _Step(
        plan, "numpy", start, weights, alive, everyone[alive], (UNIFORM_GAS,) * 2,
        1.0e3 / dt, dt,
    )  # fmt: skip
    step = _Step(
        plan, "cuda", start, weights, alive, everyone, (UNIFORM_GAS,) * 2,
        mcc.frequency_bound("e", limit + fastest), dt, speed_limit=limit,
    )  # fmt: skip
    processes = plan.num_processes
    assert expected.counts[:processes].min() > 0
    # with a limit the null collisions are those of the candidates only
    assert step.counts[processes] <= expected.counts[processes]
    assert step.counts[processes + 1] == 0
    step.counts[processes] = expected.counts[processes]
    step.compare(expected, 1.0e-11)
    largest = step.largest_square.view(np.float64)[0]
    assert largest == pytest.approx(squares[alive].max(), rel=1.0e-15)


@pytest.mark.skipif("cuda" not in VERSIONS, reason="no C++ compiler")
def test_an_event_without_room_does_not_happen() -> None:
    """It counts as a violation of the bound, and its marker keeps its velocity."""
    mcc = _operator("vahedi_surendra", "opal")
    plan = mcc.kernel_plan("e")
    assert plan is not None
    rng = np.random.default_rng(3)
    num, room = 500, 5
    start = rng.standard_normal((3, num)) * 1.0e7
    everyone, alive = np.arange(num), np.ones(num, dtype=bool)
    full, short = (
        _Step(
            plan, "cuda", start, np.ones(num), alive, everyone, (UNIFORM_GAS,) * 2,
            0.0, 1.0 / mcc.frequency_bound("e", 3.0e7), speed_limit=0.0, room=size,
        )
        for size in (num, room)
    )  # fmt: skip
    events, lost = plan.num_processes + 2, full.markers.size - room
    assert lost > 0
    assert full.counts[events - 1] == 0 and short.counts[events - 1] == lost
    assert short.counts[: events - 2].sum() == full.counts[: events - 2].sum() - lost
    left = np.setdiff1d(full.markers, short.markers)
    assert left.size == lost
    np.testing.assert_array_equal(short.velocities[:, left], start[:, left])
    others = np.setdiff1d(everyone, left)
    np.testing.assert_array_equal(
        short.velocities[:, others], full.velocities[:, others]
    )


def test_the_gaps_of_a_tiny_probability_do_not_overflow() -> None:
    rng = np.random.default_rng(0)
    for probability in (1.0e-300, 1.0e-20, 1.0e-18, 1.0e-12):
        for _ in range(200):
            assert _geometric_candidates(rng, 1000, probability).size == 0


@pytest.mark.parametrize("stride", [1, 3])
@pytest.mark.parametrize("count", [1, 1001, 50001])
def test_max_squared_speed_kernel_matches_numpy(count, stride) -> None:
    """Serial and (above 20 000 markers) split over the threads: the same maximum."""
    rng = np.random.default_rng(2)
    rows = rng.standard_normal((3, count))
    rows[:, count // 3] *= 10.0  # the fastest marker inside a chunk, not at its end
    flat = np.ascontiguousarray(rows.T).reshape(-1)
    parts = [flat[axis:] for axis in range(3)] if stride == 3 else list(rows)
    values = []
    for implementation in ("cpp", "pyccel", "numpy"):
        host: Any = MAX_SQUARED_SPEED.host_kernel
        assert host.kernel.get(implementation) is not None
        result = np.zeros(1)
        with xp.kernels.use_host_kernel_implementation(implementation):
            MAX_SQUARED_SPEED(*parts, stride, result)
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
    single = _collided(mcc, dtype=np.float32)["cpp"]
    start = single.start.astype(float)
    nu_max = mcc.frequency_bound(
        "e", float(np.sqrt(np.max(np.sum(start**2, axis=0)))) + 1.0e5
    )
    rng = np.random.default_rng(1)
    rng.standard_normal(start.shape)
    chosen = np.sort(rng.choice(start.shape[1], 200, replace=False))
    double = _Step(
        plan, "cpp", start, np.linspace(0.5, 1.5, start.shape[1]), None, chosen,
        (UNIFORM_GAS, UNIFORM_GAS), nu_max, 0.7 / nu_max,
    )  # fmt: skip
    assert single.velocities.dtype == np.float32
    single.compare(double, 1.0e-12)
    largest = np.zeros(1)
    MAX_SQUARED_SPEED(*single.start, 1, largest)
    assert largest[0] == pytest.approx(float(np.max(np.sum(start**2, axis=0))))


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
    """Watched processes and other cross sections: no plan; profiles have one."""
    elastic = CrossSection([0.0, 100.0], [1.0e-20, 1.0e-20])

    class Step(Profile):
        max_factor = 1.0

        def __call__(self, positions):
            return xp.ones(positions.shape[0])

    def plan(process, background=None, **options):
        background = background or NeutralBackground("gas", 1.0e20, 0.025, M_HE)
        return MonteCarloCollisions(
            species_masses={"e": M_E, "ion": M_HE, "neg": M_HE},
            backgrounds=[background],
            processes={"e": [process]},
            **options,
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
    attaching = CollisionProcess(
        "attachment", "gas", elastic, products={"negative_ion": "neg"}
    )
    assert plan(attaching) is not None
    assert plan(attaching, scores=("attachment:gas",)) is None

    class Other(CrossSection):
        """Not the table the kernel reads."""

    other = Other([0.0, 100.0], [1.0e-20, 1.0e-20])
    assert plan(CollisionProcess("elastic", "gas", other)) is None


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


@pytest.mark.parametrize("use_kernel", [True, False])
@pytest.mark.parametrize("boost", [1.0, 4.0])
def test_stripping_releases_its_electrons_with_every_projectile(use_kernel, boost):
    """Two electrons per projectile, also when most events are forced ones."""
    mcc = _operator_of("stripping", boost, use_kernel=use_kernel)
    velocities = xp.ones((5000, 3)) * 1.0e6
    created = mcc.collide(
        "e", xp.zeros((5000, 1)), velocities, xp.ones(5000), 3.0e-8
    ).created  # fmt: skip
    projectiles, electrons = (
        sum(float(xp.sum(batch.weights)) for batch in created[name])
        for name in ("atom", "light")
    )
    assert projectiles > 100.0
    assert electrons == pytest.approx(2.0 * projectiles)
