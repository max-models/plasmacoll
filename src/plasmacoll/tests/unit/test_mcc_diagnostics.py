"""The deferred collision diagnostics stay in their arrays until they are read."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest
from cunumpy.kernel_testing import emulation_compiler

from plasmacoll import CollisionProcess, MonteCarloCollisions, NeutralBackground
from plasmacoll.mcc import MCCDiagnostics
from plasmacoll.tests.unit._helpers import M_E, M_HE, constant


def _deferred(counts, weights, energy, warn=None):
    diagnostics = MCCDiagnostics(candidates=5, collision_probability=0.25)
    names = ("elastic:gas", "ionization:gas")
    diagnostics._set_deferred(names, counts, weights, energy, warn)
    return diagnostics


def test_device_arrays_are_read_back_on_the_first_access() -> None:
    counts = np.array([4, 1, 2, 1, 1, 0, 3], dtype=np.int64)
    weights = np.array([8.0, 2.0])
    energy = np.array([0.25])
    warnings = []
    diagnostics = _deferred(counts, weights, energy, warnings.append)
    assert diagnostics.candidates == 5
    assert diagnostics.collision_probability == pytest.approx(0.25)
    names, device_counts, device_weights, device_energy = diagnostics.device_arrays()
    assert names == ("elastic:gas", "ionization:gas")
    assert device_counts.tolist() == [4, 1]
    assert device_weights.tolist() == [8.0, 2.0]
    assert device_energy.tolist() == [0.25]
    assert diagnostics.null_collisions == 2
    assert diagnostics.counts == {"elastic:gas": 4, "ionization:gas": 1}
    assert diagnostics.weights == {"elastic:gas": 8.0, "ionization:gas": 2.0}
    assert diagnostics.forced == {"ionization:gas": 3}
    assert diagnostics.bound_violations == 1
    assert diagnostics.energy_change == pytest.approx(0.25)
    assert diagnostics.real_collisions == 5
    assert warnings == [1]
    assert diagnostics.device_arrays() is None


def test_a_device_record_does_not_call_remove_without_a_removing_process() -> None:
    """A species whose processes only scatter calls no ``remove`` (which reads the
    device mask on CuPy); one with a removing process does."""

    class Markers:
        def __init__(self):
            self.removed = []

        @property
        def positions(self):
            return xp.zeros((4, 1))

        @property
        def velocities(self):
            return xp.ones((4, 3)) * 1.0e6

        @property
        def weights(self):
            return xp.ones(4)

        def add(self, positions, velocities, weights):
            pass

        def remove(self, mask):
            self.removed.append(xp.to_numpy(mask).copy())

    elastic = CollisionProcess("elastic", "gas", constant(1.0e-18))
    attachment = CollisionProcess(
        "attachment", "gas", constant(1.0e-18), products={"negative_ion": "neg"}
    )
    scattering = MonteCarloCollisions(
        species_masses={"e": M_E},
        backgrounds=[NeutralBackground("gas", 1e20, 0.0, M_HE)],
        processes={"e": [elastic]},
        seed=1,
    )
    markers = Markers()
    scattering.collide_species({"e": markers}, dt=1.0e-6)
    assert markers.removed == []
    removing = MonteCarloCollisions(
        species_masses={"e": M_E, "neg": M_E},
        backgrounds=[NeutralBackground("gas", 1e20, 0.0, M_HE)],
        processes={"e": [attachment]},
        seed=1,
    )
    removing.collide_species({"e": markers}, dt=1.0e-6, untracked={})
    assert len(markers.removed) == 1
    assert np.any(markers.removed[0])


def test_the_kernel_plan_keeps_cross_section_tables_on_the_device() -> None:
    from cunumpy.kernel_testing import run_in_fake_cupy_subprocess

    code = """
import cunumpy as xp
from plasmacoll import (
    CollisionProcess,
    CrossSection,
    MonteCarloCollisions,
    NeutralBackground,
)

mcc = MonteCarloCollisions(
    species_masses={"e": 9.1093837015e-31},
    backgrounds=[NeutralBackground("gas", 1.0e20, 0.0, 6.646e-27)],
    processes={
        "e": [
            CollisionProcess(
                "elastic", "gas", CrossSection([0.0, 100.0], [1.0e-20, 1.0e-20])
            )
        ]
    },
    seed=1,
)
with xp.profiling.count_transfers() as transfers:
    plan = mcc.kernel_plan("e")
assert plan is not None
assert not [e for e in transfers.events if e.kind == "to_host"], transfers.report()
assert any(xp.is_gpu(a) for a in plan.arguments)
with xp.profiling.count_transfers() as transfers:
    plan.device_arguments()
assert not [e for e in transfers.events if e.kind == "to_host"], transfers.report()
print("PLAN_OK")
"""
    result = run_in_fake_cupy_subprocess(
        code, env={"CUNUMPY_BACKEND": "cupy"}, timeout=300
    )
    assert "PLAN_OK" in result.stdout


@pytest.mark.skipif(
    emulation_compiler() is None, reason="no C++ compiler for emulation"
)
def test_the_deferred_kernel_path_matches_the_host_read() -> None:
    from cunumpy.kernel_testing import run_in_fake_cupy_subprocess

    code = """
import cunumpy as xp
from cunumpy.kernel_testing import emulated_launches

from plasmacoll import CollisionProcess, MonteCarloCollisions, NeutralBackground
from plasmacoll.tests.unit._helpers import M_E, M_HE, constant
import plasmacoll.mcc as mcc_module

mcc_module._fake_cupy = lambda: False


def make():
    return MonteCarloCollisions(
        species_masses={"e": M_E},
        backgrounds=[NeutralBackground("gas", 1.0e20, 0.0, M_HE)],
        processes={"e": [CollisionProcess("elastic", "gas", constant(1.0e-18))]},
        seed=3,
    )


num = 500
velocities = xp.asarray([[3.0e6, 1.0e5, -2.0e5]] * num)
positions = xp.zeros((num, 1))
weights = xp.ones(num)
mcc = make()
plan = mcc.kernel_plan("e")
assert plan is not None
plan.device_arguments()
with emulated_launches():
    with xp.profiling.count_transfers() as transfers:
        deferred = mcc.collide(
            "e", positions, velocities, weights, 1.0e-8, deferred=True
        )
assert not [e for e in transfers.events if e.kind == "to_host"], transfers.report()
diagnostics = deferred.diagnostics
pending = diagnostics.device_arrays()
assert pending is not None
names, counts, weight_sums, energy = pending
assert all(xp.is_gpu(a) for a in (counts, weight_sums, energy))
with emulated_launches():
    host = make().collide(
        "e", positions, velocities, weights, 1.0e-8, deferred=False
    )
assert diagnostics.counts == host.diagnostics.counts
assert diagnostics.weights == host.diagnostics.weights
assert diagnostics.null_collisions == host.diagnostics.null_collisions
assert diagnostics.bound_violations == host.diagnostics.bound_violations
assert abs(diagnostics.energy_change - host.diagnostics.energy_change) <= 1e-12 * max(1.0, abs(host.diagnostics.energy_change))
assert diagnostics.device_arrays() is None
print("DEFERRED_MCC_OK")
"""
    result = run_in_fake_cupy_subprocess(
        code,
        env={"CUNUMPY_BACKEND": "cupy"},
        timeout=600,
    )
    assert "DEFERRED_MCC_OK" in result.stdout


@pytest.mark.skipif(
    emulation_compiler() is None, reason="no C++ compiler for emulation"
)
@pytest.mark.parametrize("boost", [1.0, 3.0])
def test_the_products_on_the_device_are_those_of_the_host(boost: float) -> None:
    """The same events, sorted by process and marker, with their energy; seeds alike."""
    from cunumpy.kernel_testing import run_in_fake_cupy_subprocess

    code = f"""
import cunumpy as xp
import numpy as np
from cunumpy.kernel_testing import emulated_launches

from plasmacoll import CollisionProcess, MonteCarloCollisions, NeutralBackground
from plasmacoll.tests.unit._helpers import M_E, M_HE, constant
import plasmacoll.mcc as mcc_module

mcc_module._fake_cupy = lambda: False
rng = np.random.default_rng(4)
num = 800
start = rng.standard_normal((num, 3)) * 3.0e6
where, weight = rng.random((num, 2)), rng.random(num) + 0.5
alive = rng.random(num) < 0.9


def collide(backend, deferred=False):
    xp.set_backend(backend)
    mcc = MonteCarloCollisions(
        species_masses={{"e": M_E, "ion": M_HE, "minus": M_HE}},
        backgrounds=[NeutralBackground("gas", 1.0e20, 0.025, M_HE)],
        processes={{"e": [
            CollisionProcess("elastic", "gas", constant(1.0e-18)),
            CollisionProcess("ionization", "gas", constant(1.0e-18), energy_loss=9.0,
                             products={{"electron": "e", "ion": "ion"}}, boost={boost}),
            CollisionProcess("attachment", "gas", constant(5.0e-19),
                             products={{"negative_ion": "minus"}}),
        ]}},
        seed=3,
    )
    if backend == "cupy":
        mcc.kernel_plan("e").device_arguments()
    arrays = [xp.asarray(a) for a in (where, start, weight)]
    with emulated_launches():
        return mcc.collide(
            "e", *arrays, 1.0e-9, alive=xp.asarray(alive), deferred=deferred
        )


for deferred in (False, True):
    got = collide("cupy", deferred)
    assert xp.is_gpu(got.velocities)
    energy = got.diagnostics.energy_change
    assert set(got.created) == {{"e", "ion", "minus"}}
    after = xp.to_numpy(got.velocities)
    kept = ~xp.to_numpy(got.removed)

    def kinetic(mass, w, v):
        return 0.5 * mass * np.sum(w * np.sum(v**2, axis=1))

    expected = kinetic(M_E, weight * kept, after) - kinetic(M_E, weight, start)
    for name, batches in got.created.items():
        for batch in batches:
            rows = xp.to_numpy(batch.parents)
            assert rows.size and np.all(alive[rows])
            np.testing.assert_array_equal(xp.to_numpy(batch.positions), where[rows])
            w, v = xp.to_numpy(batch.weights), xp.to_numpy(batch.velocities)
            factor = {boost} if name != "minus" else 1.0
            np.testing.assert_allclose(w, weight[rows] / factor)
            assert v.shape == (rows.size, 3)
            assert np.all(np.diff(rows) > 0)
            expected += kinetic(M_E if name == "e" else M_HE, w, v)
    scale = kinetic(M_E, weight, start)
    assert abs(energy - expected) < 1e-12 * scale, (energy, expected)
    assert sum(len(b) for b in got.created.values()) == (5 if {boost} > 1.0 else 3)
print("PRODUCTS_OK")
"""
    result = run_in_fake_cupy_subprocess(
        code, env={"CUNUMPY_BACKEND": "cupy"}, timeout=600
    )
    assert "PRODUCTS_OK" in result.stdout


@pytest.mark.skipif(
    emulation_compiler() is None, reason="no C++ compiler for emulation"
)
def test_an_old_speed_limit_changes_no_collision_on_the_device() -> None:
    """The limit of the last step, too low or too high, and none: the same velocities."""
    from cunumpy.kernel_testing import run_in_fake_cupy_subprocess

    code = """
import cunumpy as xp
import numpy as np
from cunumpy.kernel_testing import emulated_launches

from plasmacoll import CollisionProcess, MonteCarloCollisions, NeutralBackground
from plasmacoll.tests.unit._helpers import M_E, M_HE, constant
import plasmacoll.mcc as mcc_module

mcc_module._fake_cupy = lambda: False
start = np.random.default_rng(4).standard_normal((800, 3)) * 3.0e6
fastest = np.sqrt((start**2).sum(axis=1).max())
reference = None
for deferred in (False, True):
    for speed in (None, 0.0, 0.3 * fastest, 5.0 * fastest):
        mcc = MonteCarloCollisions(
            species_masses={"e": M_E},
            backgrounds=[NeutralBackground("gas", 1.0e20, 0.025, M_HE)],
            processes={"e": [CollisionProcess("elastic", "gas", constant(1.0e-18))]},
            seed=3,
        )
        if speed is not None:
            mcc._last_speeds["e"] = np.array([speed**2]).view(np.int64)
        with emulated_launches():
            got = mcc.collide(
                "e", xp.zeros((800, 1)), xp.asarray(start), xp.ones(800), 1.0e-9,
                deferred=deferred,
            )
        velocities = xp.to_numpy(got.velocities)
        reference = velocities if reference is None else reference
        np.testing.assert_array_equal(velocities, reference)
        seen = got.diagnostics
        moved = int(np.any(velocities != start, axis=1).sum())
        assert seen.real_collisions == moved > 100
        assert seen.candidates == moved + seen.null_collisions <= 800
        assert seen.bound_violations == 0
        # the next step starts from the largest speed of this one, before the collisions
        limit = mcc._speed_limit("e", None)
        assert abs(limit / (1.05 * fastest) - 1.0) < 1e-12
print("SPEED_LIMIT_OK")
"""
    result = run_in_fake_cupy_subprocess(
        code, env={"CUNUMPY_BACKEND": "cupy"}, timeout=600
    )
    assert "SPEED_LIMIT_OK" in result.stdout


def test_counters_construct_and_set_from_host_values() -> None:
    diagnostics = MCCDiagnostics(
        candidates=3,
        null_collisions=1,
        counts={"elastic": 2},
        weights={"elastic": 4.0},
        forced={"elastic": 1},
        bound_violations=0,
        collision_probability=0.5,
        energy_change=1.5,
    )
    assert diagnostics.candidates == 3
    assert diagnostics.real_collisions == 2
    assert diagnostics.energy_change == 1.5
    diagnostics.candidates = 7
    diagnostics.null_collisions = 2
    diagnostics.counts = {"attachment": 3}
    diagnostics.weights = {"attachment": 6.0}
    diagnostics.forced = {"attachment": 1}
    diagnostics.bound_violations = 4
    diagnostics.collision_probability = 0.25
    diagnostics.energy_change = 2.5
    assert diagnostics.real_collisions == 3
    assert diagnostics.forced == {"attachment": 1}
    assert diagnostics.bound_violations == 4
    assert diagnostics.collision_probability == pytest.approx(0.25)
    assert diagnostics.energy_change == 2.5
    assert "candidates=7" in repr(diagnostics)
