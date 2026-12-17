"""The physical events per process (`MCCDiagnostics.weights`) and `set_cross_section`.

The cross sections are synthetic, not physical data.
"""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import CollisionProcess, CrossSection, MonteCarloCollisions
from plasmacoll.background import NeutralBackground
from plasmacoll.mcc import MCCResult
from plasmacoll.tests.unit._helpers import HEAVY, M_E, M_HE, speed_for

#: Equal weights: an integer, so every order of summing them is exact.
EQUAL_WEIGHT = 3.0 * 2.0**20
NUM = 20_000
DT = 1.0e-9


def host(array) -> np.ndarray:
    return np.asarray(xp.to_numpy(array))


def _processes(boost: float = 1.0) -> list[CollisionProcess]:
    """Elastic and ionization (both kernel kinds), and attachment when boosted."""
    processes = [
        CollisionProcess(
            "elastic", "gas", CrossSection.constant(4.0e-20), name="elastic"
        ),
        CollisionProcess(
            "ionization",
            "gas",
            CrossSection.constant(2.0e-20, threshold=15.0),
            name="ionization",
            products={"electron": "e", "ion": "ion"},
        ),
    ]
    if boost != 1.0:
        processes.append(
            CollisionProcess(
                "attachment",
                "gas",
                CrossSection.constant(5.0e-21),
                name="attachment",
                products={"negative_ion": "neg"},
                boost=boost,
            )
        )
    return processes


def _operator(
    processes: list[CollisionProcess],
    use_kernel: bool,
    backgrounds: list[NeutralBackground] | None = None,
    seed: int = 7,
) -> MonteCarloCollisions:
    return MonteCarloCollisions(
        species_masses={"e": M_E, "ion": M_HE, "neg": M_HE},
        backgrounds=backgrounds or [NeutralBackground("gas", 1.0e21, 0.0, HEAVY)],
        processes={"e": processes},
        seed=seed,
        use_kernel=use_kernel,
    )


def _markers(seed: int, equal: bool) -> tuple:
    """Markers at 20-60 eV in random directions, with equal or widely spread weights."""
    rng = np.random.default_rng(seed)
    directions = rng.standard_normal((NUM, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    speeds = speed_for(1.0, M_E) * np.sqrt(rng.uniform(20.0, 60.0, NUM))
    weights = (
        np.full(NUM, EQUAL_WEIGHT)
        if equal
        else 10.0 ** rng.uniform(3.0, 12.0, NUM)  # nine decades
    )
    return (
        xp.zeros((NUM, 1)),
        xp.asarray(directions * speeds[:, None]),
        xp.asarray(weights),
    )


def _collide(mcc: MonteCarloCollisions, equal: bool) -> tuple:
    positions, velocities, weights = _markers(3, equal)
    result = mcc.collide("e", positions, velocities, weights, DT)
    return host(velocities), host(weights), result


def _collided(start: np.ndarray, result: MCCResult) -> dict[str, np.ndarray]:
    """The rows that collided per process, read from the markers and the products.

    The neutral is at rest and infinitely heavy: an elastic collision turns the
    velocity, an ionization changes it and makes a product electron whose parent
    is the row, a (real) attachment removes the row. A forced attachment leaves
    the row as it was.
    """
    removed = host(result.removed)
    changed = np.any(host(result.velocities) != start, axis=1) & ~removed
    ionized = np.zeros(NUM, dtype=bool)
    for batch in result.created.get("e", []):
        ionized[host(batch.parents)] = True
    return {
        "elastic": changed & ~ionized,
        "ionization": ionized,
        "attachment": removed,
    }


@pytest.mark.parametrize("use_kernel", [True, False])
@pytest.mark.parametrize("boost", [1.0, 4.0])
def test_equal_weights_give_weight_times_counts(use_kernel: bool, boost: float) -> None:
    """With equal weights w the physical events are exactly w times the counts."""
    mcc = _operator(_processes(boost), use_kernel)
    _, _, result = _collide(mcc, equal=True)
    diagnostics = result.diagnostics
    assert set(diagnostics.weights) == set(diagnostics.counts)
    for name, count in diagnostics.counts.items():
        assert count > 100, name
        assert diagnostics.weights[name] == EQUAL_WEIGHT * count
    if boost != 1.0:
        assert diagnostics.forced["attachment"] > 0


@pytest.mark.parametrize("use_kernel", [True, False])
@pytest.mark.parametrize("boost", [1.0, 4.0])
def test_weights_sum_the_collided_markers(use_kernel: bool, boost: float) -> None:
    """Weights over nine decades: each process sums the weights of its markers."""
    mcc = _operator(_processes(boost), use_kernel)
    if use_kernel and boost == 1.0:
        assert mcc.kernel_plan("e") is not None  # the fused path
    if boost != 1.0:
        assert mcc.kernel_plan("e") is None  # a boosted species: the per-process path
    start, weights, result = _collide(mcc, equal=False)
    diagnostics = result.diagnostics
    for name, rows in _collided(start, result).items():
        if name not in diagnostics.counts:
            continue
        assert diagnostics.counts[name] == int(np.count_nonzero(rows)), name
        assert diagnostics.weights[name] == pytest.approx(
            float(np.sum(weights[rows])), rel=1.0e-12, abs=0
        ), name
        # not the counts times the mean weight
        assert diagnostics.weights[name] != pytest.approx(
            diagnostics.counts[name] * float(np.mean(weights)), rel=1.0e-3, abs=0
        )


def test_no_collision_gives_no_weights() -> None:
    """A step without candidates leaves the weights empty, like the counts."""
    mcc = _operator(_processes(), True)
    positions, velocities, weights = _markers(4, True)
    result = mcc.collide("e", positions, velocities, weights, 0.0)
    assert result.diagnostics.weights == {} == result.diagnostics.counts


def _doubled(cross_section: CrossSection) -> CrossSection:
    return CrossSection(
        cross_section.energy, 2.0 * cross_section.sigma, cross_section.threshold
    )


def _excited_operator(
    excitation: CrossSection, use_kernel: bool = True, seed: int = 7
) -> MonteCarloCollisions:
    """Elastic, ionization and an excitation to ``gas*`` with its superelastic inverse."""
    processes = [
        *_processes(),
        CollisionProcess(
            "excitation",
            "gas",
            excitation,
            name="excitation",
            energy_loss=12.0,
            upper_state="gas*",
            statistical_weight_ratio=3.0,
        ),
    ]
    backgrounds = [
        NeutralBackground("gas", 1.0e21, 0.0, HEAVY),
        NeutralBackground("gas*", 1.0e20, 0.0, HEAVY),
    ]
    return _operator(processes, use_kernel, backgrounds, seed)


EXCITATION = CrossSection([12.0, 30.0, 100.0], [0.0, 3.0e-21, 1.0e-21], 12.0)


def test_set_cross_section_doubles_the_frequency_of_that_process_only() -> None:
    """The replaced process's frequency doubles, the others' stay; its inverse follows."""
    mcc = _excited_operator(EXCITATION)
    before = {p.name: p for p in mcc.processes["e"]}
    speeds = xp.asarray(np.geomspace(1.0e5, 1.0e7, 200))
    old = {
        name: host(mcc.process_frequency("e", process, speeds))
        for name, process in before.items()
    }
    mcc.set_cross_section("excitation", _doubled(EXCITATION))
    after = {p.name: p for p in mcc.processes["e"]}
    assert list(after) == list(before)  # the same processes in the same order
    for name, process in after.items():
        new = host(mcc.process_frequency("e", process, speeds))
        if name == "excitation":
            assert np.count_nonzero(old[name]) > 50
            np.testing.assert_allclose(new, 2.0 * old[name], rtol=1.0e-14, atol=0)
        elif name == "excitation (superelastic)":
            # detailed balance is linear in the forward cross section
            np.testing.assert_allclose(new, 2.0 * old[name], rtol=1.0e-12, atol=0)
        else:
            assert process is before[name]
            np.testing.assert_array_equal(new, old[name])
    rebuilt = after["excitation"].superelastic()
    np.testing.assert_array_equal(
        host(after["excitation (superelastic)"].cross_section.sigma),
        host(rebuilt.cross_section.sigma),
    )


@pytest.mark.parametrize(
    ("name", "use_kernel"),
    [("excitation", False), ("ionization", True), ("ionization", False)],
)
def test_set_cross_section_matches_an_operator_built_with_it(
    name: str, use_kernel: bool
) -> None:
    """A 0D step after the replacement is the step of an operator built from scratch.

    The bound, the kernel arrays and the inverse are rebuilt, so with the same seed
    the counts, the weights and the velocities agree exactly; on the fused path
    (an ionization replaced, no excited state) as well as the per-process path.
    """
    ionization = _processes()[1].cross_section
    if name == "excitation":
        changed = _excited_operator(EXCITATION, use_kernel)
        fresh = _excited_operator(_doubled(EXCITATION), use_kernel)
        changed.set_cross_section(name, _doubled(EXCITATION))
    else:
        changed = _operator(_processes(), use_kernel)
        fresh_processes = _processes()
        fresh_processes[1] = CollisionProcess(
            "ionization",
            "gas",
            _doubled(ionization),
            name="ionization",
            products={"electron": "e", "ion": "ion"},
        )
        fresh = _operator(fresh_processes, use_kernel)
        changed.kernel_plan("e")  # built before the replacement: must be rebuilt
        changed.set_cross_section(name, _doubled(ionization))
        if use_kernel:
            assert changed.kernel_plan("e") is not None
    assert changed.frequency_bound("e", 1.0e7) == fresh.frequency_bound("e", 1.0e7)
    results = [_collide(mcc, equal=False) for mcc in (changed, fresh)]
    (_, _, first), (_, _, second) = results
    assert first.diagnostics.counts[name] > 100
    assert first.diagnostics.counts == second.diagnostics.counts
    assert first.diagnostics.weights == second.diagnostics.weights
    np.testing.assert_array_equal(host(first.velocities), host(second.velocities))


def test_set_cross_section_rejects_unknown_and_inverse_names() -> None:
    """An unknown name raises KeyError; a superelastic inverse follows its excitation."""
    mcc = _excited_operator(EXCITATION)
    with pytest.raises(KeyError, match="no-such-process"):
        mcc.set_cross_section("no-such-process", EXCITATION)
    with pytest.raises(ValueError, match="inverse"):
        mcc.set_cross_section("excitation (superelastic)", EXCITATION)
