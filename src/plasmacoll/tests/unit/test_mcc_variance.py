"""Forced collisions, stratified sampling and score events of the MCC.

The cross sections are synthetic, not physical data.
"""

from __future__ import annotations

import math

import cunumpy as xp
import numpy as np
import pytest

from plasmacoll import (
    CollisionProcess,
    MonteCarloCollisions,
    NeutralBackground,
    ScoreRecord,
)
from plasmacoll.markers import ParticleArrays
from plasmacoll.mcc import _kronecker, _systematic_candidates
from plasmacoll.tests.unit._helpers import HEAVY, M_E, M_P, beam, constant, speed_for

DENSITY = 1.0e20
ENERGY = 50.0
SIGMA_ELASTIC = 2.0e-19
SIGMA_REACTION = 1.0e-19


def _operator(processes, **options) -> MonteCarloCollisions:
    options.setdefault("seed", 11)
    options.setdefault("bound_safety", 1.0)
    return MonteCarloCollisions(
        species_masses={"e": M_E, "ion": M_P, "n": M_P},
        backgrounds=[NeutralBackground("gas", DENSITY, 0.0, HEAVY)],
        processes={"e": processes},
        **options,
    )


def _ionizing(boost: float = 1.0) -> list[CollisionProcess]:
    return [
        CollisionProcess("elastic", "gas", constant(SIGMA_ELASTIC)),
        CollisionProcess(
            "ionization",
            "gas",
            constant(SIGMA_REACTION, threshold=10.0),
            energy_loss=10.0,
            products={"electron": "e", "ion": "ion"},
            boost=boost,
        ),
    ]


def _attaching(boost: float = 1.0) -> list[CollisionProcess]:
    return [
        CollisionProcess("elastic", "gas", constant(SIGMA_ELASTIC)),
        CollisionProcess(
            "attachment",
            "gas",
            constant(SIGMA_REACTION),
            products={"negative_ion": "n"},
            boost=boost,
        ),
    ]


def _step(fraction: float, sigma: float = SIGMA_ELASTIC + SIGMA_REACTION) -> float:
    """The time step in which a beam marker is a candidate with ``fraction``."""
    rate = DENSITY * sigma * speed_for(ENERGY, M_E)
    return -math.log(1.0 - fraction) / rate


def _events(num: int, dt: float, boost: float = 1.0) -> float:
    """The expected draws of the reaction among ``num`` beam markers in ``dt``."""
    drawn = SIGMA_ELASTIC + boost * SIGMA_REACTION
    candidate = 1.0 - math.exp(-DENSITY * drawn * speed_for(ENERGY, M_E) * dt)
    return num * candidate * boost * SIGMA_REACTION / drawn


def _host(array) -> np.ndarray:
    """``array`` as a NumPy array, whatever the backend."""
    return np.asarray(xp.to_numpy(array))


def _joined(batches, field: str) -> np.ndarray:
    return np.concatenate([_host(getattr(batch, field)) for batch in batches])


# --------------------------------------------------------------------------- #
# Forced collisions
# --------------------------------------------------------------------------- #
def test_a_boost_needs_products_and_is_at_least_one() -> None:
    with pytest.raises(ValueError, match="boost must be >= 1"):
        CollisionProcess("elastic", "gas", constant(1e-19), boost=0.5)
    with pytest.raises(ValueError, match="needs a process with products"):
        CollisionProcess("elastic", "gas", constant(1e-19), boost=4.0)


def test_a_boosted_process_makes_more_and_lighter_products_at_the_same_rate() -> None:
    num, boost, dt = 400_000, 8.0, _step(0.02)
    weights = xp.full(num, 3.0)
    results = {}
    for factor in (1.0, boost):
        mcc = _operator(_ionizing(factor), use_kernel=False)
        before = beam(num, ENERGY, M_E)
        result = mcc.collide("e", xp.zeros((num, 1)), before, weights, dt)
        results[factor] = (result, before)
    plain, _ = results[1.0]
    forced, before = results[boost]
    events = _events(num, dt, boost)
    ion_weights = _joined(forced.created["ion"], "weights")
    # the same weight of products (to the second order of the step), in eight
    # times the markers of an eighth the weight
    assert np.allclose(ion_weights, 3.0 / boost)
    assert len(ion_weights) == pytest.approx(events, rel=0.03)
    assert ion_weights.sum() == pytest.approx(3.0 * events / boost, rel=0.03)
    assert events / boost == pytest.approx(_events(num, dt), rel=0.05)
    plain_weights = _joined(plain.created["ion"], "weights")
    assert plain_weights.sum() == pytest.approx(3.0 * _events(num, dt), rel=0.06)
    # the incident electrons ionize as often as without the boost
    counts = forced.diagnostics.counts
    assert counts["ionization:gas"] == pytest.approx(events / boost, rel=0.06)
    assert forced.diagnostics.forced["ionization:gas"] == pytest.approx(
        (boost - 1.0) * events / boost, rel=0.03
    )
    changed = np.count_nonzero(
        np.any(_host(forced.velocities) != _host(before), axis=1)
    )
    assert changed == counts["ionization:gas"] + counts["elastic:gas"]
    # and the gas loses the weight of the products
    assert _joined(forced.consumed["gas"], "weights").sum() == pytest.approx(
        ion_weights.sum()
    )
    assert plain.diagnostics.forced == {}


def test_a_forced_attachment_removes_the_electron_once_in_boost_events() -> None:
    num, boost, dt = 300_000, 5.0, _step(0.03)
    events = _events(num, dt, boost)
    mcc = _operator(_attaching(boost), use_kernel=False)
    result = mcc.collide(
        "e", xp.zeros((num, 1)), beam(num, ENERGY, M_E), xp.ones(num), dt
    )
    weights = _joined(result.created["n"], "weights")
    parents = _joined(result.created["n"], "parents")
    removed = _host(result.removed)
    assert np.count_nonzero(removed) == pytest.approx(events / boost, rel=0.06)
    assert len(weights) == pytest.approx(events, rel=0.03)
    assert np.allclose(weights, 1.0 / boost)
    # every product knows the row of its parent, removed or not
    assert parents.shape == weights.shape
    assert set(np.nonzero(removed)[0]) <= set(parents)


def test_collide_now_refuses_a_boosted_process() -> None:
    mcc = _operator(_ionizing(4.0))
    with pytest.raises(ValueError, match="no boosted process"):
        mcc.collide_now("e", xp.zeros((3, 1)), beam(3, ENERGY, M_E), xp.ones(3))


def test_a_boosted_process_has_a_kernel_plan() -> None:
    assert _operator(_ionizing()).kernel_plan("e") is not None
    assert _operator(_ionizing(2.0)).kernel_plan("e") is not None


# --------------------------------------------------------------------------- #
# Stratified sampling
# --------------------------------------------------------------------------- #
def test_the_systematic_sample_takes_every_marker_with_the_same_probability() -> None:
    rng = np.random.default_rng(5)
    num, probability, draws = 97, 0.13, 20_000
    hits = np.zeros(num)
    sizes = []
    for _ in range(draws):
        chosen = _host(_systematic_candidates(rng, num, probability))
        hits[chosen] += 1
        sizes.append(len(chosen))
    sigma = math.sqrt(probability * (1.0 - probability) / draws)
    assert np.all(np.abs(hits / draws - probability) < 5.0 * sigma)
    # the size of the sample is the expectation rounded down or up
    assert set(sizes) <= {12, 13}
    assert len(_systematic_candidates(rng, 0, 0.5)) == 0
    assert len(_systematic_candidates(rng, 7, 1.0)) == 7


def test_the_kronecker_numbers_are_uniform_and_evenly_spread() -> None:
    rng = np.random.default_rng(6)
    numbers = _host(_kronecker(rng, 1000))
    assert numbers.min() >= 0.0 and numbers.max() < 1.0
    # any run of 100 holds 30 +- 3 below 0.3 (a binomial draw scatters by 4.6)
    below = np.convolve(numbers < 0.3, np.ones(100), mode="valid")
    assert np.all(np.abs(below - 30.0) <= 3.0)


@pytest.mark.parametrize("use_kernel", [False, True])
def test_stratified_collisions_per_cell_stay_near_their_expectation(
    use_kernel: bool,
) -> None:
    cells, per_cell, fraction = 200, 1000, 0.1
    num = cells * per_cell
    share = SIGMA_REACTION / (SIGMA_ELASTIC + SIGMA_REACTION)
    spread = {}
    for sampling in ("random", "stratified"):
        mcc = _operator(_ionizing(), sampling=sampling, use_kernel=use_kernel)
        assert mcc.sampling == sampling
        result = mcc.collide(
            "e",
            xp.zeros((num, 1)),
            beam(num, ENERGY, M_E),
            xp.ones(num),
            _step(fraction),
        )
        parents = _host(result.created["ion"][0].parents)
        counts = np.bincount(parents // per_cell, minlength=cells)
        spread[sampling] = (counts.mean(), counts.var())
    expected = per_cell * fraction * share
    for mean, _ in spread.values():
        assert mean == pytest.approx(expected, rel=0.03)
    # binomial for the independent draw, about one for the stratified one
    assert spread["random"][1] == pytest.approx(expected, rel=0.35)
    assert spread["stratified"][1] < 0.1 * spread["random"][1]


def test_sampling_must_be_known() -> None:
    with pytest.raises(ValueError, match="sampling must be one of"):
        _operator(_ionizing(), sampling="sobol")


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #
def test_scores_must_name_processes() -> None:
    with pytest.raises(ValueError, match="distinct process names"):
        _operator(_attaching(), scores=["nope"])
    with pytest.raises(ValueError, match="score_headroom must be > 1"):
        _operator(_attaching(), scores=["attachment:gas"], score_headroom=1.0)
    mcc = _operator(_attaching(), scores=["attachment:gas"])
    assert mcc.score_names == ("attachment:gas",)
    assert mcc.kernel_plan("e") is None


def test_a_watched_species_gets_room_for_null_collisions() -> None:
    """A beam at the bound draws no null collision: the bound is doubled for the scores."""
    num, dt = 100_000, _step(0.05)
    arguments = ("e", xp.zeros((num, 1)), beam(num, ENERGY, M_E), xp.ones(num), dt)
    plain = _operator(_attaching(), use_kernel=False).collide(*arguments)
    watched = _operator(_attaching(), scores=["elastic:gas"]).collide(*arguments)
    assert plain.diagnostics.null_collisions == 0
    assert plain.scores is None
    assert watched.diagnostics.collision_probability == pytest.approx(1.0 - 0.95**2)
    assert watched.diagnostics.null_collisions == pytest.approx(
        0.5 * watched.diagnostics.candidates, rel=0.05
    )
    assert watched.diagnostics.real_collisions == pytest.approx(
        plain.diagnostics.real_collisions, rel=0.06
    )


@pytest.mark.parametrize("boost", [1.0, 4.0])
@pytest.mark.parametrize(("fraction", "steps"), [(0.05, 12), (0.85, 3)])
def test_the_scores_give_the_derivative_of_the_survivors_of_an_attachment(
    boost: float, fraction: float, steps: int
) -> None:
    """Survivors of ``n`` steps: ``N (1 - q)^n``, ``q`` the attachment per step.

    With ``nu_max dt`` of 0.05 and of 1.9, where every real collision has a score.
    """
    num = 300_000
    # the operator leaves room for the null collisions: twice the drawn frequencies
    drawn = SIGMA_ELASTIC + boost * SIGMA_REACTION
    mcc = _operator(_attaching(boost), scores=["attachment:gas", "elastic:gas"])
    dt = _step(fraction, 2.0 * drawn)
    path = DENSITY * speed_for(ENERGY, M_E) * dt

    def remaining(attachment: float, elastic: float) -> float:
        """The survivors with the two cross sections scaled by ``1 + theta``."""
        reaction = (1.0 + attachment) * boost * SIGMA_REACTION
        total = reaction + (1.0 + elastic) * SIGMA_ELASTIC
        q = (1.0 - math.exp(-total * path)) * reaction / total / boost
        return (1.0 - q) ** steps

    velocities = beam(num, ENERGY, M_E)
    positions, weights = xp.zeros((num, 1)), xp.ones(num)
    alive = xp.ones(num, dtype=bool)
    scores = np.zeros((2, num))
    for _ in range(steps):
        result = mcc.collide(
            "e", positions, velocities, weights, dt, alive=alive, in_place=True
        )
        events = result.scores
        assert events is not None
        scores[:, _host(events.indices)] += _host(events.values)
        alive &= ~result.removed
    alive = _host(alive)
    survivors = np.count_nonzero(alive) / num
    expected = remaining(0.0, 0.0)
    assert survivors == pytest.approx(
        expected, abs=5.0 * math.sqrt(expected * (1.0 - expected) / num)
    )
    # the scores have zero mean over all markers ...
    for row in scores:
        assert abs(row.mean()) < 5.0 * row.std() / math.sqrt(num)
    # ... and weighted with the tally they are its derivatives: more elastic collisions
    # leave fewer steps to the attachment, at most one collision being made in each
    h = 1.0e-4
    derivatives = (
        (remaining(h, 0.0) - remaining(-h, 0.0)) / (2.0 * h),
        (remaining(0.0, h) - remaining(0.0, -h)) / (2.0 * h),
    )
    for row, derivative in zip(scores, derivatives, strict=True):
        samples = alive * row
        assert samples.mean() == pytest.approx(
            derivative, abs=5.0 * samples.std() / math.sqrt(num)
        )
    samples = alive * scores[0]
    assert samples.std() / math.sqrt(num) < 0.05 * abs(derivatives[0])
    if fraction > 0.5:  # large enough to see: the old rule had none
        assert derivatives[1] > 10.0 * (alive * scores[1]).std() / math.sqrt(num)


@pytest.mark.parametrize("longer", [1.0, 1.0e3, 1.0e300])
def test_the_score_of_a_candidate_without_a_frequency_is_zero(longer: float) -> None:
    """Below every threshold a candidate draws the null collision, without a NaN.

    Also in a step so long that ``exp(nu dt)`` overflows.
    """
    num = 2000
    mcc = MonteCarloCollisions(
        species_masses={"e": M_E, "ion": M_P},
        backgrounds=[NeutralBackground("gas", DENSITY, 0.0, HEAVY)],
        processes={
            "e": [
                CollisionProcess(
                    "elastic", "gas", constant(SIGMA_ELASTIC, threshold=10.0)
                ),
                *_ionizing()[1:],
            ]
        },
        seed=1,
        scores=["ionization:gas"],
    )
    # half of the markers lie below the threshold of 10 eV
    velocities = xp.concatenate([beam(num, 5.0, M_E), beam(num, ENERGY, M_E)])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = mcc.collide(
            "e",
            xp.zeros((2 * num, 1)),
            velocities,
            xp.ones(2 * num),
            longer * _step(0.9),
        )
    assert result.scores is not None
    values, indices = _host(result.scores.values), _host(result.scores.indices)
    assert np.all(np.isfinite(values)) and len(indices) > 0
    assert indices.min() >= num  # the slow ones carry no score
    assert result.diagnostics.null_collisions > num // 2


def test_collide_species_reports_the_scores_and_the_parents_of_the_products() -> None:
    num = 50_000
    mcc = _operator(_ionizing(), scores=["ionization:gas"])
    species = {
        "e": ParticleArrays(
            positions=xp.zeros((num, 1)),
            velocities=beam(num, ENERGY, M_E),
            weights=xp.ones(num),
        ),
        "ion": ParticleArrays.empty(1),
    }
    record = ScoreRecord()
    diagnostics = mcc.collide_species(species, dt=_step(0.1), scores=record)
    assert record.names == ("ionization:gas",)
    events = record.events["e"]
    indices, values = _host(events.indices), _host(events.values)
    ionized = indices[values[0] > 0.0]
    assert len(ionized) == diagnostics["e"].counts["ionization:gas"]
    # the ions and the new electrons were born of the electrons that drew ionization
    for product in ("ion", "e"):
        ((incident, parents),) = record.births[product]
        assert incident == "e"
        assert np.array_equal(np.sort(_host(parents)), np.sort(ionized))
    # the null and the elastic collisions carry the negative part
    assert np.all(values[0][values[0] > 0.0] > 0.9)
    assert np.any(values[0] < 0.0)
    # without watched processes nothing is reported
    quiet = ScoreRecord()
    _operator(_ionizing()).collide_species(
        {"e": species["e"], "ion": species["ion"]}, dt=_step(0.1), scores=quiet
    )
    assert quiet.events == {} and quiet.names == ()
