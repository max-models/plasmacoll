---
title: Null-collision method
description: What one collision step does, how the frequency bound is built, and how to choose the time step.
sidebar:
  order: 1
---

`MonteCarloCollisions` implements the null-collision method of Vahedi and Surendra
(Comput. Phys. Commun. **87**, 179 (1995)). A marker of species $s$ with velocity $\mathbf v$ meets
a neutral of background $b$ with velocity $\mathbf w$, drawn from the background's Maxwellian, at
relative speed $g = |\mathbf v - \mathbf w|$. Process $k$ has the collision frequency

$$\nu_k(g) = n_b\,\sigma_k(E)\,g,$$

where $n_b$ is the neutral density and $E$ the energy the cross section is tabulated against
(see [energy frames](/plasmacoll/guides/collision-processes/#energy-frames)).

## One step

1. **Bound.** The operator takes $g_{\max}$ as the fastest marker's speed plus eight thermal
   speeds of the neutrals and looks up a bound $\nu_{\max} \ge \sum_k \nu_k(g)$ for all
   $g \le g_{\max}$.
2. **Candidates.** Every marker becomes a candidate with probability
   $P = 1 - e^{-\nu_{\max}\Delta t}$. On NumPy the gaps between candidates are drawn from the geometric
   distribution of $P$ (the same independent draw per marker), so the cost scales with the
   candidates, not with all markers. Other generators (CuPy's) draw one number per marker.
3. **Selection.** Each candidate draws a neutral velocity and a uniform number $R \in [0, 1)$.
   With its total frequency $\nu = \sum_k\nu_k$ it collides if $R\,P < A = 1 - e^{-\nu\Delta t}$,
   with the process $k$ for which
   $\sum_{j<k}\nu_j \le R\,P\,\nu/A < \sum_{j\le k}\nu_j$. Otherwise it draws a *null*
   collision (nothing happens).
4. **Kinematics.** The chosen process changes the velocity, removes the marker or creates
   products. See [collision processes](/plasmacoll/guides/collision-processes/).

A marker thus collides with probability $1 - e^{-\nu\Delta t}$ per step, the probability of at
least one event in $\Delta t$, and with process $k$ in the share $\nu_k/\nu$. Neither depends on
the bound: one fast marker that raises $\nu_{\max}$ takes no collisions from the others.
(Accepting with $\nu/\nu_{\max}$, as the method is often written, gives $P\,\nu/\nu_{\max}$, up to
15 % less at $\nu_{\max}\Delta t = 0.6$.)

Steps 3 and 4 run in one compiled kernel (`plasmacoll.kernels.mcc_collide`, C++ on the CPU and
CUDA on the GPU) for every kind of process with a tabulated cross section (`CrossSection`). A
species with another cross section, a watched process or the `"rudd"` energy sharing runs the array
operations. The density and temperature profiles of the backgrounds are
evaluated in Python, at the candidates only. `MonteCarloCollisions.kernel_plan` says whether a
species takes the kernel. Both draw the same distributions;
`use_kernel=False` (or `PLASMACOLL_MCC_KERNEL=0`)
selects the array operations. `MCCDiagnostics.energy_change` reports the kinetic energy the
collisions added (the collided markers, the products, minus the removed markers), so an energy
budget need not sum over every marker.

## The frequency bound

At construction the operator tabulates $\nu(g) = \sum_k\nu_k(g)$ on a logarithmic grid of
`num_bound_samples` speeds, merged with the speeds of every table point and threshold, and stores
its running maximum. Because the cross sections are piecewise linear in energy, the frequency's
local maxima lie at or near those points. `bound_safety` (default 1.02) covers maxima between
grid points. Beyond the last table point the cross sections are constant and $\nu$ grows
linearly with $g$, which the direct evaluation at $g_{\max}$ covers. With tabulated cross
sections that evaluation is the tabulated frequency interpolated between the grid speeds
(and extended as $\nu \propto g$ beyond the grid), which costs no cross-section lookup.

The bound must hold. If a candidate's real total frequency exceeds $\nu_{\max}$, the candidate
always collides, but too few markers were candidates: the collision rate is underestimated. The operator counts such candidates in `MCCDiagnostics.bound_violations` and
warns once.

On the GPU, with uniform backgrounds, the compiled kernel looks at every marker itself. Its speed
limit is 1.05 times the largest speed of the last step, so that nothing has to be read before the
launch. A marker up to the limit is a candidate if $R < P$; a faster one, for which $\nu_{\max}$ is no
bound, is always one. Both collide if $R < A$, so an old limit costs work and changes no collision.

## Density profiles and thinning

A background with a profile has density $n_b\,f(\mathbf x)$. The bound uses the largest
factor $\max f$, and each candidate's real frequency uses the factor at its position. Markers
where the gas is thin are therefore mostly null collisions. This is thinning of a Poisson process.

A profile is a `DensityProfile` (piecewise linear along one axis) or a
`FunctionProfile(function, max_factor)` of all position components; any object with a
`max_factor` and a call on the positions works. A `FunctionProfile` must not exceed its
`max_factor`; where it does, the candidates are counted as bound violations.

## Flowing and heated gas

`NeutralBackground(..., drift=(ux, uy, uz))` is a gas flowing with that mean velocity, and
`temperature_profile=` scales its temperature in space like a density profile. Neutral partners
are drawn from the local drifting Maxwellian, and the bound covers relative speeds up to the
marker speed plus the flow speed plus eight of the largest thermal speeds.

A background is fixed during a step. To follow gas heating or depletion, build the new
background between steps and pass it to `MonteCarloCollisions.set_background`, which
retabulates the bound.

A cross section can change between steps in the same way, for instance as the population of a
vibrational level that it belongs to evolves. `MonteCarloCollisions.set_cross_section(name,
cross_section)` replaces the cross section of the process `name`, rebuilds its superelastic
inverse if it has one, and retabulates the bound:

```python
mcc.set_cross_section(
    "e + H2(v=1) excitation", CrossSection(energy, 2.0 * sigma, threshold)
)
```

## Counting events

`MCCDiagnostics.counts` holds the real collisions per process, counted in markers.
`MCCDiagnostics.weights` holds the same events in physical particles: the summed weights of the
markers that collided. With markers of unequal weight (after splitting and merging, or for
products of a boosted process) only the latter gives a rate:

```python
diagnostics = mcc.collide("e", positions, velocities, weights, dt).diagnostics
rate = diagnostics.weights["ionization"] / (volume * dt)  # ionizations per m^3 and s
```

For a boosted process both cover the events in which the incident marker collided, an unbiased
estimate of the events; `forced` counts the others.

## Choosing the time step

A marker collides at most once per step, and products do not collide in the step that created
them. Rates are therefore correct to first order in the marker's own $\nu\Delta t$, whatever the
bound. A population that ionizes at constant $\nu$ grows by $2 - e^{-\nu\Delta t}$ per step instead
of $e^{\nu\Delta t}$, which
[the ionization example](/plasmacoll/examples/03-ionization-attachment/) measures. Keep
$\nu_{\max}\Delta t \lesssim 0.1$ (at most 5 % of the collisions of the fastest markers are lost), or collide every $m$ steps
with $m\Delta t$ only if $\nu_{\max} m\Delta t$ stays that small.

The operator checks this: `MCCDiagnostics.collision_probability` reports
$1 - e^{-\nu_{\max}\Delta t}$ of every call, and the operator warns once when it exceeds
`max_collision_probability` (default 0.1).

## Variance reduction

Three options change how the collisions are drawn, not their rates. They are off by default
and a watched species takes the array operations.

**Forced collisions.** `CollisionProcess(..., boost=B)` draws the process $B$ times as often.
Every such event makes the products with the weight $w/B$; the incident marker really collides
in one event out of $B$ and is left as it was in the others (`MCCDiagnostics.forced` counts
those, `counts` the real ones). The expectations are unchanged, and a rare product, such as
H$^-$ from dissociative attachment, gets $B$ times the markers at $1/B$ of the weight. The bound
covers the boosted frequency, and $\nu$ is the sum of the boosted frequencies, so $B\,\nu_k\Delta t$
must stay small too: the rates are right to first order in it.

**Stratified sampling.** `MonteCarloCollisions(..., sampling="stratified")` takes every
$1/P$-th stored marker from a random offset as a candidate, and draws the numbers $R$ of the
candidates from a Kronecker sequence with a random shift. Every marker keeps its probabilities.
With the markers stored cell by cell, the collisions of a cell then stay within about one of
their expectation: 1000 markers per cell with 33 expected ionizations give a variance of 0.5
per cell instead of the binomial 35.

**Scores.** `MonteCarloCollisions(..., scores=[name, ...])` watches processes: under
$\sigma_k \to (1 + \theta_k)\,\sigma_k$ a candidate's draw has the log-probability derivative

$$s_k = \delta_{jk} + \nu_k\left(\frac{\Delta t}{e^{\nu\Delta t} - 1} - \frac{1}{\nu}\right) \ \text{(it drew } j\text{)}, \qquad s_k = -\frac{\nu_k\,\Delta t}{1 - e^{-(\nu_{\max} - \nu)\Delta t}} \ \text{(null collision)}.$$

For small steps the bracket vanishes, and the null collision gives $-\nu_k/(\nu_{\max} - \nu)$.
`MCCResult.scores` holds these changes per marker (`ScoreEvents`), and
`collide_species(..., scores=ScoreRecord())` collects them with the parents of the products,
which inherit their parent's score. Summed along a marker's history to $S_k$, they give the
derivative of any tally that is linear in the markers,
$\partial_{\theta_k}\langle\sum_i w_i g_i\rangle = \langle\sum_i w_i g_i S_{k,i}\rangle$, from the
run itself (the likelihood-ratio method; differential operator sampling in neutron transport).
It is the derivative at fixed fields: the response of a self-consistent field to the changed
charge is not in it. The scores are read from the null collisions, so the operator raises
$\nu_{\max}$ of a watched species by `score_headroom` (default 2).

## Random numbers

Every operator owns a generator. `seed` and `rank` select the stream
`numpy.random.SeedSequence(seed, spawn_key=(rank,))`, so MPI ranks that pass their rank draw
independent numbers from one seed, and a run with the same seed and rank count is reproducible.
On the CuPy backend the stream seeds a CuPy generator. A generator can also be passed directly
with `rng=`.

The compiled kernels (this one, and those of the Coulomb and DSMC collisions) take one seed per
call from the generator and draw the numbers themselves with a counter-based generator, Philox
(Salmon et al., SC'11), as a function of the seed, the marker or cell, and the number of the draw.
The result therefore does not depend on the number of threads.
