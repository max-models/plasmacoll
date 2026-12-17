---
title: Reactions between markers
description: Mutual neutralization, recombination, charge transfer and ionization between two marker species, both changed in the same event.
sidebar:
  order: 8
---

The Monte Carlo collisions collide markers with a background. A plasma species can be that
background (a `DynamicProfile` target), but then only one side changes: mutual neutralization of
H⁺ and H⁻ is two processes that keep the pairs on average, not event by event.
`plasmacoll.reactions.react` pairs the markers of two species in every cell and changes both in
the same event.

| kind              | reaction                 | what happens                                                                          | products                  |
| ----------------- | ------------------------ | ------------------------------------------------------------------------------------- | ------------------------- |
| `elastic`         | $A + B \to A + B$        | relative velocity turned isotropically in the centre of mass; also a species with itself | none                      |
| `charge_transfer` | $A^+ + A \to A + A^+$    | relative velocity reversed: for equal masses the ion takes the neutral's velocity     | none                      |
| `neutralization`  | $A^+ + B^- \to A + B$    | both lose the event weight                                                            | optional `a`, `b`         |
| `recombination`   | $e + A^+ \to A$          | both lose the event weight; the neutral at the centre-of-mass velocity                 | optional `neutral`        |
| `detachment`      | $A^- + B \to A + B + e$  | the ion loses the weight; the electron takes $\tfrac12\mu g^2 - \Delta E$             | `electron`, optional `neutral` |
| `ionization`      | $e + B \to 2e + B^+$     | the neutral marker loses the weight; the electrons share $\tfrac12 m_e g^2 - \Delta E$ | `electron`, `ion`         |

An event acts on the smaller weight of the pair, $w = \min(w_i, w_j)$, on both markers; a
heavier marker is split (its remainder keeps the old velocity). So the two species of a
neutralization lose the same weight in every step, and elastic and charge-transfer events keep
momentum and energy exactly, whatever the weights. The selection is Bird's no-time-counter
scheme with the pair probability scaled by the larger weight, which gives the rate
$n_a n_b \langle\sigma g\rangle$ for any weights.

```python
import numpy as np

from plasmacoll import CellMarkers, CrossSection, Reaction, make_rng, react
from plasmacoll.constants import ATOMIC_MASS

m_h = 1.008 * ATOMIC_MASS
rng = np.random.default_rng(0)
n, cells, volume = 2000, 4, 1e-13  # markers, cells and the volume of a cell (m^3)
keys = np.sort(np.arange(n) % cells)


def ions(temperature_ev):
    velocities = rng.normal(0.0, np.sqrt(temperature_ev * 1.602e-19 / m_h), (3, n))
    return CellMarkers.from_sorted(velocities, np.full(n, 1e6), keys, cells, m_h, 0.0)


positive, negative = ions(0.5), ions(1.0)
neutralization = Reaction(
    ("H+", "H-"),
    "neutralization",
    CrossSection.constant(1e-18),
    products={"a": "H", "b": "H"},
)
result = react(
    neutralization, positive, negative, 1e-9, volume, masses={"H": m_h}, rng=make_rng(1)
)
print(result.total, "events")
# both species lost the same weight; removed markers have zero weight
print(positive.weights.sum() - negative.weights.sum())
```

The caller removes the markers listed in `result.removed` and adds `result.created` (the
products, and the split-off parts of heavier reactants under their own species). With
positions given (`positions=(pos_a, pos_b)` in cell order) the new markers start where their
parents are.

Limits: the rate holds for the state at the start of the step to $O(\nu\Delta t)$; a cell that
would draw more candidates than it has pairs is capped and counted in
`result.bound_violations` (the step is too long for the densities). The markers of a cell are
taken as uniformly mixed. The arrays are processed on the host. Detachment does not change its
partner, and ionization by a heavy incident starts the electron at the centre of mass.
