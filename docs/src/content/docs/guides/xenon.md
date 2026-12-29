---
title: Xenon
description: Electron processes in xenon from a downloaded LXCat set, with double ionization, and Xe⁺ scattering and charge exchange, for Hall thruster models.
sidebar:
  order: 7
---

`plasmacoll.xenon` builds the collisions of a xenon discharge for `MonteCarloCollisions`,
`ZeroDReactor` and `solve_eedf`.

| Data | Source | In plasmacoll |
| --- | --- | --- |
| e + Xe | [LXCat](https://lxcat.net), e.g. the Biagi database | no: download the file, then `xenon_electron_processes` |
| Xe⁺ + Xe charge exchange | Rapp and Francis, as quoted by Szabo (MIT, 2001), Eq. (2.90) | yes, analytic fit |
| Xe⁺ + Xe elastic | Szabo (MIT, 2001), Eq. (2.93) | yes, analytic fit |

LXCat does not allow others to redistribute its data, so plasmacoll ships none of it.

## Electrons in xenon

```python
import plasmacoll
from plasmacoll.constants import ELECTRON_MASS, kelvin_to_ev
from plasmacoll.xenon import XENON_MASS

mcc = plasmacoll.MonteCarloCollisions(
    species_masses={"e": ELECTRON_MASS, "Xe+": XENON_MASS, "Xe++": XENON_MASS},
    backgrounds=[
        plasmacoll.NeutralBackground("Xe", 1.0e19, kelvin_to_ev(500.0), XENON_MASS)
    ],
    processes={
        "e": plasmacoll.xenon_electron_processes("Xe_biagi.txt"),
        "Xe+": plasmacoll.xenon_ion_processes(),
    },
)
```

The elastic process, one excitation per `EXCITATION` block and the choice between `ELASTIC` and
`EFFECTIVE` are those of [argon](/plasmacoll/guides/argon-and-metals/#electrons-in-argon). The charge
of the ion comes from the label of each `IONIZATION` block:

- `Xe^+` makes `Xe+` and one electron, `Xe^++` (or `Xe^2+`) makes `Xe++` and
  [two electrons](/plasmacoll/guides/collision-processes/#double-ionization);
- a higher charge stops with an error until it is named, e.g. `ions={1: "Xe+", 2: "Xe++", 3: "Xe+++"}`,
  or left out with `3: None`;
- a label without a readable charge is an error.

A fluid model takes the electron source of each ionization as `process.electrons` times its rate
coefficient; `net_ionization` of `solve_eedf` counts them that way already. With double ionization in
the set, `MonteCarloCollisions` leaves its compiled kernel for the slower array operations.

Check in the file's comments whether `Xe^+` is the partial cross section: if it is the total
ionization, leave the `Xe^++` block out with `ions={1: "Xe+", 2: None}`.

Energy sharing is that of Opal, Peterson and Beaty with $w = 8.7$ eV. Szabo notes that they call it a
poor fit for xenon.

## Xe⁺ in xenon

With the relative speed $g$ in m/s, $g = \sqrt{4eE/M}$ at the centre-of-mass energy $E$,

$$Q_\mathrm{cex} = (15.1262 - 0.8821\ln g)^2\times10^{-20}\ \mathrm{m^2},\qquad
Q_\mathrm{el} = \frac{8.28072\times10^{-16}}{g}\ \mathrm{m^2}.$$

Charge exchange is a `backscatter` process: the ion leaves with the atom's velocity. The elastic part
scatters isotropically. For ions of 10 to 300 eV, $Q_\mathrm{cex}$ is about $5\times10^{-19}$ m²; in
that range Szabo finds it within a factor of 1 to 2 of the calculation of Sakabe and Izawa.

## Checking a downloaded set

The tests read a made-up file (`plasmacoll.testing.fake_xenon_set`). This one reads a real one:

```bash
PLASMACOLL_LXCAT_BIAGI_XE=Xe_biagi.txt uv run pytest -k biagi
```
