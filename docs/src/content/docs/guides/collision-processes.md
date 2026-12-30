---
title: Collision processes
description: The process kinds, their products and energy bookkeeping, scattering models and the energy frames of cross sections.
sidebar:
  order: 2
---

A `CollisionProcess` names its `kind`, the `background` it collides with and its
`cross_section`. All kinematics are evaluated with a neutral partner drawn from the background's
Maxwellian, in the centre-of-mass frame where that matters. $m$ is the incident mass, $M$ the
neutral mass, $\mu = mM/(m+M)$ the reduced mass, $\mathbf V$ the centre-of-mass velocity,
$\mathbf w$ the neutral's velocity and $\mathbf g$ the relative velocity. "Scattered" means
isotropically, or with the process's [scattering model](#scattering-models).

| Kind                       | Reaction                     | What happens                                                                                                | Product roles                          |
| -------------------------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| `elastic`                  | $A + B \to A + B$            | $\mathbf g$ scattered, $\lvert\mathbf g\rvert$ kept                                                         | none                                   |
| `backscatter`              | $A^+ + A \to A + A^+$        | $\mathbf g$ reversed: for equal masses the ion leaves with the neutral's velocity                           | optional `neutral`                     |
| `excitation`               | $A + B \to A + B^*$          | scattered, $\tfrac12\mu g^2$ reduced by the energy loss                                                     | none                                   |
| `dissociation`             | $e + AB \to e + A + B$       | as excitation                                                                                               | optional `fragment`                    |
| `ionization`               | $e + B \to 2e + B^+$         | $E - E_{iz}$ shared by the two electrons, both scattered in the neutral frame; ion at $\mathbf w$           | `electron`, `ion`                      |
| `dissociative_ionization`  | $e + AB \to 2e + A^+ + B$    | as ionization                                                                                               | `electron`, `ion`, optional `fragment` |
| `attachment`               | $e + B \to B^-$              | electron removed, negative ion created at $\mathbf w$                                                       | `negative_ion`                         |
| `dissociative_attachment`  | $e + AB \to A^- + B$         | as attachment                                                                                               | `negative_ion`, optional `fragment`    |
| `detachment`               | $A^- + B \to A + B + e$      | negative ion removed, electron emitted isotropically about $\mathbf V$ with $\tfrac12\mu g^2 - E_{th}$      | `electron`                             |
| `charge_transfer`          | $A^+ + B \to A + B^+$        | incident removed; with an `ion` product, $B^+$ created at $\mathbf w$                                       | optional `ion`, `neutral`              |
| `stripping`                | $H^- + B \to H + B + e$      | incident moved to the `projectile` species at its own velocity; electrons at that velocity, ion at $\mathbf w$ | `projectile`, optional `electron`, `ion` |
| `beam_ionization`          | $X + B \to X + B^+ + e$      | fast projectile keeps its velocity; ion at $\mathbf w$; electron isotropic about $\mathbf w$, energy of width `sharing_energy` up to $2 m_e g^2$ | `ion`, optional `electron` |
| `superelastic`             | $e + B^* \to e + B$          | as excitation, with $\tfrac12\mu g^2$ raised by the energy gain `energy_loss`                              | none                                   |
| `recombination`            | $e + B^+ \to B$              | electron removed; the neutral at $\mathbf w$                                                               | optional `neutral`                     |
| `dissociative_recombination` | $e + AB^+ \to A + B$       | electron removed; fragments back to back about their centre of mass with $\tfrac12\mu g^2$ + `energy_release` | optional `fragment`, `partner_fragment` |
| `three_body_recombination` | $e + e + B^+ \to e + B$      | as recombination, at $\nu = n_b n_3 \sigma g$ with the density of the `third_body` background            | optional `neutral`                     |

`products` maps each role to a species name, for example
`{"electron": "e", "ion": "Ar+"}`. Every species involved needs a mass in `species_masses`.
Products take the position and the weight of the incident marker, which conserves charge and
particle number marker by marker, so markers may carry any weight. A code with one fixed weight
per species must give species that exchange particles the same weight. To keep the number of
markers in check, see [marker weights](#marker-weights).

## Tracking neutrals

Neutrals are a prescribed background, not markers, but the fast neutrals of charge exchange and
the fragments of dissociation can be kept as a species of their own:

- `neutral` (`backscatter`, `charge_transfer`): the fast neutral, with the incident ion's
  velocity before the collision.
- `fragment` (the dissociative kinds): one neutral fragment at the neutral's velocity.

Without a species for these roles they are dropped. Those species usually have no processes of
their own and only receive products.

## Energy loss and sharing

Excitation, dissociation, ionization and detachment lose `energy_loss` (eV), which defaults to
the threshold of the cross section. Ionization shares the residual energy $E - E_{iz}$ between the
primary and the secondary electron:

- `energy_sharing="equal"` (default): half each.
- `"uniform"`: a uniformly distributed fraction.
- `"opal"`: the secondary energy $E_s \in [0, (E-E_{iz})/2]$ drawn from the
  Opal–Peterson–Beaty distribution $\propto 1 / (1 + (E_s/w)^2)$, with `sharing_energy=w` in eV
  (about 10 eV for argon, 8.3 eV for H₂). This is the usual choice for electron swarms and
  discharges: most secondaries are slow.
- `"rudd"`, for ion impact only, with `secondaries=RUDD_H2`: the energy drawn from Rudd's
  spectrum of fast-ion ionization at the relative speed, cut at the energy available, and the
  electron emitted about the neutral's velocity. The other choices suit electrons: `"opal"` allows
  half of the available energy, far above the binary-encounter limit $\approx 4 m_e g^2 / 2$ of a
  fast ion.

If the incident species is not the product electron (ion impact, $A^+ + B \to A^+ + B^+ + e$),
the electron takes its share of the centre-of-mass energy $\tfrac12\mu g^2 - E_{iz}$ and is
emitted isotropically from $\mathbf V$, and incident and target ion separate along the incident
direction with the rest.

For fast ions on H₂, `"rudd"` with the cross section of the same model, here the ionization of
H₂ by 100 keV protons:

```python
import cunumpy as xp
import numpy as np
from plasmacoll import (
    RUDD_H2,
    CollisionProcess,
    MonteCarloCollisions,
    NeutralBackground,
)
from plasmacoll.constants import ELECTRON_MASS as m_e
from plasmacoll.constants import ELEMENTARY_CHARGE as e
from plasmacoll.constants import PROTON_MASS as m_p

ionization = CollisionProcess(
    "ionization",
    "H2",
    RUDD_H2.cross_section(np.geomspace(1.0e4, 1.0e6, 40)),  # lab frame, eV
    energy_frame="lab",
    energy_loss=15.43,
    products={"electron": "e", "ion": "H2+"},
    energy_sharing="rudd",
    secondaries=RUDD_H2,
)
collisions = MonteCarloCollisions(
    {"H+": m_p, "e": m_e, "H2+": 2 * m_p},
    [NeutralBackground("H2", 1.0e22, 0.0, 2 * m_p)],
    {"H+": [ionization]},
    seed=1,
)

num = 100_000
velocities = xp.zeros((num, 3))
velocities[:, 2] = np.sqrt(2 * 1.0e5 * e / m_p)
result = collisions.collide_now("H+", xp.zeros((num, 1)), velocities, xp.ones(num))
(electrons,) = result.created["e"]
energy = 0.5 * m_e * xp.sum(electrons.velocities**2, axis=1) / e
print(float(energy.mean()), RUDD_H2.mean_energy(1.0e5))  # both about 27 eV
```

## Scattering models

`scattering` sets the angular distribution of elastic, excitation, dissociation and ionization
collisions about the incident direction:

- `"isotropic"` (default).
- `"vahedi_surendra"`: $\cos\chi = (2 + E - 2(1+E)^R)/E$ with $E$ in eV and $R$ uniform
  (Vahedi and Surendra, Comput. Phys. Commun. 87, 179 (1995)).
- `"okhrimovskyy"`: $\cos\chi = 1 - 2R(1-\xi)/(1 + \xi(1-2R))$ with
  $\xi = 4\varepsilon/(1+4\varepsilon)$ and $\varepsilon$ the energy in Hartree
  (Okhrimovskyy et al., Phys. Rev. E 65, 037402 (2002)).

Both are screened-Coulomb forms for electrons: isotropic at low energy and forward-peaked above a
few eV. They change which cross section belongs in the `elastic` process. With isotropic
scattering it must be the **momentum-transfer** cross section, so that momentum relaxes at the
right rate; with an anisotropic model it must be the **integral elastic** cross section. Ionized
electrons are scattered with their own energies after the collision.

`plasmacoll.scattering_cosine(model, energy, uniform)` evaluates the models directly.

## Energy frames

`energy_frame` selects the energy the cross section is looked up at:

- `"center_of_mass"` (default): $E = \tfrac12\mu g^2$. Use it for ion-neutral data given in the
  centre-of-mass frame.
- `"lab"`: $E = \tfrac12 m g^2$, the incident particle's energy in the rest frame of the target.
  This is the convention of electron cross-section compilations such as LXCat, and of most
  ion-beam data.

For electrons the two agree to $O(m_e/M)$. For ions on a gas of similar mass they differ by a
factor $(m+M)/M$, so pick the one the data was tabulated in.

## Superelastic collisions

An excitation with an `upper_state` names a background of the excited particles. The operator
then adds the inverse process on that background, named `"<name> (superelastic)"`, with the
cross section of detailed balance (Klein and Rosseland),

$$
\sigma_s(E) = \frac{g_l}{g_u}\,\frac{E + \Delta E}{E}\,\sigma_x(E + \Delta E),
$$

where `statistical_weight_ratio` is $g_u/g_l$ and $\Delta E$ the excitation's energy loss. The
electron gains $\Delta E$ in the centre of mass. $\sigma_s g$ grows as $E^{-1/2}$ towards zero
energy, which no null-collision bound covers, so the table starts at
`superelastic_floor` $\Delta E$ ($10^{-3}\Delta E$ by default) and holds its first value below;
for a Maxwellian of temperature $T$ that lowers the rate by about
`superelastic_floor` $\Delta E / 2T$.

```python
import numpy as np

from plasmacoll import (
    CollisionProcess,
    CrossSection,
    MonteCarloCollisions,
    NeutralBackground,
    ParticleArrays,
)
from plasmacoll.constants import ATOMIC_MASS, ELECTRON_MASS

m_ar = 39.948 * ATOMIC_MASS
# a synthetic 4s excitation (not data): 11.55 eV threshold, 1e-20 m^2 above 13 eV
sigma_4s = CrossSection(
    energy=[11.55, 13.0, 100.0], sigma=[0.0, 1e-20, 1e-20], threshold=11.55
)
excitation = CollisionProcess(
    "excitation", "Ar", sigma_4s, upper_state="Ar*", statistical_weight_ratio=5.0
)
elastic = CollisionProcess("elastic", "Ar", CrossSection.constant(1e-19))
collisions = MonteCarloCollisions(
    {"e": ELECTRON_MASS},
    [
        NeutralBackground("Ar", 3e20, 0.026, m_ar),
        NeutralBackground("Ar*", 1e20, 0.026, m_ar),
    ],
    {"e": [elastic, excitation]},
    seed=0,
)
electrons = ParticleArrays.maxwellian(100_000, ELECTRON_MASS, 3.0, seed=1)
result = collisions.collide(
    "e", electrons.positions, electrons.velocities, electrons.weights, 2e-10
)
print(result.diagnostics.counts)
excited = result.excited[
    "Ar*"
]  # where excited atoms were made: positions, velocities, weights
deexcited = result.deexcited["Ar*"]  # where the superelastic collisions took them back
```

With the upper density of a Boltzmann distribution at the electron temperature, the electrons
keep a Maxwellian (`test_superelastic.py`). The excitations and de-excitations of a state are
reported per event, for a code that tracks the excited density.

## Recombination

The ions are a background of the electrons, usually a tracked species as a `DynamicProfile`
target (see the plasma-species targets of the particle-in-cell guide). The electron is removed;
the ion side is the model's: `MCCResult.recombined[background]` holds every event (position,
sampled ion velocity, weight), so a model can remove the ions event by event, or collide the ions
with the electrons as a second process to keep the pairs on average. For pairs kept event by event
between two marker species, see `plasmacoll.reactions`.

- `recombination` (radiative or any two-body effective rate): the optional `neutral` takes the
  ion's velocity; the energy released is radiated and not followed.
- `dissociative_recombination`: the fragments keep the momentum of the electron and the ion,
  and share $\tfrac12\mu g^2$ plus `energy_release` (the recombination energy less the
  dissociation energy) back to back in their centre of mass, isotropically. A fragment without
  a species still takes its share of the momentum, with the mass of the ion and the electron
  less the other fragment's.
- `three_body_recombination`: the frequency carries the density of a second background,
  `third_body` (usually the electrons themselves): $\nu = n_b f_b\,n_3 f_3\,\sigma g$ with
  $\sigma$ in m$^5$; a rate coefficient $K$ in m$^6$/s is
  `CrossSection.maxwell_molecule(K, ...)`. The third body's energy gain is not followed.

```python
three_body = CollisionProcess(
    "three_body_recombination",
    "H+",
    CrossSection.maxwell_molecule(k3, m_e),
    third_body="e density",
)
```

No recombination data is shipped yet.

## Marker weights

Every ionization doubles a marker, and attachment and charge transfer remove them, so the number
of markers drifts away from what a run can afford. `plasmacoll.population` controls it on any
marker container:

- `merge_markers(markers, target, cell_size=None)` groups markers in the same spatial cell and
  velocity octant by speed and replaces every group of three or more by two markers that keep
  the group's weight, momentum and kinetic energy exactly (Vranic et al., Comput. Phys. Commun.
  191, 65 (2015)).
- `split_markers(markers, max_weight)` divides markers heavier than `max_weight` into equal
  copies.

`ZeroDReactor(..., max_markers=N)` merges a species down to $N/2$ markers whenever it exceeds $N$.

## Process sets for hydrogen

`plasmacoll.proton_hydrogen_processes` returns the six processes of a test-particle model for protons
in negative-ion sources: momentum transfer with H and H₂, charge exchange with H (backscatter) and
H₂ (charge transfer), and rotational and vibrational excitation of H₂. It takes the cross-section
tables as input. See [negative-ion sources](/plasmacoll/guides/negative-ion-sources/).

## Process sets for argon

`plasmacoll.argon_electron_processes(lxcat_file)` turns a downloaded LXCat argon set into elastic,
excitation and ionization processes, and `plasmacoll.argon_ion_processes()` returns Phelps'
isotropic and backscatter Ar⁺ + Ar processes. See [argon and metals](/plasmacoll/guides/argon-and-metals/).

## Charge changes of a fast beam

A fast beam of negative ions, atoms and positive ions changes charge state on a gas or a plasma:
single stripping $H^- \to H$, double stripping $H^- \to H^+$, ionization $H \to H^+$ and electron
capture $H^+ \to H$. `ChargeStateTransitions` holds their cross sections per target, and
`charge_state_fractions(transitions, {target: line_density})` integrates the fractions of each
state along a path. The `stripping` kind does the same marker by marker: the incident marker moves
to the species of its new state with its own velocity (the momentum transfer and the binding
energies are negligible at beam energies), the released electrons, `charge_change` of them per
event as one marker of that weight, move with the projectile's velocity, and a capture can leave
the ionized target behind at the neutral's velocity. Momentum is conserved exactly when the
incident mass is the product's plus the electrons'. `detachment`, in contrast, is for thermal
negative ions: it drops the atom and emits the electron isotropically.

`stripping_processes` builds the processes from the same `ChargeStateTransitions`, so the markers
follow the fractions on average:

```python
transitions = plasmacoll.ChargeStateTransitions(
    {
        "H2": {
            ("-", "0"): 1.2e-20,
            ("-", "+"): 1.5e-21,
            ("0", "+"): 6e-21,
            ("+", "0"): 1e-21,
        }
    }
)
processes = plasmacoll.stripping_processes(
    transitions,
    {"-": "H-", "0": "H", "+": "H+"},
    electron="e",  # track the stripped electrons
    ions={"H2": "H2+"},  # and the ions a capture leaves behind
)
```

Each transition becomes a process `"<from>-><to>:<target>"` of the species of its initial
state on the background named like the target (or as given in `backgrounds`), with the constant
cross section looked up in the lab frame. Its collision frequency $n\sigma g$ equals the
fractions' $n\sigma v$ where the beam is much faster than the target particles. The cross
sections are inputs; those of hydrogen and deuterium on H₂ come with the next section.

### A beam in the gas of its beam line

`hydrogen_beam_on_h2()` collects the reactions of a hydrogen (or, at the same speed, deuterium)
beam with H₂ against the projectile's energy: the H⁻ stripping and the H⁺ capture from Janev,
Reiter and Samm (2003, eqs. (159) and (144)–(145)), the ionization of the gas by protons from
Rudd's model, and the capture above 130 keV/amu, the double stripping, the stripping of the
neutrals and the ionization by H from the recommended tables of the ORNL "Redbook" (Barnett, 1990,
`plasmacoll.redbook`). Only the ionization by H⁻ is a labelled placeholder, listed in
`reactions.placeholders`. The ionization of the
gas, the source of the backstreaming ions of an accelerator, is the `beam_ionization` kind: the
projectile keeps its velocity, the slow ion and electron are new markers.

```python
reactions = plasmacoll.hydrogen_beam_on_h2(max_energy=1.2e6)
reactions.transitions(1.0e5)  # ChargeStateTransitions at 100 keV, for the fractions
reactions.ionization(1.0e5)  # {"H2": {state: sigma}}
processes = reactions.processes(
    {"-": "H-", "0": "H", "+": "H+"},
    {"H2": "gas"},  # the background of the target
    electron="e",
    ions={"H2": "H2+"},
)
```

The gas along the beam is a `NeutralBackground` with a `DensityProfile` along the beam axis.

### Excitation by protons

`proton_h2_excitation` gives the excitation of the singlet states of H₂ by protons, each with its
energy loss, for example for a stopping power:

```python
from plasmacoll.proton_excitation import proton_h2_excitation

states = proton_h2_excitation()  # an estimate from the electron data
sum(s.energy_loss * s.cross_section(1.0e5) for s in states)  # eV m^2 at 100 keV
states = proton_h2_excitation("mccc")  # the calculated cross sections, from a folder
```

The calculation is that of Plowman et al. (2026). Its numbers may not be redistributed: download the
11 files of `proton`, `H2`, `X, v = 0`, "sum over v_f" from the [MCCC database](https://mccc-db.org)
and cite the paper and the database. The estimate takes the electron cross sections at the proton's
speed after the collision: within 15 % in the sum from 50 keV to 1 MeV, but 1.8 times too large at
10 keV. Do not use either as an `excitation` process of the Monte Carlo collisions, which would
scatter a fast proton isotropically.

## Out of scope

The targets of the Monte Carlo collisions are always neutral gases. Binary Coulomb
collisions between charged species (electron–electron, electron–ion, ion–ion) are a
separate operator, `plasmacoll.coulomb` (Takizuka–Abe pairing with Nanbu or Takizuka–Abe
scattering; see the Coulomb collisions example), or `plasmacoll.landau`, a deterministic
metriplectic Landau operator on the same markers (see the Landau collisions example).
