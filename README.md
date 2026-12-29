# plasmacoll


<!-- README.md is generated from README.qmd: edit the .qmd and run `make readme`. -->

[![Tests](https://github.com/max-models/plasmacoll/actions/workflows/test_pytest.yml/badge.svg)](https://github.com/max-models/plasmacoll/actions/workflows/test_pytest.yml)
[![Static
analysis](https://github.com/max-models/plasmacoll/actions/workflows/static_analysis.yml/badge.svg)](https://github.com/max-models/plasmacoll/actions/workflows/static_analysis.yml)
[![Docs](https://github.com/max-models/plasmacoll/actions/workflows/docs.yml/badge.svg)](https://max-models.github.io/plasmacoll/)
[![codecov](https://codecov.io/gh/max-models/plasmacoll/branch/main/graph/badge.svg)](https://codecov.io/gh/max-models/plasmacoll)
[![PyPI](https://img.shields.io/pypi/v/plasmacoll.png)](https://pypi.org/project/plasmacoll/)
[![Python](https://img.shields.io/pypi/pyversions/plasmacoll.png)](https://pypi.org/project/plasmacoll/)

Null-collision Monte Carlo collisions (MCC) of charged particles with
neutral gases, on NumPy or CuPy arrays. It is the collision step of a
particle-in-cell code, or with `ZeroDReactor` a homogeneous reactor,
optionally in an electric field, for testing cross-section sets.

- **Processes:** elastic, backscatter (resonant charge exchange),
  excitation, ionization (electron and ion impact), attachment,
  detachment, charge transfer, dissociation, dissociative attachment,
  dissociative ionization, and stripping and capture of a fast beam
  (from the same cross sections as its charge-state fractions).
  Isotropic or forward-peaked (Vahedi–Surendra, Okhrimovskyy)
  scattering, and equal, uniform or Opal–Peterson–Beaty energy sharing.
  Fast neutrals and fragments can be tracked as species.
- **Neutral gases:** drifting Maxwellians with density and temperature
  profiles, replaceable between steps for gas heating or depletion.
- **Cross sections:** from text tables, LXCat files (with `EFFECTIVE`
  sets converted to elastic, and the ion-neutral blocks of the Phelps
  database) or functions. Also Maxwell molecules for benchmarks, and
  population-weighted mixtures of level-resolved tables, e.g. H₂(v)
  dissociative attachment. Rudd’s energy distribution of the secondary
  electrons of ionization by fast ions, with its H₂ parameters.
- **Argon, xenon and metals:** electron processes from a downloaded
  LXCat set, with double ionization of xenon, Ar⁺ + Ar and Xe⁺ + Xe
  fits, and Lotz ionization cross sections for sputtered Cu and Ti atoms
  and ions.
- **Plain arrays:** markers are positions, velocities and weights. Any
  particle container with those plugs in, and
  [cunumpy](https://pypi.org/project/cunumpy/) runs the same code on CPU
  (NumPy) or GPU (CuPy). Markers can be merged and split, conserving
  weight, momentum and energy.
- **Boltzmann solver:** `solve_eedf` solves the two-term Boltzmann
  equation for electrons in a DC field (Hagelaar and Pitchford, the
  method of BOLSIG+) for the same processes: the energy distribution,
  mobility, diffusion and rate coefficients. `swarm_table` tabulates
  them against the mean energy for fluid and global models.
- **Coulomb collisions:** `collide_intra` and `collide_inter` collide
  the markers of plasma species with each other in every cell
  (Takizuka-Abe pairing, Nanbu or Takizuka-Abe scattering, unequal
  weights after Pérez et al., the NRL Coulomb logarithm per cell), with
  compiled Pyccel and CUDA kernels. `plasmacoll.landau` takes the same
  markers and collides them deterministically by a metriplectic particle
  Landau operator: number, momentum and energy kept in every cell for
  any weights, and an entropy that grows in every step.
- **Validated:** a 0D reactor reproduces the closed-form relaxation,
  growth and decay rates of Maxwell-molecule gases, and the drift
  velocity and Wannier energy of a swarm in a field. The Boltzmann
  solver reproduces the Maxwell and Druyvesteyn limits and published
  model-gas results, and the Coulomb collisions the NRL relaxation,
  isotropisation and slowing-down rates. The tests run on NumPy and on a
  CuPy stand-in, with 100 % combined coverage.

Recombination and mutual neutralization are out of scope.

Documentation: <https://max-models.github.io/plasmacoll/>

![Electron, H₂⁺ and H⁻ densities in a 0D reactor against the analytic
growth
rate](https://max-models.github.io/plasmacoll/examples/03-ionization-attachment/1.png)

## Install

``` bash
pip install plasmacoll
```

## Example

``` python
import plasmacoll
from plasmacoll.constants import ATOMIC_MASS, ELECTRON_MASS, kelvin_to_ev

argon_mass = 39.95 * ATOMIC_MASS
argon_gas = plasmacoll.NeutralBackground(
    "Ar", density=1e21, temperature=kelvin_to_ev(300.0), mass=argon_mass
)

elastic_xs = plasmacoll.CrossSection.constant(1e-19)
ionization_xs = plasmacoll.CrossSection.constant(3e-20, threshold=15.76)
elastic = plasmacoll.CollisionProcess("elastic", "Ar", elastic_xs, energy_frame="lab")
ionization = plasmacoll.CollisionProcess(
    "ionization",
    "Ar",
    ionization_xs,
    energy_frame="lab",
    products={"electron": "e", "ion": "Ar+"},
)

mcc = plasmacoll.MonteCarloCollisions(
    species_masses={"e": ELECTRON_MASS, "Ar+": argon_mass},
    backgrounds=[argon_gas],
    processes={"e": [elastic, ionization]},
    seed=1,
)

temperature = 10.0  # kT in eV
electrons = plasmacoll.ParticleArrays.maxwellian(
    100_000, ELECTRON_MASS, temperature, seed=2
)
reactor = plasmacoll.ZeroDReactor(mcc, {"e": electrons}, volume=1e-6)
history = reactor.run(dt=1e-11, num_steps=500, every=10)
print(history.density["Ar+"][-1], history.collisions["ionization:Ar"][-1])
```

In a particle-in-cell code, call
`mcc.collide(species, positions, velocities, weights, dt)` on arrays, or
`mcc.collide_species({...}, dt)` on your own particle containers. See
[Use in a particle-in-cell
code](https://max-models.github.io/plasmacoll/guides/particle-in-cell/).

plasmacoll does not ship tabulated cross-section data, only published
analytic fits, among them `plasmacoll.janev`, the openly published
hydrogen fits of Janev, Reiter and Samm (2003), and
`plasmacoll.hydrogen_elastic`, the elastic e + H and e + H₂ fits of Park
et al. (2022). Load tables from [LXCat](https://lxcat.net) or the
literature with `plasmacoll.read_lxcat` and `CrossSection.from_table`.

## Development

With [uv](https://docs.astral.sh/uv/):

``` bash
make install    # uv sync --extra dev, plus the pre-commit hooks
make test       # pytest with coverage on NumPy
make test-cupy  # the same tests on cunumpy's stand-in for CuPy (no GPU needed)
make coverage   # both runs combined, must be 100 %
make lint       # ruff check, ruff format --check, pyright, ty
```

Commit messages follow [Conventional
Commits](https://www.conventionalcommits.org/).

## Build docs

The documentation in `docs/` is an [Astro](https://astro.build/) +
[Starlight](https://starlight.astro.build/) site: hand-written guides,
the notebooks in `tutorials/` executed and published as the Examples,
and the API reference generated from the docstrings. It needs Node 22 or
newer.

``` bash
make docs-install     # npm packages and the Python docs extra
make docs-notebooks   # execute tutorials/*.ipynb and convert them to pages
make docs-dev         # live preview at http://localhost:4321/plasmacoll/
make docs-build       # the static site in docs/dist
```

`README.md` is rendered from `README.qmd` with
[Quarto](https://quarto.org/): `make readme`.

## Releases

Before merging a release to `main`, update the version in
`pyproject.toml` and `src/plasmacoll/__init__.py`, and add the release
notes to `CHANGELOG.md`. The push to `main` creates a GitHub release
with a `vX.Y.Z` tag and publishes the package to PyPI with trusted
publishing (OIDC). See the [publishing
guide](https://max-models.github.io/plasmacoll/development/publishing/).
