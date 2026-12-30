# CODEMAP: plasmacoll

plasmacoll is the collision library of max-models: null-collision Monte Carlo collisions
(MCC) of charged markers with prescribed Maxwellian neutral gases, binary Coulomb collisions
between plasma species, cross sections (tables, LXCat files, published fits), Maxwellian and
EEDF rate coefficients, and a two-term Boltzmann solver. It builds on cunumpy (NumPy/CuPy
arrays and the kernel machinery), scope-profiler (opt-in profiling regions) and methodcard
(equations declared on the code with `@method` and checked by tests). picnic uses it as its
collision step; carafe takes rates, constants and units from it.

## Layout

```
src/plasmacoll/
  __init__.py            public API re-exports (see __all__); registers the profiling tag
  mcc.py                 MonteCarloCollisions: the null-collision operator (largest module)
  process.py             CollisionProcess and the lists of kinds, product roles, frames
  background.py          NeutralBackground and density/temperature profiles
  cross_sections.py      CrossSection (tables), LXCat reader
  markers.py             MarkerSet protocol, ParticleArrays container
  population.py          merge_markers / split_markers (marker-number control)
  reactor.py             ZeroDReactor: homogeneous box, optional uniform E field
  rates.py               rate_coefficient, RateTable, eedf_rate_coefficient
  boltzmann.py           solve_eedf, swarm_table (two-term Boltzmann, Hagelaar-Pitchford)
  coulomb.py             CellMarkers, collide_intra, collide_inter, coulomb_logarithm
  dsmc.py                DSMC (NTC, VHS/VSS) of neutral markers per cell; Molecule, ARGON
  reactions.py           Reaction, react: NTC reactions between two marker species per cell
  units.py               astropy Quantities/strings in, plain SI/eV floats out
  constants.py           CODATA 2018 constants, kelvin_to_ev, ev_to_kelvin
  species.py             species("Ar+"): Species (symbol, mass, charge), PlasmaPy's names and masses
  species_data.py        its table: element and isotope masses in u, particles and nuclei in kg
                         (written by scripts/make_species_data.py)
  -- process sets and fits --
  argon.py               e + Ar from a user LXCat file; Phelps Ar+ + Ar fits
  metals.py              Lotz ionization for Cu, Ti and their ions; metal_collision_set
                         (Cu: excitation, elastic, VHS in Ar, Penning, charge exchange)
  janev.py               Janev-Reiter-Samm (2003) H2 / H- fits (JANEV_FITS)
  atomic_hydrogen.py     e + H(n) excitation/ionization (Janev; Johnson 1972), 2s and 2p, 2s-2p mixing
  hydrogen_elastic.py    Park et al. (2022) elastic e + H, e + H2 (ELASTIC_FITS)
  hydrogen.py            H+ + H/H2 process definitions (tables supplied by the user)
  charge_exchange.py     H+ + H(1s) charge exchange (Janev-Smith fit)
  vibrational.py         prescribed H2(v) populations, electronegativity estimate
  caesium.py             Cs / Cs+ in H2, e + Cs ionization on an electron background
  charge_states.py       charge-state fractions of a fast H-/H/H+ beam, stripping processes
  beam_gas.py            beam-line reactions of H/D beams on H2 (hydrogen_beam_on_h2)
  redbook.py             Barnett's tables (ORNL-6086/V1) for H beams on H2 (REDBOOK_H2)
  proton_excitation.py   H+ + H2 -> H2*: reader of MCCC files, estimate from electron data
  secondaries.py         Rudd's secondary-electron spectrum of fast-ion ionization and its sampling (RUDD_H2)
  fusion.py              Bosch-Hale fusion cross sections and reactivities
  decay.py               cluster-ion breakup in flight (electrospray): Decay, IonicLiquid
  surfaces.py            surface yields: Constant, Tabulated, Vaughan; sputter yields
                         (Bohdansky, Yamamura-Tawara, angular), SPUTTER_TARGETS;
                         ReflectionYield
  sputtering.py          sputtered-atom energies (Thompson) and directions: SputterEmission
  catalogue.py           representative cross sections for quick estimates (not evaluated)
  testing.py             fake LXCat files for wiring tests (fake_argon_set)
  fake_data.py           fabricated H2 DA level cross sections (always warn)
  _types.py, _profiling.py   Array alias; the "plasmacoll" profiling tag
  kernels/               compiled kernels, one folder each (see below)
    mcc_collide/           the MCC step: _cpp.cpp, _numpy.py, _cuda.cu
    max_squared_speed/     speed bound reduction: _cpp.cpp, _pyccel.py, _numpy.py (no CUDA)
    coulomb_collide_intra/ Coulomb pairs within a species: _cpp.cpp, _pyccel.py, _numpy.py, _cuda.cu
    coulomb_collide_inter/ Coulomb pairs between species:  _cpp.cpp, _pyccel.py, _numpy.py, _cuda.cu
    coulomb_pair.cuh       pair scattering shared by the two Coulomb CUDA kernels
    cell_sums/             weight and velocity moments per cell: _cpp.cpp, _numpy.py (no CUDA)
    collision_math.cuh     cross sections, scattering angles, energy sharing (C++ and CUDA)
    mcc_event.cuh          the kinematics of one Monte Carlo collision (C++ and CUDA)
    landau_step/           the implicit Landau step, cell by cell: _cpp.cpp, _numpy.py (no CUDA)
    landau_{density,score,drift}/       Landau sums per marker: _cpp, _pyccel, _numpy, _cuda
    landau_{density,score,drift}_pairs/ the same, each pair once: _cpp, _pyccel, _numpy
    react_cell.cuh         the reactions of one cell (C++ and CUDA, `react_collide`)
    draws.cuh              random numbers of the pair kernels (Philox of cunumpy, C++ and CUDA);
                           philox_pyccel.py is the Pyccel one
    *.hpp                  shared by the C++ kernels: marker_rows (rows of a (3, N) array),
                           scatter_pair, coulomb_pair, dsmc_pair, landau_cell (pair sums), fast_math (options of
                           the Landau sums), vector_math (inline exp, log, inverse root, sine),
                           draw_blocks (random numbers of 8 markers at once)
    dsmc_count/            NTC candidates and sigma-g bound per cell: _cpp, _pyccel, _numpy, _cuda
    dsmc_collide_intra/    DSMC pairs within a species:  _cpp.cpp, _pyccel.py, _numpy.py, _cuda.cu
    dsmc_collide_inter/    DSMC pairs between species:   _cpp.cpp, _pyccel.py, _numpy.py, _cuda.cu
    dsmc_pair.cuh          VSS pair scattering shared by the two DSMC CUDA kernels
  tests/unit/            pytest suite (test_<module>.py), data/lokib_reference.json
tutorials/               01_getting_started ... 19_marker_reactions (.ipynb)
docs/                    Astro/Starlight site: guides, numerics (method cards), examples
docs/src/components/*_demo.py   the in-browser (Pyodide) live demos: EEDF, rate coefficients
rules/                   GitHub branch rulesets (JSON)
```

Cross-section data: the package ships no tabulated data files. LXCat sets are downloaded by
the user (LXCat forbids redistribution) and read with `read_lxcat` (LXCat text format:
blocks `ELASTIC`, `EFFECTIVE`, `EXCITATION`, `IONIZATION`, `ATTACHMENT`, and the Phelps ion
blocks `ISOTROPIC`, `BACKSCAT`); plain two-column text tables (energy eV, sigma m^2) go
through `CrossSection.from_table`. `redbook.py` holds four tables of a public report; everything else is an analytic fit in code. The only data
file in the repo is the test reference `src/plasmacoll/tests/unit/data/lokib_reference.json`.

## Main objects

| Name | File | What it does / key members |
|---|---|---|
| `MonteCarloCollisions` | `mcc.py` | The operator. Init: `species_masses`, `backgrounds`, `processes` (per incident species), `seed`, `rank`. `collide` (one species' arrays), `collide_species` (several `MarkerSet`s, in place), `collide_now` (event-driven: certain collision), `attenuation` (inverse mean free path), `set_background`, `process_frequency`, `total_frequency`, `frequency_bound`, `kernel_plan`. Options `sampling` ("random" or "stratified") and `scores` (watched processes) |
| `MCCResult`, `MCCDiagnostics`, `NewMarkers` | `mcc.py` | Output of a step: new velocities, `removed`, `created` per product species (with the rows of their `parents`), `consumed` neutrals per background, `scores`; counters (candidates, null collisions, counts per process, forced events of boosted processes, bound violations, energy change) |
| `ScoreEvents`, `ScoreRecord` | `mcc.py` | Sensitivities: the score changes of the markers of a step for the watched processes (`scores=` of the operator), and what `collide_species(scores=)` collects (events per species, parents of the products) |
| `make_rng`, `scattering_cosine` | `mcc.py` | Per-rank random streams from one seed; angle models (isotropic, Vahedi-Surendra, Okhrimovskyy) |
| `CollisionProcess` | `process.py` | Frozen dataclass: `kind`, `background`, `cross_section`, `name`, `energy_loss`, `energy_frame`, `products` (role -> species), `energy_sharing`, `sharing_energy`, `scattering`, `charge_change`, `upper_state`, `statistical_weight_ratio`. Lists `PROCESS_KINDS`, `PRODUCT_ROLES`, `OPTIONAL_PRODUCT_ROLES` |
| `CrossSection` | `cross_sections.py` | Table sigma(E). `constant`, `maxwell_molecule`, `from_function`, `from_table`, `vibrational_mixture`, `elastic_from_effective`, `with_threshold`, `max_energy` |
| `read_lxcat`, `LXCatProcess`, `find_lxcat_process`, `elastic_from_lxcat` | `cross_sections.py` | LXCat parsing and the EFFECTIVE -> elastic conversion |
| `NeutralBackground` | `background.py` | Drifting Maxwellian gas: `name`, `density`, `temperature` (kT eV), `mass`, `profile`, `temperature_profile`, `drift`; `sample_velocities`, `density_factor` |
| `DensityProfile`, `FunctionProfile`, `DynamicProfile`, `Profile` | `background.py` | Spatial factors; `DynamicProfile.update` resets it each step (plasma species or depleting gas as target) |
| `MarkerSet`, `ParticleArrays` | `markers.py` | Protocol (`positions`, `velocities`, `weights`, `remove`, `add`) and a simple implementation (`maxwellian`, `empty`, `mean_energy_ev`, `temperature`) |
| `merge_markers`, `split_markers` | `population.py` | Weight-, momentum- and energy-conserving merge (Vranic) and split |
| `ZeroDReactor`, `ReactorHistory`, `ReactorState` | `reactor.py` | `step`, `run(dt, num_steps, every)`; field push `v += qE dt/m` then collisions |
| `solve_eedf`, `BoltzmannSolution` | `boltzmann.py` | EEDF in E/N (Td): `eedf`, mean energy, mobility, diffusion, rates, `drift_velocity`, `characteristic_energy`, `power_balance` |
| `swarm_table`, `SwarmTable` | `boltzmann.py` | Sweep of E/N tabulated against mean energy; `interpolate`, `rate_table` |
| `rate_coefficient`, `RateTable`, `eedf_rate_coefficient` | `rates.py` | Maxwellian `<sigma g>`; `RateTable.from_cross_section`, `RateTable.arrhenius`; rate over a given EEDF |
| `CellMarkers`, `collide_intra`, `collide_inter` | `coulomb.py` | Coulomb collisions per cell: `CellMarkers.from_sorted(velocities, weights, keys, num_cells, mass, charge, reduce)`; `coulomb_logarithm`, `relaxation_rate` |
| `Molecule`, `collide_intra`, `collide_inter` (dsmc) | `dsmc.py` | Neutral-neutral DSMC per cell on `CellMarkers` (charge unused): `collide_intra(cells, molecule, dt, cell_volume, rng)` returns collisions per cell; `viscosity`, `thermal_conductivity`, `collision_rate_coefficient`, `mean_free_path` |
| `ChargeStateTransitions`, `charge_state_fractions`, `stripping_processes` | `charge_states.py` | Beam charge-state ODE along a path, and the same data as MCC `stripping` processes |
| `BeamGasReactions`, `hydrogen_beam_on_h2` | `beam_gas.py` | Beam-line reaction set; `transitions(energy)`, `processes(...)` |
| `FusionReaction`, `FUSION_REACTIONS` | `fusion.py` | `sigma`, `reactivity`, `beam_reactivity`, `cross_section` |
| `Decay`, `IonicLiquid`, `EMI_BF4`, `EMI_IM`, `BMI_I` | `decay.py` | `rate`, `survival`, `event_times`, `decay_markers`; `IonicLiquid.fragmentation` |
| `SurfaceYield`, `surface_yield` | `surfaces.py` | Yield vs energy and angle; `surface_yield` builds one from a config entry; `to_dict` |
| `sputter_yield`, `SPUTTER_TARGETS` | `surfaces.py` | `sputter_yield(projectile, target, law, angular)`: Yamamura-Tawara or Bohdansky with Yamamura's angular factor |
| `SputterEmission`, `sputter_emission` | `sputtering.py` | `velocities(incident_energy, normals, rng, nvel)`: one sputtered atom per impact; `energies`, `mean_energy`, `max_energy` |
| `HydrogenFit`, `JANEV_FITS`, `ElasticFit`, `ELASTIC_FITS` | `janev.py`, `hydrogen_elastic.py` | Fit objects with `cross_section(...)` returning a `CrossSection` |

## How it fits together

1. **Cross sections.** Build `CrossSection` objects: from a table, a function, an LXCat file
   (`read_lxcat` -> `LXCatProcess` -> `.cross_section`), or a fit module (`JANEV_FITS[key]
   .cross_section()`, `ELASTIC_FITS`, `lotz_cross_section`, ...).
2. **Processes.** Wrap each in a `CollisionProcess(kind, background, cross_section, ...)`
   with its product species by role. Ready-made sets return lists or dicts of processes:
   `argon_electron_processes`, `argon_ion_processes`, `hydrogen_atom_processes`,
   `proton_hydrogen_processes`, `caesium_collisions`, `stripping_processes`,
   `BeamGasReactions.processes`.
3. **Gases.** One `NeutralBackground` per gas, referenced by name from the processes.
4. **Operator.** `MonteCarloCollisions(species_masses, backgrounds, processes, seed, rank)`.
   At construction it tabulates per species the running maximum of the collision frequency
   over relative speed (`_running_frequency_bound`), which `frequency_bound` uses for
   `nu_max`.
5. **Step.** `collide` per species: draws candidates with probability `1 - exp(-nu_max dt)`
   (a marker then collides with `1 - exp(-nu dt)`, its own frequency),
   samples a neutral partner per candidate, picks a process or the null collision, applies
   the kinematics in the centre-of-mass frame, returns an `MCCResult`. `collide_species`
   loops over species on `MarkerSet`s, removes consumed markers and adds the products only
   after all species have collided.
6. **Compiled path.** In `collide`, if `kernel_plan(species)` is not None (plain
   `CrossSection` tables, no watched process, no "rudd" sharing) and the environment variable
   `PLASMACOLL_MCC_KERNEL` is not `"0"`, `_collide_kernel` calls
   `plasmacoll.kernels.mcc_collide.kernel` (C++ or CUDA), `_finish_kernel` makes the products.
   `_KernelPlan.build` (end of `mcc.py`) packs the processes into flat arrays. Otherwise the
   array-operation path in `mcc.py` runs. The kernel draws its own random numbers.
7. **Kernels.** `kernels/__init__.py` makes `KERNEL_PACKAGE = cunumpy.kernels.KernelPackage(
   "plasmacoll")`; each folder's `__init__.py` does `kernel = KERNEL_PACKAGE.from_folder(
   __name__)`. Calling `kernel(...)` runs CUDA on CuPy arrays, otherwise the C++ build
   (or the Pyccel one without a C++ compiler; compiled on first use, cached in `PLASMACOLL_KERNEL_CACHE`, default
   `~/.cache/plasmacoll/kernels`; `PLASMACOLL_OPENMP=0` builds serial). Most `_numpy.py`
   files just import and run the Pyccel source as Python (for Pyodide and checks).
8. **Coulomb.** Separate from the MCC operator: sort markers by cell, wrap with
   `CellMarkers.from_sorted`, call `collide_intra` / `collide_inter` (in place); they call
   the `coulomb_collide_*` kernels via `_run` in `coulomb.py`.
9. **Fluid and global models.** `rate_coefficient` / `RateTable.from_cross_section` for
   Maxwellian rates, or `solve_eedf` / `swarm_table` -> `SwarmTable.rate_table(name)` for
   rates and transport consistent with the same `CollisionProcess` objects.

**picnic** wraps its particle collections as `MarkerSet` views and calls
`MonteCarloCollisions.collide_species` (`picnic/collisions/particles.py`), uses
`plasmacoll.coulomb` for Coulomb collisions (`picnic/collisions/coulomb.py`),
`plasmacoll.dsmc` for neutral markers (`picnic/collisions/dsmc.py`), the process
sets (`argon`, `janev`, `hydrogen_elastic`, `hydrogen_beam_on_h2`), `surfaces`, `decay`
(`EMI_BF4`), `DynamicProfile`, and `plasma_params.units` for its parameter files. **carafe**
(`carafe/reactions.py`) builds reaction rates from `CollisionProcess`, `CrossSection` and
`RateTable`, takes `ELASTIC_FITS` in `carafe/cr.py`, and uses `constants` and `units`.

## Where to look for ...

- Add a new process kind -> `process.py` (`PROCESS_KINDS`, `PRODUCT_ROLES`, `@method`
  card), kinematics in `mcc.py` (`collide` and its helpers), and `boltzmann.py` (`_KINDS`)
  if electrons use it.
- Change scattering angles -> `scattering_cosine` in `mcc.py` and the same model codes in
  `kernels/collision_math.cuh` (C++, CUDA) and `collision_math.py` (NumPy).
- Change ionization energy sharing -> `mcc.py` and `kernels/collision_math.*`.
- Why a species skips the compiled kernel -> `_KernelPlan.build` in `mcc.py`.
- Null-collision bound, `bound_safety`, `num_bound_samples` -> `MonteCarloCollisions`
  init, `_running_frequency_bound`, `frequency_bound` in `mcc.py`.
- Read a new LXCat format detail -> `read_lxcat`, `_split_reaction`, `_ion_block_kind` in
  `cross_sections.py`.
- Add a gas or species set -> a new module like `argon.py` returning `CollisionProcess`
  lists; export it in `__init__.py`.
- Add a hydrogen fit -> `janev.py` (`_fits`, `JANEV_FITS`) or `atomic_hydrogen.py`.
- Spatially varying or time-varying gas, gas depletion -> `background.py`
  (`DynamicProfile`), `MCCResult.consumed`.
- Marker containers of another code -> `MarkerSet` in `markers.py`.
- Marker number control -> `population.py`.
- Boltzmann solver internals (grid, matrix, growth models) -> `_build`, `_matrix`,
  `_solve`, `_mixture` in `boltzmann.py`.
- Maxwellian rates / tables -> `rates.py`.
- Coulomb collisions, Coulomb logarithm, MPI-summed cell moments -> `coulomb.py` and
  `kernels/coulomb_collide_*`, `kernels/coulomb_pair.cuh`.
- Neutral-neutral collisions (DSMC), VHS/VSS transport coefficients -> `dsmc.py` and
  `kernels/dsmc_*`, `kernels/dsmc_pair.cuh`.
- Beam charge states, stripping -> `charge_states.py`, `beam_gas.py`, `redbook.py`.
- Surface yields used by picnic -> `surfaces.py`.
- Unit parsing ("10 Td", "300 K") -> `units.py` (`to_unit`, `parse_quantity`,
  `unit_field`, `convert_units`).
- Profiling regions -> `@sp.profile(..., tags=PROFILE_TAGS)` in `mcc.py`, `coulomb.py`;
  tag in `_profiling.py`.

## Tests, examples and docs

- Tests: `src/plasmacoll/tests/unit/`, one `test_<module>.py` per module plus topic files
  (`test_mcc_kernels.py`, `test_coulomb_kernels.py` compare compiled and NumPy kernels;
  `test_boltzmann_lokib.py` against LoKI-B++ results in `data/lokib_reference.json`, its
  model gases and generating script in `_lokib_models.py`; `test_method_cards.py` runs
  methodcard's suite over all `@method` cards). `make test` runs on NumPy, `make test-cupy`
  on cunumpy's fake CuPy (`CUNUMPY_FAKE_CUPY=1`), `make coverage` combines both (95% in
  CI). Pytest marker `convergence` for order-of-accuracy tests.
- Tutorials: `tutorials/01_getting_started.ipynb` ... `12_cluster_fragmentation.ipynb`,
  executed and published as the docs' Examples (`make docs-notebooks`).
- Docs: `docs/src/content/docs/` with `getting-started/`, `guides/` (cross sections,
  processes, null-collision method, PIC use, argon and metals, negative-ion sources,
  validation), `numerics/` (method cards, generated from the `@method` decorators), the
  live demos `docs/src/components/*_demo.py` (Pyodide; checked by
  `.github/workflows/pyodide.yml`).
- `README.md` is rendered from `README.qmd` (`make readme`).

## Conventions and gotchas

- Units: SI everywhere, except energies and temperatures in eV, temperatures as kT
  (`NeutralBackground.temperature`, `rate_coefficient`). Cross sections in m^2. E/N in Td
  (`constants.TOWNSEND = 1e-21`). Settings also accept astropy Quantities or strings
  (`units.py`); in strings "Td" means the Townsend, not astropy's tera-day.
- `energy_frame`: the default is `"center_of_mass"`; electron sets (`argon_electron_
  processes`, Janev e + H2) use `"lab"` (incident energy, target at rest). For ions the
  choice changes the lookup energy by `m / mu`.
- `CrossSection`: linear between points, held at the last value beyond the table, zero
  below `threshold`. `energy_loss` defaults to the threshold for inelastic kinds.
- Species and backgrounds are free strings (e.g. `"e"`, `"Ar+"`, `"Ar"`); processes refer
  to backgrounds by `name`, products by role. Process names default to
  `"<kind>:<background>"` (the keys of `MCCDiagnostics.counts`). Beam states in
  `charge_states.py` are `"-"`, `"0"`, `"+"`.
- A marker collides at most once per step; the operator warns when `1 - exp(-nu_max dt)`
  exceeds `max_collision_probability`.
- Products take the position and weight of the incident marker. Collisions never change
  the backgrounds; consumed neutrals are only reported (`MCCResult.consumed`).
- Velocities are `(N, 3)` always; positions `(N, ndim)`.
- MPI: plasmacoll does no communication; `rank` gives independent random streams
  (`make_rng`) and `CellMarkers.from_sorted(reduce=...)` takes a user-supplied sum.
- Arrays go through `cunumpy` (`import cunumpy as xp`): the backend (NumPy or CuPy) is
  cunumpy's, not chosen per call.
- No measured cross sections are shipped; `catalogue.py` values are representative only,
  `fake_data.py` and `testing.py` are fabricated for tests. Recombination and mutual
  neutralization are not MCC kinds (mutual neutralization is modelled as two
  `charge_transfer` processes on `DynamicProfile` targets).
- Physics formulas carry a methodcard `@method` card; changing a formula means updating
  its card (and its SymPy rule, e.g. `_phelps_rules`, `_lotz_rules`), or
  `test_method_cards.py` fails.
- `__version__` in `__init__.py` is `"0.3.0"` while `pyproject.toml` says `0.6.0`.
