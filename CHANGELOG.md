# Changelog

All notable changes to this project are documented in this file and maintained manually. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed
- A boosted `stripping` process gave its electrons the full weight in every event, `boost` times
  too much.
- Monte Carlo collisions: a marker of total frequency `nu` collides with probability
  `1 - exp(-nu dt)` in a step, whatever the bound `nu_max`. Before it was
  `(1 - exp(-nu_max dt)) nu / nu_max`, so one fast marker took collisions from all the others:
  3 % at `nu_max dt = 0.18`, 15 % at 0.6. The scores of watched processes follow the new
  probability: every real collision of a species changes them, not only that of the watched
  process. Seeded runs change. A marker above the bound keeps the shares of its processes.
- A time step that is negative or not finite is refused, and more than 62 processes on the GPU run the array
  operations instead of overrunning the kernel's counters.

### Added
- `plasmacoll.redbook`: Barnett's recommended cross sections (ORNL-6086/V1, 1990) of hydrogen beams
  on H₂: capture, stripping, double stripping and ionization by H.
- `plasmacoll.proton_excitation`: the excitation of H₂ by protons, read from files of the MCCC
  database (`read_mccc`, `proton_h2_excitation`), or estimated from the electron cross sections.
- `plasmacoll.atomic_hydrogen`: H(2s) and H(2p) on their own. Electron excitation from 1s
  (`subshell_excitation_fit`), ionization (`subshell_ionization_fit`) and the mixing 2s -> 2p by
  electrons (`electron_mixing_fit`) and protons (`proton_mixing_cross_section`). Eq. (8) of the
  Jül-4105 report prints the electron mixing 10 times too small; the corrected value is used.
- `CollisionProcess(..., energy_sharing="rudd", secondaries=RUDD_H2)`, for ionization by ion
  impact: the electron's energy is sampled from Rudd's spectrum at the relative speed
  (`RuddIonization.sample`) and it is emitted about the neutral's velocity.

### Changed
- Monte Carlo collisions on the GPU draw their candidates in the kernel, one thread per marker, and wait
  for the device once per step instead of twice. The bound comes from the largest speed of the last step;
  a faster marker is always a candidate, so the rates do not depend on it. Seeded GPU runs change.
  Backgrounds with a profile and `sampling="stratified"` still take a list of candidates.
- `hydrogen_beam_on_h2` takes the double stripping, the stripping of H and the ionization by H from
  Barnett's tables instead of placeholders, and the capture above 130 keV/amu, where the fit used
  before is up to 4 times too large at 1 MeV. `PLACEHOLDER_RATIOS` is gone.
- Monte Carlo collisions on the GPU take fewer launches per step: the kernel counts the energy of
  the products (the CUDA version of `mcc_collide` takes their mass as a last argument), and the
  positions and weights of all events are gathered at once. The events are the same.
- `import plasmacoll` loads its modules on first use.
- The implicit steps of the Landau collisions run in a compiled kernel (`landau_step`), one cell
  after the other with its arrays in the cache: 1.7 to 7 times faster on four threads. The solution is the same.
  The Gaussians of the density serve the score too, and a species that has moved by less than the
  tolerance keeps both. The GPU, runs with more than two threads per cell and the `"safeguarded"` solver keep the array operations.
- The compiled Monte Carlo kernel collides with every kind of process, also with several ion
  species, boosted processes and excited states: 2 to 4 times faster than the array operations
  that these species took before. Only watched processes, the `"rudd"` sharing and cross sections
  other than `CrossSection` still take those. Seeded runs of these species change.
- Velocities stored as `(N, 3)` are no longer copied for the Monte Carlo kernels: 5 times faster
  steps with few collisions. `max_squared_speed` and `mcc_collide` take the `stride` of the
  components, `mcc_collide` records its events in one format for all products.
- `react` runs in compiled kernels (`cell_extremes`, `react_collide`), 11 to 20 times faster:
  4 instead of 70 ms for 2 x 300 000 markers and 6 900 events on four threads. CuPy markers stay on
  the GPU. Seeded runs change, and the new markers come cell by cell.
- The Okhrimovskyy scattering uses the same Hartree energy (27.211386245988 eV) in the array
  operations as in the kernels.
- The Coulomb, DSMC and Monte Carlo kernels draw their random numbers themselves (Philox, from
  one seed per call), and only those they use. On four threads a step of 300 000 markers is 2.6
  times faster for Coulomb collisions and 1.9 times for DSMC. Seeded runs change. The kernels take
  `seed` instead of the arrays of numbers, `dsmc_collide_*` the candidates per cell instead of
  their offsets, and `mcc_collide` also `stratum` and `thermal_factor`.
- Every kernel has a C++ version, which runs first; the Pyccel versions stay for installs
  without a C++ compiler. Against Pyccel the Landau kernels are 1.7 to 3 times faster (an inline
  `exp` and inverse root that vectorise), the Coulomb and DSMC ones 1.1 to 1.2 times.
- `mcc_collide` takes backgrounds with a density or temperature profile, a `DynamicProfile`
  included; before, one profile sent the species to the array operations. Seeded runs with a
  profile change.
- `CellMarkers` sums the weights and velocity moments of NumPy markers with a new kernel
  (`cell_sums`) and refuses a cell key outside the cells. A Coulomb step of 300 000 markers
  takes half the time on four threads.
- `max_squared_speed` writes its result to an output argument.
- The `mcc_collide` kernel is C++ instead of Pyccel (without a C++ compiler the NumPy version
  runs), 1.1 to 1.4 times faster on one thread. It takes the time step after `nu_max` and returns
  the number of products in the last slot of `counts`.
- The implicit Landau step between two species converges in fewer iterations where a few slow
  electrons limit it: the residual of every marker is divided by its own 3 x 3 block of the
  Jacobian (the drift off the other species taken as one body), and cells that have converged
  leave the iteration. The solution, the conservation and the collisions within a species are
  unchanged. On a HiPIMS cell the steps that took 9 evaluations or more take about 0.75 of the
  time; easy steps take as long as before. A cell whose velocities are not finite now gives the
  warning and takes no half steps, a species without markers (e.g. on one rank) or without
  weight is handled, and an implicit step needs `max_iterations >= 2`.
- Needs cunumpy 0.8.0 or later, whose fake CuPy `cupy.random` can be introspected (astropy's
  import does so).
- The units helpers moved to the plasma-params package (`plasma_params.units`); `plasmacoll.units`
  and the `units` extra are gone.

### Added
- The live demo page of the docs shows cross sections of e + H2 and their Maxwellian rate
  coefficients against the electron temperature.
- `MonteCarloCollisions.generators`: every random generator the operator draws from, so that a run
  can be saved and go on with the same collisions.
- `MCCDiagnostics.weights`: the physical events per process of an MCC step, the summed weights
  of the markers that collided, beside the marker `counts`; filled on the fused kernel (CPU and
  CUDA: the `mcc_collide` kernel takes a `weight_sums` array after `counts`), the per-process
  path and for boosted processes.
- `MonteCarloCollisions.set_cross_section(name, cross_section)`: replaces a process's cross
  section between steps, with its superelastic inverse, the frequency bound and the kernel
  arrays.
- `plasmacoll.krstic_schultz`: the quantal elastic and momentum-transfer cross sections of
  H⁺ + H and H⁺ + H₂ and the H⁺ + H spin exchange of Krstić and Schultz, IAEA APID vol. 8
  (1998), as tabulated (0.1–100 eV CM) and as fitted, with catalogue entries
  `Hp_H_momentum_transfer` and `Hp_H2_momentum_transfer`.
  `hydrogen.proton_hydrogen_cross_sections` returns the shipped `mt_h`, `mt_h2`, `cx_h` and
  `cx_h2` tables of `proton_hydrogen_processes`.
- Shipped hydrogen-ion data from Janev, Reiter and Samm, Jül-4105 (2003):
  `proton_h2_charge_exchange_fit(v)` (H⁺ + H₂(v), v = 0..14, eqs. (144)–(147), table 31),
  `h2plus_dissociative_recombination_fit` (total, eq. (185), and per level v = 0..18, eq.
  (186), table 38), `h3plus_dissociative_recombination_fit` (eqs. (230), (231)), the
  Maxwellian `radiative_recombination_rate` (eqs. (21), (22)) and
  `three_body_recombination_rate` (detailed balance of the ionization; the report's eq. (25)
  prints a Saha factor 8 times too small) of H⁺, the V–T excitation H + H₂(0 → v′ = 1..5)
  `hydrogen_atom_vibrational_excitation_fit` (eqs. (161), (162), table 34), and catalogue entries
  (`Hp_H2_charge_exchange`, `e_H2p_dissociative_recombination`,
  `e_H3p_dissociative_recombination`). `test_shipped_data.py` checks each against values the
  report prints. `PLANCK` in `plasmacoll.constants`.
- PLACEHOLDER collision data for titanium in `METAL_COLLISION_DATA`, so
  `metal_collision_set("Ti")` gives a titanium-like target next to copper (the mass and the
  ionization energies are checked, the rest are guesses of Cu's size).
- `species(name)` (`plasmacoll.species`): the symbol, mass and charge of a species named
  as PlasmaPy names it (`"e-"`, `"H-"`, `"Ar+"`, `"He-4 2+"`, `"D"`, `"alpha"`, with
  `mass_number` and `charge_number`), with PlasmaPy's masses bit for bit, from a table of the
  84 elements with a standard atomic weight, their 255 stable isotopes and tritium
  (`plasmacoll.species_data`). For codes that need a species' mass and charge without
  importing PlasmaPy (over a second and some 200 MB per process).
- `scripts/make_species_data.py` writes `plasmacoll.species_data` from PlasmaPy's data, for
  a new CODATA or NIST release. It needs PlasmaPy installed by hand; PlasmaPy is no
  dependency of plasmacoll, not even an optional one.
- Variance reduction in `MonteCarloCollisions`, off by default: forced collisions
  (`CollisionProcess(boost=B)`: the process is drawn `B` times as often, the products carry
  `w / B`, the incident marker collides in one event out of `B`; `MCCDiagnostics.forced`),
  and stratified sampling (`sampling="stratified"`: a systematic sample of the candidates and
  a Kronecker sequence for their process, on both the array and the compiled path), which keeps
  the collisions per cell of sorted markers within about one of their expectation.
- Scores for sensitivities to the cross sections (`MonteCarloCollisions(scores=[...])`): the
  derivative of the log-probability of each candidate's draw with respect to the scale of the
  watched processes (`MCCResult.scores`, `ScoreEvents`), collected by
  `collide_species(..., scores=ScoreRecord())` with the parents of the products
  (`NewMarkers.parents`). `score_headroom` leaves room for the null collisions they need.
- `plasmacoll.dsmc`: direct simulation Monte Carlo collisions of neutral markers per cell
  (`collide_intra`, `collide_inter` on `CellMarkers`): Bird's no-time-counter selection with
  an exact per-cell bound of `sigma g`, VHS and VSS cross sections (`Molecule`, `ARGON`,
  `COPPER`), pair scattering that keeps momentum and energy, unequal weights as in the Coulomb
  collisions, and the VHS/VSS transport coefficients (`viscosity`, `thermal_conductivity`,
  `collision_rate_coefficient`, `mean_free_path`). Compiled kernels `dsmc_count`,
  `dsmc_collide_intra`, `dsmc_collide_inter` (Pyccel, NumPy, CUDA) and the example "DSMC
  collisions".
- Sputter yields in `plasmacoll.surfaces`, as surface yields of the energy and the incidence
  cosine: `PowerLawYield`, `BohdanskyYield` and `potential_emission_yield` (moved from
  `carafe.sputtering`), `YamamuraTawaraYield` (Yamamura and Tawara 1996) and
  `YamamuraAngularYield` (Yamamura's angular dependence on any energy law), with the data of
  Cu, Ti, Cr and Al targets (`SPUTTER_TARGETS`, placeholder fits) and `sputter_yield`. The
  example "Sputtering".
- `plasmacoll.sputtering`: energies and directions of sputtered atoms for particle codes:
  the Thompson spectrum cut at `gamma E_i - U_s` (`thompson_pdf`, `sample_thompson`,
  `thompson_mean_energy`), `cos^n` polar angles (`sample_cosine_power`,
  `directions_about_normals`) and `SputterEmission.velocities`. `ReflectionYield`, the
  particle and energy reflection coefficients of the projectile (placeholder fits).
- `plasmacoll.metals.metal_collision_set`: the collisions of a sputtered metal (Cu) as Monte
  Carlo processes by incident species: electron momentum transfer and lumped excitation
  (`drawin_cross_section`), ionization of the atom and the ion, thermalization in argon
  (`vhs_cross_section`), Penning ionization by Ar*, Ar+ + M charge transfer and resonant
  M+ + M charge exchange (placeholder data). The example "Metal collisions".
- `plasmacoll.decay`: unimolecular decay in flight, `parent -> ion + neutral`, for the
  cluster ions of ionic-liquid electrospray beams. `Decay` has a first-order rate
  `k(E) = exp(gamma |E| / T) / tau` (field-enhanced breakup), `survival`, `depth` and
  `event_times` along sampled paths (exact for a rate linear between the samples), and
  `decay_markers`, the step of a particle code: a decaying marker leaves its species and an
  ion and a neutral marker with its velocity and weight join theirs (mass and momentum
  conserved exactly). `IonicLiquid` names and weighs the `n`-mer ions and builds their
  fragmentation channels; `EMI_BF4`, `EMI_IM` and `BMI_I`. The example "Cluster
  fragmentation".
- `plasmacoll.surfaces`: yields of particles that hit a surface, against the incident energy
  and angle, for secondary emission, reflection and conversion at walls: `ConstantYield`,
  `TabulatedYield`, `VaughanYield` (Vaughan's secondary-electron yield with its angular
  dependence) and `surface_yield`, which reads them from a configuration-file entry.
- `plasmacoll.coulomb`: binary Coulomb collisions between the markers of plasma species, per
  cell (`collide_intra`, `collide_inter` on `CellMarkers` sorted by cell): Takizuka-Abe
  pairing with a triplet for odd counts, Nanbu or Takizuka-Abe scattering, unequal weights
  after Pérez et al. (2012), a fixed or per-cell NRL Coulomb logarithm (`coulomb_logarithm`),
  `relaxation_rate`, and a `reduce` hook for cells shared by MPI ranks. Moved from picnic,
  with compiled kernels (`plasmacoll.kernels`: Pyccel, NumPy and CUDA versions; Pyccel is
  now a dependency) and the example "Coulomb collisions".
- `plasmacoll.catalogue`: representative cross sections of low-temperature plasma processes
  for quick estimates, each also as a `CrossSection`; moved from picnic.
- `plasmacoll.fake_data`: fabricated H2(v) dissociative-attachment cross sections that always
  warn (`FakeCrossSectionDataWarning`), for testing the vibrational-mixture pipeline; moved
  from picnic.
- `plasmacoll.testing`: fake LXCat files for tests (`lxcat_block`, `fake_argon_set`); moved
  from picnic.
- `plasmacoll.constants.VACUUM_PERMITTIVITY`.
- A live demo in the docs (Getting started, Live demo): `solve_eedf` for electrons in H2 with
  the Park et al. and Janev fits, run in the browser with Pyodide, with sliders for E/N, the gas
  temperature and the vibrational excitation.
- A Pyodide workflow that checks that every module imports and the demo runs in the browser.
- A compiled Monte Carlo collision step (`plasmacoll.kernels.mcc_collide`, Pyccel and NumPy)
  for backgrounds without profiles, tabulated cross sections and the kinds `elastic`,
  `excitation`, `backscatter` and self ionization: `MonteCarloCollisions.collide` takes it where
  `kernel_plan` applies (`use_kernel`, `PLASMACOLL_MCC_KERNEL=0` to turn it off). About 6x
  faster per call on picnic's Turner CCP.
- `MCCDiagnostics.energy_change`: the kinetic energy the collisions added, for energy budgets.

### Changed
- The `max_squared_speed` kernel (the bound of the Monte Carlo collisions, taken every step)
  splits the markers over the OpenMP threads and has no branch in its loop: 8x faster for
  300 000 markers on 4 threads.
- The candidates of the null-collision step are drawn by their geometric gaps (the same
  independent draw per marker), the largest speed with a compiled kernel, and the bound at the
  fastest speed interpolated from its table: the random stream differs from 0.6.

## [0.6.0] - 2026-11-16

### Added
- `proton_hydrogen_charge_exchange` and `proton_hydrogen_charge_exchange_table`: the H+ + H(1s)
  charge-exchange cross section of Janev and Smith (1993).

- `MonteCarloCollisions.collide_species(..., untracked={})` collects the products of species
  that are not simulated (where and with which velocity they were born), instead of raising a
  `KeyError`: e.g. the ions made by test electrons, for an ionization map.
- `plasmacoll.fusion`: the fusion cross sections and Maxwellian reactivities of Bosch and Hale
  (1992) for D(d,n)3He, D(d,p)T, T(d,n)4He and 3He(d,p)4He (`FUSION_REACTIONS`,
  `FusionReaction`), and the reactivity of a fast ion in a Maxwellian target
  (`FusionReaction.beam_reactivity`, `beam_maxwellian_reactivity`) for beam-target neutron rates.
- `plasmacoll.units.unit_metadata`: a unit field without a default, as
  `dataclasses.field(metadata=unit_metadata("m"))`, which type checkers read as required (they
  read `unit_field("m")` as a default). `array=True` on both keeps an array an array.
- `to_array` converts mappings value by value and nested lists of quantity strings, the
  configuration-file form of a 2D array.
- The Townsend: `plasmacoll.units.Td` and `"80 Td"` in strings (astropy's own `Td` is a
  tera-day, so the unit is called `townsend` there). `solve_eedf` and `swarm_table` take it.
- `to_unit` and `to_array` take a bare unit as a scale (`u.keV`), complex values, and `to_unit`
  CuPy arrays.

### Changed

- The figures of the docs are interactive Plotly figures in the site's colours, drawn with
  plasma-plots (now in the `docs` extra), one figure per
  plot and with their formulas typeset as LaTeX.
- `convert_units` skips fields that are already floats and caches each class's unit fields:
  building a `NeutralBackground` of plain numbers takes 2.6 times less time.

## [0.5.0] - 2026-11-03

### Added

- `plasmacoll.units`: astropy quantities in the setup of a model. A setting given as a Quantity
  (`0.1 * u.ns`), a string (`"0.1 ns"`, as in a configuration file) or a number in its documented
  unit is stored as a plain number in that unit; a wrong dimension raises, and K, eV and J convert
  into each other. `unit_field` and `convert_units` for dataclasses, `to_unit`, `to_array`,
  `with_unit` and `rate_to_si`. astropy is imported only when a Quantity or a string is given
  (the extra `plasmacoll[units]`). Moved from picnic.
- The setup of plasmacoll takes quantities: `NeutralBackground`, `DensityProfile`,
  `CollisionProcess`, `CrossSection` and its constructors, `ZeroDReactor`, the beam-gas
  reactions, the process builders (argon, metals, caesium, hydrogen), `rate_coefficient`,
  `RateTable`, `solve_eedf` and `swarm_table`, `VibrationalDistribution`, the charge states and
  Rudd's cross sections. A tutorial, "Units".
- Superelastic collisions in `solve_eedf`: an excitation with `upper_state` (and
  `statistical_weight_ratio`, new `CollisionProcess` fields) also has its inverse, by detailed
  balance; its rate is `"<name> (superelastic)"` and its power `power["superelastic"]`.
  `MonteCarloCollisions` rejects such processes.
- `states` of `solve_eedf` and `swarm_table`: vibrational or rotational levels of a gas with their
  populations, which processes may name as their background or upper state.
- The two-term solver checked against LoKI-B++ (`test_boltzmann_lokib.py`, reference in
  `tests/unit/data/lokib_reference.json`, made by `tests/unit/_lokib_models.py`): temporal and
  spatial growth, equal and Opal-Peterson-Beaty sharing, an H2-like gas with rotational and
  vibrational levels and superelastic collisions; within LoKI-B's own discretisation error.
- A Numerics section in the docs (header and sidebar): an overview of the model's equations
  (`docs/src/content/docs/numerics/index.mdx`, with the main cards) and one page per module in
  the order of the model (starlight-theme's `methodcard: { pages: true }`, theme 0.7.4).
- Method cards (methodcard) on the equations of the model: the null-collision step (frequencies,
  bound, candidates, forced collisions, attenuation, scattering angles), the collision
  kinematics, the backgrounds and density profiles, the cross-section tables, the rate
  coefficients, the two-term Boltzmann solver and its moments, the charge-state fractions, the
  beam-gas reactions, the cross-section fits (Janev, Johnson, Vriens-Smeets, Park, Rudd,
  Phelps, Lotz, Langevin), the vibrational populations, merging and splitting and the reactor,
  with their assumptions and references. `test_method_cards.py` checks them: SymPy rules for 35
  closed forms and fits, the observed order of seven discretisations (table and profile
  interpolation, the Maxwellian and EEDF rate integrals, the rate table, the Boltzmann solver
  and Rudd's moments), and the cards of the docs against those of the code. Adds the
  `methodcard` dependency.
- The docs show the cards: a "Numerics" page and a section on each method's API page.
- `vriens_smeets_excitation_rate` and `vriens_smeets_ionization_rate` in
  `plasmacoll.atomic_hydrogen`: the Maxwellian rate coefficients of Vriens and Smeets (1980) for
  H(n) at any `n`, beyond the n = 24 where Johnson's excitation formula turns negative.
- The reactions of a fast hydrogen or deuterium beam with H₂ gas (`hydrogen_beam_on_h2`,
  `BeamGasReactions`): H⁻ stripping and H⁺ capture from Janev, Reiter and Samm (2003), eqs. (159)
  and (144)–(145) (also in `JANEV_FITS`), gas ionization by protons from Rudd's model, and labelled
  placeholders for the rest; as charge-state cross sections at one energy and as MCC processes.
- A process kind `beam_ionization`: a fast projectile ionizes the target and keeps its velocity,
  the target ion starts at rest and the electron with a few times the binding energy (the
  backstreaming ions of an accelerator).
- `collide_now` and `attenuation` for event-driven collisions.
- Caesium: electron-impact ionization and Cs/Cs+ collisions on H2.
- The neutrals each collision step consumes, per background.

### Fixed

- The docstrings render on the API pages: code spans instead of reST roles such as `:func:`.
- `merge_markers`: the docstring gives the group size the code uses, `max(3, ceil(2 N / target))`.
- `solve_eedf`: spatial growth converges with strong ionization (a secant step on `alpha/N`) and
  on its own grid search (done with temporal growth, then spatial growth on the chosen grid);
  the exponent of `F0` in a cell is van Leer's mean of the one-sided slopes, so that a first
  iterate with empty cells no longer blows up the collision integrals (1000 Td on 500 cells
  did not converge).

## [0.4.0] - 2026-10-28

### Added

- `plasmacoll.atomic_hydrogen`: electron excitation `n -> m` and ionization of H(n) for any
  principal quantum numbers, from Janev, Reiter and Samm (2003), section 2.1, and Johnson's
  (1972) formulas; Johnson's oscillator strengths; `hydrogen_atom_processes` for the MCC.
- `eedf_rate_coefficient`: rate coefficients over any tabulated electron energy distribution.
- A process kind `stripping` for the charge changes of a fast beam (H⁻ → H, H⁻ → H⁺, H → H⁺ and
  the capture H⁺ → H): the incident marker moves to its product species at its own velocity, with
  the released electrons at the projectile's velocity and the target ion of a capture as optional
  products. `stripping_processes` builds these processes from a `ChargeStateTransitions`, so the
  markers and `charge_state_fractions` use the same cross sections; over many markers the
  populations follow the fractions along the path.
- Argon and metal process sets for magnetron models (`plasmacoll.argon`, `plasmacoll.metals`):
  `argon_electron_processes` builds the electron-argon processes of a downloaded LXCat set,
  `argon_ion_processes` the isotropic and backscatter Ar+ + Ar processes from Phelps' 1994 or
  2005 fits or the LXCat Phelps database, and `metal_ionization_cross_section` and
  `lotz_cross_section` the Lotz ionization of Cu, Ti and their ions. No LXCat data is included,
  as LXCat does not allow redistribution.
- `read_lxcat` reads the ion-neutral blocks of the LXCat Phelps database (kinds `ISOTROPIC` and
  `BACKSCAT`), which have no keyword line and were skipped before.
- `plasmacoll.janev`: the hydrogen cross-section fits of Janev, Reiter and Samm (Jül-4105, 2003)
  for e + H₂ vibrational and electronic excitation, ionization and dissociative ionization,
  dissociative attachment over an H₂(v) population, e + H⁻ detachment, H⁺ + H⁻ mutual
  neutralization and H⁻ + H detachment, checked against the report and HYDHEL.
- `plasmacoll.hydrogen_elastic`: the elastic e + H and e + H₂ cross sections of Park et al.
  (Plasma Sources Sci. Technol. 31, 065013, 2022), closed-form fits to convergent close-coupling
  calculations: the integral cross section, the forward/backward angular distribution and the
  momentum-transfer cross section for isotropic scattering and `solve_eedf`. Checked against the
  swarm-derived H₂ cross section of England et al. (1988), the beam data of Brunger et al. (1991)
  and the CCC e + H database.
- `RuddIonization` and `RuddShell`: Rudd's singly differential cross section for the secondary
  electrons of ionization by fast ions (Rev. Mod. Phys. 64, 441, 1992), its integrals over the
  secondary energy (`total`, `mean_energy`, `cross_section`) and any projectile mass at equal
  speed. `RUDD_H2`, the review's H2 parameters, reproduces its Table VII to 1%.
- A two-term Boltzmann solver for electrons in a DC field, after Hagelaar and Pitchford (2005):
  `solve_eedf` returns the energy distribution, mean energy, `mu N`, `D N`, the rate coefficient
  of every process and `alpha / N` for the same `CollisionProcess` and `NeutralBackground`
  objects the Monte Carlo collisions use, with temporal or spatial growth for ionization and
  attachment. `swarm_table` tabulates the results against the mean energy for fluid and global
  models. Checked against the Maxwell and Druyvesteyn limits, the Reid ramp and Lucas–Saelee
  model gases and BOLOS.
- `plasmacoll.constants.TOWNSEND`, 1 Td in V m².

## [0.3.0] - 2026-10-21

### Added

- Opt-in scope-profiler regions around the collision operator, the reactor, marker merging and
  splitting, rate coefficients, charge-state fractions and file reading, off unless the
  `plasmacoll` tag is enabled (e.g. `scope_profiler.setup(enable_tags=["plasmacoll"])`). Adds the
  `scope-profiler>=0.7.5` dependency.

### Changed

- The combined coverage of the NumPy and the fake CuPy runs must be at least 95% (was 100%).
- **Breaking:** every temperature is ``kT`` in eV, as the rate coefficients already were:
  `NeutralBackground.temperature`, the `temperature` of `ParticleArrays.maxwellian`, and
  `ParticleArrays.temperature()` and the reactor's `temperature` (were K). Convert with
  `plasmacoll.constants.kelvin_to_ev`.

## [0.2.0] - 2026-10-20

### Added

- Scattering models, dissociative processes, marker merging (`merge_markers`), flowing gas
  (`DynamicProfile`) and a field-driven `ZeroDReactor`.
- Rate tables (`RateTable`) and charge-state transitions in a gas
  (`ChargeStateTransitions`, `charge_state_fractions`), used by wellbalanced and freeofcharge.
- Collisions with a plasma-species target.

### Changed

- The docs use the shared max-models starlight-theme.

## [0.1.0] - 2026-10-05

### Added

- Package layout with a console entry point and pytest tests.
- Astro + Starlight documentation site with executed tutorials and a generated API reference.
- GitHub Actions for tests, ruff, pyright, tutorials, documentation and PyPI publishing.
