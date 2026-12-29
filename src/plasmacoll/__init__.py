"""Null-collision Monte Carlo collisions of charged particles with neutral gases.

plasmacoll collides markers (positions, velocities and weights in NumPy or CuPy
arrays, through `cunumpy`) with prescribed Maxwellian neutral backgrounds:
elastic and backscatter collisions, excitation, ionization, attachment,
detachment, charge transfer, dissociation and the charge changes of fast beams, with cross sections from tables,
LXCat files or functions (process sets for argon and sputtered metals in
`plasmacoll.argon` and `plasmacoll.metals`, caesium in hydrogen in `plasmacoll.caesium`;
the fusion cross sections and reactivities of Bosch and Hale in `plasmacoll.fusion`), and the Coulomb collisions between plasma species, binary in `plasmacoll.coulomb` and by a metriplectic Landau operator in `plasmacoll.landau`. It is the collision step of a particle-in-cell code,
or with `ZeroDReactor` a homogeneous reactor (optionally in an electric
field) for testing cross-section sets. `solve_eedf` solves the two-term
Boltzmann equation for the same processes, for rates and transport
coefficients consistent with them.

Example:
    >>> import plasmacoll
    >>> from plasmacoll.constants import ELECTRON_MASS, ATOMIC_MASS, kelvin_to_ev
    >>> mcc = plasmacoll.MonteCarloCollisions(
    ...     species_masses={"e": ELECTRON_MASS},
    ...     backgrounds=[plasmacoll.NeutralBackground(
    ...         "Ar", 1e21, kelvin_to_ev(300.0), 39.95 * ATOMIC_MASS)],
    ...     processes={"e": [plasmacoll.CollisionProcess(
    ...         "elastic", "Ar", plasmacoll.CrossSection.constant(1e-19))]},
    ...     seed=1,
    ... )
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

import scope_profiler as sp

from plasmacoll._profiling import PROFILE_TAGS

# `species` is also the name of its module, which would take the place of the function on a
# later import: it is not lazy
from plasmacoll.species import Species, species

if TYPE_CHECKING:
    from plasmacoll.argon import (
        argon_electron_processes,
        argon_ion_cross_sections,
        argon_ion_processes,
    )
    from plasmacoll.atomic_hydrogen import hydrogen_atom_processes
    from plasmacoll.background import (
        DensityProfile,
        DynamicProfile,
        FunctionProfile,
        NeutralBackground,
        Profile,
    )
    from plasmacoll.beam_gas import (
        BeamGasReaction,
        BeamGasReactions,
        hydrogen_beam_on_h2,
    )
    from plasmacoll.boltzmann import (
        BoltzmannSolution,
        SwarmTable,
        solve_eedf,
        swarm_table,
    )
    from plasmacoll.caesium import (
        caesium_collisions,
        caesium_ionization_cross_section,
        electron_background,
    )
    from plasmacoll.charge_exchange import (
        proton_hydrogen_charge_exchange,
        proton_hydrogen_charge_exchange_table,
    )
    from plasmacoll.charge_states import (
        ChargeStateTransitions,
        charge_state_fractions,
        stripping_processes,
    )
    from plasmacoll.coulomb import (
        CellMarkers,
        collide_inter,
        collide_intra,
        coulomb_logarithm,
        relaxation_rate,
    )
    from plasmacoll.cross_sections import (
        CrossSection,
        LXCatProcess,
        elastic_from_lxcat,
        find_lxcat_process,
        read_lxcat,
    )
    from plasmacoll.decay import (
        BMI_I,
        EMI_BF4,
        EMI_IM,
        Decay,
        DecayResult,
        IonicLiquid,
    )
    from plasmacoll.fusion import FUSION_REACTIONS, FusionReaction
    from plasmacoll.hydrogen import proton_hydrogen_processes
    from plasmacoll.markers import MarkerSet, ParticleArrays
    from plasmacoll.mcc import (
        MCCDiagnostics,
        MCCResult,
        MonteCarloCollisions,
        NewMarkers,
        ScoreEvents,
        ScoreRecord,
        make_rng,
        scattering_cosine,
    )
    from plasmacoll.metals import (
        LotzSubshell,
        lotz_cross_section,
        metal_collision_set,
        metal_ionization_cross_section,
        vhs_cross_section,
    )
    from plasmacoll.population import merge_markers, split_markers
    from plasmacoll.process import CollisionProcess
    from plasmacoll.rates import RateTable, eedf_rate_coefficient, rate_coefficient
    from plasmacoll.reactions import Reaction, ReactionResult, react
    from plasmacoll.reactor import ReactorHistory, ReactorState, ZeroDReactor
    from plasmacoll.secondaries import RUDD_H2, RuddIonization, RuddShell
    from plasmacoll.sputtering import SputterEmission, sputter_emission
    from plasmacoll.surfaces import (
        SPUTTER_TARGETS,
        BohdanskyYield,
        ConstantYield,
        PowerLawYield,
        ReflectionYield,
        SputterTarget,
        SurfaceYield,
        TabulatedYield,
        VaughanYield,
        YamamuraAngularYield,
        YamamuraTawaraYield,
        potential_emission_yield,
        reflection_yield,
        sputter_yield,
        surface_yield,
    )
    from plasmacoll.vibrational import (
        VibrationalDistribution,
        boltzmann_level_populations,
        estimate_electronegativity,
    )

#: The module of each public name, imported when the name is first read.
_MODULES = {
    "BMI_I": "plasmacoll.decay",
    "BeamGasReaction": "plasmacoll.beam_gas",
    "BeamGasReactions": "plasmacoll.beam_gas",
    "BohdanskyYield": "plasmacoll.surfaces",
    "BoltzmannSolution": "plasmacoll.boltzmann",
    "CellMarkers": "plasmacoll.coulomb",
    "ChargeStateTransitions": "plasmacoll.charge_states",
    "CollisionProcess": "plasmacoll.process",
    "ConstantYield": "plasmacoll.surfaces",
    "CrossSection": "plasmacoll.cross_sections",
    "Decay": "plasmacoll.decay",
    "DecayResult": "plasmacoll.decay",
    "DensityProfile": "plasmacoll.background",
    "DynamicProfile": "plasmacoll.background",
    "EMI_BF4": "plasmacoll.decay",
    "EMI_IM": "plasmacoll.decay",
    "FUSION_REACTIONS": "plasmacoll.fusion",
    "FunctionProfile": "plasmacoll.background",
    "FusionReaction": "plasmacoll.fusion",
    "IonicLiquid": "plasmacoll.decay",
    "LXCatProcess": "plasmacoll.cross_sections",
    "LotzSubshell": "plasmacoll.metals",
    "MCCDiagnostics": "plasmacoll.mcc",
    "MCCResult": "plasmacoll.mcc",
    "MarkerSet": "plasmacoll.markers",
    "MonteCarloCollisions": "plasmacoll.mcc",
    "NeutralBackground": "plasmacoll.background",
    "NewMarkers": "plasmacoll.mcc",
    "ParticleArrays": "plasmacoll.markers",
    "PowerLawYield": "plasmacoll.surfaces",
    "Profile": "plasmacoll.background",
    "RUDD_H2": "plasmacoll.secondaries",
    "RateTable": "plasmacoll.rates",
    "Reaction": "plasmacoll.reactions",
    "ReactionResult": "plasmacoll.reactions",
    "ReactorHistory": "plasmacoll.reactor",
    "ReactorState": "plasmacoll.reactor",
    "ReflectionYield": "plasmacoll.surfaces",
    "RuddIonization": "plasmacoll.secondaries",
    "RuddShell": "plasmacoll.secondaries",
    "SPUTTER_TARGETS": "plasmacoll.surfaces",
    "ScoreEvents": "plasmacoll.mcc",
    "ScoreRecord": "plasmacoll.mcc",
    "SputterEmission": "plasmacoll.sputtering",
    "SputterTarget": "plasmacoll.surfaces",
    "SurfaceYield": "plasmacoll.surfaces",
    "SwarmTable": "plasmacoll.boltzmann",
    "TabulatedYield": "plasmacoll.surfaces",
    "VaughanYield": "plasmacoll.surfaces",
    "VibrationalDistribution": "plasmacoll.vibrational",
    "YamamuraAngularYield": "plasmacoll.surfaces",
    "YamamuraTawaraYield": "plasmacoll.surfaces",
    "ZeroDReactor": "plasmacoll.reactor",
    "argon_electron_processes": "plasmacoll.argon",
    "argon_ion_cross_sections": "plasmacoll.argon",
    "argon_ion_processes": "plasmacoll.argon",
    "boltzmann_level_populations": "plasmacoll.vibrational",
    "caesium_collisions": "plasmacoll.caesium",
    "caesium_ionization_cross_section": "plasmacoll.caesium",
    "charge_state_fractions": "plasmacoll.charge_states",
    "collide_inter": "plasmacoll.coulomb",
    "collide_intra": "plasmacoll.coulomb",
    "coulomb_logarithm": "plasmacoll.coulomb",
    "eedf_rate_coefficient": "plasmacoll.rates",
    "elastic_from_lxcat": "plasmacoll.cross_sections",
    "electron_background": "plasmacoll.caesium",
    "estimate_electronegativity": "plasmacoll.vibrational",
    "find_lxcat_process": "plasmacoll.cross_sections",
    "hydrogen_atom_processes": "plasmacoll.atomic_hydrogen",
    "hydrogen_beam_on_h2": "plasmacoll.beam_gas",
    "lotz_cross_section": "plasmacoll.metals",
    "make_rng": "plasmacoll.mcc",
    "merge_markers": "plasmacoll.population",
    "metal_collision_set": "plasmacoll.metals",
    "metal_ionization_cross_section": "plasmacoll.metals",
    "potential_emission_yield": "plasmacoll.surfaces",
    "proton_hydrogen_charge_exchange": "plasmacoll.charge_exchange",
    "proton_hydrogen_charge_exchange_table": "plasmacoll.charge_exchange",
    "proton_hydrogen_processes": "plasmacoll.hydrogen",
    "rate_coefficient": "plasmacoll.rates",
    "react": "plasmacoll.reactions",
    "read_lxcat": "plasmacoll.cross_sections",
    "reflection_yield": "plasmacoll.surfaces",
    "relaxation_rate": "plasmacoll.coulomb",
    "scattering_cosine": "plasmacoll.mcc",
    "solve_eedf": "plasmacoll.boltzmann",
    "split_markers": "plasmacoll.population",
    "sputter_emission": "plasmacoll.sputtering",
    "sputter_yield": "plasmacoll.surfaces",
    "stripping_processes": "plasmacoll.charge_states",
    "surface_yield": "plasmacoll.surfaces",
    "swarm_table": "plasmacoll.boltzmann",
    "vhs_cross_section": "plasmacoll.metals",
}

__version__ = "0.3.0"

# The decorated functions pick the tag up, so registering after the imports is in time.
sp.register_opt_in_tag(*PROFILE_TAGS)

__all__ = [
    "BMI_I",
    "BohdanskyYield",
    "EMI_BF4",
    "EMI_IM",
    "Decay",
    "DecayResult",
    "IonicLiquid",
    "FUSION_REACTIONS",
    "PowerLawYield",
    "ReflectionYield",
    "RUDD_H2",
    "BeamGasReaction",
    "BeamGasReactions",
    "BoltzmannSolution",
    "CellMarkers",
    "ChargeStateTransitions",
    "CollisionProcess",
    "ConstantYield",
    "CrossSection",
    "DensityProfile",
    "DynamicProfile",
    "FunctionProfile",
    "FusionReaction",
    "LXCatProcess",
    "LotzSubshell",
    "MCCDiagnostics",
    "MCCResult",
    "MarkerSet",
    "MonteCarloCollisions",
    "NeutralBackground",
    "NewMarkers",
    "ParticleArrays",
    "Profile",
    "RateTable",
    "Reaction",
    "ReactionResult",
    "ReactorHistory",
    "ReactorState",
    "RuddIonization",
    "RuddShell",
    "SPUTTER_TARGETS",
    "SputterEmission",
    "SputterTarget",
    "SurfaceYield",
    "SwarmTable",
    "TabulatedYield",
    "VaughanYield",
    "VibrationalDistribution",
    "YamamuraAngularYield",
    "YamamuraTawaraYield",
    "ZeroDReactor",
    "argon_electron_processes",
    "argon_ion_cross_sections",
    "argon_ion_processes",
    "boltzmann_level_populations",
    "caesium_collisions",
    "caesium_ionization_cross_section",
    "charge_state_fractions",
    "collide_inter",
    "collide_intra",
    "coulomb_logarithm",
    "eedf_rate_coefficient",
    "elastic_from_lxcat",
    "electron_background",
    "estimate_electronegativity",
    "find_lxcat_process",
    "hydrogen_atom_processes",
    "hydrogen_beam_on_h2",
    "lotz_cross_section",
    "make_rng",
    "merge_markers",
    "metal_collision_set",
    "metal_ionization_cross_section",
    "potential_emission_yield",
    "reflection_yield",
    "proton_hydrogen_charge_exchange",
    "proton_hydrogen_charge_exchange_table",
    "proton_hydrogen_processes",
    "rate_coefficient",
    "react",
    "read_lxcat",
    "relaxation_rate",
    "scattering_cosine",
    "solve_eedf",
    "split_markers",
    "sputter_emission",
    "sputter_yield",
    "stripping_processes",
    "surface_yield",
    "swarm_table",
    "vhs_cross_section",
    "ScoreEvents",
    "ScoreRecord",
    "Species",
    "species",
]


def __getattr__(name: str) -> Any:
    """Import a public name on first use, so that importing the package stays fast."""
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_MODULES[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_MODULES})
