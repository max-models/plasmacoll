"""Write `plasmacoll.species_data` from PlasmaPy's particle data.

`plasmacoll.species` gives the masses, charges and symbols PlasmaPy's ``Particle``
gives, bit for bit, from the table this script writes. Run it again when PlasmaPy
updates its data (a new CODATA or NIST release), then run plasmacoll's species
tests::

    python scripts/make_species_data.py src/plasmacoll/species_data.py

It needs PlasmaPy (and so astropy) installed. PlasmaPy is not a dependency of
plasmacoll, not even an optional one: install it by hand into a separate
environment (``pip install plasmapy``) for this script only.

The table keeps the elements with a standard atomic weight, their stable isotopes
and tritium, the elementary particles and the bare nuclei PlasmaPy gives measured
masses. Masses of atoms are kept in u, as PlasmaPy stores them, so that an ion's
mass, computed in u and then converted to kg, matches PlasmaPy's.
"""

import math
import sys
import warnings

#: Elementary particles, in the order of the table.
PARTICLE_NAMES = ("e-", "e+", "mu-", "mu+", "n")
#: Bare nuclei with measured masses, in the order of the table.
NUCLEUS_NAMES = ("p+", "D 1+", "T 1+", "He-3 2+")
#: The isotopes of hydrogen PlasmaPy names by their own symbols: symbol -> key.
HYDROGEN_KEYS = {"D": "H-2", "T": "H-3"}

HEADER = '''"""Masses of the elements, their stable isotopes and the elementary particles.

Generated from PlasmaPy's particle data (NIST standard atomic weights and atomic
masses, CODATA 2022 constants), so that `plasmacoll.species` gives the masses PlasmaPy
gave, bit for bit. Atoms are neutral; an ion's mass is the atom's less its charge number
times the electron mass, in u, then in kg; the bare nuclei of ``NUCLEI`` (proton,
deuteron, triton, helion) have their own masses.

Written by ``scripts/make_species_data.py`` (with PlasmaPy installed): do not edit.
"""
'''


def _in_u(particle, attribute: str) -> float:
    """Return PlasmaPy's stored ``attribute`` of ``particle`` in u (nan if unknown)."""
    value = particle._attributes[attribute]
    if value is None:
        return math.nan
    if str(value.unit) != "u":
        raise ValueError(f"{particle}: {attribute} in {value.unit}, not u")
    return float(value.value)


def elements() -> list[tuple[str, int, float]]:
    """Return (symbol, atomic number, standard atomic weight [u]) of the elements.

    Only the elements with a standard atomic weight, those with a stable isotope.
    """
    from plasmapy.particles import Particle, atomic_symbol

    table = []
    for number in range(1, 119):
        symbol = atomic_symbol(number)
        try:
            weight = _in_u(Particle(symbol), "standard atomic weight")
        except KeyError:
            continue
        if not math.isnan(weight):
            table.append((symbol, number, weight))
    return table


def isotopes(symbols: list[str]) -> list[tuple[str, int, float]]:
    """Return ("symbol-A", mass number, atomic mass [u]) of the elements' isotopes.

    The stable isotopes and tritium; deuterium and tritium as ``"H-2"`` and ``"H-3"``.
    """
    from plasmapy.particles import Particle, known_isotopes

    table = []
    for symbol in symbols:
        for isotope in known_isotopes(symbol):
            particle = Particle(isotope)
            name = str(particle.symbol)
            if not (particle.is_category("stable") or name == "T"):
                continue
            try:
                mass = _in_u(particle, "isotope mass")
            except KeyError:
                continue
            if math.isnan(mass):
                continue
            table.append(
                (HYDROGEN_KEYS.get(name, name), int(particle.mass_number), mass)
            )
    return table


def particles(names: tuple[str, ...]) -> dict[str, tuple[float, int]]:
    """Return symbol -> (mass [kg], charge number) of the named particles."""
    from plasmapy.particles import Particle

    table = {}
    for name in names:
        particle = Particle(name)
        if particle.symbol != name:
            raise ValueError(f"{name!r} is {particle.symbol!r} in PlasmaPy")
        table[name] = (float(particle.mass.si.value), int(particle.charge_number))
    return table


def constants() -> tuple[float, float]:
    """Return the atomic mass constant [kg] and the electron mass [u]."""
    import astropy.units as au
    from astropy.constants import m_e

    return float(au.u.to(au.kg)), float(m_e.to(au.u).value)


def _mass_charge_lines(
    comment: str, name: str, table: dict[str, tuple[float, int]]
) -> list[str]:
    """Return the lines of a symbol -> (mass, charge number) dictionary."""
    lines = [f"#: {comment}", f"{name}: dict[str, tuple[float, int]] = {{"]
    lines += [
        f'    "{key}": ({mass!r}, {charge}),' for key, (mass, charge) in table.items()
    ]
    return [*lines, "}", ""]


def _number_mass_lines(
    comment: str, name: str, table: list[tuple[str, int, float]]
) -> list[str]:
    """Return the lines of a symbol -> (number, mass) dictionary."""
    lines = [f"#: {comment}", f"{name}: dict[str, tuple[int, float]] = {{"]
    lines += [f'    "{key}": ({number}, {mass!r}),' for key, number, mass in table]
    return [*lines, "}", ""]


def module_text() -> str:
    """Return the text of ``species_data.py``."""
    atomic_mass_constant, electron_mass_u = constants()
    element_table = elements()
    lines = [
        HEADER,
        "#: The atomic mass constant [kg] (CODATA 2022): 1 u in kg.",
        f"ATOMIC_MASS_CONSTANT = {atomic_mass_constant!r}",
        "#: The electron mass [u] (CODATA 2022), for the ions.",
        f"ELECTRON_MASS_U = {electron_mass_u!r}",
        "",
        *_mass_charge_lines(
            "Elementary particles: symbol -> (mass [kg], charge number).",
            "PARTICLES",
            particles(PARTICLE_NAMES),
        ),
        *_mass_charge_lines(
            "Bare nuclei with their own measured masses: symbol -> (mass [kg], charge number).",
            "NUCLEI",
            particles(NUCLEUS_NAMES),
        ),
        *_number_mass_lines(
            "Elements: symbol -> (atomic number, standard atomic weight [u]).",
            "ELEMENTS",
            element_table,
        ),
        *_number_mass_lines(
            'Isotopes: "symbol-A" -> (mass number, atomic mass [u]); stable ones and tritium.',
            "ISOTOPES",
            isotopes([symbol for symbol, _, _ in element_table]),
        ),
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


def main(path: str) -> None:
    """Write the table to ``path``."""
    warnings.filterwarnings("ignore")  # PlasmaPy's warnings about unstable isotopes
    with open(path, "w") as file:
        file.write(module_text())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(f"usage: python {sys.argv[0]} <path of species_data.py>")
    main(sys.argv[1])
