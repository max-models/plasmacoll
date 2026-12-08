"""Species by name: the mass and charge of ``"e-"``, ``"H-"``, ``"Ar+"``, ``"He-4 2+"``.

`species` reads the particle names PlasmaPy's ``Particle`` reads (the subset a
plasma model needs) and gives the same masses, charges and symbols, without
importing PlasmaPy (over a second and some 200 MB per process):

- elementary particles: ``"e-"`` (``"e"``, ``"electron"``), ``"e+"`` (``"positron"``),
  ``"mu-"``, ``"mu+"``, ``"n"`` (``"neutron"``);
- an element, ``"Ar"``, or an isotope, ``"He-4"``, ``"D"``, ``"T"`` (``"H-2"``,
  ``"H-3"``), with a charge: ``"Ar+"``, ``"O-"``, ``"He++"``, ``"He 2+"``,
  ``"H 0+"`` (neutral), or the keywords ``charge_number`` and ``mass_number``;
- bare nuclei: ``"p+"`` (``"p"``, ``"proton"``, ``"H-1 1+"``), ``"D+"``
  (``"deuteron"``), ``"T+"`` (``"triton"``), ``"He-3 2+"`` (``"helion"``),
  ``"alpha"`` (``"He-4 2+"``).

An element without a mass number has its standard atomic weight. An ion's mass is
the neutral atom's less its charge number times the electron mass; the bare
nuclei above have their measured masses (`plasmacoll.species_data`). An atom given
without a charge (``"Ar"``) has ``charge_number`` None and charge 0.

Example:
    >>> from plasmacoll.species import species
    >>> hm = species("H-")
    >>> hm.symbol, hm.charge_number
    ('H 1-', -1)
    >>> species("D", charge_number=1) == species("D+")
    True
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from plasmacoll.constants import ELEMENTARY_CHARGE
from plasmacoll.species_data import (
    ATOMIC_MASS_CONSTANT,
    ELECTRON_MASS_U,
    ELEMENTS,
    ISOTOPES,
    NUCLEI,
    PARTICLES,
)

#: Other names of particles: name -> symbol.
ALIASES = {
    "e": "e-",
    "electron": "e-",
    "positron": "e+",
    "neutron": "n",
    "muon": "mu-",
    "antimuon": "mu+",
    "p": "p+",
    "proton": "p+",
    "deuteron": "D 1+",
    "triton": "T 1+",
    "helion": "He-3 2+",
    "alpha": "He-4 2+",
}

#: The isotopes of hydrogen with their own symbols: mass number -> symbol.
_HYDROGEN_ISOTOPES = {2: "D", 3: "T"}

# an element or isotope and its charge: "He", "He-4", "D", "He 2+", "He-4 2+",
# "He++", "O-", "Ar +1"
_NAME = re.compile(
    r"^(?P<element>[A-Z][a-z]?)(?:-(?P<mass>\d+))?"
    r"(?:\s*(?P<signs>\++|-+)"
    r"|\s+(?P<count>\d+)(?P<sign>[+-])"
    r"|\s*(?P<sign_first>[+-])(?P<count_after>\d+))?$"
)


@dataclass(frozen=True)
class Species:
    """A particle species: its symbol, mass and charge.

    Attributes:
    ----------
    symbol : str
        The canonical name, PlasmaPy's: ``"e-"``, ``"p+"``, ``"H 1-"``,
        ``"Ar"``, ``"He-4 2+"``, ``"D 1+"``.
    mass : float
        The mass [kg].
    charge_number : int or None
        The charge in elementary charges; None for an atom or isotope given
        without a charge.
    element : str or None
        The element's symbol (``"H"`` for ``"D"``), None for an elementary
        particle.
    mass_number : int or None
        The mass number of an isotope or nucleus, None for an element of
        natural composition and the elementary particles.
    """

    symbol: str
    mass: float
    charge_number: int | None
    element: str | None = None
    mass_number: int | None = None

    @property
    def charge(self) -> float:
        """Return the charge [C]; 0 when no charge was given."""
        return (self.charge_number or 0) * ELEMENTARY_CHARGE

    @property
    def atomic_number(self) -> int | None:
        """Return the atomic number of the element, None for an elementary particle."""
        return None if self.element is None else ELEMENTS[self.element][0]

    @property
    def isotope(self) -> str | None:
        """Return the isotope's symbol (``"He-4"``, ``"D"``), or None."""
        if self.element is None or self.mass_number is None:
            return None
        if self.element == "H" and self.mass_number in _HYDROGEN_ISOTOPES:
            return _HYDROGEN_ISOTOPES[self.mass_number]
        return f"{self.element}-{self.mass_number}"

    def __str__(self) -> str:
        """Return the symbol."""
        return self.symbol


def _charge_of(match: re.Match[str]) -> int | None:
    """Return the charge number a name gives, or None if it gives none."""
    if match["signs"]:
        signs = match["signs"]
        return len(signs) if signs[0] == "+" else -len(signs)
    if match["count"] is not None:
        count = int(match["count"])
        return count if match["sign"] == "+" else -count
    if match["count_after"] is not None:
        count = int(match["count_after"])
        return count if match["sign_first"] == "+" else -count
    return None


def _ion_symbol(base: str, charge_number: int | None) -> str:
    """Return PlasmaPy's symbol of ``base`` with ``charge_number``: ``"He 2+"``."""
    if charge_number is None:
        return base
    sign = "-" if charge_number < 0 else "+"
    return f"{base} {abs(charge_number)}{sign}"


def _nucleus(symbol: str) -> Species:
    """Return the bare nucleus ``symbol`` of `NUCLEI`."""
    mass, charge = NUCLEI[symbol]
    element, number = {
        "p+": ("H", 1),
        "D 1+": ("H", 2),
        "T 1+": ("H", 3),
        "He-3 2+": ("He", 3),
    }[symbol]
    return Species(symbol, mass, charge, element, number)


def species(
    name: str | Species,
    *,
    mass_number: int | None = None,
    charge_number: int | None = None,
) -> Species:
    """Return the species ``name``: its symbol, mass and charge.

    Parameters
    ----------
    name : str or Species
        A particle name (see the module), or a `Species`, returned as it is
        unless a keyword changes it.
    mass_number : int, optional
        The mass number, for an element given without one.
    charge_number : int, optional
        The charge number, for an atom or isotope given without one.

    Returns:
    -------
    Species
        The species.

    Raises:
    ------
    ValueError
        If the name is not a known particle, element or stable isotope (or
        tritium), the keywords contradict the name, or the charge number is
        above the atomic number.
    """
    if isinstance(name, Species):
        if mass_number is None and charge_number is None:
            return name
        name = name.symbol
    text = name.strip()
    # the word aliases in any case ("Electron"), the symbols as written ("P" is phosphorus)
    text = ALIASES.get(text if len(text) <= 2 else text.lower(), text)
    if text in PARTICLES or text in NUCLEI:
        if mass_number is not None or charge_number is not None:
            raise ValueError(f"{name!r} takes no mass_number or charge_number")
        if text in PARTICLES:
            mass, charge = PARTICLES[text]
            return Species(text, mass, charge)
        return _nucleus(text)
    match = _NAME.match(text)
    if match is None:
        raise ValueError(f"unknown particle {name!r}")
    element = match["element"]
    number = None if match["mass"] is None else int(match["mass"])
    if element in ("D", "T"):
        if number is not None:
            raise ValueError(f"{name!r}: D and T take no mass number")
        number = {"D": 2, "T": 3}[element]
        element = "H"
    if element not in ELEMENTS:
        raise ValueError(f"unknown element {element!r} in {name!r}")
    if mass_number is not None:
        if number is not None and number != mass_number:
            raise ValueError(f"{name!r} has mass number {number}, not {mass_number}")
        number = int(mass_number)
    charge = _charge_of(match)
    if charge_number is not None:
        if charge is not None and charge != charge_number:
            raise ValueError(
                f"{name!r} has charge number {charge}, not {charge_number}"
            )
        charge = int(charge_number)
    atomic_number = ELEMENTS[element][0]
    if charge is not None and charge > atomic_number:
        raise ValueError(
            f"{name!r}: charge number {charge} above the atomic number {atomic_number}"
        )
    if number is None:
        base, atom_mass = element, ELEMENTS[element][1]
    else:
        isotope = f"{element}-{number}"
        if isotope not in ISOTOPES:
            raise ValueError(f"{isotope!r} is not a stable isotope (or tritium)")
        atom_mass = ISOTOPES[isotope][1]
        base = _HYDROGEN_ISOTOPES.get(number, isotope) if element == "H" else isotope
    symbol = _ion_symbol(base, charge)
    if symbol == "H-1 1+":
        symbol = "p+"
    if symbol in NUCLEI:
        return _nucleus(symbol)
    # in u, then in kg, as PlasmaPy does: the same masses bit for bit
    mass = (atom_mass - (charge or 0) * ELECTRON_MASS_U) * ATOMIC_MASS_CONSTANT
    return Species(symbol, mass, charge, element, number)
