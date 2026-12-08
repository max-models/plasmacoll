"""plasmacoll.species against the masses, charges and symbols PlasmaPy gives."""

import pytest

from plasmacoll.constants import ELEMENTARY_CHARGE
from plasmacoll.species import Species, species

# name, PlasmaPy's symbol, mass [kg] and charge number (None: not given), from
# plasmapy.particles.Particle (PlasmaPy 2025, CODATA 2022)
PLASMAPY = [
    ("e-", "e-", 9.1093837139e-31, -1),
    ("electron", "e-", 9.1093837139e-31, -1),
    ("e", "e-", 9.1093837139e-31, -1),
    ("Electron", "e-", 9.1093837139e-31, -1),
    ("e+", "e+", 9.1093837139e-31, 1),
    ("positron", "e+", 9.1093837139e-31, 1),
    ("n", "n", 1.67492750056e-27, 0),
    ("neutron", "n", 1.67492750056e-27, 0),
    ("mu-", "mu-", 1.883531594e-28, -1),
    ("p+", "p+", 1.67262192595e-27, 1),
    ("p", "p+", 1.67262192595e-27, 1),
    ("proton", "p+", 1.67262192595e-27, 1),
    ("H", "H", 1.67382338147136e-27, None),
    ("H-", "H 1-", 1.67473431984275e-27, -1),
    ("H+", "H 1+", 1.6729124430999697e-27, 1),
    ("H 0+", "H 0+", 1.67382338147136e-27, 0),
    ("H 1+", "H 1+", 1.6729124430999697e-27, 1),
    ("H 1-", "H 1-", 1.67473431984275e-27, -1),
    ("H-1", "H-1", 1.673532840653473e-27, None),
    ("H-1 1+", "p+", 1.67262192595e-27, 1),
    ("D", "D", 3.3444946913495014e-27, None),
    ("D+", "D 1+", 3.343583719e-27, 1),
    ("D-", "D 1-", 3.3454056297208916e-27, -1),
    ("D 0+", "D 0+", 3.3444946913495014e-27, 0),
    ("D 1+", "D 1+", 3.343583719e-27, 1),
    ("deuteron", "D 1+", 3.343583719e-27, 1),
    ("T", "T", 5.008267659740904e-27, None),
    ("T+", "T 1+", 5.007356665e-27, 1),
    ("triton", "T 1+", 5.007356665e-27, 1),
    ("He", "He", 6.64647699833733e-27, None),
    ("He+", "He 1+", 6.64556605996594e-27, 1),
    ("He++", "He 2+", 6.64465512159455e-27, 2),
    ("He 2+", "He 2+", 6.64465512159455e-27, 2),
    ("He-3", "He-3", 5.008234519034274e-27, None),
    ("He-3 2+", "He-3 2+", 5.006412642291494e-27, 2),
    ("helion", "He-3 2+", 5.006412642291494e-27, 2),
    ("He-4", "He-4", 6.646479080869192e-27, None),
    ("He-4 2+", "He-4 2+", 6.644657204126412e-27, 2),
    ("alpha", "He-4 2+", 6.644657204126412e-27, 2),
    ("Li-7 1+", "Li-7 1+", 1.1649436875779894e-26, 1),
    ("B", "B", 1.794378517874952e-26, None),
    ("C+", "C 1+", 1.994382381842673e-26, 1),
    ("N+", "N 1+", 2.325825979999105e-26, 1),
    ("O", "O", 2.656696456365108e-26, None),
    ("O-", "O 1-", 2.656787550202247e-26, -1),
    ("O 2-", "O 2-", 2.656878644039386e-26, -2),
    ("Ne+", "Ne 1+", 3.350826931071353e-26, 1),
    ("Ar", "Ar", 6.633521472521616e-26, None),
    ("Ar+", "Ar 1+", 6.633430378684477e-26, 1),
    ("Ar 0+", "Ar 0+", 6.633521472521616e-26, 0),
    ("Ar 2+", "Ar 2+", 6.633339284847338e-26, 2),
    ("Kr+", "Kr 1+", 1.3914894195898677e-25, 1),
    ("Xe+", "Xe 1+", 2.180162450373422e-25, 1),
    ("Cs", "Cs", 2.206946954520502e-25, None),
    ("Cs+", "Cs 1+", 2.206937845136788e-25, 1),
    ("Cu", "Cu", 1.0552061567359032e-25, None),
    ("Cu+", "Cu 1+", 1.0551970473521892e-25, 1),
    ("Mo+", "Mo 1+", 1.593278127245026e-25, 1),
    ("W", "W", 3.052735024302528e-25, None),
    ("W+", "W 1+", 3.0527259149188144e-25, 1),
    ("Fe-56", "Fe-56", 9.288214709351768e-26, None),
    ("P", "P", 5.1433141909108595e-26, None),
    ("U", "U", 3.9525630458744247e-25, None),
]

# the same with keywords: name, keywords, symbol, mass, charge number
PLASMAPY_KEYWORDS = [
    ("H", {"mass_number": 2, "charge_number": 1}, "D 1+", 3.343583719e-27, 1),
    ("Ar", {"charge_number": 1}, "Ar 1+", 6.633430378684477e-26, 1),
    ("He", {"mass_number": 4}, "He-4", 6.646479080869192e-27, None),
    ("H", {"charge_number": -1}, "H 1-", 1.67473431984275e-27, -1),
]


@pytest.mark.parametrize(("name", "symbol", "mass", "charge_number"), PLASMAPY)
def test_species_matches_plasmapy(name, symbol, mass, charge_number):
    result = species(name)
    assert result.symbol == symbol
    assert result.mass == mass  # bit for bit: the same table and arithmetic
    assert result.charge_number == charge_number
    assert result.charge == (charge_number or 0) * ELEMENTARY_CHARGE
    assert str(result) == symbol
    # the symbol names the same species
    assert species(result.symbol) == result


@pytest.mark.parametrize(
    ("name", "keywords", "symbol", "mass", "charge_number"), PLASMAPY_KEYWORDS
)
def test_keywords_match_plasmapy(name, keywords, symbol, mass, charge_number):
    result = species(name, **keywords)
    assert (result.symbol, result.mass, result.charge_number) == (
        symbol,
        mass,
        charge_number,
    )


def test_a_species_passes_through_and_takes_keywords():
    deuterium = species("D")
    assert species(deuterium) is deuterium
    assert species(deuterium, charge_number=1) == species("deuteron")


def test_the_parts_of_a_species():
    alpha = species("alpha")
    assert (alpha.element, alpha.mass_number, alpha.atomic_number) == ("He", 4, 2)
    assert alpha.isotope == "He-4"
    assert species("D-").isotope == "D"
    assert species("T").isotope == "T"
    assert species("Ar+").isotope is None
    electron = species("e-")
    assert (electron.element, electron.atomic_number, electron.isotope) == (
        None,
        None,
        None,
    )
    assert isinstance(electron, Species)


@pytest.mark.parametrize(
    ("name", "keywords", "message"),
    [
        ("Xx", {}, "unknown element"),
        ("e--", {}, "unknown particle"),
        ("h", {}, "unknown particle"),
        ("e-", {"charge_number": 1}, "takes no"),
        ("D-3", {}, "take no mass number"),
        ("He-4", {"mass_number": 3}, "mass number 4"),
        ("He+", {"charge_number": 2}, "charge number 1"),
        ("H 2+", {}, "above the atomic number"),
        ("Ar-30", {}, "not a stable isotope"),
    ],
)
def test_species_refuses(name, keywords, message):
    with pytest.raises(ValueError, match=message):
        species(name, **keywords)
