"""The cross section and rate coefficient demo of the docs (docs/src/components)."""

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest

from plasmacoll.constants import ELECTRON_MASS
from plasmacoll.hydrogen_elastic import ELASTIC_FITS
from plasmacoll.janev import JANEV_FITS
from plasmacoll.rates import rate_coefficient

DEMO = Path(__file__).parents[4] / "docs" / "src" / "components" / "rates_demo.py"
pytestmark = pytest.mark.skipif(not DEMO.exists(), reason="needs the repository")

#: The choices of the page and the package's cross section behind each.
FITS = {
    "ionization": lambda: JANEV_FITS["e_h2_ionization"].cross_section(),
    "excitation b 3Σu": lambda: JANEV_FITS["e_h2_triplet_b"].cross_section(),
    "excitation B 1Σu": lambda: JANEV_FITS["e_h2_singlet_B"].cross_section(),
    "excitation C 1Πu": lambda: JANEV_FITS["e_h2_singlet_C"].cross_section(),
    "elastic (momentum transfer)": lambda: ELASTIC_FITS["H2"].cross_section(),
}


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("rates_demo", DEMO)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_choices_are_those_of_the_page(demo) -> None:
    page = DEMO.parents[1] / "content/docs/getting-started/live-demo.mdx"
    assert list(demo.PROCESSES) == list(FITS)
    for process in FITS:
        assert f"'{process}'" in page.read_text(encoding="utf-8")


@pytest.mark.parametrize("temperature", [0.1, 10.0, 100.0])
@pytest.mark.parametrize("process", FITS)
def test_the_marked_rate_is_the_rate_coefficient(demo, process, temperature) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = demo.run(process=process, temperature=temperature)
    expected = float(rate_coefficient(FITS[process](), temperature, ELECTRON_MASS))
    rate = result["numbers"]["Rate coefficient (m³/s)"]
    assert rate == pytest.approx(expected, rel=1e-12, abs=0.0)

    sigma_figure, rate_figure = result["figure"]
    line, marker = rate_figure["data"]
    drawn = expected > demo.SMALLEST_RATE
    assert list(marker["x"]) == ([temperature] if drawn else [])
    assert list(marker["y"]) == ([rate] if drawn else [])
    # nothing on the logarithmic axes is zero, negative or not finite
    for trace in (sigma_figure["data"][0], line):
        for values in (trace["x"], trace["y"]):
            values = np.asarray(values)
            assert values.size > 1
            assert np.all(np.isfinite(values) & (values > 0.0))
    # the curve passes through the marked point
    if drawn:
        curve = np.interp(np.log(temperature), np.log(line["x"]), line["y"])
        assert curve == pytest.approx(rate, rel=1e-3, abs=0.0)


def test_a_rate_that_underflows_is_not_drawn(demo) -> None:
    result = demo.run(process="ionization", temperature=0.1)
    line, marker = result["figure"][1]["data"]
    assert result["numbers"]["Rate coefficient (m³/s)"] == 0.0
    assert list(marker["y"]) == []
    assert min(line["x"]) > 0.1
