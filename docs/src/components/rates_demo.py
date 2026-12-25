"""The second live demo of the docs: cross sections and rate coefficients of e + H2.

It runs in the browser (Pyodide). The cross sections are the published fits the
package ships, as in ``plasmacoll_demo.py``: the elastic momentum transfer of Park
et al. (2022) and the electronic excitation and ionization of Janev, Reiter and
Samm (2003), all from H2(v=0). `plasmacoll.rates.rate_coefficient` averages them
over a Maxwellian; ``run`` takes the values of the controls and returns the two
figures, the rate at the slider's temperature and the threshold.
"""

import functools

import cunumpy as xp
import numpy as np

from plasmacoll.constants import ELECTRON_MASS
from plasmacoll.hydrogen_elastic import ELASTIC_FITS
from plasmacoll.janev import JANEV_FITS
from plasmacoll.rates import rate_coefficient

#: The choices of the control and the key of their fit in `JANEV_FITS`
#: (None: the elastic momentum transfer of `ELASTIC_FITS`).
PROCESSES = {
    "ionization": "e_h2_ionization",
    "excitation b 3Σu": "e_h2_triplet_b",
    "excitation B 1Σu": "e_h2_singlet_B",
    "excitation C 1Πu": "e_h2_singlet_C",
    "elastic (momentum transfer)": None,
}
#: The electron temperatures of the curve in eV.
TEMPERATURES = np.geomspace(0.1, 100.0, 61)
#: Rate coefficients below this (m^3/s) are not drawn: no reaction on any time scale.
SMALLEST_RATE = 1.0e-30


@functools.cache
def cross_section(process):
    """Return the tabulated cross section of a choice of `PROCESSES`, up to 10 keV."""
    key = PROCESSES[process]
    if key is None:
        return ELASTIC_FITS["H2"].cross_section()
    return JANEV_FITS[key].cross_section()


@functools.cache
def curve(process):
    """Return the Maxwellian rate coefficients (m^3/s) at `TEMPERATURES`."""
    return rate_coefficient(cross_section(process), TEMPERATURES, ELECTRON_MASS)


def _log_axes(x_title, y_title, x_range):
    """A Plotly layout with two logarithmic axes; ``x_range`` in data units."""
    return {
        "xaxis": {
            "title": {"text": x_title},
            "type": "log",
            "range": [float(np.log10(value)) for value in x_range],
        },
        "yaxis": {
            "title": {"text": y_title},
            "type": "log",
            "exponentformat": "power",
        },
        "showlegend": False,
    }


def run(process="ionization", temperature=10.0):
    """Average the cross section of an e + H2 process over a Maxwellian.

    Args:
        process: A key of `PROCESSES`.
        temperature: The electron temperature in eV.

    Returns:
        The Plotly figures of the cross section against energy and of the rate
        coefficient against temperature (``figure``), and the rate coefficient at
        ``temperature`` with the threshold (``numbers``).
    """
    table = cross_section(process)
    energy, sigma = xp.to_numpy(table.energy), xp.to_numpy(table.sigma)
    positive = (energy > 0.0) & (sigma > 0.0)
    rates = curve(process)
    drawn = rates > SMALLEST_RATE
    rate = float(rate_coefficient(table, temperature, ELECTRON_MASS))
    marker = [temperature] if rate > SMALLEST_RATE else []

    sigma_figure = {
        "data": [{"x": energy[positive], "y": sigma[positive], "mode": "lines"}],
        "layout": _log_axes("electron energy (eV)", "σ (m²)", (0.1, 1.0e4)),
    }
    # six decades below the maximum: the rise from zero at a threshold would set the axis
    top = float(np.log10(sigma.max()))
    sigma_figure["layout"]["yaxis"]["range"] = [top - 6.0, top + 0.3]
    if PROCESSES[process] is None:
        fit = ELASTIC_FITS["H2"]
        sigma_figure["layout"]["shapes"] = [
            {
                "type": "line",
                "x0": bound,
                "x1": bound,
                "yref": "paper",
                "y0": 0,
                "y1": 1,
                "line": {"dash": "dot", "width": 1, "color": "gray"},
            }
            for bound in (fit.valid_from, fit.valid_to)
        ]
    rate_figure = {
        "data": [
            {"x": TEMPERATURES[drawn], "y": rates[drawn], "mode": "lines"},
            {
                "x": marker,
                "y": [rate] * len(marker),
                "mode": "markers",
                "marker": {"size": 10},
            },
        ],
        "layout": _log_axes(
            "electron temperature (eV)",
            "rate coefficient (m³/s)",
            (TEMPERATURES[0], TEMPERATURES[-1]),
        ),
    }
    return {
        "figure": [sigma_figure, rate_figure],
        "numbers": {
            "Rate coefficient (m³/s)": rate,
            "Threshold (eV)": float(table.threshold),
        },
    }
