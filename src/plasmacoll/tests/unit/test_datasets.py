"""Labelled xarray datasets: `variable` and `stack`."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from plasmacoll.datasets import stack, variable


class _Result:
    def __init__(self, value: float) -> None:
        self.value = value

    def to_dataset(self) -> xr.Dataset:
        return xr.Dataset(
            {
                "density": variable(
                    "x", [self.value, 2.0 * self.value], "density", "m^-3"
                )
            }
        )


def test_a_variable_carries_its_label_and_units() -> None:
    v = variable("x", [1.0, 2.0], "density", "m^-3")
    assert v.dims == ("x",)
    assert v.attrs == {"long_name": "density", "units": "m^-3"}


def test_a_variable_without_units_has_no_units_attribute() -> None:
    assert variable("x", [1.0], "count").attrs == {"long_name": "count"}


def test_a_scan_stacks_along_its_parameter() -> None:
    ds = stack([_Result(1.0), _Result(3.0)], "power", [50.0, 100.0], units="W")
    assert ds.density.dims == ("power", "x")
    assert ds.coords["power"].attrs == {"long_name": "power", "units": "W"}
    assert ds.density.attrs == {"long_name": "density", "units": "m^-3"}
    np.testing.assert_allclose(ds.density.sel(power=100.0), [3.0, 6.0])


def test_a_scan_needs_one_value_per_result() -> None:
    with pytest.raises(ValueError, match="one value per result"):
        stack([_Result(1.0)], "power", [1.0, 2.0])


def test_attributes_and_a_long_name_are_set() -> None:
    ds = stack([_Result(1.0)], "p", [1.0], long_name="pressure", attrs={"case": "a"})
    assert ds.coords["p"].attrs == {"long_name": "pressure"}
    assert ds.attrs == {"case": "a"}
