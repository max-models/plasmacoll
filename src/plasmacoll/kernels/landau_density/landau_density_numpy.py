"""The ``landau_density`` kernel without Pyccel: the Pyccel source run as Python.

Identical results, slow: use it only on small cases and for checks.
"""

from plasmacoll.kernels.landau_density.landau_density_pyccel import landau_density

__all__ = ["landau_density"]
