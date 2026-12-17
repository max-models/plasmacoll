"""The ``landau_density_pairs`` kernel without Pyccel: the Pyccel source run as Python.

Identical results, slow: use it only on small cases and for checks.
"""

from plasmacoll.kernels.landau_density_pairs.landau_density_pairs_pyccel import (
    landau_density_pairs,
)

__all__ = ["landau_density_pairs"]
