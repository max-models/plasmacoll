"""The ``landau_drift_pairs`` kernel without Pyccel: the Pyccel source run as Python.

Identical results, slow: use it only on small cases and for checks.
"""

from plasmacoll.kernels.landau_drift_pairs.landau_drift_pairs_pyccel import (
    landau_drift_pairs,
)

__all__ = ["landau_drift_pairs"]
