"""The ``landau_drift`` kernel without Pyccel: the Pyccel source run as Python.

Identical results, slow: use it only on small cases and for checks.
"""

from plasmacoll.kernels.landau_drift.landau_drift_pyccel import landau_drift

__all__ = ["landau_drift"]
