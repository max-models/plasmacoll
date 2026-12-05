"""The ``landau_score`` kernel without Pyccel: the Pyccel source run as Python.

Identical results, slow: use it only on small cases and for checks.
"""

from plasmacoll.kernels.landau_score.landau_score_pyccel import landau_score

__all__ = ["landau_score"]
