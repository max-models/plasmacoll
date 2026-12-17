"""The ``landau_score_pairs`` kernel without Pyccel: the Pyccel source run as Python.

Identical results, slow: use it only on small cases and for checks.
"""

from plasmacoll.kernels.landau_score_pairs.landau_score_pairs_pyccel import (
    landau_score_pairs,
)

__all__ = ["landau_score_pairs"]
