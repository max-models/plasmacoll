"""The ``dsmc_collide_inter`` kernel without Pyccel: the Pyccel source run as Python.

This version is the Pyccel one interpreted: identical results, slow (use it only on small cases and for checks).
"""

from plasmacoll.kernels.dsmc_collide_inter.dsmc_collide_inter_pyccel import (
    dsmc_collide_inter,
)

__all__ = ["dsmc_collide_inter"]
