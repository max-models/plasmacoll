"""The ``dsmc_collide_intra`` kernel without Pyccel: the Pyccel source run as Python.

The random numbers are drawn outside the kernel, so this version is the Pyccel one
interpreted: identical results, slow (use it only on small cases and for checks).
"""

from plasmacoll.kernels.dsmc_collide_intra.dsmc_collide_intra_pyccel import (
    dsmc_collide_intra,
)

__all__ = ["dsmc_collide_intra"]
