"""The ``dsmc_count`` kernel without Pyccel: the Pyccel source run as Python.

The random numbers are drawn outside the kernel, so this version is the Pyccel one
interpreted: identical results, slow (use it only on small cases and for checks).
"""

from plasmacoll.kernels.dsmc_count.dsmc_count_pyccel import dsmc_count

__all__ = ["dsmc_count"]
