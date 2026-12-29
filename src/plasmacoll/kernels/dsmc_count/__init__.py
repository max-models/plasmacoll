"""The dsmc_count kernel: the number of no-time-counter candidate pairs of every cell.

C++, Pyccel, NumPy and CUDA versions with the same arguments. ``kernel(...)`` runs the
CUDA version when the arrays are CuPy arrays, and otherwise the C++ version, or the next
one if there is no C++ compiler; one CUDA thread per cell. `plasmacoll.dsmc` calls it.
"""

from plasmacoll.kernels import KERNEL_PACKAGE, RANDOM_HEADERS

kernel = KERNEL_PACKAGE.from_folder(__name__, include_dirs=RANDOM_HEADERS)
