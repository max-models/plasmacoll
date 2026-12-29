"""The react_collide kernel: the reactions of the markers of two species, per cell.

C++, NumPy and CUDA versions with the same arguments; the first and the last share
``react_cell.cuh``. One CUDA thread per cell. `plasmacoll.reactions` calls it.
"""

from plasmacoll.kernels import KERNEL_PACKAGE, RANDOM_HEADERS

# no Pyccel version: without a C++ compiler the NumPy one runs
kernel = KERNEL_PACKAGE.from_folder(
    __name__, host_suffix="_numpy", compile_host=None, include_dirs=RANDOM_HEADERS
)
