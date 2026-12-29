"""The cell_extremes kernel: the mean velocity of a cell, and its farthest and heaviest marker.

C++, NumPy and CUDA versions with the same arguments. `plasmacoll.reactions` calls it.
"""

from plasmacoll.kernels import KERNEL_PACKAGE

# no Pyccel version: without a C++ compiler the NumPy one runs
kernel = KERNEL_PACKAGE.from_folder(__name__, host_suffix="_numpy", compile_host=None)
