"""The landau_step kernel: the implicit Landau step of every cell, solved cell by cell.

A C++ version, in which the threads share the cells, and a NumPy version, which runs the
array operations of `plasmacoll.landau` over all cells at once. No CUDA version: on the GPU
`plasmacoll.landau` runs those array operations with the CUDA kernels of the pair sums.
"""

from plasmacoll.kernels import KERNEL_PACKAGE

# no Pyccel version: without a C++ compiler the NumPy one runs
kernel = KERNEL_PACKAGE.from_folder(
    __name__, host_suffix="_numpy", compile_host=None, missing_cuda="fallback"
)
