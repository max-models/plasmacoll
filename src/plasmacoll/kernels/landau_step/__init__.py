"""The landau_step kernel: the implicit Landau step of every cell, solver loop included.

C++ and NumPy versions with the same arguments (no CUDA version: on the GPU
`plasmacoll.landau` iterates with array operations and the kernels of the pair sums, as the
NumPy version does). `plasmacoll.landau` calls it.
"""

from plasmacoll.kernels import KERNEL_PACKAGE

# no Pyccel version: without a C++ compiler the array operations of the NumPy one run
kernel = KERNEL_PACKAGE.from_folder(
    __name__, host_suffix="_numpy", compile_host=None, missing_cuda="fallback"
)
