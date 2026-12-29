"""The cell_sums kernel: the weight and the velocity moments of every cell.

C++ and NumPy versions with the same arguments (no CUDA version; on the GPU
`plasmacoll.coulomb.CellMarkers` sums with array operations). `plasmacoll.coulomb` calls it.
"""

from plasmacoll.kernels import KERNEL_PACKAGE

# no Pyccel version: without a C++ compiler the NumPy one runs
kernel = KERNEL_PACKAGE.from_folder(
    __name__, host_suffix="_numpy", compile_host=None, missing_cuda="fallback"
)
