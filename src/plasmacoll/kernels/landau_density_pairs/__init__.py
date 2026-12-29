"""The landau_density_pairs kernel: the Gaussian sums of `landau_density`, each pair once.

C++, Pyccel and NumPy versions, no CUDA version: the threads share the cells, and each pair
of a cell adds its term to both markers. `plasmacoll.landau` calls it on the CPU when
there are enough cells for the threads, and `landau_density` otherwise.
"""

from plasmacoll.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, missing_cuda="fallback")
