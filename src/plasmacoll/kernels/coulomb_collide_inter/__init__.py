"""The coulomb_collide_inter kernel of the binary Coulomb collisions.

C++, Pyccel, NumPy and CUDA versions with the same arguments. ``kernel(...)`` runs the
CUDA version when the arrays are CuPy arrays, and otherwise the C++ version, or the next
one if there is no C++ compiler; one CUDA thread per cell (the first array is the
per-cell coefficient). `plasmacoll.coulomb` calls it.
"""

from plasmacoll.kernels import KERNEL_PACKAGE, RANDOM_HEADERS

kernel = KERNEL_PACKAGE.from_folder(__name__, include_dirs=RANDOM_HEADERS)
