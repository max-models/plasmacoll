"""The mcc_collide kernel of the Monte Carlo collisions with neutral backgrounds.

C++, NumPy and CUDA versions; without a C++ compiler the NumPy one runs. The CUDA version
takes four more arguments at the end (``alive``, one byte per marker or an empty array for
all, ``product_mass_at``, for the energy of the products, and ``speed_limit`` and
``largest_square``, to look at every marker instead of a list of candidates), see
``mcc_collide_cuda.cu``. `plasmacoll.mcc` calls it unless
`plasmacoll.mcc.MonteCarloCollisions.kernel_plan` is None.
"""

from plasmacoll.kernels import KERNEL_PACKAGE, RANDOM_HEADERS

# no Pyccel version: without a C++ compiler the NumPy one runs
kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    include_dirs=RANDOM_HEADERS,
)
