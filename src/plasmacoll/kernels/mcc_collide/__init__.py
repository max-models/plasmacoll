"""The mcc_collide kernel of the Monte Carlo collisions with neutral backgrounds.

C++, NumPy and CUDA versions; without a C++ compiler the NumPy one runs. The CUDA version
takes one more argument at the end (``alive``, one byte per marker or an empty array for
all), see ``mcc_collide_cuda.cu``. `plasmacoll.mcc` calls it for the common case, see
`plasmacoll.mcc.MonteCarloCollisions.kernel_plan`.
"""

from plasmacoll.kernels import KERNEL_PACKAGE, RANDOM_HEADERS

# no Pyccel version: without a C++ compiler the NumPy one runs
kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    include_dirs=RANDOM_HEADERS,
)
