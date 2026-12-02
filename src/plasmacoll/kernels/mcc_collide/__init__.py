"""The mcc_collide kernel of the Monte Carlo collisions with neutral backgrounds.

Pyccel, NumPy and CUDA versions. The CUDA version takes one more argument at the end
(``alive``, one byte per marker or an empty array for all) and counts the products
in ``counts[num_processes + 2]``, see ``mcc_collide_cuda.cu``.
`plasmacoll.mcc` calls it for the common case, see
`plasmacoll.mcc.MonteCarloCollisions.kernel_plan`.
"""

from plasmacoll.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
