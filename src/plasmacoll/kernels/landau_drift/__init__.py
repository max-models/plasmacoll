"""The landau_drift kernel: the Landau-tensor sum of every marker over the markers of its cell.

C++, Pyccel, NumPy and CUDA versions with the same arguments: one CUDA thread per marker
(the first array, the cell of every marker, sets the thread count). `plasmacoll.landau`
calls it.
"""

from plasmacoll.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
