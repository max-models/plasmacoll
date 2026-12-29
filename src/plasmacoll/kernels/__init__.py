"""plasmacoll's compiled kernels, one folder per kernel.

Every kernel ``<name>`` lives in its own folder, with versions that take the same arguments::

    plasmacoll/kernels/<name>/__init__.py        kernel = KERNEL_PACKAGE.from_folder(__name__)
    plasmacoll/kernels/<name>/<name>_cpp.cpp     CPU, compiled with a C++ compiler on first use
    plasmacoll/kernels/<name>/<name>_pyccel.py   CPU, compiled with Pyccel on first use
    plasmacoll/kernels/<name>/<name>_numpy.py    CPU, when nothing can be compiled
    plasmacoll/kernels/<name>/<name>_cuda.cu     GPU, compiled with NVRTC

Every kernel has a C++ version, which runs first; the older ones keep their Pyccel version
for installs without a C++ compiler. Code that C++ versions share is in ``kernels/*.hpp``.
``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays and the compiled
host version otherwise (see `cunumpy.kernels.KernelPackage`). The builds are
kept under ``PLASMACOLL_KERNEL_CACHE`` (default ``~/.cache/plasmacoll/kernels``;
``PLASMACOLL_OPENMP=0`` builds serial). Importing a kernel needs neither a compiler nor CuPy.

The kernels that need random numbers draw them where they are used, as a function of a
``seed`` argument (one per call, `plasmacoll.mcc.draw_seed`), the cell or marker, and a
counter: all versions draw the same ones, whatever the number of threads (``draws.cuh``,
``philox_pyccel.py``).

The kernels include those of the binary Coulomb collisions (`plasmacoll.coulomb`):
``coulomb_collide_intra`` and ``coulomb_collide_inter``, with the pair scattering of
their CUDA versions in ``coulomb_pair.cuh``; those of the Landau collisions
(`plasmacoll.landau`): ``landau_density``, ``landau_score`` and ``landau_drift``, and
their pair forms ``landau_density_pairs``, ``landau_score_pairs`` and
``landau_drift_pairs`` (CPU only), and ``landau_step``, the whole implicit step of a cell (C++;
its NumPy version is the array operations of `plasmacoll.landau`). ``cell_extremes`` and
``react_collide`` are those of the reactions (`plasmacoll.reactions`; the reactions of a cell
are in ``react_cell.cuh``, shared by C++ and CUDA). ``cell_sums`` sums the weights and velocity moments of
the cells for both.
"""

import cunumpy as xp

#: The build cache and launch options of plasmacoll's kernels.
KERNEL_PACKAGE = xp.kernels.KernelPackage("plasmacoll")

#: Where a C++ version that draws random numbers finds its headers: plasmacoll's and
#: ``cunumpy/random.cuh``.
RANDOM_HEADERS = (*xp.kernels.source_roots("plasmacoll"), xp.cuda.cuda_include_dir())
