// The CUDA version (GPU) of the coulomb_collide_inter kernel;
// coulomb_collide_inter_pyccel.py next to this file is the Pyccel version (CPU),
// with the same arguments. One thread per cell: the markers of both species in
// the cell are shuffled, and each marker of the species with more markers there
// collides with one of the other, whose markers are reused in turn.
// A template over the element types Real of the velocities and Weight of the weights
// (float or double, the markers' precision, deduced by cunumpy's CudaKernelTemplate); the arithmetic is
// in double for both.
#include "cunumpy/array_view.cuh"
#include "plasmacoll/kernels/coulomb_pair.cuh"

template <typename Real, typename Weight>
__global__
void coulomb_collide_inter(
    Array1D<double> coef,
    Array1D<long long> start_a,
    Array1D<long long> start_b,
    Array2D<Real> velocities_a,
    Array2D<Real> velocities_b,
    Array1D<Weight> weights_a,
    Array1D<Weight> weights_b,
    Array1D<long long> order_a,
    Array1D<long long> order_b,
    long long seed,
    double mass_a,
    double mass_b,
    long long method
) {
    const long long cell = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (cell >= coef.shape[0]) return;
    const long long first_a = start_a(cell), count_a = start_a(cell + 1) - first_a;
    const long long first_b = start_b(cell), count_b = start_b(cell + 1) - first_b;
    const CellDraws draws = make_draws(seed, cell);
    coulomb_shuffle(order_a, draws, SHUFFLE_A, first_a, count_a);
    coulomb_shuffle(order_b, draws, SHUFFLE_B, first_b, count_b);
    if (count_a == 0 || count_b == 0 || coef(cell) <= 0.0) return;
    const long long pairs = count_a > count_b ? count_a : count_b;
    double paired = 0.0;
    for (long long k = 0; k < pairs; ++k) {
        paired += fmin((double)weights_a(order_a(first_a + k % count_a)),
                       (double)weights_b(order_b(first_b + k % count_b)));
    }
    if (paired <= 0.0) return;
    const double scale = coef(cell) / paired;
    for (long long k = 0; k < pairs; ++k) {
        const long long ia = order_a(first_a + k % count_a);
        const long long ib = order_b(first_b + k % count_b);
        coulomb_scatter_pair(velocities_a, ia, (double)weights_a(ia), velocities_b, ib,
                             (double)weights_b(ib), mass_a, mass_b, scale, method, draws, k);
    }
}
