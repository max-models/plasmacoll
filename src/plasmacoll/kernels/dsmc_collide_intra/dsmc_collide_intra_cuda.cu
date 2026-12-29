// The CUDA version (GPU) of the dsmc_collide_intra kernel;
// dsmc_collide_intra_pyccel.py next to this file is the Pyccel version (CPU),
// with the same arguments. One thread per cell: the cell's no-time-counter
// candidates, one after the other.
// A template over the element types Real of the velocities and Weight of the weights
// (float or double, the markers' precision, deduced by cunumpy's CudaKernelTemplate);
// the arithmetic is in double for both.
#include "cunumpy/array_view.cuh"
#include "plasmacoll/kernels/dsmc_pair.cuh"

template <typename Real, typename Weight>
__global__
void dsmc_collide_intra(
    Array1D<long long> candidates,
    Array1D<long long> cell_start,
    Array2D<Real> velocities,
    Array1D<Weight> weights,
    Array1D<double> sigma_g_max,
    Array1D<double> weight_max,
    long long seed,
    Array1D<long long> collisions,
    double mass,
    double sigma_coef,
    double exponent,
    double alpha
) {
    const long long cell = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (cell >= collisions.shape[0]) return;
    const long long start = cell_start(cell);
    const long long count = cell_start(cell + 1) - start;
    const CellDraws draws = make_draws(seed, cell);
    long long done = 0;
    for (long long k = 0; k < candidates(cell); ++k) {
        const cunumpy_u32x4 bits = draws.bits(k, CANDIDATE);
        const long long first = pick(bits.v[0], count);
        long long second = pick(bits.v[1], count - 1);
        if (second >= first) second += 1;
        const long long ia = start + first, ib = start + second;
        const double sigma_g =
            dsmc_sigma_g(velocities, ia, velocities, ib, sigma_coef, exponent);
        if (sigma_g > sigma_g_max(cell)) sigma_g_max(cell) = sigma_g;
        const double wa = weights(ia), wb = weights(ib);
        const double heavy = fmax(wa, wb);
        if (second_uniform(bits) * sigma_g_max(cell) * weight_max(cell) < sigma_g * heavy) {
            const cunumpy_u32x4 angle = draws.bits(k, ANGLE);
            const double accept =
                wa != wb ? first_uniform(draws.bits(k, HEAVIER)) * heavy : 0.0;
            dsmc_scatter(velocities, ia, velocities, ib, mass, mass, alpha,
                         first_uniform(angle), second_uniform(angle), accept < wb, accept < wa);
            done += 1;
        }
    }
    collisions(cell) = done;
}
