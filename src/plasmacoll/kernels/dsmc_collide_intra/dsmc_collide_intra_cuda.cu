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
    Array1D<long long> offsets,
    Array1D<long long> cell_start,
    Array2D<Real> velocities,
    Array1D<Weight> weights,
    Array1D<double> sigma_g_max,
    Array1D<double> weight_max,
    Array2D<double> uniforms,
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
    long long done = 0;
    for (long long k = offsets(cell); k < offsets(cell + 1); ++k) {
        long long first = (long long)(uniforms(0, k) * (double)count);
        if (first >= count) first = count - 1;
        long long second = (long long)(uniforms(1, k) * (double)(count - 1));
        if (second >= count - 1) second = count - 2;
        if (second >= first) second += 1;
        const long long ia = start + first, ib = start + second;
        const double sigma_g =
            dsmc_sigma_g(velocities, ia, velocities, ib, sigma_coef, exponent);
        if (sigma_g > sigma_g_max(cell)) sigma_g_max(cell) = sigma_g;
        const double wa = weights(ia), wb = weights(ib);
        const double heavy = fmax(wa, wb);
        if (uniforms(2, k) * sigma_g_max(cell) * weight_max(cell) < sigma_g * heavy) {
            const double accept = uniforms(5, k) * heavy;
            dsmc_scatter(velocities, ia, velocities, ib, mass, mass, alpha,
                         uniforms(3, k), uniforms(4, k), accept < wb, accept < wa);
            done += 1;
        }
    }
    collisions(cell) = done;
}
