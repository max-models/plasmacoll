// The CUDA version (GPU) of the dsmc_count kernel; dsmc_count_pyccel.py next to
// this file is the Pyccel version (CPU), with the same arguments. One thread per
// cell: the exact bound of sigma g, the largest weight and the number of
// no-time-counter candidates.
// A template over the element types Real of the velocities and Weight of the weights
// (float or double, the markers' precision, deduced by cunumpy's CudaKernelTemplate);
// the arithmetic is in double for both.
#include "cunumpy/array_view.cuh"
#include "plasmacoll/kernels/dsmc_pair.cuh"

template <typename Real>
__device__ __forceinline__ double dsmc_largest_deviation(
    Array2D<Real> velocities, long long start, long long count, double mx,
    double my, double mz) {
    double largest = 0.0;
    for (long long i = start; i < start + count; ++i) {
        const double dx = velocities(0, i) - mx;
        const double dy = velocities(1, i) - my;
        const double dz = velocities(2, i) - mz;
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > largest) largest = d2;
    }
    return largest;
}

template <typename Weight>
__device__ __forceinline__ double dsmc_largest_weight(Array1D<Weight> weights,
                                                      long long start,
                                                      long long count) {
    double largest = 0.0;
    for (long long i = start; i < start + count; ++i) {
        if (weights(i) > largest) largest = weights(i);
    }
    return largest;
}

template <typename Real, typename Weight>
__global__
void dsmc_count(
    Array1D<long long> start_a,
    Array1D<long long> start_b,
    Array2D<Real> velocities_a,
    Array2D<Real> velocities_b,
    Array1D<Weight> weights_a,
    Array1D<Weight> weights_b,
    Array1D<double> scale,
    long long seed,
    Array1D<double> sigma_g_max,
    Array1D<double> weight_max,
    Array1D<long long> candidates,
    double sigma_coef,
    double exponent,
    long long same
) {
    const long long cell = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (cell >= scale.shape[0]) return;
    const long long first_a = start_a(cell), count_a = start_a(cell + 1) - first_a;
    const long long first_b = start_b(cell);
    const long long count_b = same == 1 ? 0 : start_b(cell + 1) - first_b;
    const double pairs = same == 1 ? 0.5 * (double)count_a * (double)(count_a - 1)
                                   : (double)count_a * (double)count_b;
    sigma_g_max(cell) = 0.0;
    weight_max(cell) = 0.0;
    candidates(cell) = 0;
    if (pairs <= 0.0) return;
    const double total = (double)(count_a + count_b);
    double mx = 0.0, my = 0.0, mz = 0.0;
    for (long long i = first_a; i < first_a + count_a; ++i) {
        mx += velocities_a(0, i);
        my += velocities_a(1, i);
        mz += velocities_a(2, i);
    }
    for (long long i = first_b; i < first_b + count_b; ++i) {
        mx += velocities_b(0, i);
        my += velocities_b(1, i);
        mz += velocities_b(2, i);
    }
    mx /= total;
    my /= total;
    mz /= total;
    const double largest = fmax(
        dsmc_largest_deviation(velocities_a, first_a, count_a, mx, my, mz),
        dsmc_largest_deviation(velocities_b, first_b, count_b, mx, my, mz));
    const double bound = 2.0 * sqrt(largest);
    if (bound <= 0.0) return;
    sigma_g_max(cell) = sigma_coef * pow(bound, exponent);
    const double weight = fmax(dsmc_largest_weight(weights_a, first_a, count_a),
                               dsmc_largest_weight(weights_b, first_b, count_b));
    weight_max(cell) = weight;
    const double expected = pairs * sigma_g_max(cell) * weight * scale(cell);
    long long number = (long long)expected;
    const double rounding = first_uniform(make_draws(seed, cell).bits(0, ROUNDING));
    if (rounding < expected - (double)number) number += 1;
    candidates(cell) = number;
}
