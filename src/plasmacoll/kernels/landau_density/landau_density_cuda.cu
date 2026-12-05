// The CUDA version (GPU) of the landau_density kernel; landau_density_pyccel.py next
// to this file is the Pyccel version (CPU), with the same arguments. One thread per
// marker sums the Gaussians of the markers of its cell.
#include "cunumpy/array_view.cuh"

extern "C" __global__
void landau_density(
    Array1D<long long> keys,
    Array1D<long long> cell_start,
    Array2D<double> velocities,
    Array1D<double> weights,
    Array1D<double> inv_two_eps2,
    Array1D<double> density
) {
    const long long p = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (p >= keys.shape[0]) return;
    const long long cell = keys(p);
    const double a = inv_two_eps2(cell);
    const double vx = velocities(0, p), vy = velocities(1, p), vz = velocities(2, p);
    double total = 0.0;
    for (long long q = cell_start(cell); q < cell_start(cell + 1); ++q) {
        const double ux = vx - velocities(0, q);
        const double uy = vy - velocities(1, q);
        const double uz = vz - velocities(2, q);
        total += weights(q) * exp(-a * (ux * ux + uy * uy + uz * uz));
    }
    density(p) = total;
}
