// The CUDA version (GPU) of the landau_score kernel; landau_score_pyccel.py next to
// this file is the Pyccel version (CPU), with the same arguments. One thread per
// marker sums over the markers of its cell.
#include "cunumpy/array_view.cuh"

extern "C" __global__
void landau_score(
    Array1D<long long> keys,
    Array1D<long long> cell_start,
    Array2D<double> velocities,
    Array1D<double> weights,
    Array1D<double> inv_two_eps2,
    Array1D<double> density,
    Array2D<double> score
) {
    const long long p = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (p >= keys.shape[0]) return;
    const long long cell = keys(p);
    const double a = inv_two_eps2(cell);
    const double vx = velocities(0, p), vy = velocities(1, p), vz = velocities(2, p);
    const double inv_fp = 1.0 / density(p);
    double gx = 0.0, gy = 0.0, gz = 0.0;
    for (long long q = cell_start(cell); q < cell_start(cell + 1); ++q) {
        const double ux = vx - velocities(0, q);
        const double uy = vy - velocities(1, q);
        const double uz = vz - velocities(2, q);
        const double factor = -2.0 * a * weights(q)
            * exp(-a * (ux * ux + uy * uy + uz * uz)) * (inv_fp + 1.0 / density(q));
        gx += factor * ux;
        gy += factor * uy;
        gz += factor * uz;
    }
    score(0, p) = gx;
    score(1, p) = gy;
    score(2, p) = gz;
}
