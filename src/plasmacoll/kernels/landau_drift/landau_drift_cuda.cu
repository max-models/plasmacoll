// The CUDA version (GPU) of the landau_drift kernel; landau_drift_pyccel.py next to
// this file is the Pyccel version (CPU), with the same arguments. One thread per
// marker of species a sums the softened Landau tensor over the markers of b in its cell.
#include "cunumpy/array_view.cuh"

extern "C" __global__
void landau_drift(
    Array1D<long long> keys_a,
    Array1D<long long> start_b,
    Array2D<double> velocities_a,
    Array2D<double> velocities_b,
    Array1D<double> weights_b,
    Array2D<double> score_a,
    Array2D<double> score_b,
    Array1D<double> softening2,
    Array2D<double> drift
) {
    const long long p = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (p >= keys_a.shape[0]) return;
    const long long cell = keys_a(p);
    const double delta2 = softening2(cell);
    const double vx = velocities_a(0, p), vy = velocities_a(1, p), vz = velocities_a(2, p);
    const double gx = score_a(0, p), gy = score_a(1, p), gz = score_a(2, p);
    double dx = 0.0, dy = 0.0, dz = 0.0;
    for (long long q = start_b(cell); q < start_b(cell + 1); ++q) {
        const double ux = vx - velocities_b(0, q);
        const double uy = vy - velocities_b(1, q);
        const double uz = vz - velocities_b(2, q);
        const double u2 = ux * ux + uy * uy + uz * uz;
        if (u2 > 0.0) {
            const double ex = gx - score_b(0, q);
            const double ey = gy - score_b(1, q);
            const double ez = gz - score_b(2, q);
            const double proj = ux * ex + uy * ey + uz * ez;
            const double soft = u2 + delta2;
            const double scale = weights_b(q) / (soft * sqrt(soft));
            dx += scale * (u2 * ex - proj * ux);
            dy += scale * (u2 * ey - proj * uy);
            dz += scale * (u2 * ez - proj * uz);
        }
    }
    drift(0, p) = dx;
    drift(1, p) = dy;
    drift(2, p) = dz;
}
