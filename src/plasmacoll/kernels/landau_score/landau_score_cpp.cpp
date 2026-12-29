// The gradient of the discrete entropy of every marker, per cell.
//
// The C++ version (CPU); landau_score_pyccel.py next to this file has the same arguments and
// documents them. See fast_math.hpp for the vectorised sums.

#include "plasmacoll/kernels/fast_math.hpp"

#include <cstdint>

#include "plasmacoll/kernels/marker_rows.hpp"

extern "C" void landau_score(
    int64_t* keys, const int64_t* keys_shape,
    int64_t* cell_start, const int64_t*,
    double* velocities, const int64_t* velocities_shape,
    double* weights, const int64_t*,
    double* inv_two_eps2, const int64_t*,
    double* density, const int64_t*,
    double* score, const int64_t* score_shape) {
    const plasmacoll::Rows<double> v(velocities, velocities_shape), g(score, score_shape);
#pragma omp parallel for schedule(dynamic, 64)
    for (int64_t p = 0; p < keys_shape[0]; ++p) {
        const int64_t c = keys[p], last = cell_start[c + 1];
        const double a = inv_two_eps2[c], inv_fp = 1.0 / density[p];
        const double vx = v.x[p], vy = v.y[p], vz = v.z[p];
        double gx = 0.0, gy = 0.0, gz = 0.0;
#pragma omp simd reduction(+ : gx, gy, gz)
        for (int64_t q = cell_start[c]; q < last; ++q) {
            const double ux = vx - v.x[q], uy = vy - v.y[q], uz = vz - v.z[q];
            const double factor = -2.0 * a * weights[q] *
                                  plasmacoll::exp_negative(-a * (ux * ux + uy * uy + uz * uz)) *
                                  (inv_fp + 1.0 / density[q]);
            gx += factor * ux;
            gy += factor * uy;
            gz += factor * uz;
        }
        g.x[p] = gx;
        g.y[p] = gy;
        g.z[p] = gz;
    }
}
