// The Landau-tensor sum of every marker over the markers of its cell.
//
// The C++ version (CPU); landau_drift_pyccel.py next to this file has the same arguments and
// documents them. See fast_math.hpp for the vectorised sums.

#include "plasmacoll/kernels/fast_math.hpp"

#include <cstdint>

#include "plasmacoll/kernels/marker_rows.hpp"

extern "C" void landau_drift(
    int64_t* keys_a, const int64_t* keys_a_shape,
    int64_t* start_b, const int64_t*,
    double* velocities_a, const int64_t* velocities_a_shape,
    double* velocities_b, const int64_t* velocities_b_shape,
    double* weights_b, const int64_t*,
    double* score_a, const int64_t* score_a_shape,
    double* score_b, const int64_t* score_b_shape,
    double* softening2, const int64_t*,
    double* drift, const int64_t* drift_shape) {
    using Vectors = plasmacoll::Rows<double>;
    const Vectors va(velocities_a, velocities_a_shape), vb(velocities_b, velocities_b_shape);
    const Vectors ga(score_a, score_a_shape), gb(score_b, score_b_shape);
    const Vectors d(drift, drift_shape);
#pragma omp parallel for schedule(dynamic, 64)
    for (int64_t p = 0; p < keys_a_shape[0]; ++p) {
        const int64_t c = keys_a[p], last = start_b[c + 1];
        const double delta2 = softening2[c];
        const double vx = va.x[p], vy = va.y[p], vz = va.z[p];
        const double gx = ga.x[p], gy = ga.y[p], gz = ga.z[p];
        double dx = 0.0, dy = 0.0, dz = 0.0;
#pragma omp simd reduction(+ : dx, dy, dz)
        for (int64_t q = start_b[c]; q < last; ++q) {
            const double ux = vx - vb.x[q], uy = vy - vb.y[q], uz = vz - vb.z[q];
            const double u2 = ux * ux + uy * uy + uz * uz;
            const double ex = gx - gb.x[q], ey = gy - gb.y[q], ez = gz - gb.z[q];
            const double proj = ux * ex + uy * ey + uz * ez;
            // a pair at zero relative velocity adds nothing (1: any number with a root)
            const double soft = u2 > 0.0 ? u2 + delta2 : 1.0;
            const double root = plasmacoll::inverse_root(soft);
            const double scale = u2 > 0.0 ? weights_b[q] * root * root * root : 0.0;
            dx += scale * (u2 * ex - proj * ux);
            dy += scale * (u2 * ey - proj * uy);
            dz += scale * (u2 * ez - proj * uz);
        }
        d.x[p] = dx;
        d.y[p] = dy;
        d.z[p] = dz;
    }
}
