// The gradient of the discrete entropy of every marker, each pair of a cell once.
//
// The C++ version (CPU); landau_score_pairs_pyccel.py next to this file has the same arguments and
// documents them. See fast_math.hpp for the vectorised sums.

#include "plasmacoll/kernels/fast_math.hpp"

#include <cstdint>
#include <vector>

#include "plasmacoll/kernels/marker_rows.hpp"

extern "C" void landau_score_pairs(
    int64_t* cell_start, const int64_t* cell_start_shape,
    double* velocities, const int64_t* velocities_shape,
    double* weights, const int64_t*,
    double* inv_two_eps2, const int64_t*,
    double* density, const int64_t*,
    double* score, const int64_t* score_shape) {
    const plasmacoll::Rows<double> v(velocities, velocities_shape), g(score, score_shape);
#pragma omp parallel
    {
        std::vector<double> buffer;
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < cell_start_shape[0] - 1; ++c) {
            const int64_t first = cell_start[c], last = cell_start[c + 1], count = last - first;
            const double a = inv_two_eps2[c];
            buffer.resize(static_cast<size_t>(3 * count));
            // the terms of a marker with those after it; a term is odd in u = v_p - v_q
            double* const tx = buffer.data();
            double* const ty = tx + count;
            double* const tz = ty + count;
            for (int64_t p = first; p < last; ++p) g.x[p] = g.y[p] = g.z[p] = 0.0;
            for (int64_t p = first; p < last; ++p) {
                const double vx = v.x[p], vy = v.y[p], vz = v.z[p];
                const double inv_fp = 1.0 / density[p], wp = weights[p];
#pragma omp simd
                for (int64_t q = p + 1; q < last; ++q) {
                    const double ux = vx - v.x[q], uy = vy - v.y[q], uz = vz - v.z[q];
                    const double factor = -2.0 * a *
                                          plasmacoll::exp_negative(-a * (ux * ux + uy * uy + uz * uz)) *
                                          (inv_fp + 1.0 / density[q]);
                    tx[q - first] = factor * ux;
                    ty[q - first] = factor * uy;
                    tz[q - first] = factor * uz;
                }
                double gx = 0.0, gy = 0.0, gz = 0.0;
#pragma omp simd reduction(+ : gx, gy, gz)
                for (int64_t q = p + 1; q < last; ++q) {
                    const double wq = weights[q];
                    const double x = tx[q - first], y = ty[q - first], z = tz[q - first];
                    gx += wq * x;
                    gy += wq * y;
                    gz += wq * z;
                    g.x[q] -= wp * x;
                    g.y[q] -= wp * y;
                    g.z[q] -= wp * z;
                }
                g.x[p] += gx;
                g.y[p] += gy;
                g.z[p] += gz;
            }
        }
    }
}
