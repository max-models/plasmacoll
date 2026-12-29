// The Landau-tensor sums of both species of a pair, each pair of markers once.
//
// The C++ version (CPU); landau_drift_pairs_pyccel.py next to this file has the same arguments and
// documents them. See fast_math.hpp for the vectorised sums.

#include "plasmacoll/kernels/fast_math.hpp"

#include <cstdint>
#include <vector>

#include "plasmacoll/kernels/marker_rows.hpp"

namespace {

using Vectors = plasmacoll::Rows<double>;

// The terms Q(u) (g_p - g_q) of marker p of a with the partners begin .. end - 1 of b, odd in
// the pair, to t.
void pair_terms(const Vectors& va, const Vectors& ga, int64_t p, const Vectors& vb,
                const Vectors& gb, int64_t begin, int64_t end, double delta2, const Vectors& t) {
    const double vx = va.x[p], vy = va.y[p], vz = va.z[p];
    const double gx = ga.x[p], gy = ga.y[p], gz = ga.z[p];
#pragma omp simd
    for (int64_t q = begin; q < end; ++q) {
        const double ux = vx - vb.x[q], uy = vy - vb.y[q], uz = vz - vb.z[q];
        const double u2 = ux * ux + uy * uy + uz * uz;
        const double ex = gx - gb.x[q], ey = gy - gb.y[q], ez = gz - gb.z[q];
        const double proj = ux * ex + uy * ey + uz * ez;
        // a pair at zero relative velocity adds nothing (1: any number with a root)
        const double soft = u2 > 0.0 ? u2 + delta2 : 1.0;
        const double root = plasmacoll::inverse_root(soft);
        const double scale = u2 > 0.0 ? root * root * root : 0.0;
        t.x[q - begin] = scale * (u2 * ex - proj * ux);
        t.y[q - begin] = scale * (u2 * ey - proj * uy);
        t.z[q - begin] = scale * (u2 * ez - proj * uz);
    }
}

}  // namespace

extern "C" void landau_drift_pairs(
    int64_t* start_a, const int64_t* start_a_shape,
    int64_t* start_b, const int64_t*,
    double* velocities_a, const int64_t* velocities_a_shape,
    double* velocities_b, const int64_t* velocities_b_shape,
    double* weights_a, const int64_t*,
    double* weights_b, const int64_t*,
    double* score_a, const int64_t* score_a_shape,
    double* score_b, const int64_t* score_b_shape,
    double* softening2, const int64_t*,
    int64_t same,
    double* drift_a, const int64_t* drift_a_shape,
    double* drift_b, const int64_t* drift_b_shape) {
    const Vectors va(velocities_a, velocities_a_shape), vb(velocities_b, velocities_b_shape);
    const Vectors ga(score_a, score_a_shape), gb(score_b, score_b_shape);
    const Vectors da(drift_a, drift_a_shape);
    // the partners' drifts: of the same species when a and b are one
    const Vectors db = same != 0 ? da : Vectors(drift_b, drift_b_shape);
#pragma omp parallel
    {
        std::vector<double> buffer;
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < start_a_shape[0] - 1; ++c) {
            const int64_t first = start_b[c], last = start_b[c + 1], count = last - first;
            const int64_t shape[2] = {3, count};
            buffer.resize(static_cast<size_t>(3 * count));
            const Vectors t(buffer.data(), shape);
            for (int64_t p = start_a[c]; p < start_a[c + 1]; ++p) da.x[p] = da.y[p] = da.z[p] = 0.0;
            for (int64_t q = first; q < last; ++q) db.x[q] = db.y[q] = db.z[q] = 0.0;
            for (int64_t p = start_a[c]; p < start_a[c + 1]; ++p) {
                const double wp = weights_a[p];
                const int64_t start = same != 0 ? p + 1 : first;
                pair_terms(va, ga, p, vb, gb, start, last, softening2[c], t);
                double dx = 0.0, dy = 0.0, dz = 0.0;
#pragma omp simd reduction(+ : dx, dy, dz)
                for (int64_t q = start; q < last; ++q) {
                    const double wq = weights_b[q];
                    const double x = t.x[q - start], y = t.y[q - start], z = t.z[q - start];
                    dx += wq * x;
                    dy += wq * y;
                    dz += wq * z;
                    db.x[q] -= wp * x;
                    db.y[q] -= wp * y;
                    db.z[q] -= wp * z;
                }
                da.x[p] += dx;
                da.y[p] += dy;
                da.z[p] += dz;
            }
        }
    }
}
