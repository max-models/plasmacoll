// The pair sums of the Landau collisions in one cell, each pair of markers once: shared by the
// pair kernels (landau_density_pairs, landau_score_pairs, landau_drift_pairs) and landau_step.
//
// Include it before any other header (fast_math.hpp). The Rows point at the first marker of the
// cell; the buffers have to hold one value (density) or three (score, drift) per marker.
#ifndef PLASMACOLL_LANDAU_CELL_HPP
#define PLASMACOLL_LANDAU_CELL_HPP

#include "plasmacoll/kernels/fast_math.hpp"

#include <cstdint>

#include "plasmacoll/kernels/marker_rows.hpp"

namespace plasmacoll {

using Vectors = Rows<double>;

// The Gaussian sums f of the markers at their own velocities, `a` = 1 / (2 eps^2).
inline void cell_density(const Vectors& v, const double* w, int64_t count, double a, double* f,
                         double* gauss) {
    for (int64_t p = 0; p < count; ++p) f[p] = w[p];
    for (int64_t p = 0; p < count; ++p) {
        const double vx = v.x[p], vy = v.y[p], vz = v.z[p], wp = w[p];
        // the Gaussians of a marker with those after it
#pragma omp simd
        for (int64_t q = p + 1; q < count; ++q) {
            const double ux = vx - v.x[q], uy = vy - v.y[q], uz = vz - v.z[q];
            gauss[q] = exp_negative(-a * (ux * ux + uy * uy + uz * uz));
        }
        double total = 0.0;
#pragma omp simd reduction(+ : total)
        for (int64_t q = p + 1; q < count; ++q) {
            total += w[q] * gauss[q];
            f[q] += wp * gauss[q];
        }
        f[p] += total;
    }
}

// The gradients g of the entropy at the densities f.
inline void cell_score(const Vectors& v, const double* w, int64_t count, double a, const double* f,
                       const Vectors& g, double* buffer) {
    // the terms of a marker with those after it; a term is odd in u = v_p - v_q
    double* const tx = buffer;
    double* const ty = tx + count;
    double* const tz = ty + count;
    for (int64_t p = 0; p < count; ++p) g.x[p] = g.y[p] = g.z[p] = 0.0;
    for (int64_t p = 0; p < count; ++p) {
        const double vx = v.x[p], vy = v.y[p], vz = v.z[p];
        const double inv_fp = 1.0 / f[p], wp = w[p];
#pragma omp simd
        for (int64_t q = p + 1; q < count; ++q) {
            const double ux = vx - v.x[q], uy = vy - v.y[q], uz = vz - v.z[q];
            const double factor = -2.0 * a * exp_negative(-a * (ux * ux + uy * uy + uz * uz)) *
                                  (inv_fp + 1.0 / f[q]);
            tx[q] = factor * ux;
            ty[q] = factor * uy;
            tz[q] = factor * uz;
        }
        double gx = 0.0, gy = 0.0, gz = 0.0;
#pragma omp simd reduction(+ : gx, gy, gz)
        for (int64_t q = p + 1; q < count; ++q) {
            const double wq = w[q], x = tx[q], y = ty[q], z = tz[q];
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

// The terms Q(u) (g_p - g_q) of marker p of a with the partners begin .. end - 1 of b, odd in
// the pair, to t.
inline void drift_terms(const Vectors& va, const Vectors& ga, int64_t p, const Vectors& vb,
                        const Vectors& gb, int64_t begin, int64_t end, double delta2,
                        const Vectors& t) {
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
        const double root = inverse_root(soft);
        const double scale = u2 > 0.0 ? root * root * root : 0.0;
        t.x[q - begin] = scale * (u2 * ex - proj * ux);
        t.y[q - begin] = scale * (u2 * ey - proj * uy);
        t.z[q - begin] = scale * (u2 * ez - proj * uz);
    }
}

// The drifts da of the markers of a off those of b, and db of b off a. With `same` the
// species are one: vb, gb, wb and db are those of a.
inline void cell_drift(const Vectors& va, const Vectors& ga, const double* wa, int64_t count_a,
                       const Vectors& vb, const Vectors& gb, const double* wb, int64_t count_b,
                       double delta2, bool same, const Vectors& da, const Vectors& db,
                       double* buffer) {
    const Vectors t(buffer, buffer + count_b, buffer + 2 * count_b);
    for (int64_t p = 0; p < count_a; ++p) da.x[p] = da.y[p] = da.z[p] = 0.0;
    for (int64_t q = 0; q < count_b; ++q) db.x[q] = db.y[q] = db.z[q] = 0.0;
    for (int64_t p = 0; p < count_a; ++p) {
        const double wp = wa[p];
        const int64_t start = same ? p + 1 : 0;
        drift_terms(va, ga, p, vb, gb, start, count_b, delta2, t);
        double dx = 0.0, dy = 0.0, dz = 0.0;
#pragma omp simd reduction(+ : dx, dy, dz)
        for (int64_t q = start; q < count_b; ++q) {
            const double wq = wb[q];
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

}  // namespace plasmacoll

#endif
