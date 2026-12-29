// The pair sums of the Landau collisions in one cell, each pair of markers once: shared by the
// pair kernels (landau_density_pairs, landau_score_pairs, landau_drift_pairs) and landau_step.
//
// Include it before any other header (fast_math.hpp). The Rows point at the first marker of the
// cell.
#ifndef PLASMACOLL_LANDAU_CELL_HPP
#define PLASMACOLL_LANDAU_CELL_HPP

#include "plasmacoll/kernels/fast_math.hpp"

#include <cstdint>

#include "plasmacoll/kernels/marker_rows.hpp"

namespace plasmacoll {

using Vectors = Rows<double>;

// The Gaussian sums f of the markers at their own velocities, `a` = 1 / (2 eps^2). The Gaussians
// of the pairs go to `kept`, marker after marker, if it is not null.
inline void cell_density(const Vectors& v, const double* w, int64_t count, double a,
                         double* __restrict__ f, double* kept = nullptr) {
    for (int64_t p = 0; p < count; ++p) f[p] = w[p];
    for (int64_t p = 0; p < count; ++p) {
        const double vx = v.x[p], vy = v.y[p], vz = v.z[p], wp = w[p];
        double total = 0.0;
        // the Gaussian of a marker with one after it, added to both
        const auto add = [&](int64_t q) __attribute__((always_inline)) {
            const double ux = vx - v.x[q], uy = vy - v.y[q], uz = vz - v.z[q];
            const double gauss = exp_negative(-a * (ux * ux + uy * uy + uz * uz));
            total += w[q] * gauss;
            f[q] += wp * gauss;
            return gauss;
        };
        if (kept == nullptr) {
#pragma omp simd reduction(+ : total)
            for (int64_t q = p + 1; q < count; ++q) add(q);
        } else {
            double* __restrict__ const row = kept - (p + 1);
#pragma omp simd reduction(+ : total)
            for (int64_t q = p + 1; q < count; ++q) row[q] = add(q);
            kept += count - p - 1;
        }
        f[p] += total;
    }
}

// The gradients g of the entropy at the densities f, from the Gaussians that cell_density kept
// at the same velocities if `kept` is not null. `inverse` holds one value per marker.
inline void cell_score(const Vectors& v, const double* w, int64_t count, double a, const double* f,
                       const Vectors& g, double* __restrict__ inverse,
                       const double* kept = nullptr) {
    double* __restrict__ const ox = g.x;
    double* __restrict__ const oy = g.y;
    double* __restrict__ const oz = g.z;
    for (int64_t p = 0; p < count; ++p) inverse[p] = 1.0 / f[p];
    for (int64_t p = 0; p < count; ++p) ox[p] = oy[p] = oz[p] = 0.0;
    for (int64_t p = 0; p < count; ++p) {
        const double vx = v.x[p], vy = v.y[p], vz = v.z[p];
        const double inv_fp = inverse[p], wp = w[p];
        double gx = 0.0, gy = 0.0, gz = 0.0;
        // the term of a marker with one after it, odd in u = v_p - v_q, added to both
        const auto add = [&](int64_t q, double gauss, double ux, double uy, double uz)
                             __attribute__((always_inline)) {
            const double factor = -2.0 * a * gauss * (inv_fp + inverse[q]);
            const double mine = w[q] * factor, others = wp * factor;
            gx += mine * ux;
            gy += mine * uy;
            gz += mine * uz;
            ox[q] -= others * ux;
            oy[q] -= others * uy;
            oz[q] -= others * uz;
        };
        if (kept == nullptr) {
#pragma omp simd reduction(+ : gx, gy, gz)
            for (int64_t q = p + 1; q < count; ++q) {
                const double ux = vx - v.x[q], uy = vy - v.y[q], uz = vz - v.z[q];
                add(q, exp_negative(-a * (ux * ux + uy * uy + uz * uz)), ux, uy, uz);
            }
        } else {
            const double* __restrict__ const row = kept - (p + 1);
#pragma omp simd reduction(+ : gx, gy, gz)
            for (int64_t q = p + 1; q < count; ++q)
                add(q, row[q], vx - v.x[q], vy - v.y[q], vz - v.z[q]);
            kept += count - p - 1;
        }
        ox[p] += gx;
        oy[p] += gy;
        oz[p] += gz;
    }
}

// The drifts da of the markers of a off those of b, the sums of the terms Q(u) (g_p - g_q), odd in
// the pair, and db of b off a. With `same` the species are one: vb, gb, wb and db are those of a.
inline void cell_drift(const Vectors& va, const Vectors& ga, const double* wa, int64_t count_a,
                       const Vectors& vb, const Vectors& gb, const double* wb, int64_t count_b,
                       double delta2, bool same, const Vectors& da, const Vectors& db) {
    for (int64_t p = 0; p < count_a; ++p) da.x[p] = da.y[p] = da.z[p] = 0.0;
    for (int64_t q = 0; q < count_b; ++q) db.x[q] = db.y[q] = db.z[q] = 0.0;
    for (int64_t p = 0; p < count_a; ++p) {
        const double vx = va.x[p], vy = va.y[p], vz = va.z[p];
        const double gx = ga.x[p], gy = ga.y[p], gz = ga.z[p], wp = wa[p];
        double dx = 0.0, dy = 0.0, dz = 0.0;
        {
            // no alias in this loop: with one species, p itself is not among the q
            double* __restrict__ const ox = db.x;
            double* __restrict__ const oy = db.y;
            double* __restrict__ const oz = db.z;
#pragma omp simd reduction(+ : dx, dy, dz)
            for (int64_t q = same ? p + 1 : 0; q < count_b; ++q) {
                const double ux = vx - vb.x[q], uy = vy - vb.y[q], uz = vz - vb.z[q];
                const double u2 = ux * ux + uy * uy + uz * uz;
                const double ex = gx - gb.x[q], ey = gy - gb.y[q], ez = gz - gb.z[q];
                const double proj = ux * ex + uy * ey + uz * ez;
                // a pair at zero relative velocity adds nothing (1: any number with a root)
                const double soft = u2 > 0.0 ? u2 + delta2 : 1.0;
                const double root = inverse_root(soft);
                const double scale = u2 > 0.0 ? root * root * root : 0.0;
                const double x = scale * (u2 * ex - proj * ux);
                const double y = scale * (u2 * ey - proj * uy);
                const double z = scale * (u2 * ez - proj * uz);
                dx += wb[q] * x;
                dy += wb[q] * y;
                dz += wb[q] * z;
                ox[q] -= wp * x;
                oy[q] -= wp * y;
                oz[q] -= wp * z;
            }
        }
        da.x[p] += dx;
        da.y[p] += dy;
        da.z[p] += dz;
    }
}

}  // namespace plasmacoll

#endif
