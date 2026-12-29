// The pair scattering of the binary Coulomb collisions, shared by the C++ versions of
// coulomb_collide_intra and coulomb_collide_inter (the arithmetic of coulomb_pair.cuh).
#ifndef PLASMACOLL_COULOMB_PAIR_HPP
#define PLASMACOLL_COULOMB_PAIR_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

#include "plasmacoll/kernels/draws.cuh"
#include "plasmacoll/kernels/scatter_pair.hpp"

namespace plasmacoll {

// What the counters of a cell are for (CellDraws::bits).
enum CoulombDraw { SHUFFLE_A = 0, ANGLE = 1, HEAVIER = 2, SHUFFLE_B = 3 };

// The cosine of the scattering angle for the scattering parameter s. Method 0 (Takizuka
// and Abe): tan(chi / 2) normal with the variance s / 2, by Box-Muller. Method 1 (Nanbu):
// coth A - 1/A = exp(-s), from the fit of Perez et al. (2012).
inline double coulomb_cos_chi(double s, int64_t method, double r1, double r2) {
    if (method == 0) {
        const double delta = std::sqrt(-s * std::log(r1)) * std::cos(TWO_PI * r2);
        const double square = delta * delta;
        return (1.0 - square) / (1.0 + square);
    }
    double cosine;
    if (s < 0.1) {
        cosine = 1.0 + s * std::log(r1);
    } else if (s < 6.0) {
        double a, inverse;
        if (s < 3.0) {
            inverse = 0.0056958 +
                      s * (0.9560202 +
                           s * (-0.508139 +
                                s * (0.47913906 + s * (-0.12788975 + s * 0.02389567))));
            a = 1.0 / inverse;
        } else {
            a = 3.0 * std::exp(-s);
            inverse = 1.0 / a;
        }
        cosine = inverse * std::log(std::exp(-a) + 2.0 * r1 * std::sinh(a));
    } else {
        cosine = 2.0 * r1 - 1.0;
    }
    return std::min(std::max(cosine, -1.0), 1.0);
}

// Collide marker ia of va with ib of vb: s = coef / u^3 with u the relative speed. The
// heavier marker (weights wa, wb) changes with the probability w_light / w_heavy.
template <typename Real>
inline void coulomb_scatter(const Rows<Real>& va, int64_t ia, double wa, const Rows<Real>& vb,
                            int64_t ib, double wb, double mass_a, double mass_b, double coef,
                            int64_t method, const CellDraws& draws, int64_t k) {
    const Relative u = relative_velocity(va, ia, vb, ib);
    if (u.square <= 0.0) return;
    const double speed = std::sqrt(u.square);
    const cunumpy_u32x4 angle = draws.bits(k, ANGLE);
    // the heavier marker's number, and a second one for the angle of Takizuka and Abe
    double accept = 0.0, r2 = 0.0;
    if (method == 0 || wa != wb) {
        const cunumpy_u32x4 more = draws.bits(k, HEAVIER);
        accept = first_uniform(more) * std::max(wa, wb);
        r2 = second_uniform(more);
    }
    const double cos_chi =
        coulomb_cos_chi(coef / (u.square * speed), method, 1.0 - first_uniform(angle), r2);
    turn_pair(va, ia, vb, ib, u, speed, cos_chi, second_uniform(angle), mass_a, mass_b,
              accept < wb, accept < wa);
}

// Write a random permutation of first .. first + count - 1 to order (Fisher-Yates), with one
// word of the random bits per step.
inline void shuffle_cell(int64_t* order, const CellDraws& draws, int purpose, int64_t first,
                         int64_t count) {
    for (int64_t k = 0; k < count; ++k) order[k] = first + k;
    cunumpy_u32x4 bits{};
    for (int64_t k = count - 1; k > 0; --k) {
        if (k == count - 1 || k % 4 == 3) bits = draws.bits(k / 4, purpose);
        std::swap(order[k], order[pick(bits.v[k % 4], k + 1)]);
    }
}

}  // namespace plasmacoll

#endif
