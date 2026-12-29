// The pair scattering of the binary Coulomb collisions, shared by the C++ versions of
// coulomb_collide_intra and coulomb_collide_inter (the arithmetic of coulomb_pair.cuh).
#ifndef PLASMACOLL_COULOMB_PAIR_HPP
#define PLASMACOLL_COULOMB_PAIR_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "plasmacoll/kernels/scatter_pair.hpp"

namespace plasmacoll {

// The (5, N) uniforms of the Coulomb kernels: the shuffle, two for the angle, the azimuth
// and the acceptance of the heavier marker.
struct CoulombUniforms {
    const double *shuffle, *r1, *r2, *r3, *accept;
    CoulombUniforms(const double* data, const int64_t* shape)
        : shuffle(data), r1(data + shape[1]), r2(data + 2 * shape[1]),
          r3(data + 3 * shape[1]), accept(data + 4 * shape[1]) {}
};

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
                            int64_t method, const CoulombUniforms& uniforms, int64_t slot) {
    const Relative u = relative_velocity(va, ia, vb, ib);
    if (u.square <= 0.0) return;
    const double speed = std::sqrt(u.square);
    const double cos_chi = coulomb_cos_chi(coef / (u.square * speed), method,
                                           uniforms.r1[slot], uniforms.r2[slot]);
    const double accept = uniforms.accept[slot] * std::max(wa, wb);
    turn_pair(va, ia, vb, ib, u, speed, cos_chi, uniforms.r3[slot], mass_a, mass_b,
              accept < wb, accept < wa);
}

// Write a random permutation of first .. first + count - 1 to order (Fisher-Yates).
inline void shuffle_cell(int64_t* order, const double* uniform, int64_t first, int64_t count) {
    for (int64_t k = 0; k < count; ++k) order[k] = first + k;
    for (int64_t k = count - 1; k > 0; --k) {
        const int64_t j = std::min(static_cast<int64_t>(uniform[k] * (k + 1)), k);
        std::swap(order[k], order[j]);
    }
}

}  // namespace plasmacoll

#endif
