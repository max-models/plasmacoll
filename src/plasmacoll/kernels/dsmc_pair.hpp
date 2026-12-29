// The candidate pair of the DSMC collisions, shared by the C++ versions of
// dsmc_collide_intra and dsmc_collide_inter (the arithmetic of dsmc_pair.cuh).
#ifndef PLASMACOLL_DSMC_PAIR_HPP
#define PLASMACOLL_DSMC_PAIR_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "plasmacoll/kernels/draws.cuh"
#include "plasmacoll/kernels/scatter_pair.hpp"

namespace plasmacoll {

// sigma(g) g = coef g^exponent, and the VSS exponent alpha of the scattering angle.
struct CrossSectionLaw {
    double coef, exponent, alpha;
};

// What the counters of a cell are for (CellDraws::bits); ROUNDING is that of dsmc_count.
enum DsmcDraw { CANDIDATE = 0, ANGLE = 1, HEAVIER = 2, ROUNDING = 3 };

// Collide candidate k of a cell, markers ia of va and ib of vb, with the probability
// sigma g w_heavy / (sigma_g_max weight_max); a sigma g above the bound raises it.
// `candidate` are the bits that picked the markers: words 2 and 3 are left for the acceptance.
// Returns whether the pair collided.
template <typename Real>
inline bool dsmc_candidate(const Rows<Real>& va, int64_t ia, double wa, const Rows<Real>& vb,
                           int64_t ib, double wb, double mass_a, double mass_b,
                           const CrossSectionLaw& law, double& sigma_g_max, double weight_max,
                           const CellDraws& draws, const cunumpy_u32x4& candidate, int64_t k) {
    const Relative u = relative_velocity(va, ia, vb, ib);
    if (!(u.square > 0.0)) return false;
    const double speed = std::sqrt(u.square);
    const double sigma_g = law.coef * std::pow(speed, law.exponent);
    if (sigma_g > sigma_g_max) sigma_g_max = sigma_g;
    const double heavy = std::max(wa, wb);
    if (!(second_uniform(candidate) * sigma_g_max * weight_max < sigma_g * heavy)) return false;
    const cunumpy_u32x4 angle = draws.bits(k, ANGLE);
    const double r = first_uniform(angle);
    const double cos_chi =
        2.0 * (law.alpha == 1.0 ? r : std::pow(r, 1.0 / law.alpha)) - 1.0;
    const double accept = wa != wb ? first_uniform(draws.bits(k, HEAVIER)) * heavy : 0.0;
    turn_pair(va, ia, vb, ib, u, speed, cos_chi, second_uniform(angle), mass_a, mass_b,
              accept < wb, accept < wa);
    return true;
}

}  // namespace plasmacoll

#endif
