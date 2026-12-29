// The candidate pair of the DSMC collisions, shared by the C++ versions of
// dsmc_collide_intra and dsmc_collide_inter (the arithmetic of dsmc_pair.cuh).
#ifndef PLASMACOLL_DSMC_PAIR_HPP
#define PLASMACOLL_DSMC_PAIR_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "plasmacoll/kernels/scatter_pair.hpp"

namespace plasmacoll {

// sigma(g) g = coef g^exponent, and the VSS exponent alpha of the scattering angle.
struct CrossSectionLaw {
    double coef, exponent, alpha;
};

// The (6, candidates) uniforms: the two picks, the acceptance, the angle, the azimuth and
// the acceptance of the heavier marker.
struct DsmcUniforms {
    const double *first, *second, *collide, *cosine, *azimuth, *heavy;
    DsmcUniforms(const double* data, const int64_t* shape)
        : first(data), second(data + shape[1]), collide(data + 2 * shape[1]),
          cosine(data + 3 * shape[1]), azimuth(data + 4 * shape[1]),
          heavy(data + 5 * shape[1]) {}
};

// Collide candidate k, markers ia of va and ib of vb, with the probability
// sigma g w_heavy / (sigma_g_max weight_max); a sigma g above the bound raises it.
// Returns whether the pair collided.
template <typename Real>
inline bool dsmc_candidate(const Rows<Real>& va, int64_t ia, double wa, const Rows<Real>& vb,
                           int64_t ib, double wb, double mass_a, double mass_b,
                           const CrossSectionLaw& law, double& sigma_g_max, double weight_max,
                           const DsmcUniforms& uniforms, int64_t k) {
    const Relative u = relative_velocity(va, ia, vb, ib);
    if (!(u.square > 0.0)) return false;
    const double speed = std::sqrt(u.square);
    const double sigma_g = law.coef * std::pow(speed, law.exponent);
    if (sigma_g > sigma_g_max) sigma_g_max = sigma_g;
    const double heavy = std::max(wa, wb);
    if (!(uniforms.collide[k] * sigma_g_max * weight_max < sigma_g * heavy)) return false;
    const double r = uniforms.cosine[k];
    const double cos_chi =
        2.0 * (law.alpha == 1.0 ? r : std::pow(r, 1.0 / law.alpha)) - 1.0;
    const double accept = uniforms.heavy[k] * heavy;
    turn_pair(va, ia, vb, ib, u, speed, cos_chi, uniforms.azimuth[k], mass_a, mass_b,
              accept < wb, accept < wa);
    return true;
}

}  // namespace plasmacoll

#endif
