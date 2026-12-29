// The turn of the relative velocity of a pair of markers, shared by the C++ versions of the
// Coulomb and DSMC kernels. Real is float or double storage; the arithmetic is in double.
#ifndef PLASMACOLL_SCATTER_PAIR_HPP
#define PLASMACOLL_SCATTER_PAIR_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "plasmacoll/kernels/marker_rows.hpp"

namespace plasmacoll {

constexpr double TWO_PI = 6.283185307179586;

struct Relative {
    double x, y, z, square;
};

template <typename Real>
inline Relative relative_velocity(const Rows<Real>& va, int64_t ia, const Rows<Real>& vb,
                                  int64_t ib) {
    const double x = static_cast<double>(va.x[ia]) - static_cast<double>(vb.x[ib]);
    const double y = static_cast<double>(va.y[ia]) - static_cast<double>(vb.y[ib]);
    const double z = static_cast<double>(va.z[ia]) - static_cast<double>(vb.z[ib]);
    return {x, y, z, x * x + y * y + z * z};
}

template <typename Real>
inline void add_velocity(const Rows<Real>& v, int64_t i, double factor, double dx, double dy,
                         double dz) {
    v.x[i] = static_cast<Real>(static_cast<double>(v.x[i]) + factor * dx);
    v.y[i] = static_cast<Real>(static_cast<double>(v.y[i]) + factor * dy);
    v.z[i] = static_cast<Real>(static_cast<double>(v.z[i]) + factor * dz);
}

// Turn the relative velocity u (not zero) by the angle of cos_chi at the azimuth
// 2 pi r_phi. The change is shared in the ratio of the masses, which keeps the pair's
// momentum and energy, and applied to a marker only if its update flag is set.
template <typename Real>
inline void turn_pair(const Rows<Real>& va, int64_t ia, const Rows<Real>& vb, int64_t ib,
                      const Relative& u, double speed, double cos_chi, double r_phi,
                      double mass_a, double mass_b, bool update_a, bool update_b) {
    const double one_minus = 1.0 - cos_chi;
    const double sin_chi = std::sqrt(std::max(0.0, (1.0 - cos_chi) * (1.0 + cos_chi)));
    const double phi = TWO_PI * r_phi;
    const double a = sin_chi * std::cos(phi), b = sin_chi * std::sin(phi);
    const double across = std::sqrt(u.x * u.x + u.y * u.y);
    double dx, dy, dz;
    if (across > 1.0e-12 * speed) {
        const double ex = u.x / across, ey = u.y / across;
        dx = ex * u.z * a - ey * speed * b - u.x * one_minus;
        dy = ey * u.z * a + ex * speed * b - u.y * one_minus;
        dz = -across * a - u.z * one_minus;
    } else {
        dx = speed * a;
        dy = speed * b;
        dz = -u.z * one_minus;
    }
    const double total = mass_a + mass_b;
    if (update_a) add_velocity(va, ia, mass_b / total, dx, dy, dz);
    if (update_b) add_velocity(vb, ib, -mass_a / total, dx, dy, dz);
}

}  // namespace plasmacoll

#endif
