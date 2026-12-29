// The pair arithmetic of the DSMC collisions, shared by the CUDA versions of
// dsmc_collide_intra and dsmc_collide_inter (the same arithmetic as their Pyccel
// versions' _sigma_g and _scatter). Real is the element type of the velocities (float
// or double); the arithmetic is in double.
#ifndef PLASMACOLL_DSMC_PAIR_CUH
#define PLASMACOLL_DSMC_PAIR_CUH

#include "cunumpy/array_view.cuh"
#include "plasmacoll/kernels/draws.cuh"

#define PLASMACOLL_DSMC_TWO_PI 6.283185307179586

// What the counters of a cell are for (CellDraws::bits); ROUNDING is that of dsmc_count.
enum DsmcDraw { CANDIDATE = 0, ANGLE = 1, HEAVIER = 2, ROUNDING = 3 };

// sigma(g) g = sigma_coef g^exponent of marker ia of va and ib of vb.
template <typename Real>
__device__ __forceinline__ double dsmc_sigma_g(Array2D<Real> va, long long ia,
                                               Array2D<Real> vb, long long ib,
                                               double sigma_coef, double exponent) {
    const double gx = (double)va(0, ia) - (double)vb(0, ib);
    const double gy = (double)va(1, ia) - (double)vb(1, ib);
    const double gz = (double)va(2, ia) - (double)vb(2, ib);
    const double g2 = gx * gx + gy * gy + gz * gz;
    if (g2 <= 0.0) return 0.0;
    return sigma_coef * pow(sqrt(g2), exponent);
}

// Turn the relative velocity by the VSS angle (cos chi = 2 r_cos^(1/alpha) - 1)
// at the azimuth 2 pi r_phi, sharing the change in the ratio of the masses.
template <typename Real>
__device__ __forceinline__ void dsmc_scatter(
    Array2D<Real> va, long long ia, Array2D<Real> vb, long long ib,
    double mass_a, double mass_b, double alpha, double r_cos, double r_phi,
    bool update_a, bool update_b) {
    const double ux = (double)va(0, ia) - (double)vb(0, ib);
    const double uy = (double)va(1, ia) - (double)vb(1, ib);
    const double uz = (double)va(2, ia) - (double)vb(2, ib);
    const double u2 = ux * ux + uy * uy + uz * uz;
    if (u2 <= 0.0) return;
    const double u = sqrt(u2);
    const double cos_chi = alpha == 1.0 ? 2.0 * r_cos - 1.0
                                        : 2.0 * pow(r_cos, 1.0 / alpha) - 1.0;
    const double one_minus = 1.0 - cos_chi;
    const double sin_chi = sqrt(fmax(0.0, (1.0 - cos_chi) * (1.0 + cos_chi)));
    const double phi = PLASMACOLL_DSMC_TWO_PI * r_phi;
    const double cos_phi = cos(phi);
    const double sin_phi = sin(phi);
    const double u_perp = sqrt(ux * ux + uy * uy);
    double dux, duy, duz;
    if (u_perp > 1.0e-12 * u) {
        dux = (ux / u_perp) * uz * sin_chi * cos_phi
              - (uy / u_perp) * u * sin_chi * sin_phi - ux * one_minus;
        duy = (uy / u_perp) * uz * sin_chi * cos_phi
              + (ux / u_perp) * u * sin_chi * sin_phi - uy * one_minus;
        duz = -u_perp * sin_chi * cos_phi - uz * one_minus;
    } else {
        dux = u * sin_chi * cos_phi;
        duy = u * sin_chi * sin_phi;
        duz = -uz * one_minus;
    }
    const double total = mass_a + mass_b;
    if (update_a) {
        const double fa = mass_b / total;
        va(0, ia) = (Real)((double)va(0, ia) + fa * dux);
        va(1, ia) = (Real)((double)va(1, ia) + fa * duy);
        va(2, ia) = (Real)((double)va(2, ia) + fa * duz);
    }
    if (update_b) {
        const double fb = mass_a / total;
        vb(0, ib) = (Real)((double)vb(0, ib) - fb * dux);
        vb(1, ib) = (Real)((double)vb(1, ib) - fb * duy);
        vb(2, ib) = (Real)((double)vb(2, ib) - fb * duz);
    }
}

#endif
