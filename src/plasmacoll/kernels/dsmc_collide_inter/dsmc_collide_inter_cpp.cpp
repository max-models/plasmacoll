// DSMC collisions of the markers of two species, per cell.
//
// The C++ version (CPU); dsmc_collide_inter_pyccel.py next to this file has the same
// arguments and documents them.

#include <algorithm>
#include <cstdint>

#include "plasmacoll/kernels/dsmc_pair.hpp"

template <typename S, typename W>
void dsmc_collide_inter(
    int64_t* offsets, const int64_t*,
    int64_t* start_a, const int64_t*,
    int64_t* start_b, const int64_t*,
    S* velocities_a, const int64_t* velocities_a_shape,
    S* velocities_b, const int64_t* velocities_b_shape,
    W* weights_a, const int64_t*,
    W* weights_b, const int64_t*,
    double* sigma_g_max, const int64_t*,
    double* weight_max, const int64_t*,
    double* uniforms, const int64_t* uniforms_shape,
    int64_t* collisions, const int64_t* collisions_shape,
    double mass_a,
    double mass_b,
    double sigma_coef,
    double exponent,
    double alpha) {
    using namespace plasmacoll;
    const Rows<S> va(velocities_a, velocities_a_shape), vb(velocities_b, velocities_b_shape);
    const DsmcUniforms draws(uniforms, uniforms_shape);
    const CrossSectionLaw law{sigma_coef, exponent, alpha};
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t c = 0; c < collisions_shape[0]; ++c) {
        const int64_t count_a = start_a[c + 1] - start_a[c];
        const int64_t count_b = start_b[c + 1] - start_b[c];
        double bound = sigma_g_max[c];
        int64_t done = 0;
        for (int64_t k = offsets[c]; k < offsets[c + 1]; ++k) {
            const int64_t ia =
                start_a[c] + std::min(static_cast<int64_t>(draws.first[k] * count_a), count_a - 1);
            const int64_t ib =
                start_b[c] + std::min(static_cast<int64_t>(draws.second[k] * count_b), count_b - 1);
            done += dsmc_candidate(va, ia, weights_a[ia], vb, ib, weights_b[ib], mass_a, mass_b,
                                   law, bound, weight_max[c], draws, k);
        }
        sigma_g_max[c] = bound;
        collisions[c] = done;
    }
}
