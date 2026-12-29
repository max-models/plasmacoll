// DSMC collisions of the markers of one species with each other, per cell.
//
// The C++ version (CPU); dsmc_collide_intra_pyccel.py next to this file has the same
// arguments and documents them.

#include <cstdint>

#include "plasmacoll/kernels/dsmc_pair.hpp"

template <typename S, typename W>
void dsmc_collide_intra(
    int64_t* candidates, const int64_t*,
    int64_t* cell_start, const int64_t*,
    S* velocities, const int64_t* velocities_shape,
    W* weights, const int64_t*,
    double* sigma_g_max, const int64_t*,
    double* weight_max, const int64_t*,
    int64_t seed,
    int64_t* collisions, const int64_t* collisions_shape,
    double mass,
    double sigma_coef,
    double exponent,
    double alpha) {
    using namespace plasmacoll;
    const Rows<S> v(velocities, velocities_shape);
    const CrossSectionLaw law{sigma_coef, exponent, alpha};
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t c = 0; c < collisions_shape[0]; ++c) {
        const int64_t start = cell_start[c], count = cell_start[c + 1] - start;
        const CellDraws draws = make_draws(seed, c);
        double bound = sigma_g_max[c];
        int64_t done = 0;
        for (int64_t k = 0; k < candidates[c]; ++k) {
            // two different markers: the second from the others
            const cunumpy_u32x4 bits = draws.bits(k, CANDIDATE);
            const int64_t first = pick(bits.v[0], count);
            int64_t second = pick(bits.v[1], count - 1);
            if (second >= first) ++second;
            const int64_t ia = start + first, ib = start + second;
            done += dsmc_candidate(v, ia, weights[ia], v, ib, weights[ib], mass, mass, law,
                                   bound, weight_max[c], draws, bits, k);
        }
        sigma_g_max[c] = bound;
        collisions[c] = done;
    }
}
