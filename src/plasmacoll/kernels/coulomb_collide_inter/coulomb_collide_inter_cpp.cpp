// Binary Coulomb collisions of the markers of two species, per cell.
//
// The C++ version (CPU); coulomb_collide_inter_pyccel.py next to this file has the same
// arguments and documents them.

#include <algorithm>
#include <cstdint>

#include "plasmacoll/kernels/coulomb_pair.hpp"

template <typename S, typename W>
void coulomb_collide_inter(
    double* coef, const int64_t* coef_shape,
    int64_t* start_a, const int64_t*,
    int64_t* start_b, const int64_t*,
    S* velocities_a, const int64_t* velocities_a_shape,
    S* velocities_b, const int64_t* velocities_b_shape,
    W* weights_a, const int64_t*,
    W* weights_b, const int64_t*,
    int64_t* order_a, const int64_t*,
    int64_t* order_b, const int64_t*,
    double* uniforms, const int64_t* uniforms_shape,
    double mass_a,
    double mass_b,
    int64_t method) {
    using namespace plasmacoll;
    const Rows<S> va(velocities_a, velocities_a_shape), vb(velocities_b, velocities_b_shape);
    const CoulombUniforms draws(uniforms, uniforms_shape);
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t c = 0; c < coef_shape[0]; ++c) {
        const int64_t count_a = start_a[c + 1] - start_a[c];
        const int64_t count_b = start_b[c + 1] - start_b[c];
        const int64_t slot = start_a[c] + start_b[c];
        int64_t* const cell_a = order_a + start_a[c];
        int64_t* const cell_b = order_b + start_b[c];
        shuffle_cell(cell_a, draws.shuffle + slot, start_a[c], count_a);
        shuffle_cell(cell_b, draws.shuffle + slot + count_a, start_b[c], count_b);
        if (count_a == 0 || count_b == 0 || coef[c] <= 0.0) continue;
        // every marker of the larger group gets a partner, reused in turn
        const int64_t pairs = std::max(count_a, count_b);
        double paired = 0.0;
        for (int64_t k = 0; k < pairs; ++k)
            paired += std::min(static_cast<double>(weights_a[cell_a[k % count_a]]),
                               static_cast<double>(weights_b[cell_b[k % count_b]]));
        if (paired <= 0.0) continue;
        // n_a n_b / n_ab with n_ab = paired / V: coef holds W_a W_b / V
        const double scale = coef[c] / paired;
        for (int64_t k = 0; k < pairs; ++k) {
            const int64_t ia = cell_a[k % count_a], ib = cell_b[k % count_b];
            coulomb_scatter(va, ia, weights_a[ia], vb, ib, weights_b[ib], mass_a, mass_b, scale,
                            method, draws, slot + k);
        }
    }
}
