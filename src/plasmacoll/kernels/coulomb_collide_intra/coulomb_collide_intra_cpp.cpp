// Binary Coulomb collisions of the markers of one species with each other, per cell.
//
// The C++ version (CPU); coulomb_collide_intra_pyccel.py next to this file has the same
// arguments and documents them.

#include <algorithm>
#include <cstdint>

#include "plasmacoll/kernels/coulomb_pair.hpp"

namespace {

using namespace plasmacoll;

template <typename S, typename W>
void collide_cell(const Rows<S>& v, const W* weights, int64_t* order,
                  const CoulombUniforms& uniforms, int64_t start, int64_t count, double coef,
                  double mass, int64_t method) {
    int64_t* const cell = order + start;
    shuffle_cell(cell, uniforms.shuffle + start, start, count);
    if (count < 2 || coef <= 0.0) return;
    const auto weight = [&](int64_t k) { return static_cast<double>(weights[cell[k]]); };
    // an odd count: the first three markers collide as a triplet, three pairs of half a
    // step each (Takizuka and Abe 1977)
    const int64_t first = count % 2 == 1 ? 3 : 0;
    // the weight of the pairs, sum of min(w_i, w_j) (half for the triplet)
    double paired = 0.0;
    for (int64_t k = 0; k < first; ++k) paired += 0.5 * std::min(weight(k), weight((k + 1) % 3));
    for (int64_t k = first; k < count - 1; k += 2) paired += std::min(weight(k), weight(k + 1));
    if (paired <= 0.0) return;
    // n^2 / n_12 with n_12 = 2 * paired / V: coef holds W^2 / V
    const double scale = coef / (2.0 * paired);
    const auto collide = [&](int64_t k, int64_t partner, double strength) {
        coulomb_scatter(v, cell[k], weight(k), v, cell[partner], weight(partner), mass, mass,
                        strength, method, uniforms, start + k);
    };
    for (int64_t k = 0; k < first; ++k) collide(k, (k + 1) % 3, 0.5 * scale);
    for (int64_t k = first; k < count - 1; k += 2) collide(k, k + 1, scale);
}

}  // namespace

template <typename S, typename W>
void coulomb_collide_intra(
    double* coef, const int64_t* coef_shape,
    int64_t* cell_start, const int64_t*,
    S* velocities, const int64_t* velocities_shape,
    W* weights, const int64_t*,
    int64_t* order, const int64_t*,
    double* uniforms, const int64_t* uniforms_shape,
    double mass,
    int64_t method) {
    const Rows<S> v(velocities, velocities_shape);
    const CoulombUniforms draws(uniforms, uniforms_shape);
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t c = 0; c < coef_shape[0]; ++c)
        collide_cell(v, weights, order, draws, cell_start[c], cell_start[c + 1] - cell_start[c],
                     coef[c], mass, method);
}
