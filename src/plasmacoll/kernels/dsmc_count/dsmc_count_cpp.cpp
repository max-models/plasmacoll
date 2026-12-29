// The number of no-time-counter candidate pairs of every cell, and the cell bounds.
//
// The C++ version (CPU); dsmc_count_pyccel.py next to this file has the same arguments and
// documents them.

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "plasmacoll/kernels/dsmc_pair.hpp"

namespace {

using plasmacoll::Rows;

struct Sum {
    double x, y, z;
};

template <typename S>
Sum velocity_sum(const Rows<S>& v, int64_t first, int64_t last) {
    double x = 0.0, y = 0.0, z = 0.0;
#pragma omp simd reduction(+ : x, y, z)
    for (int64_t i = first; i < last; ++i) {
        x += static_cast<double>(v.x[i]);
        y += static_cast<double>(v.y[i]);
        z += static_cast<double>(v.z[i]);
    }
    return {x, y, z};
}

// The largest squared distance of the markers from the velocity mean.
template <typename S>
double largest_deviation(const Rows<S>& v, int64_t first, int64_t last, const Sum& mean) {
    double largest = 0.0;
#pragma omp simd reduction(max : largest)
    for (int64_t i = first; i < last; ++i) {
        const double x = static_cast<double>(v.x[i]) - mean.x;
        const double y = static_cast<double>(v.y[i]) - mean.y;
        const double z = static_cast<double>(v.z[i]) - mean.z;
        const double square = x * x + y * y + z * z;
        largest = square > largest ? square : largest;
    }
    return largest;
}

template <typename W>
double largest_weight(const W* weights, int64_t first, int64_t last) {
    double largest = 0.0;
#pragma omp simd reduction(max : largest)
    for (int64_t i = first; i < last; ++i) {
        const double weight = static_cast<double>(weights[i]);
        largest = weight > largest ? weight : largest;
    }
    return largest;
}

}  // namespace

template <typename S, typename W>
void dsmc_count(
    int64_t* start_a, const int64_t*,
    int64_t* start_b, const int64_t*,
    S* velocities_a, const int64_t* velocities_a_shape,
    S* velocities_b, const int64_t* velocities_b_shape,
    W* weights_a, const int64_t*,
    W* weights_b, const int64_t*,
    double* scale, const int64_t* scale_shape,
    int64_t seed,
    double* sigma_g_max, const int64_t*,
    double* weight_max, const int64_t*,
    int64_t* candidates, const int64_t*,
    double sigma_coef,
    double exponent,
    int64_t same) {
    const Rows<S> va(velocities_a, velocities_a_shape), vb(velocities_b, velocities_b_shape);
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t c = 0; c < scale_shape[0]; ++c) {
        const int64_t first_a = start_a[c], last_a = start_a[c + 1];
        // a species with itself: the b arguments are not read
        const int64_t first_b = same == 1 ? 0 : start_b[c];
        const int64_t last_b = same == 1 ? 0 : start_b[c + 1];
        const double count_a = static_cast<double>(last_a - first_a);
        const double count_b = static_cast<double>(last_b - first_b);
        const double pairs = same == 1 ? 0.5 * count_a * (count_a - 1.0) : count_a * count_b;
        sigma_g_max[c] = 0.0;
        weight_max[c] = 0.0;
        candidates[c] = 0;
        if (pairs <= 0.0) continue;
        const Sum a = velocity_sum(va, first_a, last_a), b = velocity_sum(vb, first_b, last_b);
        const double total = count_a + count_b;
        const Sum mean{(a.x + b.x) / total, (a.y + b.y) / total, (a.z + b.z) / total};
        const double bound = 2.0 * std::sqrt(std::max(largest_deviation(va, first_a, last_a, mean),
                                                      largest_deviation(vb, first_b, last_b, mean)));
        if (bound <= 0.0) continue;
        sigma_g_max[c] = sigma_coef * std::pow(bound, exponent);
        weight_max[c] = std::max(largest_weight(weights_a, first_a, last_a),
                                 largest_weight(weights_b, first_b, last_b));
        const double expected = pairs * sigma_g_max[c] * weight_max[c] * scale[c];
        const int64_t number = static_cast<int64_t>(expected);
        const double rounding =
            first_uniform(make_draws(seed, c).bits(0, plasmacoll::ROUNDING));
        candidates[c] = number + (rounding < expected - static_cast<double>(number) ? 1 : 0);
    }
}
