// The weight and the velocity moments of the markers of every cell.
//
// The C++ version (CPU); cell_sums_numpy.py next to this file has the same arguments and
// documents them.

#include <cstdint>

namespace {
// Fewest markers worth splitting over the threads.
constexpr int64_t MIN_PARALLEL_MARKERS = 20000;
}  // namespace

template <typename S, typename W>
void cell_sums(
    int64_t* cell_start, const int64_t*,
    S* velocities, const int64_t* velocities_shape,
    W* weights, const int64_t*,
    double* sums, const int64_t* sums_shape) {
    const int64_t rows = sums_shape[0], cells = sums_shape[1];
    const int64_t markers = cell_start[cells] - cell_start[0];
#pragma omp parallel for schedule(dynamic, 16) if (markers >= MIN_PARALLEL_MARKERS)
    for (int64_t c = 0; c < cells; ++c) {
        const int64_t first = cell_start[c], last = cell_start[c + 1];
        double weight = 0.0;
#pragma omp simd reduction(+ : weight)
        for (int64_t i = first; i < last; ++i) weight += static_cast<double>(weights[i]);
        sums[c] = weight;
        if (rows == 1) continue;
        double square = 0.0;
        for (int64_t d = 0; d < rows - 2; ++d) {
            const S* const v = velocities + d * velocities_shape[1];
            double momentum = 0.0;
#pragma omp simd reduction(+ : momentum, square)
            for (int64_t i = first; i < last; ++i) {
                const double component = static_cast<double>(v[i]);
                const double term = static_cast<double>(weights[i]) * component;
                momentum += term;
                square += term * component;
            }
            sums[(1 + d) * cells + c] = momentum;
        }
        sums[(rows - 1) * cells + c] = square;
    }
}
