// The mean velocity of every cell, the largest distance of a marker from it, the largest
// weight, and the markers that are not valid.
//
// The C++ version (CPU); cell_extremes_numpy.py next to this file has the same arguments and
// documents them.

#include <cmath>
#include <cstdint>

template <typename S, typename W>
void cell_extremes(
    int64_t* cell_start, const int64_t*,
    S* velocities, const int64_t* velocities_shape,
    W* weights, const int64_t*,
    double* mean, const int64_t* mean_shape,
    double* spread, const int64_t*,
    double* weight_max, const int64_t*,
    int64_t* invalid, const int64_t*) {
    const int64_t cells = mean_shape[1];
    const S* const vx = velocities;
    const S* const vy = velocities + velocities_shape[1];
    const S* const vz = velocities + 2 * velocities_shape[1];
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t c = 0; c < cells; ++c) {
        const int64_t first = cell_start[c], last = cell_start[c + 1];
        double x = 0.0, y = 0.0, z = 0.0, heaviest = 0.0;
        // a sum of zeros of the finite numbers, NaN with one that is not
        double finite = 0.0;
        int64_t negative = 0;
#pragma omp simd reduction(+ : x, y, z, finite, negative) reduction(max : heaviest)
        for (int64_t i = first; i < last; ++i) {
            const double vxi = vx[i], vyi = vy[i], vzi = vz[i], w = weights[i];
            x += vxi;
            y += vyi;
            z += vzi;
            finite += 0.0 * vxi + 0.0 * vyi + 0.0 * vzi + 0.0 * w;
            negative += w < 0.0 ? 1 : 0;
            heaviest = heaviest < w ? w : heaviest;
        }
        const double count = last > first ? static_cast<double>(last - first) : 1.0;
        x /= count;
        y /= count;
        z /= count;
        double farthest = 0.0;
#pragma omp simd reduction(max : farthest)
        for (int64_t i = first; i < last; ++i) {
            const double dx = vx[i] - x, dy = vy[i] - y, dz = vz[i] - z;
            const double square = dx * dx + dy * dy + dz * dz;
            farthest = farthest < square ? square : farthest;
        }
        mean[c] = x;
        mean[cells + c] = y;
        mean[2 * cells + c] = z;
        spread[c] = std::sqrt(farthest);
        weight_max[c] = heaviest;
        invalid[c] = finite == 0.0 ? (negative > 0 ? 2 : 0) : 1;
    }
}
