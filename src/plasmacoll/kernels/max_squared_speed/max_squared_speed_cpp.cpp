// The largest squared speed of markers stored as three component rows or as (N, 3).
//
// The C++ version (CPU); max_squared_speed_pyccel.py next to this file has the same
// arguments and documents them.

#include <cstdint>

namespace {
// Fewest markers worth splitting over the threads.
constexpr int64_t MIN_PARALLEL_MARKERS = 20000;

// The stride is a constant of the loop, which the compiler then vectorises.
template <int64_t STRIDE, typename S>
double largest_of(const S* vx, const S* vy, const S* vz, int64_t count) {
    double largest = 0.0;
#pragma omp parallel for simd schedule(static) reduction(max : largest) \
    if (parallel : count >= MIN_PARALLEL_MARKERS)
    for (int64_t i = 0; i < count; ++i) {
        const double x = static_cast<double>(vx[i * STRIDE]);
        const double y = static_cast<double>(vy[i * STRIDE]);
        const double z = static_cast<double>(vz[i * STRIDE]);
        const double square = x * x + y * y + z * z;
        largest = square > largest ? square : largest;
    }
    return largest;
}

}  // namespace

// `stride`: 1 for component rows, 3 for markers stored as (N, 3).
template <typename S>
void max_squared_speed(
    S* vx, const int64_t* vx_shape,
    S* vy, const int64_t*,
    S* vz, const int64_t*,
    int64_t stride,
    double* result, const int64_t*) {
    const int64_t count = (vx_shape[0] + stride - 1) / stride;
    result[0] = stride == 3 ? largest_of<3>(vx, vy, vz, count)
                            : largest_of<1>(vx, vy, vz, count);
}
