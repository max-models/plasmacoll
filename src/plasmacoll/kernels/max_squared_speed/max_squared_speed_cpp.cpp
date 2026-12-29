// The largest squared speed of markers stored as three component rows.
//
// The C++ version (CPU); max_squared_speed_pyccel.py next to this file has the same
// arguments and documents them.

#include <cstdint>

namespace {
// Fewest markers worth splitting over the threads.
constexpr int64_t MIN_PARALLEL_MARKERS = 20000;
}  // namespace

template <typename S>
void max_squared_speed(
    S* vx, const int64_t* vx_shape,
    S* vy, const int64_t*,
    S* vz, const int64_t*,
    double* result, const int64_t*) {
    const int64_t count = vx_shape[0];
    double largest = 0.0;
#pragma omp parallel for simd schedule(static) reduction(max : largest) \
    if (parallel : count >= MIN_PARALLEL_MARKERS)
    for (int64_t i = 0; i < count; ++i) {
        const double x = static_cast<double>(vx[i]);
        const double y = static_cast<double>(vy[i]);
        const double z = static_cast<double>(vz[i]);
        const double square = x * x + y * y + z * z;
        largest = square > largest ? square : largest;
    }
    result[0] = largest;
}
