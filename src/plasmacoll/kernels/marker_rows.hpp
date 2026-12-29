// The component rows of a (3, N) marker array of the C++ kernels.
//
// The rows may be longer than the markers used (a view of a larger store): the row length
// comes from the array's shape, never from a count of markers.
#ifndef PLASMACOLL_MARKER_ROWS_HPP
#define PLASMACOLL_MARKER_ROWS_HPP

#include <cstdint>

namespace plasmacoll {

template <typename T>
struct Rows {
    T* x;
    T* y;
    T* z;
    Rows(T* data, const int64_t* shape)
        : x(data), y(data + shape[1]), z(data + 2 * shape[1]) {}
    Rows(T* x, T* y, T* z) : x(x), y(y), z(z) {}

    // The rows from marker `first` on.
    Rows from(int64_t first) const { return {x + first, y + first, z + first}; }
};

}  // namespace plasmacoll

#endif
