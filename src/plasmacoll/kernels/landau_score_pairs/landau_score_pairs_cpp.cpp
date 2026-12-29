// The gradient of the discrete entropy of every marker, each pair of a cell once.
//
// The C++ version (CPU); landau_score_pairs_pyccel.py next to this file has the same arguments and
// documents them. See landau_cell.hpp for the sums.

#include "plasmacoll/kernels/landau_cell.hpp"

#include <vector>

extern "C" void landau_score_pairs(
    int64_t* cell_start, const int64_t* cell_start_shape,
    double* velocities, const int64_t* velocities_shape,
    double* weights, const int64_t*,
    double* inv_two_eps2, const int64_t*,
    double* density, const int64_t*,
    double* score, const int64_t* score_shape) {
    const plasmacoll::Vectors v(velocities, velocities_shape), g(score, score_shape);
#pragma omp parallel
    {
        std::vector<double> buffer;
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < cell_start_shape[0] - 1; ++c) {
            const int64_t first = cell_start[c], count = cell_start[c + 1] - first;
            buffer.resize(static_cast<size_t>(3 * count));
            plasmacoll::cell_score(v.from(first), weights + first, count, inv_two_eps2[c],
                                   density + first, g.from(first), buffer.data());
        }
    }
}
