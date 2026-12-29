// The Landau-tensor sums of both species of a pair, each pair of markers once.
//
// The C++ version (CPU); landau_drift_pairs_pyccel.py next to this file has the same arguments and
// documents them. See landau_cell.hpp for the sums.

#include "plasmacoll/kernels/landau_cell.hpp"

#include <vector>

extern "C" void landau_drift_pairs(
    int64_t* start_a, const int64_t* start_a_shape,
    int64_t* start_b, const int64_t*,
    double* velocities_a, const int64_t* velocities_a_shape,
    double* velocities_b, const int64_t* velocities_b_shape,
    double* weights_a, const int64_t*,
    double* weights_b, const int64_t*,
    double* score_a, const int64_t* score_a_shape,
    double* score_b, const int64_t* score_b_shape,
    double* softening2, const int64_t*,
    int64_t same,
    double* drift_a, const int64_t* drift_a_shape,
    double* drift_b, const int64_t* drift_b_shape) {
    using plasmacoll::Vectors;
    const Vectors va(velocities_a, velocities_a_shape), vb(velocities_b, velocities_b_shape);
    const Vectors ga(score_a, score_a_shape), gb(score_b, score_b_shape);
    const Vectors da(drift_a, drift_a_shape);
    // the partners' drifts: of the same species when a and b are one
    const Vectors db = same != 0 ? da : Vectors(drift_b, drift_b_shape);
#pragma omp parallel
    {
        std::vector<double> buffer;
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < start_a_shape[0] - 1; ++c) {
            const int64_t a = start_a[c], b = start_b[c], count_b = start_b[c + 1] - b;
            buffer.resize(static_cast<size_t>(3 * count_b));
            plasmacoll::cell_drift(va.from(a), ga.from(a), weights_a + a, start_a[c + 1] - a,
                                   vb.from(b), gb.from(b), weights_b + b, count_b, softening2[c],
                                   same != 0, da.from(a), db.from(b), buffer.data());
        }
    }
}
