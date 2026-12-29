// The regularised density of every marker at its own velocity, each pair of a cell once.
//
// The C++ version (CPU); landau_density_pairs_pyccel.py next to this file has the same arguments and
// documents them. See fast_math.hpp for the vectorised sums.

#include "plasmacoll/kernels/fast_math.hpp"

#include <cstdint>
#include <vector>

#include "plasmacoll/kernels/marker_rows.hpp"

extern "C" void landau_density_pairs(
    int64_t* cell_start, const int64_t* cell_start_shape,
    double* velocities, const int64_t* velocities_shape,
    double* weights, const int64_t*,
    double* inv_two_eps2, const int64_t*,
    double* density, const int64_t*) {
    const plasmacoll::Rows<double> v(velocities, velocities_shape);
#pragma omp parallel
    {
        std::vector<double> buffer;
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < cell_start_shape[0] - 1; ++c) {
            const int64_t first = cell_start[c], count = cell_start[c + 1] - first;
            const double a = inv_two_eps2[c];
            const double* const x = v.x + first;
            const double* const y = v.y + first;
            const double* const z = v.z + first;
            const double* const w = weights + first;
            double* const f = density + first;
            buffer.resize(static_cast<size_t>(count));
            // the Gaussians of a marker with those after it
            double* const gauss = buffer.data();
            for (int64_t p = 0; p < count; ++p) f[p] = w[p];
            for (int64_t p = 0; p < count; ++p) {
                const double vx = x[p], vy = y[p], vz = z[p], wp = w[p];
#pragma omp simd
                for (int64_t q = p + 1; q < count; ++q) {
                    const double ux = vx - x[q], uy = vy - y[q], uz = vz - z[q];
                    gauss[q] = plasmacoll::exp_negative(-a * (ux * ux + uy * uy + uz * uz));
                }
                double total = 0.0;
#pragma omp simd reduction(+ : total)
                for (int64_t q = p + 1; q < count; ++q) {
                    total += w[q] * gauss[q];
                    f[q] += wp * gauss[q];
                }
                f[p] += total;
            }
        }
    }
}
