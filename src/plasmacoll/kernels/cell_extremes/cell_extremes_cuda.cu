// The CUDA version (GPU) of the cell_extremes kernel; cell_extremes_numpy.py next to this
// file is the NumPy version (CPU), with the same arguments. One thread per cell.
#include "cunumpy/array_view.cuh"

template <typename Real, typename Weight>
__global__
void cell_extremes(
    Array1D<long long> cell_start,
    Array2D<Real> velocities,
    Array1D<Weight> weights,
    Array2D<double> mean,
    Array1D<double> spread,
    Array1D<double> weight_max,
    Array1D<long long> invalid
) {
    const long long cell = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (cell >= mean.shape[1]) return;
    const long long first = cell_start(cell), last = cell_start(cell + 1);
    double sum[3] = {0.0, 0.0, 0.0}, heaviest = 0.0;
    // a sum of zeros of the finite numbers, NaN with one that is not
    double finite = 0.0;
    bool negative = false;
    for (long long i = first; i < last; ++i) {
        const double w = weights(i);
        for (int d = 0; d < 3; ++d) {
            const double v = velocities(d, i);
            sum[d] += v;
            finite += 0.0 * v;
        }
        finite += 0.0 * w;
        negative = negative || w < 0.0;
        heaviest = heaviest < w ? w : heaviest;
    }
    const double count = last > first ? (double)(last - first) : 1.0;
    for (int d = 0; d < 3; ++d) mean(d, cell) = sum[d] / count;
    double farthest = 0.0;
    for (long long i = first; i < last; ++i) {
        double square = 0.0;
        for (int d = 0; d < 3; ++d) {
            const double difference = (double)velocities(d, i) - mean(d, cell);
            square += difference * difference;
        }
        farthest = farthest < square ? square : farthest;
    }
    spread(cell) = sqrt(farthest);
    weight_max(cell) = heaviest;
    invalid(cell) = finite == 0.0 ? (negative ? 2 : 0) : 1;
}
