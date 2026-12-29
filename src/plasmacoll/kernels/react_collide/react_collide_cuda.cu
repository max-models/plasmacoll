// The CUDA version (GPU) of the react_collide kernel; react_collide_numpy.py next to this
// file is the NumPy version (CPU), with the same arguments. One thread per cell: the cell's
// candidates, one after the other.
// A template over the element types Real of the velocities and Weight of the weights (float
// or double, the markers' precision, deduced by cunumpy's CudaKernelTemplate); the
// arithmetic is in double for both.
#include "cunumpy/array_view.cuh"
#include "plasmacoll/kernels/react_cell.cuh"

template <typename Real, typename Weight>
__global__
void react_collide(
    Array1D<long long> offsets,
    Array1D<long long> every_pair,
    Array1D<long long> start_a,
    Array1D<long long> start_b,
    Array2D<Real> velocities_a,
    Array2D<Real> velocities_b,
    Array1D<Weight> weights_a,
    Array1D<Weight> weights_b,
    Array1D<double> sigma_g_max,
    Array1D<double> weight_max,
    Array1D<double> table_energy,
    Array1D<double> table_sigmas,
    long long seed,
    long long kind,
    long long scattering,
    long long sharing,
    long long same,
    Array1D<double> constants,
    Array1D<long long> counts,
    Array1D<long long> violations,
    Array1D<long long> below,
    Array1D<double> energy_change,
    Array1D<long long> event_a,
    Array1D<long long> event_b,
    Array1D<long long> event_split,
    Array1D<double> event_weight,
    Array2D<double> event_velocity
) {
    const long long cell = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (cell >= every_pair.shape[0]) return;
    const ReactionLaw law = make_reaction(kind, scattering, sharing, same, constants);
    react_cell<Real, Weight>(cell, law, seed, offsets, every_pair, start_a, start_b,
                             velocities_a, same ? velocities_a : velocities_b, weights_a,
                             same ? weights_a : weights_b, sigma_g_max, weight_max, table_energy,
                             table_sigmas, table_energy.shape[0], counts, violations, below,
                             energy_change, event_a, event_b, event_split, event_weight,
                             event_velocity);
}
