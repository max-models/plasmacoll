// The reactions of the markers of two species, per cell.
//
// The C++ version (CPU); react_collide_numpy.py next to this file has the same arguments and
// documents them.

#include <cstdint>

#include "plasmacoll/kernels/react_cell.cuh"

template <typename S, typename W>
void react_collide(
    int64_t* offsets, const int64_t*,
    int64_t* every_pair, const int64_t* every_pair_shape,
    int64_t* start_a, const int64_t*,
    int64_t* start_b, const int64_t*,
    S* velocities_a, const int64_t* velocities_a_shape,
    S* velocities_b, const int64_t* velocities_b_shape,
    W* weights_a, const int64_t*,
    W* weights_b, const int64_t*,
    double* sigma_g_max, const int64_t*,
    double* weight_max, const int64_t*,
    double* table_energy, const int64_t* table_energy_shape,
    double* table_sigmas, const int64_t*,
    int64_t seed,
    int64_t kind,
    int64_t scattering,
    int64_t sharing,
    int64_t same,
    double* constants, const int64_t*,
    int64_t* counts, const int64_t*,
    int64_t* violations, const int64_t*,
    int64_t* below, const int64_t*,
    double* energy_change, const int64_t*,
    int64_t* event_a, const int64_t*,
    int64_t* event_b, const int64_t*,
    int64_t* event_split, const int64_t*,
    double* event_weight, const int64_t*,
    double* event_velocity, const int64_t* event_velocity_shape) {
    using Integers = HostArray<int64_t>;
    using Doubles = HostArray<double>;
    const HostArray<S> va{velocities_a, velocities_a_shape[1]};
    const HostArray<S> vb = same ? va : HostArray<S>{velocities_b, velocities_b_shape[1]};
    const HostArray<W> wa{weights_a, 0}, wb = same ? wa : HostArray<W>{weights_b, 0};
    const ReactionLaw law =
        make_reaction(kind, scattering, sharing, same, Doubles{constants, 0});
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t c = 0; c < every_pair_shape[0]; ++c)
        react_cell<S, W>(c, law, seed, Integers{offsets, 0}, Integers{every_pair, 0},
                         Integers{start_a, 0}, Integers{start_b, 0}, va, vb, wa, wb,
                         Doubles{sigma_g_max, 0}, Doubles{weight_max, 0}, Doubles{table_energy, 0},
                         Doubles{table_sigmas, 0}, table_energy_shape[0], Integers{counts, 0},
                         Integers{violations, 0}, Integers{below, 0}, Doubles{energy_change, 0},
                         Integers{event_a, 0}, Integers{event_b, 0}, Integers{event_split, 0},
                         Doubles{event_weight, 0}, Doubles{event_velocity, event_velocity_shape[1]});
}
