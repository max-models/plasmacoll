// The CUDA version (GPU) of the mcc_collide kernel; mcc_collide_numpy.py next to this
// file is the NumPy version (CPU) and documents the arguments and the algorithm.
// One thread per candidate (launch with n_threads = the number of candidates), or, with
// `speed_limit` >= 0, one per marker: see below.
//
// Differences from the CPU version, which loops over the candidates:
//  * `alive` (one byte per marker, or empty for all) is read here, so the caller
//    needs no compaction of the candidates (which would synchronize with the host);
//  * the counters are summed per block in shared memory and added to `counts` once
//    per block; the events are appended through an atomic counter kept in
//    counts[num_processes + 2] (their order is not that of the candidates), and
//    `energy_change[0]` is summed per block;
//  * the weight sums per process are summed per block in shared memory as well;
//  * `product_mass_at` (num_processes, 3): the mass that the products of a process move with at
//    the three velocities of an event, per unit weight of the marker; their kinetic energy
//    is added to `energy_change` (the caller of the CPU version sums the products it makes);
//  * `counts`, `weight_sums` and `energy_change` must be zeroed before the launch;
//  * with `speed_limit` (m/s) >= 0 the kernel looks at every marker and `candidates` is not
//    read. A marker up to that speed whose random number is above the probability of `nu_max`
//    cannot collide and is left at once; a faster one, for which `nu_max` is no bound, is
//    always a candidate. So the limit changes the work and not the collisions, and may come
//    from an earlier step. The density and the temperature must be uniform, `stratum` -1;
//  * `largest_square[0]`, zero before the launch, gets the bits of the largest squared speed of
//    the living markers before the collisions (only with `speed_limit` >= 0): the order of
//    positive doubles is that of their bits;
//  * an event without room in the event arrays does not happen and counts as a violation.
// The candidates are distinct markers, so the velocity writes do not race.
// A template over the element type Real of the velocity rows (float or double, the
// markers' precision, deduced by cunumpy's CudaKernelTemplate); the arithmetic is
// in double for both.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "plasmacoll/kernels/mcc_event.cuh"

#define MCC_MAX_PROCESSES 62

// The velocity of the partner of candidate c (marker i) from background b.
__device__ Vector3 mcc_partner(long long seed, long long i, long long b, long long c,
                               const Array1D<double>& background_thermal,
                               const Array2D<double>& background_drift,
                               const Array2D<double>& thermal_factor) {
    // normal n = 3 b + axis is half of pair n / 2
    double z[4];
    const long long pair = 3 * b / 2, odd = b % 2;
    cunumpy_normal2(seed, i, MCC_NEUTRAL + pair, &z[0], &z[1]);
    cunumpy_normal2(seed, i, MCC_NEUTRAL + 1 + pair, &z[2], &z[3]);
    const double thermal = thermal_factor.shape[1] == 0
                               ? background_thermal(b)
                               : background_thermal(b) * thermal_factor(b, c);
    return {background_drift(b, 0) + thermal * z[odd],
            background_drift(b, 1) + thermal * z[odd + 1],
            background_drift(b, 2) + thermal * z[odd + 2]};
}

__device__ void mcc_store(const Array2D<double>& rows, int first_row, long long column,
                          const Vector3& u) {
    rows(first_row, column) = u.x;
    rows(first_row + 1, column) = u.y;
    rows(first_row + 2, column) = u.z;
}

template <typename Real>
__global__
void mcc_collide(
    Array1D<Real> vx_all,
    Array1D<Real> vy_all,
    Array1D<Real> vz_all,
    long long stride,
    Array1D<double> weights,
    Array1D<long long> candidates,
    long long seed,
    double stratum,
    Array2D<double> density_factor,
    Array2D<double> thermal_factor,
    double nu_max,
    double dt,
    double mass,
    Array1D<double> background_mass,
    Array1D<double> background_thermal,
    Array2D<double> background_drift,
    Array1D<long long> kind,
    Array1D<long long> scattering,
    Array1D<long long> background,
    Array1D<long long> third_body,
    Array1D<double> density,
    Array1D<double> boost,
    Array1D<long long> recorded,
    Array1D<long long> removes,
    Array1D<double> lookup_mass,
    Array1D<double> loss,
    Array1D<double> threshold,
    Array1D<long long> sharing,
    Array1D<double> sharing_width,
    Array2D<double> product_mass,
    Array1D<long long> table_start,
    Array1D<long long> table_length,
    Array1D<double> table_energy,
    Array1D<double> table_sigmas,
    Array1D<long long> counts,
    Array1D<double> weight_sums,
    Array1D<long long> event_marker,
    Array1D<long long> event_process,
    Array2D<double> event_velocity,
    Array1D<double> energy_change,
    Array1D<signed char> alive,
    Array2D<double> product_mass_at,
    double speed_limit,
    Array1D<long long> largest_square
) {
    const long long num_processes = kind.shape[0];
    // the counts but that of the events, which is not summed per block
    __shared__ unsigned long long block_counts[2 * MCC_MAX_PROCESSES + 3];
    __shared__ double block_weights[MCC_MAX_PROCESSES];
    __shared__ double block_change[1];
    __shared__ unsigned long long block_largest[1];
    const bool every_marker = speed_limit >= 0.0;
    for (int k = threadIdx.x; k < 2 * num_processes + 3; k += blockDim.x) block_counts[k] = 0;
    for (int k = threadIdx.x; k < num_processes; k += blockDim.x) block_weights[k] = 0.0;
    if (threadIdx.x == 0) {
        block_change[0] = 0.0;
        block_largest[0] = 0;
    }
    __syncthreads();

    const long long c = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    double change = 0.0;
    if (c < (every_marker ? weights.shape[0] : candidates.shape[0])) {
        const long long i = every_marker ? c : candidates(c), at = i * stride;
        bool drawn_one = alive.shape[0] == 0 || alive(i) != 0;
        Vector3 v{0.0, 0.0, 0.0};
        cunumpy_u32x4 process{};
        // the probability to be a candidate
        double candidate = 0.0;
        if (drawn_one) {
            v = {(double)vx_all(at), (double)vy_all(at), (double)vz_all(at)};
            process = cunumpy_random_bits(seed, i, MCC_PROCESS);
            candidate = -expm1(-nu_max * dt);
            if (every_marker) {
                const double speed2 = square(v);
                if (speed2 > 0.0)
                    atomicMax(&block_largest[0], (unsigned long long)__double_as_longlong(speed2));
                if (!(speed2 <= speed_limit * speed_limit)) candidate = 1.0;
                drawn_one = first_uniform(process) < candidate;
            }
        }
        if (drawn_one) {
            double frequency[MCC_MAX_PROCESSES];
            double total = 0.0;
            // the partner of the background of the last process looked at
            Vector3 w{0.0, 0.0, 0.0};
            long long drawn = -1;
            for (long long p = 0; p < num_processes; ++p) {
                const long long b = background(p);
                if (b != drawn) {
                    w = mcc_partner(seed, i, b, c, background_thermal, background_drift,
                                    thermal_factor);
                    drawn = b;
                }
                const double speed = sqrt(square(v - w));
                const double energy =
                    0.5 * lookup_mass(p) * speed * speed / PLASMACOLL_ELEMENTARY_CHARGE;
                const double sigma = table_sigma(energy, table_energy, table_sigmas,
                                                 table_start(p), table_length(p), threshold(p));
                double local = density(p);
                if (density_factor.shape[1] != 0) {
                    local *= density_factor(b, c);
                    if (third_body(p) >= 0) local *= density_factor(third_body(p), c);
                }
                frequency[p] = local * sigma * speed;
                total += frequency[p];
            }
            const bool bounded = !every_marker || candidate < 1.0;
            if (bounded && total > nu_max * (1.0 + 1.0e-9))
                atomicAdd(&block_counts[num_processes + 1], 1ull);
            // a collision with probability 1 - exp(-total dt) per step, whatever the bound; the
            // process then in proportion to its frequency
            const double collision = -expm1(-total * dt);
            double fraction_of_bound = first_uniform(process);
            if (stratum >= 0.0) {
                fraction_of_bound = stratum + 0.6180339887498949 * (double)c;
                fraction_of_bound -= floor(fraction_of_bound);
            }
            // a marker that was drawn by this number has it below `candidate` already
            const double reach =
                every_marker ? fraction_of_bound : fraction_of_bound * candidate;
            long long chosen = -1;
            if (reach < collision) {
                // a total above the bound: every candidate collides
                const double selection = reach / lesser(collision, candidate) * total;
                double cumulative = 0.0;
                for (long long p = 0; p < num_processes && chosen < 0; ++p) {
                    cumulative += frequency[p];
                    if (selection < cumulative) chosen = p;
                }
            }
            if (chosen < 0) {
                atomicAdd(&block_counts[num_processes], 1ull);
            } else {
                const long long p = chosen;
                const long long b = background(p);
                if (b != drawn)
                    w = mcc_partner(seed, i, b, c, background_thermal, background_drift,
                                    thermal_factor);
                const MccProcess law{kind(p), scattering(p), sharing(p), lookup_mass(p), loss(p),
                                     sharing_width(p), background_mass(b),
                                     product_mass(p, 0), product_mass(p, 1)};
                const MccEvent event =
                    mcc_event(law, mass, v, w, second_uniform(process), seed, i);
                // a forced event only makes products: the marker stays as it is
                const bool forced =
                    boost(p) > 1.0 &&
                    !(first_uniform(cunumpy_random_bits(seed, i, MCC_FORCED)) * boost(p) < 1.0);
                long long slot = -1;
                if (recorded(p))
                    slot = (long long)cunumpy_atomic_add(
                        (unsigned long long*)&counts(num_processes + 2), 1ull);
                const bool lost = slot >= event_marker.shape[0];
                if (lost) atomicAdd(&block_counts[num_processes + 1], 1ull);
                if (recorded(p) && !lost) {
                    event_marker(slot) = i;
                    event_process(slot) = forced ? p + num_processes : p;
                    mcc_store(event_velocity, 0, slot, w);
                    mcc_store(event_velocity, 3, slot, event.first);
                    mcc_store(event_velocity, 6, slot, event.second);
                    // a velocity without a product is not defined for every process
                    const Vector3 made[3] = {w, event.first, event.second};
                    for (int k = 0; k < 3; ++k)
                        if (product_mass_at(p, k) != 0.0)
                            change += 0.5 * product_mass_at(p, k) * weights(i) * square(made[k]);
                }
                if (lost) {
                    // no room for its products: the marker stays as it is
                } else if (forced) {
                    atomicAdd(&block_counts[num_processes + 3 + p], 1ull);
                } else {
                    atomicAdd(&block_counts[p], 1ull);
                    cunumpy_atomic_add(&block_weights[p], weights(i));
                    const double after = removes(p) ? 0.0 : square(event.incident);
                    change += 0.5 * mass * weights(i) * (after - square(v));
                    if (!removes(p)) {
                        vx_all(at) = (Real)event.incident.x;
                        vy_all(at) = (Real)event.incident.y;
                        vz_all(at) = (Real)event.incident.z;
                    }
                }
            }
        }
    }
    if (change != 0.0) cunumpy_atomic_add(&block_change[0], change);
    __syncthreads();
    if (threadIdx.x == 0 && block_change[0] != 0.0)
        cunumpy_atomic_add(&energy_change(0), block_change[0]);
    if (threadIdx.x == 0 && block_largest[0] != 0)
        atomicMax((unsigned long long*)&largest_square(0), block_largest[0]);
    for (int k = threadIdx.x; k < 2 * num_processes + 3; k += blockDim.x)
        if (block_counts[k]) cunumpy_atomic_add((unsigned long long*)&counts(k), block_counts[k]);
    for (int k = threadIdx.x; k < num_processes; k += blockDim.x)
        if (block_weights[k] != 0.0) cunumpy_atomic_add(&weight_sums(k), block_weights[k]);
}
