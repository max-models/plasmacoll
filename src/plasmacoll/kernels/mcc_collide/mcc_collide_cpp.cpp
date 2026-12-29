// The null-collision Monte Carlo step of the candidates of one species.
//
// The C++ version (CPU); mcc_collide_numpy.py next to this file has the same arguments and
// documents them. Two passes over the processes of a candidate: the frequencies and their
// sum, then the draw. The loop over the candidates is serial, so the events keep the order
// of their markers. The numbers that every candidate needs are drawn for a block of candidates
// at once (vectorised), those of a collision when it happens. The arithmetic is in double for
// float32 velocities too.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "plasmacoll/kernels/draw_blocks.hpp"
#include "plasmacoll/kernels/mcc_event.cuh"

namespace {

constexpr double GOLDEN_STEP = 0.6180339887498949;

void store(double* rows, int64_t room, int64_t first_row, int64_t column, const Vector3& u) {
    rows[first_row * room + column] = u.x;
    rows[(first_row + 1) * room + column] = u.y;
    rows[(first_row + 2) * room + column] = u.z;
}

}  // namespace

template <typename S>
void mcc_collide(
    S* vx_all, const int64_t*,
    S* vy_all, const int64_t*,
    S* vz_all, const int64_t*,
    int64_t stride,
    double* weights, const int64_t*,
    int64_t* candidates, const int64_t* candidates_shape,
    int64_t seed,
    double stratum,
    double* density_factor, const int64_t* density_factor_shape,
    double* thermal_factor, const int64_t* thermal_factor_shape,
    double nu_max,
    double dt,
    double mass,
    double* background_mass, const int64_t* background_mass_shape,
    double* background_thermal, const int64_t*,
    double* background_drift, const int64_t*,
    int64_t* kind, const int64_t* kind_shape,
    int64_t* scattering, const int64_t*,
    int64_t* background, const int64_t*,
    int64_t* third_body, const int64_t*,
    double* density, const int64_t*,
    double* boost, const int64_t*,
    int64_t* recorded, const int64_t*,
    int64_t* removes, const int64_t*,
    double* lookup_mass, const int64_t*,
    double* loss, const int64_t*,
    double* threshold, const int64_t*,
    int64_t* sharing, const int64_t*,
    double* sharing_width, const int64_t*,
    double* product_mass, const int64_t*,
    int64_t* table_start, const int64_t*,
    int64_t* table_length, const int64_t*,
    double* table_energy, const int64_t*,
    double* table_sigmas, const int64_t*,
    int64_t* counts, const int64_t*,
    double* weight_sums, const int64_t*,
    int64_t* event_marker, const int64_t*,
    int64_t* event_process, const int64_t*,
    double* event_velocity, const int64_t* event_velocity_shape,
    double* energy_change, const int64_t*) {
    const int64_t num_candidates = candidates_shape[0];
    const int64_t num_processes = kind_shape[0];
    const int64_t num_backgrounds = background_mass_shape[0];
    const int64_t room = event_velocity_shape[1];
    const int64_t factors = density_factor_shape[1];  // 0: every background is uniform
    const int64_t thermal_factors = thermal_factor_shape[1];
    const HostArray<double> energies{table_energy, 0}, sigmas{table_sigmas, 0};
    std::vector<double> frequency(static_cast<size_t>(num_processes));
    std::vector<Vector3> partner(static_cast<size_t>(num_backgrounds));
    const double candidate = -std::expm1(-nu_max * dt);  // the probability of a candidate
    int64_t num_events = 0;
    double change = 0.0;
    using plasmacoll::LANES;
    uint64_t stream[LANES] = {};
    double process[LANES], share[LANES];
    // one more than used for an odd number: they come in pairs
    std::vector<double> normals(static_cast<size_t>((3 * num_backgrounds + 1) * LANES));
    for (int64_t c = 0; c < num_candidates; ++c) {
        const int64_t i = candidates[c], at = i * stride;
        const Vector3 v{static_cast<double>(vx_all[at]), static_cast<double>(vy_all[at]),
                        static_cast<double>(vz_all[at])};
        const int64_t lane = c % LANES;
        if (lane == 0) {
            for (int64_t l = 0; l < std::min<int64_t>(LANES, num_candidates - c); ++l)
                stream[l] = static_cast<uint64_t>(candidates[c + l]);
            plasmacoll::uniform_block(seed, stream, MCC_PROCESS, process, share);
            // normal n = 3 b + axis is half of pair n / 2
            for (int64_t n = 0; n < 3 * num_backgrounds; n += 2) {
                double* const z = normals.data() + n * LANES;
                plasmacoll::normal_block(seed, stream, MCC_NEUTRAL + n / 2, z, z + LANES);
            }
        }
        for (int64_t b = 0; b < num_backgrounds; ++b) {
            const double* const drift = background_drift + 3 * b;
            const double* const normal = normals.data() + 3 * b * LANES + lane;
            const double thermal =
                thermal_factors == 0 ? background_thermal[b]
                                     : background_thermal[b] * thermal_factor[b * thermal_factors + c];
            partner[b] = {drift[0] + thermal * normal[0], drift[1] + thermal * normal[LANES],
                          drift[2] + thermal * normal[2 * LANES]};
        }
        double total = 0.0;
        for (int64_t p = 0; p < num_processes; ++p) {
            const double speed = std::sqrt(square(v - partner[background[p]]));
            const double energy =
                0.5 * lookup_mass[p] * speed * speed / PLASMACOLL_ELEMENTARY_CHARGE;
            double local = density[p];
            if (factors != 0) {
                local *= density_factor[background[p] * factors + c];
                if (third_body[p] >= 0) local *= density_factor[third_body[p] * factors + c];
            }
            frequency[p] = local * speed *
                           table_sigma(energy, energies, sigmas, table_start[p], table_length[p],
                                       threshold[p]);
            total += frequency[p];
        }
        if (total > nu_max * (1.0 + 1.0e-9)) counts[num_processes + 1] += 1;
        // a collision with probability 1 - exp(-total dt) per step, whatever the bound; the
        // process then in proportion to its frequency
        const double collision = -std::expm1(-total * dt);
        double fraction_of_bound = process[lane];
        if (stratum >= 0.0) {
            fraction_of_bound = stratum + GOLDEN_STEP * static_cast<double>(c);
            fraction_of_bound -= std::floor(fraction_of_bound);
        }
        const double reach = fraction_of_bound * candidate;
        int64_t chosen = -1;
        if (reach < collision) {
            // a total above the bound: every candidate collides
            const double selection = reach / std::min(collision, candidate) * total;
            double cumulative = 0.0;
            for (int64_t p = 0; p < num_processes && chosen < 0; ++p) {
                cumulative += frequency[p];
                if (selection < cumulative) chosen = p;
            }
        }
        if (chosen < 0) {
            counts[num_processes] += 1;
            continue;
        }
        const int64_t p = chosen;
        const Vector3& w = partner[background[p]];
        const MccProcess law{kind[p], scattering[p], sharing[p], lookup_mass[p], loss[p],
                             sharing_width[p], background_mass[background[p]],
                             product_mass[2 * p], product_mass[2 * p + 1]};
        const MccEvent event = mcc_event(law, mass, v, w, share[lane], seed, i);
        // a forced event only makes products: the marker stays as it is
        const bool forced = boost[p] > 1.0 &&
                            !(first_uniform(cunumpy_random_bits(seed, i, MCC_FORCED)) * boost[p] < 1.0);
        if (recorded[p]) {
            event_marker[num_events] = i;
            event_process[num_events] = forced ? p + num_processes : p;
            store(event_velocity, room, 0, num_events, w);
            store(event_velocity, room, 3, num_events, event.first);
            store(event_velocity, room, 6, num_events, event.second);
            num_events += 1;
        }
        if (forced) {
            counts[num_processes + 3 + p] += 1;
            continue;
        }
        counts[p] += 1;
        weight_sums[p] += weights[i];
        const double after = removes[p] ? 0.0 : square(event.incident);
        change += 0.5 * mass * weights[i] * (after - square(v));
        if (!removes[p]) {
            vx_all[at] = static_cast<S>(event.incident.x);
            vy_all[at] = static_cast<S>(event.incident.y);
            vz_all[at] = static_cast<S>(event.incident.z);
        }
    }
    energy_change[0] += change;
    counts[num_processes + 2] += num_events;
}
