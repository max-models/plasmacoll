// The reactions of the markers of one cell: the same code in the C++ and the CUDA versions of
// react_collide (react_collide_numpy.py documents the arguments).
#ifndef PLASMACOLL_REACT_CELL_CUH
#define PLASMACOLL_REACT_CELL_CUH

#include "plasmacoll/kernels/collision_math.cuh"

// The kinds of plasmacoll.reactions.
enum ReactionKind {
    REACT_ELASTIC = 0,
    REACT_CHARGE_TRANSFER = 1,
    REACT_NEUTRALIZATION = 2,
    REACT_RECOMBINATION = 3,
    REACT_DETACHMENT = 4,
    REACT_ELECTRON_IONIZATION = 5,
    REACT_ION_IONIZATION = 6
};
// The purposes of the random numbers of a candidate (draws.cuh).
enum ReactDraw { REACT_CANDIDATE = 0, REACT_ANGLE = 1, REACT_SECOND_ANGLE = 2, REACT_SHARE = 3 };

struct ReactionLaw {
    long long kind, scattering, sharing;
    bool same;
    double mass_a, mass_b;
    double energy_mass;     // of the energy the cross section is looked up at
    double threshold;       // of the cross section, eV
    double loss, release;   // J
    double sharing_width;   // J
    double split_a, split_b;     // the masses the products of a neutralization fly apart with
    double product_mass[3];      // of the velocities an event writes, 0 for none
};

template <typename Constants>
__device__ __forceinline__ ReactionLaw make_reaction(long long kind, long long scattering,
                                                     long long sharing, long long same,
                                                     const Constants& c) {
    return {kind, scattering, sharing, same != 0, c(0), c(1), c(2), c(3), c(4), c(5),
            c(6), c(7), c(8), {c(9), c(10), c(11)}};
}

template <typename Velocities>
__device__ __forceinline__ Vector3 velocity_of(const Velocities& v, long long i) {
    return {(double)v(0, i), (double)v(1, i), (double)v(2, i)};
}

// Give the weight `weight` of marker i the velocity u: the whole marker, or a part that is
// split off. Returns whether it was split.
template <typename Real, typename Weight, typename Velocities, typename Weights>
__device__ __forceinline__ bool change_marker(const Velocities& v, const Weights& w, long long i,
                                              double weight, const Vector3& u) {
    if ((double)w(i) <= weight) {
        v(0, i) = (Real)u.x;
        v(1, i) = (Real)u.y;
        v(2, i) = (Real)u.z;
        return false;
    }
    w(i) = (Weight)((double)w(i) - weight);
    return true;
}

template <typename Weight, typename Weights>
__device__ __forceinline__ void take_weight(const Weights& w, long long i, double weight) {
    const double left = w(i);
    w(i) = left <= weight ? (Weight)0 : (Weight)(left - weight);
}

template <typename Real, typename Weight, typename Integers, typename Velocities,
          typename Weights, typename Table, typename Doubles, typename Events>
__device__ void react_cell(long long cell, const ReactionLaw& law, long long seed,
                           const Integers& offsets, const Integers& every_pair,
                           const Integers& start_a, const Integers& start_b,
                           const Velocities& va, const Velocities& vb, const Weights& wa,
                           const Weights& wb, const Doubles& bound, const Doubles& weight_max,
                           const Table& energies, const Table& sigmas, long long table_length,
                           const Integers& counts, const Integers& violations,
                           const Integers& below, const Doubles& energy_change,
                           const Integers& event_a, const Integers& event_b,
                           const Integers& event_split, const Doubles& event_weight,
                           const Events& event_velocity) {
    const long long slots = offsets(cell), candidates = offsets(cell + 1) - slots;
    const long long first_a = start_a(cell), count_a = start_a(cell + 1) - first_a;
    const long long first_b = start_b(cell), count_b = start_b(cell + 1) - first_b;
    const bool every = every_pair(cell) != 0;
    const CellDraws draws = make_draws(seed, cell);
    const double total = law.mass_a + law.mass_b;
    const double reduced = law.mass_a * law.mass_b / total;
    if (every) {
        // the pairs wait in the slots of the events, of which there are never more
        long long n = slots;
        for (long long i = 0; i < count_a; ++i)
            for (long long j = law.same ? i + 1 : 0; j < count_b; ++j, ++n) {
                event_a(n) = first_a + i;
                event_b(n) = first_b + j;
            }
    }
    long long events = 0, exceeded = 0, forbidden = 0;
    double change = 0.0;
    for (long long k = 0; k < candidates; ++k) {
        const cunumpy_u32x4 bits = draws.bits(k, REACT_CANDIDATE);
        long long i, j;
        if (every) {
            // the pairs in a random order (Fisher-Yates)
            const long long n = slots + k + pick(bits.v[0], candidates - k);
            i = event_a(n);
            j = event_b(n);
            event_a(n) = event_a(slots + k);
            event_b(n) = event_b(slots + k);
        } else {
            i = pick(bits.v[0], count_a);
            if (law.same) {
                // among the other markers of the cell
                j = pick(bits.v[1], count_a - 1);
                if (j >= i) ++j;
            } else {
                j = pick(bits.v[1], count_b);
            }
            i += first_a;
            j += first_b;
        }
        const Vector3 v1 = velocity_of(va, i), v2 = velocity_of(vb, j);
        const Vector3 g = v1 - v2;
        const double speed = sqrt(square(g));
        const double lookup = 0.5 * law.energy_mass * speed * speed / PLASMACOLL_ELEMENTARY_CHARGE;
        const double sigma_g =
            table_sigma(lookup, energies, sigmas, 0, table_length, law.threshold) * speed;
        const double ratio = bound(cell) > 0.0 ? sigma_g / bound(cell) : 0.0;
        if (ratio > 1.0 + 1.0e-9) ++exceeded;
        const double w1 = wa(i), w2 = wb(j);
        const double weight = lesser(w1, w2);
        if (!(second_uniform(bits) * weight_max(cell) < ratio * greater(w1, w2)) || !(weight > 0.0))
            continue;
        const double available =
            0.5 * (law.kind == REACT_ELECTRON_IONIZATION ? law.mass_a : reduced) * speed * speed;
        if (law.loss > 0.0 && available < law.loss) {
            // a cross section non-zero below its threshold: no event, counted
            ++forbidden;
            continue;
        }
        const Vector3 centre = (law.mass_a / total) * v1 + (law.mass_b / total) * v2;
        const double residual = greater(available - law.loss, 0.0);
        Vector3 u[3] = {v1, v2, {0.0, 0.0, 0.0}};
        long long split = 0;
        bool uses_b = true;
        if (law.kind == REACT_ELASTIC || law.kind == REACT_CHARGE_TRANSFER) {
            const Vector3 turned =
                law.kind == REACT_ELASTIC
                    ? speed * scattered(law.scattering, lookup, draws.bits(k, REACT_ANGLE),
                                        unit_vector(g, speed))
                    : -1.0 * g;
            u[0] = centre + (law.mass_b / total) * turned;
            u[1] = centre - (law.mass_a / total) * turned;
            if (change_marker<Real, Weight>(va, wa, i, weight, u[0])) split += 1;
            if (change_marker<Real, Weight>(vb, wb, j, weight, u[1])) split += 2;
        } else if (law.kind == REACT_NEUTRALIZATION) {
            if (law.release > 0.0) {
                const double both = law.split_a + law.split_b;
                const double energy = 0.5 * reduced * speed * speed + law.release;
                const Vector3 apart = sqrt(2.0 * energy * both / (law.split_a * law.split_b)) *
                                      isotropic(draws.bits(k, REACT_ANGLE));
                u[0] = centre + (law.split_b / both) * apart;
                u[1] = centre - (law.split_a / both) * apart;
            }
            take_weight<Weight>(wa, i, weight);
            take_weight<Weight>(wb, j, weight);
        } else if (law.kind == REACT_RECOMBINATION) {
            take_weight<Weight>(wa, i, weight);
            take_weight<Weight>(wb, j, weight);
        } else if (law.kind == REACT_DETACHMENT) {
            u[2] = centre + sqrt(2.0 * residual / law.product_mass[2]) *
                                isotropic(draws.bits(k, REACT_ANGLE));
            take_weight<Weight>(wa, i, weight);
            uses_b = false;
        } else {
            double uniform = 0.0;
            if (law.sharing != SHARE_EQUAL) uniform = first_uniform(draws.bits(k, REACT_SHARE));
            const double secondary =
                secondary_share(law.sharing, law.sharing_width, residual, uniform) * residual;
            const double primary = residual - secondary;
            const double electron_speed = sqrt(2.0 * secondary / law.product_mass[2]);
            const Vector3 along = unit_vector(g, speed);
            if (law.kind == REACT_ELECTRON_IONIZATION) {
                u[0] = v2 + sqrt(2.0 * primary / law.mass_a) *
                                scattered(law.scattering, primary / PLASMACOLL_ELEMENTARY_CHARGE,
                                          draws.bits(k, REACT_ANGLE), along);
                u[2] = v2 + electron_speed *
                                scattered(law.scattering, secondary / PLASMACOLL_ELEMENTARY_CHARGE,
                                          draws.bits(k, REACT_SECOND_ANGLE), along);
            } else {
                const Vector3 apart = sqrt(2.0 * primary / reduced) * along;
                u[0] = centre + (law.mass_b / total) * apart;
                u[1] = centre - (law.mass_a / total) * apart;
                u[2] = centre + electron_speed * isotropic(draws.bits(k, REACT_ANGLE));
            }
            if (change_marker<Real, Weight>(va, wa, i, weight, u[0])) split += 1;
            take_weight<Weight>(wb, j, weight);
        }
        change -= 0.5 * weight * law.mass_a * square(v1);
        if (uses_b) change -= 0.5 * weight * law.mass_b * square(v2);
        const long long slot = slots + events;
        for (int n = 0; n < 3; ++n) {
            change += 0.5 * weight * law.product_mass[n] * square(u[n]);
            event_velocity(3 * n, slot) = u[n].x;
            event_velocity(3 * n + 1, slot) = u[n].y;
            event_velocity(3 * n + 2, slot) = u[n].z;
        }
        event_a(slot) = i;
        event_b(slot) = j;
        event_split(slot) = split;
        event_weight(slot) = weight;
        ++events;
    }
    for (long long n = slots + events; n < slots + candidates; ++n) event_a(n) = -1;
    counts(cell) = events;
    violations(cell) = exceeded;
    below(cell) = forbidden;
    energy_change(cell) = change;
}

#endif
