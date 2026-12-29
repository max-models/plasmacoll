// The kinematics of one Monte Carlo collision with a neutral: the same code in the C++ and the
// CUDA versions of mcc_collide (mcc_collide_numpy.py documents the arguments).
#ifndef PLASMACOLL_MCC_EVENT_CUH
#define PLASMACOLL_MCC_EVENT_CUH

#include "plasmacoll/kernels/collision_math.cuh"

// The kinds of processes, by their kinematics.
enum MccKind {
    MCC_SCATTER = 0,         // elastic, (de-)excitation, dissociation
    MCC_BACKSCATTER = 1,
    MCC_IONIZATION = 2,      // by the electron's own species
    MCC_ION_IONIZATION = 3,  // by another species
    MCC_BEAM_IONIZATION = 4,
    MCC_DETACHMENT = 5,
    MCC_DISSOCIATIVE_RECOMBINATION = 6,
    MCC_TRANSFER = 7  // the products take the velocities of the marker and the neutral
};
// The counters of the random numbers of a marker; from MCC_NEUTRAL those of the neutrals.
enum MccDraw { MCC_PROCESS = 0, MCC_ANGLE = 1, MCC_SECOND_ANGLE = 2, MCC_NEUTRAL = 3 };
#define MCC_FORCED (1ull << 40)  // whether an event of a boosted process is a forced one

struct MccProcess {
    long long kind, scattering, sharing;
    double lookup_mass;    // of the energy the cross section is looked up at
    double loss;           // J, negative if gained
    double sharing_width;  // J
    double neutral_mass;
    double first_mass, second_mass;  // of the products `first` and `second`, 0 for none
};

struct MccEvent {
    Vector3 incident;       // the new velocity of the marker (the old one if it is removed)
    Vector3 first, second;  // of the products, see mcc_collide_numpy.py
};

// Marker i with velocity v collides with a neutral of velocity w; `share` is uniform.
__device__ __forceinline__ MccEvent mcc_event(const MccProcess& process, double mass,
                                              const Vector3& v, const Vector3& w, double share,
                                              long long seed, long long i) {
    const double q = PLASMACOLL_ELEMENTARY_CHARGE;
    const double neutral_mass = process.neutral_mass, total_mass = mass + neutral_mass;
    const double reduced_mass = mass * neutral_mass / total_mass;
    const Vector3 relative = v - w;
    const double speed_squared = square(relative), g = sqrt(speed_squared);
    const Vector3 center = (1.0 / total_mass) * (mass * v + neutral_mass * w);
    MccEvent event{v, v, w};
    switch (process.kind) {
        case MCC_SCATTER: {
            const double energy = 0.5 * process.lookup_mass * speed_squared / q;
            const double new_speed =
                sqrt(greater(speed_squared - 2.0 * process.loss / reduced_mass, 0.0));
            const Vector3 along = scattered(process.scattering, energy,
                                            cunumpy_random_bits(seed, i, MCC_ANGLE),
                                            unit_vector(relative, g));
            event.incident = center + (neutral_mass / total_mass * new_speed) * along;
            break;
        }
        case MCC_BACKSCATTER:
            event.incident = center - (neutral_mass / total_mass) * relative;
            break;
        case MCC_IONIZATION: {
            const double residual = greater(0.5 * mass * speed_squared - process.loss, 0.0);
            const double part =
                secondary_share(process.sharing, process.sharing_width, residual, share);
            const double primary = (1.0 - part) * residual, secondary = part * residual;
            const Vector3 axis = unit_vector(relative, g);
            event.incident =
                w + sqrt(2.0 * primary / mass) *
                        scattered(process.scattering, primary / q,
                                  cunumpy_random_bits(seed, i, MCC_ANGLE), axis);
            event.first =
                w + sqrt(2.0 * secondary / process.first_mass) *
                        scattered(process.scattering, secondary / q,
                                  cunumpy_random_bits(seed, i, MCC_SECOND_ANGLE), axis);
            break;
        }
        case MCC_ION_IONIZATION: {
            const double residual =
                greater(0.5 * reduced_mass * speed_squared - process.loss, 0.0);
            const double secondary =
                residual * secondary_share(process.sharing, process.sharing_width, residual, share);
            const Vector3 apart = sqrt(2.0 * (residual - secondary) / reduced_mass) *
                                  unit_vector(relative, g);
            event.incident = center + (neutral_mass / total_mass) * apart;
            event.second = center - (mass / total_mass) * apart;
            event.first = center + sqrt(2.0 * secondary / process.first_mass) *
                                       isotropic(cunumpy_random_bits(seed, i, MCC_ANGLE));
            break;
        }
        case MCC_BEAM_IONIZATION:
            if (process.first_mass > 0.0) {
                const double width = process.sharing_width;
                const double most = 2.0 * process.first_mass * speed_squared;
                const double energy = width * tan(share * atan(most / width));
                event.first = w + sqrt(2.0 * energy / process.first_mass) *
                                      isotropic(cunumpy_random_bits(seed, i, MCC_ANGLE));
            }
            break;
        case MCC_DETACHMENT: {
            const double residual =
                greater(0.5 * reduced_mass * speed_squared - process.loss, 0.0);
            event.first = center + sqrt(2.0 * residual / process.first_mass) *
                                       isotropic(cunumpy_random_bits(seed, i, MCC_ANGLE));
            break;
        }
        case MCC_DISSOCIATIVE_RECOMBINATION: {
            // the fragments fly apart back to back with the energy left (loss = -release)
            const double first = process.first_mass, second = process.second_mass;
            const double whole = first + second;
            const Vector3 middle = (1.0 / whole) * (mass * v + neutral_mass * w);
            const double energy =
                greater(0.5 * mass * square(v) + 0.5 * neutral_mass * square(w) - process.loss -
                            0.5 * whole * square(middle), 0.0);
            const Vector3 apart = sqrt(2.0 * energy * whole / (first * second)) *
                                  isotropic(cunumpy_random_bits(seed, i, MCC_ANGLE));
            event.first = middle + (second / whole) * apart;
            event.second = middle - (first / whole) * apart;
            break;
        }
        default:  // MCC_TRANSFER
            break;
    }
    return event;
}

#endif
