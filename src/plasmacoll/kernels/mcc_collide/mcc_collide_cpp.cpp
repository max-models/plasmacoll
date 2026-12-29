// The null-collision Monte Carlo step of the candidates of one species.
//
// The C++ version (CPU); mcc_collide_numpy.py next to this file has the same arguments and
// documents them. Two passes over the processes of a candidate: the frequencies and their
// sum, then the draw. The loop over the candidates is serial, so the products keep the order
// of their parents. The numbers that every candidate needs are drawn for a block of candidates
// at once (vectorised), those of a collision when it happens. The arithmetic is in double for float32 velocities too.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "plasmacoll/kernels/draw_blocks.hpp"
#include "plasmacoll/kernels/draws.cuh"

namespace {

constexpr double ELEMENTARY_CHARGE = 1.602176634e-19;
constexpr double HARTREE_EV = 27.211386245988;
constexpr double PI = 3.14159265358979323846;
constexpr double GOLDEN_STEP = 0.6180339887498949;

enum Kind : int64_t { SCATTER = 0, BACKSCATTER = 1, IONIZATION = 2 };
enum Scattering : int64_t { ISOTROPIC = 0, VAHEDI_SURENDRA = 1, OKHRIMOVSKYY = 2 };
enum Sharing : int64_t { EQUAL = 0, UNIFORM = 1, OPAL = 2 };

struct Vector {
    double x, y, z;
};

inline double norm(const Vector& a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }

// The cross section at `energy` (eV): linear between points, held outside.
inline double cross_section(double energy, const double* table_energy, const double* table_sigma,
                            int64_t length, double threshold) {
    if (energy < threshold) return 0.0;
    const int64_t last = length - 1;
    if (energy <= table_energy[0]) return table_sigma[0];
    if (energy >= table_energy[last]) return table_sigma[last];
    int64_t low = 0, high = last;
    while (high - low > 1) {
        const int64_t middle = (low + high) / 2;
        if (table_energy[middle] <= energy) low = middle;
        else high = middle;
    }
    const double width = table_energy[high] - table_energy[low];
    if (width <= 0.0) return table_sigma[high];
    const double t = (energy - table_energy[low]) / width;
    return table_sigma[low] + t * (table_sigma[high] - table_sigma[low]);
}

// The cosine of the scattering angle of plasmacoll.mcc.scattering_cosine.
inline double cos_chi_of(int64_t model, double energy_ev, double uniform) {
    if (energy_ev < 0.0) energy_ev = 0.0;
    double cosine;
    if (model == VAHEDI_SURENDRA) {
        if (energy_ev < 1.0e-6) return 1.0 - 2.0 * uniform;
        cosine = (2.0 + energy_ev - 2.0 * std::pow(1.0 + energy_ev, uniform)) / energy_ev;
    } else if (model == OKHRIMOVSKYY) {
        const double scaled = 4.0 * energy_ev / HARTREE_EV;
        const double xi = scaled / (1.0 + scaled);
        cosine = 1.0 - 2.0 * uniform * (1.0 - xi) / (1.0 + xi * (1.0 - 2.0 * uniform));
    } else {
        return 1.0 - 2.0 * uniform;
    }
    return std::min(std::max(cosine, -1.0), 1.0);
}

// A unit vector at the model's angle about the unit vector g (isotropic: any).
inline Vector direction(int64_t model, double energy_ev, double u1, double u2, const Vector& g) {
    const double cos_chi = cos_chi_of(model, energy_ev, u1);
    const double sin_chi = std::sqrt(std::max(1.0 - cos_chi * cos_chi, 0.0));
    const double phi = 2.0 * PI * u2;
    const double a = sin_chi * std::cos(phi), b = sin_chi * std::sin(phi);
    if (model == ISOTROPIC) return {a, b, cos_chi};
    // first = axis x g / |axis x g|, axis the coordinate axis least aligned with g
    const double ax = std::abs(g.x) > 0.9 ? 0.0 : 1.0, ay = 1.0 - ax;
    Vector f{ay * g.z, -ax * g.z, ax * g.y - ay * g.x};
    const double length = norm(f);
    f = {f.x / length, f.y / length, f.z / length};
    const Vector s{g.y * f.z - g.z * f.y, g.z * f.x - g.x * f.z, g.x * f.y - g.y * f.x};
    return {cos_chi * g.x + a * f.x + b * s.x, cos_chi * g.y + a * f.y + b * s.y,
            cos_chi * g.z + a * f.z + b * s.z};
}

}  // namespace

template <typename S>
void mcc_collide(
    S* vx_all, const int64_t* vx_all_shape,
    S* vy_all, const int64_t* vy_all_shape,
    S* vz_all, const int64_t* vz_all_shape,
    double* weights, const int64_t* weights_shape,
    int64_t* candidates, const int64_t* candidates_shape,
    int64_t seed,
    double stratum,
    double* density_factor, const int64_t* density_factor_shape,
    double* thermal_factor, const int64_t* thermal_factor_shape,
    double nu_max,
    double dt,
    double mass,
    double* background_mass, const int64_t* background_mass_shape,
    double* background_thermal, const int64_t* background_thermal_shape,
    double* background_drift, const int64_t* background_drift_shape,
    int64_t* kind, const int64_t* kind_shape,
    int64_t* scattering, const int64_t* scattering_shape,
    int64_t* background, const int64_t* background_shape,
    double* density, const int64_t* density_shape,
    double* lookup_mass, const int64_t* lookup_mass_shape,
    double* loss, const int64_t* loss_shape,
    double* threshold, const int64_t* threshold_shape,
    int64_t* sharing, const int64_t* sharing_shape,
    double* sharing_width, const int64_t* sharing_width_shape,
    int64_t* table_start, const int64_t* table_start_shape,
    int64_t* table_length, const int64_t* table_length_shape,
    double* table_energy, const int64_t* table_energy_shape,
    double* table_sigma, const int64_t* table_sigma_shape,
    int64_t* counts, const int64_t* counts_shape,
    double* weight_sums, const int64_t* weight_sums_shape,
    int64_t* product_parent, const int64_t* product_parent_shape,
    double* product_electron, const int64_t* product_electron_shape,
    double* product_ion, const int64_t* product_ion_shape,
    double* energy_change, const int64_t* energy_change_shape) {
    const int64_t num_candidates = candidates_shape[0];
    const int64_t num_processes = kind_shape[0];
    const int64_t num_backgrounds = background_mass_shape[0];
    const int64_t room = product_electron_shape[1];
    const int64_t factors = density_factor_shape[1];  // 0: every background is uniform
    const int64_t thermal_factors = thermal_factor_shape[1];
    std::vector<double> frequency(static_cast<size_t>(num_processes));
    std::vector<Vector> partner(static_cast<size_t>(num_backgrounds));
    const double candidate = -std::expm1(-nu_max * dt);  // the probability of a candidate
    int64_t num_products = 0;
    double change = 0.0;
    using plasmacoll::LANES;
    uint64_t stream[LANES] = {};
    double process[LANES], share[LANES];
    // one more than used for an odd number: they come in pairs
    std::vector<double> normals(static_cast<size_t>((3 * num_backgrounds + 1) * LANES));
    for (int64_t c = 0; c < num_candidates; ++c) {
        const int64_t i = candidates[c];
        const double vx = vx_all[i], vy = vy_all[i], vz = vz_all[i];
        const int64_t lane = c % LANES;
        if (lane == 0) {
            for (int64_t l = 0; l < std::min<int64_t>(LANES, num_candidates - c); ++l)
                stream[l] = static_cast<uint64_t>(candidates[c + l]);
            plasmacoll::uniform_block(seed, stream, 0, process, share);
            // normal n = 3 b + axis is half of pair n / 2
            for (int64_t n = 0; n < 3 * num_backgrounds; n += 2) {
                double* const z = normals.data() + n * LANES;
                plasmacoll::normal_block(seed, stream, 3 + n / 2, z, z + LANES);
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
            const Vector& w = partner[background[p]];
            const double speed = norm({vx - w.x, vy - w.y, vz - w.z});
            const double energy = 0.5 * lookup_mass[p] * speed * speed / ELEMENTARY_CHARGE;
            const double local =
                factors == 0 ? density[p] : density[p] * density_factor[background[p] * factors + c];
            frequency[p] = local * speed *
                           cross_section(energy, table_energy + table_start[p],
                                         table_sigma + table_start[p], table_length[p], threshold[p]);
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
        counts[p] += 1;
        weight_sums[p] += weights[i];
        const Vector w = partner[background[p]];
        const Vector relative{vx - w.x, vy - w.y, vz - w.z};
        const double g = norm(relative);
        const double neutral_mass = background_mass[background[p]];
        const double total_mass = mass + neutral_mass;
        const double reduced_mass = mass * neutral_mass / total_mass;
        const Vector center{(mass * vx + neutral_mass * w.x) / total_mass,
                            (mass * vy + neutral_mass * w.y) / total_mass,
                            (mass * vz + neutral_mass * w.z) / total_mass};
        Vector unit{0.0, 0.0, 1.0};
        if (g > 0.0) unit = {relative.x / g, relative.y / g, relative.z / g};
        Vector v;
        const auto about = [&](double energy_ev, int purpose) {
            const cunumpy_u32x4 bits = cunumpy_random_bits(seed, i, purpose);
            return direction(scattering[p], energy_ev, first_uniform(bits), second_uniform(bits),
                             unit);
        };
        if (kind[p] == SCATTER) {
            const double lookup_energy = 0.5 * lookup_mass[p] * g * g / ELEMENTARY_CHARGE;
            const double new_speed = std::sqrt(std::max(g * g - 2.0 * loss[p] / reduced_mass, 0.0));
            const Vector d = about(lookup_energy, 1);
            const double factor = neutral_mass / total_mass * new_speed;
            v = {center.x + factor * d.x, center.y + factor * d.y, center.z + factor * d.z};
        } else if (kind[p] == BACKSCATTER) {
            const double factor = neutral_mass / total_mass;
            v = {center.x - factor * relative.x, center.y - factor * relative.y,
                 center.z - factor * relative.z};
        } else {
            const double residual = std::max(0.5 * mass * g * g - loss[p], 0.0);
            double fraction = 0.0;
            if (sharing[p] == EQUAL) {
                fraction = 0.5;
            } else if (sharing[p] == UNIFORM) {
                fraction = share[lane];
            } else if (residual > 0.0) {
                const double width = sharing_width[p];
                fraction = width * std::tan(share[lane] * std::atan(residual / (2.0 * width))) / residual;
            }
            const double primary_energy = (1.0 - fraction) * residual;
            const double secondary_energy = fraction * residual;
            const double primary_speed = std::sqrt(2.0 * primary_energy / mass);
            const double secondary_speed = std::sqrt(2.0 * secondary_energy / mass);
            const Vector first = about(primary_energy / ELEMENTARY_CHARGE, 1);
            const Vector second = about(secondary_energy / ELEMENTARY_CHARGE, 2);
            v = {w.x + primary_speed * first.x, w.y + primary_speed * first.y,
                 w.z + primary_speed * first.z};
            product_parent[num_products] = i;
            product_electron[num_products] = w.x + secondary_speed * second.x;
            product_electron[room + num_products] = w.y + secondary_speed * second.y;
            product_electron[2 * room + num_products] = w.z + secondary_speed * second.z;
            product_ion[num_products] = w.x;
            product_ion[product_ion_shape[1] + num_products] = w.y;
            product_ion[2 * product_ion_shape[1] + num_products] = w.z;
            num_products += 1;
        }
        change += 0.5 * mass * weights[i] *
                  (v.x * v.x + v.y * v.y + v.z * v.z - vx * vx - vy * vy - vz * vz);
        vx_all[i] = static_cast<S>(v.x);
        vy_all[i] = static_cast<S>(v.y);
        vz_all[i] = static_cast<S>(v.z);
    }
    energy_change[0] += change;
    counts[num_processes + 2] += num_products;
}
