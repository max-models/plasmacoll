// The CUDA version (GPU) of the mcc_collide kernel; mcc_collide_numpy.py next to this
// file is the NumPy version (CPU) and documents the arguments and the algorithm.
// One thread per candidate (launch with n_threads = the number of candidates).
//
// Differences from the CPU version, which loops over the candidates:
//  * `alive` (one byte per marker, or empty for all) is read here, so the caller
//    needs no compaction of the candidates (which would synchronize with the host);
//  * the counters are summed per block in shared memory and added to `counts` once
//    per block; the products are appended through an atomic counter kept in
//    counts[num_processes + 2] (their order is not that of the candidates), and
//    `energy_change[0]` is summed per block;
//  * the weight sums per process are summed per block in shared memory as well;
//  * `counts`, `weight_sums` and `energy_change` must be zeroed before the launch.
// The candidates are distinct markers, so the velocity writes do not race.
// A template over the element type Real of the velocity rows (float or double, the
// markers' precision, deduced by cunumpy's CudaKernelTemplate); the arithmetic is
// in double for both.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "plasmacoll/kernels/draws.cuh"

#define MCC_MAX_PROCESSES 62

__device__ const double ELEMENTARY_CHARGE = 1.602176634e-19;
__device__ const double HARTREE_EV = 27.211386245988;

__device__ double mcc_sigma(double energy, const Array1D<double>& table_energy,
                            const Array1D<double>& table_sigma, long long start,
                            long long length, double threshold) {
    if (energy < threshold) return 0.0;
    const long long last = start + length - 1;
    if (energy <= table_energy(start)) return table_sigma(start);
    if (energy >= table_energy(last)) return table_sigma(last);
    long long low = start, high = last;
    while (high - low > 1) {
        const long long middle = (low + high) / 2;
        if (table_energy(middle) <= energy) low = middle; else high = middle;
    }
    const double width = table_energy(high) - table_energy(low);
    if (width <= 0.0) return table_sigma(high);
    const double t = (energy - table_energy(low)) / width;
    return table_sigma(low) + t * (table_sigma(high) - table_sigma(low));
}

__device__ double mcc_cos_chi(long long model, double energy_ev, double uniform) {
    if (energy_ev < 0.0) energy_ev = 0.0;
    double cosine;
    if (model == 1) {  // VAHEDI_SURENDRA
        if (energy_ev < 1.0e-6) return 1.0 - 2.0 * uniform;
        cosine = (2.0 + energy_ev - 2.0 * pow(1.0 + energy_ev, uniform)) / energy_ev;
    } else if (model == 2) {  // OKHRIMOVSKYY
        const double scaled = 4.0 * energy_ev / HARTREE_EV;
        const double xi = scaled / (1.0 + scaled);
        cosine = 1.0 - 2.0 * uniform * (1.0 - xi) / (1.0 + xi * (1.0 - 2.0 * uniform));
    } else {
        return 1.0 - 2.0 * uniform;
    }
    return fmin(fmax(cosine, -1.0), 1.0);
}

__device__ void mcc_direction(long long model, double energy_ev, double u1, double u2,
                              double gx, double gy, double gz, double* out) {
    const double cos_chi = mcc_cos_chi(model, energy_ev, u1);
    const double sin_chi = sqrt(fmax(1.0 - cos_chi * cos_chi, 0.0));
    const double phi = 2.0 * 3.14159265358979323846 * u2;
    double sp, cp;
    sincos(phi, &sp, &cp);
    if (model == 0) {  // ISOTROPIC
        out[0] = sin_chi * cp; out[1] = sin_chi * sp; out[2] = cos_chi;
        return;
    }
    double ax, ay;
    if (fabs(gx) > 0.9) { ax = 0.0; ay = 1.0; } else { ax = 1.0; ay = 0.0; }
    double fx = ay * gz, fy = -ax * gz, fz = ax * gy - ay * gx;
    const double norm = sqrt(fx * fx + fy * fy + fz * fz);
    fx /= norm; fy /= norm; fz /= norm;
    const double sx = gy * fz - gz * fy;
    const double sy = gz * fx - gx * fz;
    const double sz = gx * fy - gy * fx;
    const double a = sin_chi * cp, b = sin_chi * sp;
    out[0] = cos_chi * gx + a * fx + b * sx;
    out[1] = cos_chi * gy + a * fy + b * sy;
    out[2] = cos_chi * gz + a * fz + b * sz;
}

// The velocity of the partner of candidate c (marker i) from background b.
__device__ void mcc_partner(long long seed, long long i, long long b, long long c,
                            const Array1D<double>& background_thermal,
                            const Array2D<double>& background_drift,
                            const Array2D<double>& thermal_factor, double* out) {
    // normal n = 3 b + axis is half of pair n / 2
    double z[4];
    const long long pair = 3 * b / 2, odd = b % 2;
    cunumpy_normal2(seed, i, 3 + pair, &z[0], &z[1]);
    cunumpy_normal2(seed, i, 4 + pair, &z[2], &z[3]);
    const double thermal = thermal_factor.shape[1] == 0
                               ? background_thermal(b)
                               : background_thermal(b) * thermal_factor(b, c);
    out[0] = background_drift(b, 0) + thermal * z[odd];
    out[1] = background_drift(b, 1) + thermal * z[odd + 1];
    out[2] = background_drift(b, 2) + thermal * z[odd + 2];
}

template <typename Real>
__global__
void mcc_collide(
    Array1D<Real> vx_all,
    Array1D<Real> vy_all,
    Array1D<Real> vz_all,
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
    Array1D<double> density,
    Array1D<double> lookup_mass,
    Array1D<double> loss,
    Array1D<double> threshold,
    Array1D<long long> sharing,
    Array1D<double> sharing_width,
    Array1D<long long> table_start,
    Array1D<long long> table_length,
    Array1D<double> table_energy,
    Array1D<double> table_sigma,
    Array1D<long long> counts,
    Array1D<double> weight_sums,
    Array1D<long long> product_parent,
    Array2D<double> product_electron,
    Array2D<double> product_ion,
    Array1D<double> energy_change,
    Array1D<signed char> alive
) {
    const long long num_processes = kind.shape[0];
    __shared__ unsigned long long block_counts[MCC_MAX_PROCESSES + 2];
    __shared__ double block_weights[MCC_MAX_PROCESSES];
    __shared__ double block_change[1];
    for (int k = threadIdx.x; k < num_processes + 2; k += blockDim.x) block_counts[k] = 0;
    for (int k = threadIdx.x; k < num_processes; k += blockDim.x) block_weights[k] = 0.0;
    if (threadIdx.x == 0) block_change[0] = 0.0;
    __syncthreads();

    const long long c = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    double change = 0.0;
    if (c < candidates.shape[0]) {
        const long long i = candidates(c);
        if (alive.shape[0] == 0 || alive(i) != 0) {
            const double vx = (double)vx_all(i), vy = (double)vy_all(i), vz = (double)vz_all(i);
            double frequency[MCC_MAX_PROCESSES];
            double total = 0.0;
            // the partner of the background of the last process looked at
            double partner[3];
            long long drawn = -1;
            const cunumpy_u32x4 process = cunumpy_random_bits(seed, i, 0);
            for (long long p = 0; p < num_processes; ++p) {
                const long long b = background(p);
                if (b != drawn) {
                    mcc_partner(seed, i, b, c, background_thermal, background_drift,
                                thermal_factor, partner);
                    drawn = b;
                }
                const double pgx = vx - partner[0], pgy = vy - partner[1], pgz = vz - partner[2];
                const double pg = sqrt(pgx * pgx + pgy * pgy + pgz * pgz);
                const double energy = 0.5 * lookup_mass(p) * pg * pg / ELEMENTARY_CHARGE;
                const double sigma = mcc_sigma(energy, table_energy, table_sigma,
                                               table_start(p), table_length(p), threshold(p));
                const double local = density_factor.shape[1] == 0
                                         ? density(p) : density(p) * density_factor(b, c);
                frequency[p] = local * sigma * pg;
                total += frequency[p];
            }
            if (total > nu_max * (1.0 + 1.0e-9)) atomicAdd(&block_counts[num_processes + 1], 1ull);
            // a collision with probability 1 - exp(-total dt) per step, whatever the bound; the
            // process then in proportion to its frequency
            const double collision = -expm1(-total * dt);
            const double candidate = -expm1(-nu_max * dt);
            double fraction_of_bound = first_uniform(process);
            if (stratum >= 0.0) {
                fraction_of_bound = stratum + 0.6180339887498949 * (double)c;
                fraction_of_bound -= floor(fraction_of_bound);
            }
            const double reach = fraction_of_bound * candidate;
            long long chosen = -1;
            if (reach < collision) {
                // a total above the bound: every candidate collides
                const double selection = reach / fmin(collision, candidate) * total;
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
                atomicAdd(&block_counts[p], 1ull);
                cunumpy_atomic_add(&block_weights[p], weights(i));
                const long long b = background(p);
                if (b != drawn)
                    mcc_partner(seed, i, b, c, background_thermal, background_drift,
                                thermal_factor, partner);
                const double wx = partner[0], wy = partner[1], wz = partner[2];
                const double gx = vx - wx, gy = vy - wy, gz = vz - wz;
                const double g = sqrt(gx * gx + gy * gy + gz * gz);
                const double neutral_mass = background_mass(b);
                const double total_mass = mass + neutral_mass;
                const double reduced_mass = mass * neutral_mass / total_mass;
                const double cx = (mass * vx + neutral_mass * wx) / total_mass;
                const double cy = (mass * vy + neutral_mass * wy) / total_mass;
                const double cz = (mass * vz + neutral_mass * wz) / total_mass;
                double ux = 0.0, uy = 0.0, uz = 1.0;
                if (g > 0.0) { ux = gx / g; uy = gy / g; uz = gz / g; }
                double nx, ny, nz, d[3];
                const cunumpy_u32x4 angle = cunumpy_random_bits(seed, i, 1);
                if (kind(p) == 0) {  // SCATTER
                    const double lookup_energy = 0.5 * lookup_mass(p) * g * g / ELEMENTARY_CHARGE;
                    const double speed_squared = g * g - 2.0 * loss(p) / reduced_mass;
                    const double new_speed = sqrt(fmax(speed_squared, 0.0));
                    mcc_direction(scattering(p), lookup_energy, first_uniform(angle), second_uniform(angle),
                                  ux, uy, uz, d);
                    const double factor = neutral_mass / total_mass * new_speed;
                    nx = cx + factor * d[0]; ny = cy + factor * d[1]; nz = cz + factor * d[2];
                } else if (kind(p) == 1) {  // BACKSCATTER
                    const double factor = neutral_mass / total_mass;
                    nx = cx - factor * gx; ny = cy - factor * gy; nz = cz - factor * gz;
                } else {  // IONIZATION
                    const double energy = 0.5 * mass * g * g;
                    const double residual = fmax(energy - loss(p), 0.0);
                    double fraction;
                    if (sharing(p) == 0) {
                        fraction = 0.5;
                    } else if (sharing(p) == 1) {
                        fraction = second_uniform(process);
                    } else if (residual > 0.0) {
                        const double width = sharing_width(p);
                        fraction = width * tan(second_uniform(process) * atan(residual / (2.0 * width))) / residual;
                    } else {
                        fraction = 0.0;
                    }
                    const double primary_energy = (1.0 - fraction) * residual;
                    const double secondary_energy = fraction * residual;
                    const double primary_speed = sqrt(2.0 * primary_energy / mass);
                    const double secondary_speed = sqrt(2.0 * secondary_energy / mass);
                    mcc_direction(scattering(p), primary_energy / ELEMENTARY_CHARGE,
                                  first_uniform(angle), second_uniform(angle), ux, uy, uz, d);
                    nx = wx + primary_speed * d[0];
                    ny = wy + primary_speed * d[1];
                    nz = wz + primary_speed * d[2];
                    const cunumpy_u32x4 other = cunumpy_random_bits(seed, i, 2);
                    mcc_direction(scattering(p), secondary_energy / ELEMENTARY_CHARGE,
                                  first_uniform(other), second_uniform(other), ux, uy, uz, d);
                    const long long slot = (long long)cunumpy_atomic_add(
                        (unsigned long long*)&counts(num_processes + 2), 1ull);
                    product_parent(slot) = i;
                    product_electron(0, slot) = wx + secondary_speed * d[0];
                    product_electron(1, slot) = wy + secondary_speed * d[1];
                    product_electron(2, slot) = wz + secondary_speed * d[2];
                    product_ion(0, slot) = wx;
                    product_ion(1, slot) = wy;
                    product_ion(2, slot) = wz;
                }
                change = 0.5 * mass * weights(i) *
                         (nx * nx + ny * ny + nz * nz - vx * vx - vy * vy - vz * vz);
                vx_all(i) = (Real)nx; vy_all(i) = (Real)ny; vz_all(i) = (Real)nz;
            }
        }
    }
    if (change != 0.0) cunumpy_atomic_add(&block_change[0], change);
    __syncthreads();
    if (threadIdx.x == 0 && block_change[0] != 0.0)
        cunumpy_atomic_add(&energy_change(0), block_change[0]);
    for (int k = threadIdx.x; k < num_processes + 2; k += blockDim.x)
        if (block_counts[k]) cunumpy_atomic_add((unsigned long long*)&counts(k), block_counts[k]);
    for (int k = threadIdx.x; k < num_processes; k += blockDim.x)
        if (block_weights[k] != 0.0) cunumpy_atomic_add(&weight_sums(k), block_weights[k]);
}
