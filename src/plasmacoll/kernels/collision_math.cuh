// The physics of one collision, shared by the C++ and the CUDA versions of mcc_collide and
// react_collide: cross sections, scattering angles and the sharing of the energy.
#ifndef PLASMACOLL_COLLISION_MATH_CUH
#define PLASMACOLL_COLLISION_MATH_CUH

#include "plasmacoll/kernels/draws.cuh"

#define PLASMACOLL_ELEMENTARY_CHARGE 1.602176634e-19
#define PLASMACOLL_HARTREE_EV 27.211386245988

// The codes of the scattering models and of the energy sharing (plasmacoll.process).
enum ScatteringModel { ISOTROPIC = 0, VAHEDI_SURENDRA = 1, OKHRIMOVSKYY = 2 };
enum EnergySharing { SHARE_EQUAL = 0, SHARE_UNIFORM = 1, SHARE_OPAL = 2 };

struct Vector3 {
    double x, y, z;
};
__device__ __forceinline__ Vector3 operator+(const Vector3& a, const Vector3& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
__device__ __forceinline__ Vector3 operator-(const Vector3& a, const Vector3& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__device__ __forceinline__ Vector3 operator*(double s, const Vector3& a) {
    return {s * a.x, s * a.y, s * a.z};
}
__device__ __forceinline__ double square(const Vector3& a) {
    return a.x * a.x + a.y * a.y + a.z * a.z;
}
// a / length, or the z axis for a zero length.
__device__ __forceinline__ Vector3 unit_vector(const Vector3& a, double length) {
    if (!(length > 0.0)) return {0.0, 0.0, 1.0};
    return {a.x / length, a.y / length, a.z / length};
}

__device__ __forceinline__ double lesser(double a, double b) { return b < a ? b : a; }
__device__ __forceinline__ double greater(double a, double b) { return a < b ? b : a; }

// An array of a C++ kernel as the array views of the CUDA ones: a(i), a(i, j).
template <typename T>
struct HostArray {
    T* data;
    long long row;  // the length of a row of a two-dimensional array

    T& operator()(long long i) const { return data[i]; }
    T& operator()(long long i, long long j) const { return data[i * row + j]; }
};

// The cross section at `energy` (eV) of the table of `length` points from `start`: linear
// between the points, held outside, zero below the threshold.
template <typename Table>
__device__ __forceinline__ double table_sigma(double energy, const Table& energies,
                                              const Table& sigmas, long long start,
                                              long long length, double threshold) {
    if (energy < threshold) return 0.0;
    const long long last = start + length - 1;
    if (energy <= energies(start)) return sigmas(start);
    if (energy >= energies(last)) return sigmas(last);
    long long low = start, high = last;
    while (high - low > 1) {
        const long long middle = (low + high) / 2;
        if (energies(middle) <= energy) low = middle;
        else high = middle;
    }
    const double width = energies(high) - energies(low);
    if (width <= 0.0) return sigmas(high);
    const double t = (energy - energies(low)) / width;
    return sigmas(low) + t * (sigmas(high) - sigmas(low));
}

// The cosine of the scattering angle of plasmacoll.mcc.scattering_cosine.
__device__ __forceinline__ double cos_chi_of(long long model, double energy_ev, double uniform) {
    if (energy_ev < 0.0) energy_ev = 0.0;
    double cosine;
    if (model == VAHEDI_SURENDRA) {
        if (energy_ev < 1.0e-6) return 1.0 - 2.0 * uniform;
        cosine = (2.0 + energy_ev - 2.0 * pow(1.0 + energy_ev, uniform)) / energy_ev;
    } else if (model == OKHRIMOVSKYY) {
        const double scaled = 4.0 * energy_ev / PLASMACOLL_HARTREE_EV;
        const double xi = scaled / (1.0 + scaled);
        cosine = 1.0 - 2.0 * uniform * (1.0 - xi) / (1.0 + xi * (1.0 - 2.0 * uniform));
    } else {
        return 1.0 - 2.0 * uniform;
    }
    return lesser(greater(cosine, -1.0), 1.0);
}

// A unit vector at the model's angle about the unit vector g (isotropic: any).
__device__ __forceinline__ Vector3 scattered(long long model, double energy_ev,
                                             const cunumpy_u32x4& bits, const Vector3& g) {
    const double cos_chi = cos_chi_of(model, energy_ev, first_uniform(bits));
    const double sin_chi = sqrt(greater(1.0 - cos_chi * cos_chi, 0.0));
    const double phi = 2.0 * 3.14159265358979323846 * second_uniform(bits);
    const double a = sin_chi * cos(phi), b = sin_chi * sin(phi);
    if (model == ISOTROPIC) return {a, b, cos_chi};
    // first = axis x g / |axis x g|, axis the coordinate axis least aligned with g
    const double ax = (g.x > 0.9 || g.x < -0.9) ? 0.0 : 1.0, ay = 1.0 - ax;
    Vector3 first{ay * g.z, -ax * g.z, ax * g.y - ay * g.x};
    first = (1.0 / sqrt(square(first))) * first;
    const Vector3 second{g.y * first.z - g.z * first.y, g.z * first.x - g.x * first.z,
                         g.x * first.y - g.y * first.x};
    return cos_chi * g + a * first + b * second;
}

__device__ __forceinline__ Vector3 isotropic(const cunumpy_u32x4& bits) {
    return scattered(ISOTROPIC, 0.0, bits, {0.0, 0.0, 1.0});
}

// The fraction of the energy `residual` that the secondary electron gets; `width` of the
// Opal sharing in the unit of `residual`.
__device__ __forceinline__ double secondary_share(long long sharing, double width,
                                                  double residual, double uniform) {
    if (sharing == SHARE_EQUAL) return 0.5;
    if (sharing == SHARE_UNIFORM) return uniform;
    if (!(residual > 0.0)) return 0.0;
    return width * tan(uniform * atan(residual / (2.0 * width))) / residual;
}

#endif
