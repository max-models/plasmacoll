// Elementary functions without branches or calls, so that a loop with them is vectorised.
#ifndef PLASMACOLL_VECTOR_MATH_HPP
#define PLASMACOLL_VECTOR_MATH_HPP

#include <cstdint>
#include <cstring>

namespace plasmacoll {

// exp(x) for x <= 0, to about 1e-15 relative, 0 below -708, NaN for NaN.
//
// Inline and without branches, so that a loop with it is vectorised: the compilers do so for
// std::exp only with a vector math library and flags of their own. exp(x) = 2^k exp(r) with
// |r| <= ln(2) / 2, exp(r) by the polynomial of degree 10 of the smallest error, 4e-16.
inline double exp_negative(double x) {
    const double bounded = x < -708.0 ? -708.0 : x;
    const double k = __builtin_floor(bounded * 1.4426950408889634 + 0.5);
    const double r = bounded - k * 0.693147180559945309417;
    double sum = 2.7626371065696354e-07;
    sum = sum * r + 2.764019739169484e-06;
    sum = sum * r + 2.480150431378554e-05;
    sum = sum * r + 0.00019841170230570286;
    sum = sum * r + 0.001388888893251478;
    sum = sum * r + 0.008333333385699212;
    sum = sum * r + 0.041666666666573066;
    sum = sum * r + 0.16666666666554314;
    sum = sum * r + 0.5000000000000006;
    sum = sum * r + 1.0000000000000067;
    sum = sum * r + 1.0;
    // 2^k from the exponent bits: k + 1023 in the low bits of the mantissa of 2^52 + ...
    const double shifted = k + (4503599627370496.0 + 1023.0);
    int64_t bits;
    std::memcpy(&bits, &shifted, sizeof bits);
    bits <<= 52;
    double power;
    std::memcpy(&power, &bits, sizeof power);
    return x < -708.0 ? 0.0 : sum * power;
}

// 1 / sqrt(x) for a normal x > 0, to about 4e-16 relative.
//
// GCC keeps std::sqrt as a scalar call that may set errno, so a loop with it is not
// vectorised. A first guess from the exponent bits (within 4 %), then
// Newton steps, each squaring the error.
inline double inverse_root(double x) {
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    bits = 0x5fe6eb50c7b537a9ULL - (bits >> 1);
    double root;
    std::memcpy(&root, &bits, sizeof root);
    const double half = 0.5 * x;
    root *= 1.5 - half * root * root;
    root *= 1.5 - half * root * root;
    root *= 1.5 - half * root * root;
    root *= 1.5 - half * root * root;
    return root;
}

// log(x) for x in (0, 1], to about 4e-16 relative. x = 2^k m with m in [1/sqrt(2), sqrt(2)),
// log m = 2 atanh(f) with f = (m - 1) / (m + 1), the series to f^21.
inline double log_unit(double x) {
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    // the bits of 1/sqrt(2) taken off: the exponent field is then k, shifted by 1024
    const uint64_t shifted = bits - 0x3fe6a09e667f3bcdULL + (1024ULL << 52);
    const uint64_t exponent = shifted >> 52;
    bits -= (exponent - 1024ULL) << 52;
    double m;
    std::memcpy(&m, &bits, sizeof m);
    // the integer to a double by the mantissa of 2^52 + exponent
    const uint64_t packed = exponent | 0x4330000000000000ULL;
    double k;
    std::memcpy(&k, &packed, sizeof k);
    k -= 4503599627370496.0 + 1024.0;
    const double f = (m - 1.0) / (m + 1.0), f2 = f * f;
    double sum = 1.0 / 21.0;
    sum = sum * f2 + 1.0 / 19.0;
    sum = sum * f2 + 1.0 / 17.0;
    sum = sum * f2 + 1.0 / 15.0;
    sum = sum * f2 + 1.0 / 13.0;
    sum = sum * f2 + 1.0 / 11.0;
    sum = sum * f2 + 1.0 / 9.0;
    sum = sum * f2 + 1.0 / 7.0;
    sum = sum * f2 + 1.0 / 5.0;
    sum = sum * f2 + 1.0 / 3.0;
    sum = sum * f2 + 1.0;
    return k * 0.693147180559945309417 + 2.0 * f * sum;
}

// cos and sin of 2 pi u for u in [0, 1), to about 1e-15: the series at a quarter of the
// angle 2 pi (u - 1/2), then the angle doubled twice.
inline void turn(double u, double& cosine, double& sine) {
    const double g = 1.57079632679489661923 * (u - 0.5), g2 = g * g;
    double s = 1.0 / 355687428096000.0;
    s = s * g2 - 1.0 / 1307674368000.0;
    s = s * g2 + 1.0 / 6227020800.0;
    s = s * g2 - 1.0 / 39916800.0;
    s = s * g2 + 1.0 / 362880.0;
    s = s * g2 - 1.0 / 5040.0;
    s = s * g2 + 1.0 / 120.0;
    s = s * g2 - 1.0 / 6.0;
    s = g * (s * g2 + 1.0);
    double c = 1.0 / 20922789888000.0;
    c = c * g2 - 1.0 / 87178291200.0;
    c = c * g2 + 1.0 / 479001600.0;
    c = c * g2 - 1.0 / 3628800.0;
    c = c * g2 + 1.0 / 40320.0;
    c = c * g2 - 1.0 / 720.0;
    c = c * g2 + 1.0 / 24.0;
    c = c * g2 - 0.5;
    c = c * g2 + 1.0;
    const double s2 = 2.0 * s * c, c2 = 1.0 - 2.0 * s * s;
    sine = -2.0 * s2 * c2;
    cosine = 2.0 * s2 * s2 - 1.0;
}

}  // namespace plasmacoll

#endif
