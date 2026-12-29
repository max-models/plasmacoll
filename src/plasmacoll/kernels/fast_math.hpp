// Vectorised arithmetic of the Landau kernels: include it before any other header.
//
// The sums of the Landau collisions are the cost of the operator, and their rounding stays
// within the tolerance of the implicit step. The options are set here because the build has
// one set of flags for all kernels.
#ifndef PLASMACOLL_FAST_MATH_HPP
#define PLASMACOLL_FAST_MATH_HPP

#if defined(__clang__)
#pragma clang fp reassociate(on) contract(fast)
#elif defined(__GNUC__)
#pragma GCC optimize("O3", "fast-math", "no-finite-math-only")
#endif

#include <cmath>
#include <cstdint>
#include <cstring>

namespace plasmacoll {

// exp(x) for x <= 0, to about 1e-15 relative, 0 below -708, NaN for NaN.
//
// Inline and without branches, so that a loop with it is vectorised: the compilers do so for
// std::exp only with a vector math library and flags of their own. exp(x) = 2^k exp(r) with
// |r| <= ln(2) / 2, the series of exp(r) to r^13.
inline double exp_negative(double x) {
    const double bounded = x < -708.0 ? -708.0 : x;
    const double k = __builtin_floor(bounded * 1.4426950408889634 + 0.5);
    const double r = bounded - k * 0.693147180559945309417;
    double sum = 1.0 / 6227020800.0;
    sum = sum * r + 1.0 / 479001600.0;
    sum = sum * r + 1.0 / 39916800.0;
    sum = sum * r + 1.0 / 3628800.0;
    sum = sum * r + 1.0 / 362880.0;
    sum = sum * r + 1.0 / 40320.0;
    sum = sum * r + 1.0 / 5040.0;
    sum = sum * r + 1.0 / 720.0;
    sum = sum * r + 1.0 / 120.0;
    sum = sum * r + 1.0 / 24.0;
    sum = sum * r + 1.0 / 6.0;
    sum = sum * r + 0.5;
    sum = sum * r + 1.0;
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
// GCC keeps std::sqrt as a scalar call that may set errno, whatever the options above, so a
// loop with it is not vectorised. A first guess from the exponent bits (within 4 %), then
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

}  // namespace plasmacoll

#endif
