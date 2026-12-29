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

#include "plasmacoll/kernels/vector_math.hpp"

#endif
