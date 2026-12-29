// The random numbers of cunumpy/random.cuh for LANES streams at once, vectorised.
#ifndef PLASMACOLL_DRAW_BLOCKS_HPP
#define PLASMACOLL_DRAW_BLOCKS_HPP

#include <cstdint>

#include "plasmacoll/kernels/vector_math.hpp"

namespace plasmacoll {

constexpr int LANES = 8;

// Two doubles in [0, 1) per stream: cunumpy_uniform2(seed, stream[i], counter).
inline void uniform_block(uint64_t seed, const uint64_t* stream, uint64_t counter, double* u0,
                          double* u1) {
    // 32-bit words in 64-bit lanes, for the 64-bit products
    uint64_t c0[LANES], c1[LANES], c2[LANES], c3[LANES];
    constexpr uint64_t MASK = 0xffffffffULL;
#pragma omp simd
    for (int i = 0; i < LANES; ++i) {
        c0[i] = counter & MASK;
        c1[i] = counter >> 32;
        c2[i] = stream[i] & MASK;
        c3[i] = stream[i] >> 32;
    }
    uint64_t key0 = seed & MASK, key1 = seed >> 32;
    for (int round = 0; round < 10; ++round) {
#pragma omp simd
        for (int i = 0; i < LANES; ++i) {
            const uint64_t p0 = 0xD2511F53ULL * (c0[i] & MASK);
            const uint64_t p1 = 0xCD9E8D57ULL * (c2[i] & MASK);
            c0[i] = (p1 >> 32) ^ c1[i] ^ key0;
            c1[i] = p1 & MASK;
            c2[i] = (p0 >> 32) ^ c3[i] ^ key1;
            c3[i] = p0 & MASK;
        }
        key0 = (key0 + 0x9E3779B9ULL) & MASK;
        key1 = (key1 + 0xBB67AE85ULL) & MASK;
    }
#pragma omp simd
    for (int i = 0; i < LANES; ++i) {
        // 53 bits to a double in two exact parts, each through the mantissa of 2^52
        const auto small = [](uint64_t bits) {
            bits |= 0x4330000000000000ULL;
            double value;
            std::memcpy(&value, &bits, sizeof value);
            return value - 4503599627370496.0;
        };
        u0[i] = (small(c0[i]) * 2097152.0 + small(c1[i] >> 11)) * (1.0 / 9007199254740992.0);
        u1[i] = (small(c2[i]) * 2097152.0 + small(c3[i] >> 11)) * (1.0 / 9007199254740992.0);
    }
}

// Two standard normal numbers per stream (Box-Muller): cunumpy_normal2 to round-off.
inline void normal_block(uint64_t seed, const uint64_t* stream, uint64_t counter, double* z0,
                         double* z1) {
    double u0[LANES], u1[LANES];
    uniform_block(seed, stream, counter, u0, u1);
#pragma omp simd
    for (int i = 0; i < LANES; ++i) {
        const double square = -2.0 * log_unit(1.0 - u0[i]);
        const double radius = square * inverse_root(square);
        double cosine, sine;
        turn(u1[i], cosine, sine);
        z0[i] = radius * cosine;
        z1[i] = radius * sine;
    }
}

}  // namespace plasmacoll

#endif
