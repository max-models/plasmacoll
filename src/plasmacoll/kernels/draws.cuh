// The random numbers of the pair kernels, drawn where they are used: the same code in the
// C++ and the CUDA versions (philox_pyccel.py is the same for the Pyccel and NumPy ones).
//
// Philox4x32-10 (cunumpy/random.cuh) maps (seed, cell, counter) to 128 random bits, without
// a state: the numbers depend neither on the threads nor on the order of the cells. The seed
// is drawn anew for every call of a kernel. Counter 4 k + purpose belongs to pair or
// candidate k of the cell.
#ifndef PLASMACOLL_DRAWS_CUH
#define PLASMACOLL_DRAWS_CUH

#if !defined(__CUDACC__) && !defined(__device__)
#define __device__
#define __forceinline__ inline
#include <cmath>
using std::atan;
using std::cos;
using std::expm1;
using std::floor;
using std::log;
using std::pow;
using std::sin;
using std::sqrt;
using std::tan;
#endif

#include "cunumpy/random.cuh"

struct CellDraws {
    unsigned long long seed, cell;

    __device__ __forceinline__ cunumpy_u32x4 bits(long long k, int purpose) const {
        return cunumpy_random_bits(seed, cell, 4ull * (unsigned long long)k + purpose);
    }
};

__device__ __forceinline__ CellDraws make_draws(long long seed, long long cell) {
    return {(unsigned long long)seed, (unsigned long long)cell};
}

// A double in [0, 1) from words 0 and 1, and one from words 2 and 3.
__device__ __forceinline__ double first_uniform(const cunumpy_u32x4& bits) {
    return cunumpy_u64_to_uniform(bits.v[0], bits.v[1]);
}
__device__ __forceinline__ double second_uniform(const cunumpy_u32x4& bits) {
    return cunumpy_u64_to_uniform(bits.v[2], bits.v[3]);
}

// An integer in 0 .. count - 1 from 32 random bits (count below 2^31; the bias of a
// value is below count / 2^32).
__device__ __forceinline__ long long pick(unsigned int word, long long count) {
    return (long long)(((unsigned long long)word * (unsigned long long)count) >> 32);
}

#endif
