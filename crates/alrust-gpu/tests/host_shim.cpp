// SPDX-License-Identifier: MIT OR Apache-2.0
// Runs kernels.cu on the CPU: one loop iteration per CUDA thread.
#include <math.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

#define __device__
#define __global__
struct Dim {
    unsigned x;
};
static thread_local Dim blockIdx, blockDim = {256}, threadIdx;

static inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) {
#ifdef _MSC_VER
    return __umulh(a, b);
#else
    return (unsigned long long)(((unsigned __int128)a * b) >> 64);
#endif
}

#include "kernels.cu"

#define EACH_THREAD(n)                                                                  \
    blockDim.x = 256;                                                                   \
    for (blockIdx.x = 0; blockIdx.x * 256ULL < (u64)(n); blockIdx.x++)                  \
        for (threadIdx.x = 0; threadIdx.x < 256; threadIdx.x++)

extern "C" void host_count_samples(const i64 *indptr, const i64 *seeds, i64 *counts, i64 *error,
                                   i64 num_seeds, i64 num_nodes, i64 num_edges, i64 fanout,
                                   int replace) {
    EACH_THREAD(num_seeds)
    count_samples(indptr, seeds, counts, error, num_seeds, num_nodes, num_edges, fanout, replace);
}

extern "C" void host_sample_neighbors(const i64 *indptr, const i64 *indices, const i64 *seeds,
                                      const i64 *offsets, i64 *neighbors, i64 *eids,
                                      i64 num_seeds, i64 fanout, int replace, u64 rng_seed) {
    EACH_THREAD(num_seeds)
    sample_neighbors(indptr, indices, seeds, offsets, neighbors, eids, num_seeds, fanout, replace,
                     rng_seed);
}

extern "C" void host_mish(const float *x, float *out, i64 n) {
    EACH_THREAD(n) mish(x, out, n);
}
