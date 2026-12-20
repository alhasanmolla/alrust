// SPDX-License-Identifier: MIT OR Apache-2.0
// CUDA kernels for alrust, compiled at runtime with NVRTC.
//
// Sampling is a line-by-line port of crates/alrust-core/src/graph.rs: the same SplitMix64 stream
// per seed and the same Floyd selection, so CPU and GPU return identical samples.
// tests/host_kernels.rs also compiles this file as plain C++ to check that without a GPU.

typedef long long i64;
typedef unsigned long long u64;

static __device__ inline u64 mix64(u64 z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static __device__ inline u64 next_u64(u64 *state) {
    *state += 0x9E3779B97F4A7C15ULL;
    return mix64(*state);
}

// Lemire's unbiased range reduction in [0, bound).
static __device__ inline u64 gen_range(u64 *state, u64 bound) {
    u64 x = next_u64(state);
    u64 low = x * bound;
    if (low < bound) {
        u64 t = (0 - bound) % bound;
        while (low < t) {
            x = next_u64(state);
            low = x * bound;
        }
    }
    return __umul64hi(x, bound);
}

// counts[i] = number of samples for seeds[i]. *error = 1 for a bad seed, 2 for a bad indptr.
extern "C" __global__ void count_samples(const i64 *indptr, const i64 *seeds, i64 *counts,
                                         i64 *error, i64 num_seeds, i64 num_nodes, i64 num_edges,
                                         i64 fanout, int replace) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_seeds) return;
    i64 u = seeds[i];
    i64 count = 0;
    if (u < 0 || u >= num_nodes) {
        *error = 1;
    } else {
        i64 start = indptr[u], end = indptr[u + 1];
        if (start < 0 || end < start || end > num_edges) {
            *error = 2;
        } else {
            i64 deg = end - start;
            count = deg == 0 ? 0 : (replace || deg > fanout ? fanout : deg);
        }
    }
    counts[i] = count;
}

// Fill neighbors/eids for every seed. Runs only after count_samples reported no error.
extern "C" __global__ void sample_neighbors(const i64 *indptr, const i64 *indices,
                                            const i64 *seeds, const i64 *offsets, i64 *neighbors,
                                            i64 *eids, i64 num_seeds, i64 fanout, int replace,
                                            u64 rng_seed) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_seeds) return;
    i64 u = seeds[i];
    i64 start = indptr[u];
    i64 deg = indptr[u + 1] - start;
    i64 *out_e = eids + offsets[i];
    i64 *out_n = neighbors + offsets[i];
    i64 k = offsets[i + 1] - offsets[i];
    u64 state = mix64(rng_seed ^ mix64((u64)i + 0x9E3779B97F4A7C15ULL));

    for (i64 c = 0; c < k; c++) {
        i64 pick;
        if (replace) {
            pick = (i64)gen_range(&state, (u64)deg);
        } else if (deg <= fanout) {
            pick = c;
        } else {
            // Floyd: draw t in [0, j]; if already chosen, take j itself.
            i64 j = deg - k + c;
            pick = (i64)gen_range(&state, (u64)j + 1);
            for (i64 p = 0; p < c; p++) {
                if (out_e[p] == start + pick) {
                    pick = j;
                    break;
                }
            }
        }
        out_e[c] = start + pick;
        out_n[c] = indices[start + pick];
    }
}

// Mish with one exp and no log; see crates/alrust-core/src/activations.rs.
extern "C" __global__ void mish(const float *x, float *out, i64 n) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float u = expf(v > 40.0f ? 40.0f : v);
    float a = u * (u + 2.0f);
    out[i] = v * (a / (a + 2.0f));
}
