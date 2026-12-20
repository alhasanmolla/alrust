// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sparse CSR graph operations: uniform neighbor sampling (CPU + Rayon).
//!
//! Uses Floyd's O(fanout) unbiased sampling without replacement so high-degree hub
//! nodes do not incur O(degree) copies, and per-seed deterministic SplitMix64/Xoshiro
//! state so parallel Rayon execution is bitwise-identical to sequential execution.

use crate::error::{AlRustError, Result};

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Batches with fewer seeds than this always run on the calling thread.
pub const SAMPLE_PAR_THRESHOLD: usize = 512;

/// Result of CSR neighbor sampling for a batch of `seeds`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NeighborSampleOutput {
    /// Length `seeds.len() + 1`: CSR offsets into `neighbors` and `eids`.
    pub indptr: Vec<i64>,
    /// Sampled neighbor node IDs (length `indptr[seeds.len()]`).
    pub neighbors: Vec<i64>,
    /// Original CSR edge indices in `[0, indices.len())` (length `indptr[seeds.len()]`).
    pub eids: Vec<i64>,
}

/// SplitMix64 output function: a bijection that scrambles every bit.
#[inline(always)]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// Deterministic SplitMix64 stream for one seed position.
#[derive(Clone)]
struct FastRng {
    state: u64,
}

impl FastRng {
    /// The position is mixed before use. SplitMix64 streams whose states differ by a multiple of
    /// `GOLDEN` are shifted copies of each other, so `state = seed ^ (idx * GOLDEN)` would hand
    /// neighbouring positions the same numbers.
    #[inline(always)]
    fn new(base_seed: u64, seed_idx: usize) -> Self {
        Self {
            state: mix64(base_seed ^ mix64((seed_idx as u64).wrapping_add(GOLDEN))),
        }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GOLDEN);
        mix64(self.state)
    }

    /// Lemire's fast unbiased range reduction in `[0, bound)`.
    #[inline(always)]
    fn gen_range_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        let bound_u64 = bound as u64;
        let mut x = self.next_u64();
        let mut m = (x as u128) * (bound_u64 as u128);
        let mut l = m as u64;
        if l < bound_u64 {
            let t = bound_u64.wrapping_neg() % bound_u64;
            while l < t {
                x = self.next_u64();
                m = (x as u128) * (bound_u64 as u128);
                l = m as u64;
            }
        }
        (m >> 64) as usize
    }
}

/// Validate CSR `indptr` and `seeds`. Returns `num_nodes`.
pub fn validate_csr(indptr: &[i64], indices_len: usize, seeds: &[i64]) -> Result<usize> {
    if indptr.is_empty() {
        return Err(AlRustError::InvalidShape(
            "CSR indptr must have length >= 1 (num_nodes + 1)".to_string(),
        ));
    }
    if indptr[0] != 0 {
        return Err(AlRustError::InvalidArgument(format!(
            "CSR indptr[0] must be 0, got {}",
            indptr[0]
        )));
    }
    let num_nodes = indptr.len() - 1;
    let mut prev = 0i64;
    for (i, &val) in indptr.iter().enumerate() {
        if val < prev {
            return Err(AlRustError::InvalidArgument(format!(
                "CSR indptr must be non-decreasing: indptr[{i}]={val} < prev={prev}"
            )));
        }
        prev = val;
    }
    if prev as usize != indices_len {
        return Err(AlRustError::InvalidShape(format!(
            "CSR indptr[-1] ({prev}) != indices.len() ({indices_len})"
        )));
    }

    for (i, &u) in seeds.iter().enumerate() {
        if u < 0 || (u as usize) >= num_nodes {
            return Err(AlRustError::IndexOutOfBounds(format!(
                "seed[{i}] = {u} out of bounds for num_nodes = {num_nodes}"
            )));
        }
    }
    Ok(num_nodes)
}

/// Allocate a zeroed buffer, returning an error instead of aborting if it cannot fit in memory.
fn try_zeroed(len: usize) -> Result<Vec<i64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        AlRustError::InvalidArgument(format!("cannot allocate {len} samples; reduce fanout"))
    })?;
    v.resize(len, 0);
    Ok(v)
}

/// Check only what sampling `seeds` reads, so the cost does not grow with the graph.
///
/// [`validate_csr`] additionally checks every other row.
fn check_rows(indptr: &[i64], indices_len: usize, seeds: &[i64]) -> Result<()> {
    let (Some(&first), Some(&last)) = (indptr.first(), indptr.last()) else {
        return Err(AlRustError::InvalidShape(
            "CSR indptr must have length >= 1 (num_nodes + 1)".to_string(),
        ));
    };
    if first != 0 {
        return Err(AlRustError::InvalidArgument(format!(
            "CSR indptr[0] must be 0, got {first}"
        )));
    }
    if usize::try_from(last) != Ok(indices_len) {
        return Err(AlRustError::InvalidShape(format!(
            "CSR indptr[-1] ({last}) != indices.len() ({indices_len})"
        )));
    }
    let num_nodes = indptr.len() - 1;
    for (i, &u) in seeds.iter().enumerate() {
        if u < 0 || (u as usize) >= num_nodes {
            return Err(AlRustError::IndexOutOfBounds(format!(
                "seed[{i}] = {u} out of bounds for num_nodes = {num_nodes}"
            )));
        }
        let (start, end) = (indptr[u as usize], indptr[u as usize + 1]);
        if start < 0 || end < start || end > last {
            return Err(AlRustError::InvalidArgument(format!(
                "CSR indptr must be non-decreasing: row {u} is [{start}, {end})"
            )));
        }
    }
    Ok(())
}

struct SampleSeedCtx<'a> {
    start: usize,
    deg: usize,
    fanout: usize,
    replace: bool,
    indices: &'a [i64],
    out_nbrs: &'a mut [i64],
    out_eids: &'a mut [i64],
}

#[cfg(feature = "rayon")]
struct ParSeedTask<'a> {
    seed_idx: usize,
    start: usize,
    deg: usize,
    out_nbrs: &'a mut [i64],
    out_eids: &'a mut [i64],
}

#[inline]
fn sample_single_seed(ctx: SampleSeedCtx<'_>, rng: &mut FastRng) {
    let k = ctx.out_nbrs.len();
    if k == 0 || ctx.deg == 0 {
        return;
    }
    if !ctx.replace {
        if ctx.deg <= ctx.fanout {
            for i in 0..ctx.deg {
                let eid = ctx.start + i;
                ctx.out_nbrs[i] = ctx.indices[eid];
                ctx.out_eids[i] = eid as i64;
            }
            return;
        }
        // Floyd's O(k) algorithm for unbiased sampling without replacement
        if k <= 64 {
            let mut chosen = [0usize; 64];
            for (count, j) in ((ctx.deg - k)..ctx.deg).enumerate() {
                let t = rng.gen_range_usize(j + 1);
                let pick = if chosen[..count].contains(&t) { j } else { t };
                chosen[count] = pick;
                let eid = ctx.start + pick;
                ctx.out_nbrs[count] = ctx.indices[eid];
                ctx.out_eids[count] = eid as i64;
            }
        } else {
            let mut chosen_set = std::collections::HashSet::with_capacity(k);
            for (count, j) in ((ctx.deg - k)..ctx.deg).enumerate() {
                let t = rng.gen_range_usize(j + 1);
                let pick = if chosen_set.contains(&t) { j } else { t };
                chosen_set.insert(pick);
                let eid = ctx.start + pick;
                ctx.out_nbrs[count] = ctx.indices[eid];
                ctx.out_eids[count] = eid as i64;
            }
        }
    } else {
        for i in 0..k {
            let pick = rng.gen_range_usize(ctx.deg);
            let eid = ctx.start + pick;
            ctx.out_nbrs[i] = ctx.indices[eid];
            ctx.out_eids[i] = eid as i64;
        }
    }
}

/// Sample up to `fanout` neighbors per seed node from a CSR graph `(indptr, indices)`.
pub fn csr_sample_neighbors(
    indptr: &[i64],
    indices: &[i64],
    seeds: &[i64],
    fanout: usize,
    replace: bool,
    rng_seed: u64,
) -> Result<NeighborSampleOutput> {
    check_rows(indptr, indices.len(), seeds)?;

    let mut out_indptr = Vec::with_capacity(seeds.len() + 1);
    out_indptr.push(0i64);
    let mut total_sampled = 0i64;
    for &u in seeds {
        let u_idx = u as usize;
        let deg = (indptr[u_idx + 1] - indptr[u_idx]) as usize;
        let count = if deg == 0 || fanout == 0 {
            0
        } else if replace {
            fanout
        } else {
            deg.min(fanout)
        };
        total_sampled = i64::try_from(count)
            .ok()
            .and_then(|c| total_sampled.checked_add(c))
            .ok_or_else(|| {
                AlRustError::InvalidArgument(format!(
                    "fanout {fanout} gives more samples than int64 can index"
                ))
            })?;
        out_indptr.push(total_sampled);
    }

    let total_usize = total_sampled as usize;
    let mut neighbors = try_zeroed(total_usize)?;
    let mut eids = try_zeroed(total_usize)?;

    if total_usize == 0 {
        return Ok(NeighborSampleOutput {
            indptr: out_indptr,
            neighbors,
            eids,
        });
    }

    #[cfg(feature = "rayon")]
    {
        if seeds.len() >= SAMPLE_PAR_THRESHOLD {
            // `out_indptr` gives exact offsets, so split the outputs into disjoint mutable slices
            // sequentially, then fill them in parallel without `unsafe` or extra allocations.
            let mut slice_tasks: Vec<ParSeedTask<'_>> = Vec::with_capacity(seeds.len());
            let mut rem_nbrs = neighbors.as_mut_slice();
            let mut rem_eids = eids.as_mut_slice();
            for (seed_idx, &u) in seeds.iter().enumerate() {
                let u_idx = u as usize;
                let start = indptr[u_idx] as usize;
                let deg = (indptr[u_idx + 1] - indptr[u_idx]) as usize;
                let count = (out_indptr[seed_idx + 1] - out_indptr[seed_idx]) as usize;
                let (n_head, n_tail) = rem_nbrs.split_at_mut(count);
                let (e_head, e_tail) = rem_eids.split_at_mut(count);
                rem_nbrs = n_tail;
                rem_eids = e_tail;
                slice_tasks.push(ParSeedTask {
                    seed_idx,
                    start,
                    deg,
                    out_nbrs: n_head,
                    out_eids: e_head,
                });
            }
            slice_tasks.into_par_iter().for_each(|task| {
                let mut rng = FastRng::new(rng_seed, task.seed_idx);
                sample_single_seed(
                    SampleSeedCtx {
                        start: task.start,
                        deg: task.deg,
                        fanout,
                        replace,
                        indices,
                        out_nbrs: task.out_nbrs,
                        out_eids: task.out_eids,
                    },
                    &mut rng,
                );
            });
            return Ok(NeighborSampleOutput {
                indptr: out_indptr,
                neighbors,
                eids,
            });
        }
    }

    for (seed_idx, &u) in seeds.iter().enumerate() {
        let u_idx = u as usize;
        let start = indptr[u_idx] as usize;
        let deg = (indptr[u_idx + 1] - indptr[u_idx]) as usize;
        let out_start = out_indptr[seed_idx] as usize;
        let out_end = out_indptr[seed_idx + 1] as usize;
        let mut rng = FastRng::new(rng_seed, seed_idx);
        sample_single_seed(
            SampleSeedCtx {
                start,
                deg,
                fanout,
                replace,
                indices,
                out_nbrs: &mut neighbors[out_start..out_end],
                out_eids: &mut eids[out_start..out_end],
            },
            &mut rng,
        );
    }

    Ok(NeighborSampleOutput {
        indptr: out_indptr,
        neighbors,
        eids,
    })
}

/// RNG seed of hop `hop`. Hop 0 uses `rng_seed` itself, so a one-hop subgraph draws the same
/// samples as [`csr_sample_neighbors`].
pub fn hop_seed(rng_seed: u64, hop: usize) -> u64 {
    if hop == 0 {
        rng_seed
    } else {
        mix64(rng_seed.wrapping_add((hop as u64).wrapping_mul(GOLDEN)))
    }
}

/// Multi-hop sampled subgraph with nodes relabelled to `0..nodes.len()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubgraphOutput {
    /// Global ID of every local node: the seeds, then new nodes in order of first appearance.
    pub nodes: Vec<i64>,
    /// Local ID of each edge's sampled neighbor (message source).
    pub row: Vec<i64>,
    /// Local ID of the node each edge was sampled for (message target).
    pub col: Vec<i64>,
    /// Original CSR position of each edge.
    pub eids: Vec<i64>,
    /// Nodes added by the seeds and by each hop (length `fanouts.len() + 1`).
    pub nodes_per_hop: Vec<i64>,
    /// Edges added by each hop (length `fanouts.len()`).
    pub edges_per_hop: Vec<i64>,
}

/// Open-addressing map from global node ID (`>= 0`) to local ID.
struct NodeMap {
    slots: Vec<(i64, i64)>,
    len: usize,
}

impl NodeMap {
    const EMPTY: i64 = -1;

    fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
        }
    }

    /// Make room for `extra` more keys at a load of at most one half.
    fn reserve(&mut self, extra: usize) {
        let needed = ((self.len + extra).max(8) * 2).next_power_of_two();
        if needed <= self.slots.len() {
            return;
        }
        let old = std::mem::replace(&mut self.slots, vec![(Self::EMPTY, 0); needed]);
        for (key, value) in old {
            if key != Self::EMPTY {
                let slot = self.find(key);
                self.slots[slot] = (key, value);
            }
        }
    }

    /// Slot holding `key`, or the empty slot where it belongs.
    #[inline]
    fn find(&self, key: i64) -> usize {
        let mask = self.slots.len() - 1;
        let mut slot = ((key as u64).wrapping_mul(GOLDEN) >> 32) as usize & mask;
        while self.slots[slot].0 != key && self.slots[slot].0 != Self::EMPTY {
            slot = (slot + 1) & mask;
        }
        slot
    }

    /// Local ID of `key`, and whether it was just added (as `next`).
    #[inline]
    fn get_or_insert(&mut self, key: i64, next: i64) -> (i64, bool) {
        let slot = self.find(key);
        if self.slots[slot].0 == key {
            return (self.slots[slot].1, false);
        }
        self.slots[slot] = (key, next);
        self.len += 1;
        (next, true)
    }
}

/// Sample a multi-hop subgraph around distinct `seeds` in one call.
///
/// Hop `k` samples up to `fanouts[k]` neighbors of every node first reached by hop `k - 1`.
pub fn csr_sample_subgraph(
    indptr: &[i64],
    indices: &[i64],
    seeds: &[i64],
    fanouts: &[usize],
    replace: bool,
    rng_seed: u64,
) -> Result<SubgraphOutput> {
    check_rows(indptr, indices.len(), seeds)?;
    let num_nodes = indptr.len() as i64 - 1;

    let mut map = NodeMap::new();
    map.reserve(seeds.len());
    for (i, &u) in seeds.iter().enumerate() {
        if !map.get_or_insert(u, i as i64).1 {
            return Err(AlRustError::InvalidArgument(format!(
                "seeds must be distinct: node {u} appears more than once"
            )));
        }
    }

    let mut out = SubgraphOutput {
        nodes: seeds.to_vec(),
        row: Vec::new(),
        col: Vec::new(),
        eids: Vec::new(),
        nodes_per_hop: vec![seeds.len() as i64],
        edges_per_hop: Vec::with_capacity(fanouts.len()),
    };
    let mut start = 0;
    for (hop, &fanout) in fanouts.iter().enumerate() {
        let end = out.nodes.len();
        let hop_out = csr_sample_neighbors(
            indptr,
            indices,
            &out.nodes[start..end],
            fanout,
            replace,
            hop_seed(rng_seed, hop),
        )?;
        let edges = hop_out.neighbors.len();
        map.reserve(edges);
        out.row.reserve(edges);
        out.col.reserve(edges);
        for (i, range) in hop_out.indptr.windows(2).enumerate() {
            let target = (start + i) as i64;
            for &v in &hop_out.neighbors[range[0] as usize..range[1] as usize] {
                if v < 0 || v >= num_nodes {
                    return Err(AlRustError::IndexOutOfBounds(format!(
                        "CSR indices contain {v}, out of bounds for num_nodes = {num_nodes}"
                    )));
                }
                let (local, added) = map.get_or_insert(v, out.nodes.len() as i64);
                if added {
                    out.nodes.push(v);
                }
                out.row.push(local);
                out.col.push(target);
            }
        }
        out.eids.extend_from_slice(&hop_out.eids);
        out.nodes_per_hop.push((out.nodes.len() - end) as i64);
        out.edges_per_hop.push(edges as i64);
        start = end;
    }
    Ok(out)
}
