// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row copies that connect the directions and layers of a stacked recurrent network.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::error::{AlRustError, Result};

/// Values per thread below which more threads do not pay off.
#[cfg(feature = "rayon")]
const GRAIN: usize = 1 << 15;

/// For every row of a packed batch, the row that takes its place when each sequence is reversed.
///
/// Reversing twice gives the original order, so the same rows serve both directions.
pub fn reversed_rows(batch_sizes: &[usize]) -> Result<Vec<usize>> {
    if batch_sizes.windows(2).any(|w| w[0] < w[1]) || batch_sizes.last() == Some(&0) {
        return Err(AlRustError::InvalidArgument(
            "batch_sizes must be positive and must not increase".into(),
        ));
    }
    let mut offsets = Vec::with_capacity(batch_sizes.len());
    let mut tokens = 0;
    for &size in batch_sizes {
        offsets.push(tokens);
        tokens += size;
    }
    // Sequence `b` ends at the last step that still has more than `b` sequences.
    let mut last = vec![0; batch_sizes.first().copied().unwrap_or(0)];
    for (t, &size) in batch_sizes.iter().enumerate() {
        let next = batch_sizes.get(t + 1).copied().unwrap_or(0);
        last[next..size].fill(t);
    }
    let mut rows = Vec::with_capacity(tokens);
    for (t, &size) in batch_sizes.iter().enumerate() {
        rows.extend((0..size).map(|b| offsets[last[b] - t] + b));
    }
    Ok(rows)
}

/// True if [`copy_rows`] may use more than one thread.
pub fn copy_may_parallelize(values: usize) -> bool {
    #[cfg(feature = "rayon")]
    return values >= 2 * GRAIN;
    #[cfg(not(feature = "rayon"))]
    {
        let _ = values;
        false
    }
}

/// `width` columns of a row-major matrix with `cols` columns, starting at column `first`.
#[derive(Debug, Clone, Copy)]
pub struct Columns {
    pub cols: usize,
    pub first: usize,
}

/// Copy `width` values per row. Row `r` of `dst` comes from row `rows[r]` of `src`, or from row `r`
/// without `rows`. Other columns of `dst` stay as they are.
pub fn copy_rows<T: Copy + Send + Sync>(
    src: &[T],
    from: Columns,
    dst: &mut [T],
    to: Columns,
    width: usize,
    rows: Option<&[usize]>,
) -> Result<()> {
    let fits = |len: usize, c: Columns| {
        c.cols > 0 && len % c.cols == 0 && c.first.saturating_add(width) <= c.cols
    };
    let n = dst.len() / to.cols.max(1);
    if !fits(src.len(), from)
        || !fits(dst.len(), to)
        || src.len() / from.cols != n
        || rows.is_some_and(|rows| rows.len() != n || rows.iter().any(|&r| r >= n))
    {
        return Err(AlRustError::InvalidShape(
            "copy_rows: sizes do not fit together".into(),
        ));
    }
    let copy = |first: usize, part: &mut [T]| {
        for (k, out) in part.chunks_exact_mut(to.cols).enumerate() {
            let row = rows.map_or(first + k, |rows| rows[first + k]);
            let start = row * from.cols + from.first;
            out[to.first..to.first + width].copy_from_slice(&src[start..start + width]);
        }
    };
    #[cfg(feature = "rayon")]
    if copy_may_parallelize(n * width) {
        let parts = (n * width / GRAIN).min(rayon::current_num_threads());
        let chunk = n.div_ceil(parts.max(1));
        dst.par_chunks_mut(chunk * to.cols)
            .enumerate()
            .for_each(|(k, part)| copy(k * chunk, part));
        return Ok(());
    }
    copy(0, dst);
    Ok(())
}
