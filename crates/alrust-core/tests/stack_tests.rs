// SPDX-License-Identifier: MIT OR Apache-2.0
use alrust_core::stack::{Columns, copy_rows, reversed_rows};
use proptest::prelude::*;

/// Batch sizes of a packed batch, and for every row its `(sequence, position from the start)`.
fn pack(mut lengths: Vec<usize>) -> (Vec<usize>, Vec<(usize, usize)>, Vec<usize>) {
    lengths.sort_unstable_by(|a, b| b.cmp(a));
    let sizes: Vec<usize> = (0..lengths[0])
        .map(|t| lengths.iter().filter(|&&l| l > t).count())
        .collect();
    let rows = sizes
        .iter()
        .enumerate()
        .flat_map(|(t, &size)| (0..size).map(move |b| (b, t)))
        .collect();
    (sizes, rows, lengths)
}

#[test]
fn miri_safe_reversed_rows_small_case() {
    // Lengths 3 and 1: packed rows are a0 b0 a1 a2.
    assert_eq!(reversed_rows(&[2, 1, 1]).unwrap(), [3, 1, 2, 0]);
    assert!(reversed_rows(&[]).unwrap().is_empty());
    assert!(reversed_rows(&[1, 2]).is_err());
    assert!(reversed_rows(&[2, 0]).is_err());
}

#[test]
fn miri_safe_copy_rows_rejects_bad_sizes() {
    let c = |cols, first| Columns { cols, first };
    let src = [1.0, 2.0, 3.0, 4.0];
    let mut dst = [0.0; 4];
    assert!(copy_rows(&src, c(2, 1), &mut dst, c(2, 0), 2, None).is_err());
    assert!(copy_rows(&src, c(3, 0), &mut dst, c(2, 0), 2, None).is_err());
    assert!(copy_rows(&src, c(0, 0), &mut dst, c(2, 0), 0, None).is_err());
    assert!(copy_rows(&src, c(4, 0), &mut dst, c(2, 0), 2, None).is_err());
    assert!(copy_rows(&src, c(2, 0), &mut dst, c(2, 0), 2, Some(&[0, 2])).is_err());
    assert!(copy_rows(&src, c(2, 0), &mut dst, c(2, 0), 2, Some(&[1, 0])).is_ok());
    assert_eq!(dst, [3.0, 4.0, 1.0, 2.0]);
}

proptest! {
    #[test]
    fn every_sequence_is_reversed(lengths in prop::collection::vec(1usize..40, 1..40)) {
        let (sizes, rows, lengths) = pack(lengths);
        let reversed = reversed_rows(&sizes).unwrap();
        prop_assert_eq!(reversed.len(), rows.len());
        for (r, &from) in reversed.iter().enumerate() {
            let ((b, t), (b_from, t_from)) = (rows[r], rows[from]);
            prop_assert_eq!((b, lengths[b] - 1 - t), (b_from, t_from));
            prop_assert_eq!(reversed[from], r);
        }
    }

    /// Large enough for several threads. Joining and then splitting gives the inputs back.
    #[test]
    fn join_and_split_are_inverse(tokens in 1usize..900, width in 1usize..130) {
        let rows: Vec<usize> = (0..tokens).rev().collect();
        let value = |seed: usize| (0..tokens * width).map(|k| k * 2 + seed).collect::<Vec<_>>();
        let (a, b) = (value(0), value(1));
        let (one, left) = (Columns { cols: width, first: 0 }, Columns { cols: 2 * width, first: 0 });
        let right = Columns { first: width, ..left };
        let mut joined = vec![usize::MAX; 2 * tokens * width];
        copy_rows(&a, one, &mut joined, left, width, None).unwrap();
        copy_rows(&b, one, &mut joined, right, width, Some(&rows)).unwrap();
        for (r, row) in joined.chunks_exact(2 * width).enumerate() {
            let from = tokens - 1 - r;
            prop_assert_eq!(&row[..width], &a[r * width..][..width]);
            prop_assert_eq!(&row[width..], &b[from * width..][..width]);
        }
        let (mut a2, mut b2) = (vec![0; a.len()], vec![0; b.len()]);
        copy_rows(&joined, left, &mut a2, one, width, None).unwrap();
        copy_rows(&joined, right, &mut b2, one, width, Some(&rows)).unwrap();
        prop_assert_eq!((a2, b2), (a, b));
    }
}
