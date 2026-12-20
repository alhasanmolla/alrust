// SPDX-License-Identifier: MIT OR Apache-2.0
//! LSTM inference for few sequences: the threads share every time step.
//!
//! [`crate::native_lstm`] gives each thread its own sequences, so a single one runs on one core.
//! Here each thread owns some hidden units, and with them the rows of both weight matrices that
//! compute their gates. Those rows stay in the L2 cache of its core. After every step the threads
//! wait for each other, because the next step reads the hidden state of all units.
//!
//! Waiting threads must all be running, or they would wait forever. Every worker of the pool gets
//! exactly one part, and [`IN_USE`] allows one such call at a time in the whole process: two of
//! them could each hold the workers that the other one needs.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::activations::lstm_row_f32;
use crate::lstm::LstmInput;
use crate::native::{PackedB, mul_packed, mul_transposed_add_stride};
use crate::native_lstm::{UNPACKED_MAX_TOKENS, WINDOW};

/// Units are handed out in blocks of this size: one cache line, so that no two threads write to
/// the same one if `y` is aligned.
const BLOCK: usize = 16;
/// Multiply-adds that make one more thread worthwhile.
const WORK_PER_THREAD: usize = 1 << 19;
/// More were not measured.
const MAX_THREADS: usize = 8;
/// Polls before a waiting thread offers its core to others.
const SPINS: u32 = 4096;

static IN_USE: Mutex<()> = Mutex::new(());

/// On its own cache lines, so that writing it does not slow down the other threads.
#[repr(align(128))]
struct Progress(AtomicUsize);

struct Barrier {
    steps_done: Vec<Progress>,
    failed: AtomicBool,
}

impl Barrier {
    /// Report `step` as done and wait until every thread has done it.
    fn wait(&self, me: usize, step: usize) {
        self.steps_done[me].0.store(step, Ordering::Release);
        for other in &self.steps_done {
            let mut polls = 0;
            while other.0.load(Ordering::Acquire) < step {
                assert!(
                    !self.failed.load(Ordering::Relaxed),
                    "another thread panicked"
                );
                polls += 1;
                if polls < SPINS {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
    }
}

/// Tells the others not to wait if this thread panics.
struct PanicGuard<'a>(&'a Barrier);

impl Drop for PanicGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.failed.store(true, Ordering::Relaxed);
        }
    }
}

/// An output that the threads fill together.
#[derive(Clone, Copy)]
struct Shared(*mut f32);
// SAFETY: every thread writes only to the columns of its own units, and reads values of others only
// after the barrier reported them as written.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

/// True if a call with this many multiply-adds may be split.
pub(crate) fn may_split(work: usize) -> bool {
    work >= 2 * WORK_PER_THREAD
}

/// Number of threads for this call; below 2 the caller should use the usual path.
fn threads(p: &LstmInput<'_, f32>) -> usize {
    let (i, h, batch) = (p.input_size, p.hidden_size, p.batch_sizes[0]);
    let tokens = p.x.len() / i;
    if tokens != batch * p.batch_sizes.len() {
        return 1; // lengths differ
    }
    let work = tokens.saturating_mul(4 * h).saturating_mul(i + h);
    let parts = (work / WORK_PER_THREAD)
        .min(h / BLOCK)
        .min(MAX_THREADS)
        .min(rayon::current_num_threads());
    // With a sequence for every thread, the usual path needs no waiting.
    if batch < parts { parts } else { 1 }
}

/// Forward pass without a tape. Returns false, with the outputs untouched, if this call is not for
/// this kernel or another one is running. Shapes are validated by the caller; at least one token.
pub(crate) fn forward(
    p: &LstmInput<'_, f32>,
    bias: &[f32],
    y: &mut [f32],
    h_n: &mut [f32],
    c_n: &mut [f32],
) -> bool {
    let parts = threads(p);
    if parts < 2 {
        return false;
    }
    let _in_use = match IN_USE.try_lock() {
        Ok(guard) => guard,
        // The mutex protects no data, so a panic in an earlier call does not matter.
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    let (h, batch, tokens) = (p.hidden_size, p.batch_sizes[0], p.x.len() / p.input_size);
    assert!(y.len() == tokens * h && h_n.len() == batch * h && c_n.len() == batch * h);
    assert!(bias.len() == 4 * h);

    let new = || Progress(AtomicUsize::new(0));
    let barrier = Barrier {
        steps_done: std::iter::repeat_with(new).take(parts).collect(),
        failed: AtomicBool::new(false),
    };
    let (blocks, shared_y, shared_c) = (
        h.div_ceil(BLOCK),
        Shared(y.as_mut_ptr()),
        Shared(c_n.as_mut_ptr()),
    );
    let edge = |part: usize| (part * blocks / parts * BLOCK).min(h);
    rayon::broadcast(|ctx| {
        let me = ctx.index();
        if me < parts {
            let _guard = PanicGuard(&barrier);
            let units = (edge(me), edge(me + 1));
            // SAFETY: the lengths are asserted above, and the units of the parts do not overlap.
            unsafe { run_part(p, bias, units, me, &barrier, shared_y, shared_c) };
        }
    });
    h_n.copy_from_slice(&y[(tokens - batch) * h..]);
    true
}

/// One matrix: the rows of the own units for all four gates.
enum Rows<'a> {
    Stored(&'a [f32]),
    Packed(PackedB),
}

impl<'a> Rows<'a> {
    /// `w` is `[4h, k]`.
    fn new(w: &'a [f32], k: usize, h: usize, (first, end): (usize, usize), pack: bool) -> Self {
        if !pack {
            return Self::Stored(w);
        }
        let mut own = Vec::with_capacity(4 * (end - first) * k);
        for gate in w.chunks_exact(h * k) {
            own.extend_from_slice(&gate[first * k..end * k]);
        }
        Self::Packed(PackedB::from_transposed(k, 4 * (end - first), &own))
    }

    /// `z += a * rows^T` for `m` rows of `a`; `z` is `[m, 4 * units]`.
    fn mul_add(
        &self,
        m: usize,
        a: &[f32],
        k: usize,
        h: usize,
        (first, end): (usize, usize),
        z: &mut [f32],
    ) {
        let units = end - first;
        match self {
            Self::Packed(w) => mul_packed(m, a, w, z, true),
            Self::Stored(w) => {
                for (g, gate) in w.chunks_exact(h * k).enumerate() {
                    let rows = &gate[first * k..end * k];
                    mul_transposed_add_stride(m, a, rows, k, &mut z[g * units..], 4 * units);
                }
            }
        }
    }
}

/// The share of one thread, from the first step to the last.
///
/// # Safety
/// `y` must hold `[tokens, h]` values and `c_n` `[batch, h]`. Every part of the call must run at the
/// same time with the same `barrier`, its own index `me` and units that no other part has.
unsafe fn run_part(
    p: &LstmInput<'_, f32>,
    bias: &[f32],
    units: (usize, usize),
    me: usize,
    barrier: &Barrier,
    y: Shared,
    c_n: Shared,
) {
    let (i, h, batch) = (p.input_size, p.hidden_size, p.batch_sizes[0]);
    let (steps, (first, end)) = (p.batch_sizes.len(), units);
    let n = end - first;
    let pack = steps * batch > UNPACKED_MAX_TOKENS;
    let w_ih = Rows::new(p.w_ih, i, h, units, pack);
    let w_hh = Rows::new(p.w_hh, h, h, units, pack);
    let own = |row: &[f32]| row[first..end].to_vec();
    let bias: Vec<f32> = bias.chunks_exact(h).flat_map(own).collect();
    let mut c: Vec<f32> = p.c_0.chunks_exact(h).flat_map(own).collect();
    let window = (WINDOW / batch).max(1);
    let mut z = vec![0.0f32; window.min(steps) * batch * 4 * n];

    for t in 0..steps {
        let at = t % window;
        if at == 0 {
            let rows = window.min(steps - t) * batch;
            let z = &mut z[..rows * 4 * n];
            z.fill(0.0);
            w_ih.mul_add(rows, &p.x[t * batch * i..][..rows * i], i, h, units, z);
        }
        let z = &mut z[at * batch * 4 * n..][..batch * 4 * n];
        let prev = if t == 0 {
            p.h_0
        } else {
            // SAFETY: step `t - 1` is inside `y`. All threads have finished writing it, and nobody
            // writes to it again.
            unsafe { std::slice::from_raw_parts(y.0.add((t - 1) * batch * h), batch * h) }
        };
        w_hh.mul_add(batch, prev, h, h, units, z);
        for (b, (z, c)) in z
            .chunks_exact_mut(4 * n)
            .zip(c.chunks_exact_mut(n))
            .enumerate()
        {
            // SAFETY: inside `y`, and only this thread touches these columns until the barrier.
            let out =
                unsafe { std::slice::from_raw_parts_mut(y.0.add((t * batch + b) * h + first), n) };
            lstm_row_f32(z, &bias, c, out);
        }
        barrier.wait(me, t + 1);
    }
    for (b, c) in c.chunks_exact(n).enumerate() {
        // SAFETY: inside `c_n`; only this thread writes these columns and nobody reads them.
        unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), c_n.0.add(b * h + first), n) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        };
        (0..len).map(|_| next()).collect()
    }

    struct Case {
        i: usize,
        h: usize,
        sizes: Vec<usize>,
        data: [Vec<f32>; 6],
    }

    impl Case {
        fn new(batch: usize, steps: usize, i: usize, h: usize) -> Self {
            let lens = [
                (steps * batch * i, 1.0),
                (batch * h, 1.0),
                (batch * h, 1.0),
                (4 * h * i, 0.1),
                (4 * h * h, 0.1),
                (4 * h, 1.0),
            ];
            let mut seed = 0;
            Self {
                i,
                h,
                sizes: vec![batch; steps],
                data: lens.map(|(len, scale)| {
                    seed += 1;
                    values(seed, len, scale)
                }),
            }
        }

        fn input(&self) -> LstmInput<'_, f32> {
            let [x, h_0, c_0, w_ih, w_hh, _] = &self.data;
            LstmInput {
                x,
                batch_sizes: &self.sizes,
                h_0,
                c_0,
                w_ih,
                w_hh,
                b_ih: None,
                b_hh: None,
                input_size: self.i,
                hidden_size: self.h,
            }
        }

        /// `[y, h_n, c_n]` and whether this kernel ran.
        fn run(&self, usual: bool) -> (bool, [Vec<f32>; 3]) {
            let (state, tokens) = (self.data[1].len(), self.data[0].len() / self.i);
            let mut out = [
                vec![0.0; tokens * self.h],
                vec![0.0; state],
                vec![0.0; state],
            ];
            let [y, h_n, c_n] = &mut out;
            let (p, bias) = (self.input(), &self.data[5]);
            if usual {
                // A tape keeps the call on the usual path.
                let (mut g, mut c) = (vec![0.0; 4 * y.len()], vec![0.0; y.len()]);
                crate::native_lstm::forward(&p, bias, y, h_n, c_n, Some((&mut g, &mut c)));
                return (false, out);
            }
            let ran = forward(&p, bias, y, h_n, c_n);
            (ran, out)
        }
    }

    fn pool(threads: usize) -> rayon::ThreadPool {
        let builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
        builder.build().expect("thread pool")
    }

    #[test]
    fn equals_the_usual_path_bit_for_bit() {
        if !crate::native::available() {
            return;
        }
        // Stored and packed weights, several windows, sizes that are no multiple of a block.
        let shapes = [
            (1, 32, 256, 256),
            (3, 20, 100, 133),
            (1, 300, 40, 96),
            (2, 90, 7, 250),
            (1, 8, 512, 512),
        ];
        for (batch, steps, i, h) in shapes {
            let case = Case::new(batch, steps, i, h);
            let want = case.run(true).1;
            for threads in [2, 5, 8, 11] {
                let (ran, got) = loop {
                    // Another test may hold the kernel.
                    let result = pool(threads).install(|| case.run(false));
                    if result.0 || batch >= threads {
                        break result;
                    }
                    std::thread::yield_now();
                };
                if ran {
                    assert!(got == want, "B={batch} T={steps} H={h}, {threads} threads");
                }
            }
        }
    }

    #[test]
    fn leaves_other_shapes_alone() {
        if !crate::native::available() {
            return;
        }
        let pool = pool(8);
        assert!(!pool.install(|| Case::new(1, 1, 8, 32).run(false).0)); // tiny
        assert!(!pool.install(|| Case::new(8, 40, 128, 128).run(false).0)); // enough sequences
        let mut case = Case::new(2, 40, 128, 128);
        case.sizes[39] = 1; // lengths differ
        case.data[0].truncate(79 * 128);
        assert!(!pool.install(|| case.run(false).0));
    }

    /// Calls from many threads at once, on a pool that is busy with other work. They must all
    /// finish with the right result, whether they got the kernel or not.
    #[test]
    fn concurrent_calls_do_not_block_each_other() {
        if !crate::native::available() {
            return;
        }
        use rayon::prelude::*;
        let case = Case::new(1, 24, 128, 192);
        let want = case.run(true).1;
        let pool = pool(4);
        let split = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..6 {
                s.spawn(|| {
                    for _ in 0..60 {
                        let (ran, out) = pool.install(|| {
                            let sum: usize = (0..2000).into_par_iter().map(|v| v % 7).sum();
                            assert!(sum > 0);
                            case.run(false)
                        });
                        if ran {
                            split.fetch_add(1, Ordering::Relaxed);
                            assert!(out == want);
                        }
                    }
                });
            }
        });
        assert!(split.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn a_panic_releases_the_waiting_threads() {
        let barrier = Barrier {
            steps_done: (0..2).map(|_| Progress(AtomicUsize::new(0))).collect(),
            failed: AtomicBool::new(false),
        };
        std::thread::scope(|s| {
            let waiting = s.spawn(|| barrier.wait(0, 1));
            let broken = s.spawn(|| {
                let _guard = PanicGuard(&barrier);
                panic!("expected by this test");
            });
            assert!(broken.join().is_err());
            assert!(waiting.join().is_err());
        });
    }
}
