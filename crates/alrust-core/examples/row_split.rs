// SPDX-License-Identifier: MIT OR Apache-2.0
//! Experiment H6 (RESEARCH_LOG.md): can several threads share the recurrence of ONE LSTM sequence?
//!
//! Each thread owns some hidden units, and with them the rows of `W_hh` that compute their gates.
//! After every step the threads wait for each other, because the next step reads all of `h`.
//! Only the recurrence is measured. The projection of the inputs is given.
//!
//! Run: `cargo run --release -p alrust-core --example row_split`
//!
//! Fixed on 2026-12-20, before the first measurement:
//! - Deciding case: 32 steps, H=256, calls back to back, waking the threads included.
//! - STOP if 4 threads are less than 1.6x faster than 1 thread of the same code.
//! - The deciding version keeps the weights in panels. Arranging them is not part of the time. The
//!   version "as stored" needs no arranging; it was added after a trial run on the development server
//!   and is for information.
//! - Calls after a 2 ms pause are measured too: real programs do other work in between.

#[cfg(all(target_arch = "x86_64", feature = "rayon"))]
fn main() {
    experiment::run();
}

#[cfg(not(all(target_arch = "x86_64", feature = "rayon")))]
fn main() {
    println!("needs an x86-64 CPU and the `rayon` feature");
}

#[cfg(all(target_arch = "x86_64", feature = "rayon"))]
mod experiment {
    use std::arch::x86_64::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use alrust_core::lstm::{LstmInput, packed_lstm_forward_into};

    const STEPS: usize = 32;
    /// Rows of one weight panel: 8 registers of 8 values.
    const PANEL: usize = 64;
    const THREADS: [usize; 4] = [1, 2, 4, 8];
    const GATE: f64 = 1.6;

    /// Its own cache line, so that threads do not slow each other down by writing.
    #[repr(align(128))]
    struct Progress(AtomicUsize);

    #[derive(Clone, Copy)]
    struct Shared(*mut f32);
    // SAFETY: threads write disjoint ranges and read a range only after its writer reported it done.
    unsafe impl Send for Shared {}
    // SAFETY: as above.
    unsafe impl Sync for Shared {}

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

    /// The part of one thread: `units` hidden units, their weights and their projected inputs.
    struct Part {
        first: usize,
        units: usize,
        /// Panels of 64 rows, column by column. Row `g * units + u` is gate `g` of unit `u`.
        panels: Vec<f32>,
        /// `[steps, 4 * units]`
        projected: Vec<f32>,
    }

    fn split(w: &[f32], projected: &[f32], h: usize, threads: usize) -> Vec<Part> {
        let units = h / threads;
        assert!(h % threads == 0 && (4 * units) % PANEL == 0 && units % 8 == 0);
        (0..threads)
            .map(|t| {
                let first = t * units;
                let source = |row: usize| (row / units) * h + first + row % units;
                let mut panels = Vec::with_capacity(4 * units * h);
                for panel in (0..4 * units).step_by(PANEL) {
                    for col in 0..h {
                        panels.extend((panel..panel + PANEL).map(|r| w[source(r) * h + col]));
                    }
                }
                let rows = 0..4 * units;
                let projected = projected
                    .chunks_exact(4 * h)
                    .flat_map(|step| rows.clone().map(|r| step[source(r)]).collect::<Vec<_>>())
                    .collect();
                Part {
                    first,
                    units,
                    panels,
                    projected,
                }
            })
            .collect()
    }

    /// `out = add + panel * x` for 64 rows.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gemv_panel(panel: &[f32], x: *const f32, n: usize, add: &[f32], out: &mut [f32]) {
        assert!(panel.len() == n * PANEL && add.len() == PANEL && out.len() == PANEL);
        // SAFETY: the lengths were checked; `x` holds `n` values (promised by the caller).
        unsafe {
            let mut acc = [_mm256_setzero_ps(); 8];
            for (k, a) in acc.iter_mut().enumerate() {
                *a = _mm256_loadu_ps(add.as_ptr().add(8 * k));
            }
            for j in 0..n {
                let v = _mm256_broadcast_ss(&*x.add(j));
                let col = panel.as_ptr().add(j * PANEL);
                for (k, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_fmadd_ps(v, _mm256_loadu_ps(col.add(8 * k)), *a);
                }
            }
            for (k, a) in acc.iter().enumerate() {
                _mm256_storeu_ps(out.as_mut_ptr().add(8 * k), *a);
            }
        }
    }

    /// `out = add + w * x` for consecutive rows of `w` as PyTorch stores them, four at a time.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gemv_rows(w: &[f32], x: *const f32, n: usize, add: &[f32], out: &mut [f32]) {
        assert!(w.len() == n * out.len() && add.len() == out.len());
        assert!(n % 16 == 0 && out.len() % 4 == 0);
        for (k, out) in out.chunks_exact_mut(4).enumerate() {
            // SAFETY: the lengths were checked; `x` holds `n` values (promised by the caller).
            unsafe {
                let mut acc = [[_mm256_setzero_ps(); 2]; 4];
                for j in (0..n).step_by(16) {
                    let v = [_mm256_loadu_ps(x.add(j)), _mm256_loadu_ps(x.add(j + 8))];
                    for (row, acc) in acc.iter_mut().enumerate() {
                        let at = w.as_ptr().add((4 * k + row) * n + j);
                        acc[0] = _mm256_fmadd_ps(v[0], _mm256_loadu_ps(at), acc[0]);
                        acc[1] = _mm256_fmadd_ps(v[1], _mm256_loadu_ps(at.add(8)), acc[1]);
                    }
                }
                let sum = |a: [__m256; 2]| _mm256_add_ps(a[0], a[1]);
                let ab = _mm256_hadd_ps(sum(acc[0]), sum(acc[1]));
                let cd = _mm256_hadd_ps(sum(acc[2]), sum(acc[3]));
                let all = _mm256_hadd_ps(ab, cd);
                let low = _mm256_castps256_ps128(all);
                let sums = _mm_add_ps(low, _mm256_extractf128_ps::<1>(all));
                let z = _mm_add_ps(sums, _mm_loadu_ps(add.as_ptr().add(4 * k)));
                _mm_storeu_ps(out.as_mut_ptr(), z);
            }
        }
    }

    /// `exp` for moderate inputs, relative error about 1e-7.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn exp(x: __m256) -> __m256 {
        let x = _mm256_max_ps(
            _mm256_min_ps(x, _mm256_set1_ps(88.0)),
            _mm256_set1_ps(-87.0),
        );
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)),
        );
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
        let mut p = _mm256_set1_ps(1.0 / 720.0);
        for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
        }
        let bits = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
        _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(bits)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn sigmoid(x: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let e = exp(_mm256_sub_ps(_mm256_setzero_ps(), x));
        _mm256_div_ps(one, _mm256_add_ps(one, e))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn tanh(x: __m256) -> __m256 {
        let s = sigmoid(_mm256_add_ps(x, x));
        _mm256_fmsub_ps(_mm256_set1_ps(2.0), s, _mm256_set1_ps(1.0))
    }

    /// New cell and hidden state of the thread's units. Gate order: input, forget, cell, output.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gates(z: &[f32], cells: &mut [f32], h: *mut f32) {
        let units = cells.len();
        assert!(z.len() == 4 * units && units % 8 == 0);
        // SAFETY: the lengths were checked; `h` holds `units` values that only this thread writes.
        unsafe {
            for u in (0..units).step_by(8) {
                let gate = |g: usize| _mm256_loadu_ps(z.as_ptr().add(g * units + u));
                let c = _mm256_loadu_ps(cells.as_ptr().add(u));
                let new = _mm256_mul_ps(sigmoid(gate(0)), tanh(gate(2)));
                let c = _mm256_fmadd_ps(sigmoid(gate(1)), c, new);
                _mm256_storeu_ps(cells.as_mut_ptr().add(u), c);
                _mm256_storeu_ps(h.add(u), _mm256_mul_ps(sigmoid(gate(3)), tanh(c)));
            }
        }
    }

    /// One thread's share of the sequence. `y` is `[STEPS + 1, h]`, row 0 is the initial state.
    /// With `stored`, the weights are read from there instead of from the panels.
    fn work(
        part: &Part,
        stored: Option<&[f32]>,
        me: usize,
        y: Shared,
        h: usize,
        progress: &[Progress],
        start: usize,
    ) {
        let mut cells = vec![0.0; part.units];
        let mut z = vec![0.0; 4 * part.units];
        for (t, add) in part.projected.chunks_exact(4 * part.units).enumerate() {
            // SAFETY: `run` checked for AVX2 and FMA. Row `t` is complete, because every thread
            // reported it; row `t + 1` is written here only for this thread's own units.
            unsafe {
                let h_prev = y.0.add(t * h).cast_const();
                if let Some(w) = stored {
                    let n = part.units;
                    for (g, out) in z.chunks_exact_mut(n).enumerate() {
                        let rows = &w[(g * h + part.first) * h..][..n * h];
                        gemv_rows(rows, h_prev, h, &add[g * n..][..n], out);
                    }
                } else {
                    for (k, out) in z.chunks_exact_mut(PANEL).enumerate() {
                        let panel = &part.panels[k * PANEL * h..][..PANEL * h];
                        gemv_panel(panel, h_prev, h, &add[k * PANEL..][..PANEL], out);
                    }
                }
                gates(&z, &mut cells, y.0.add((t + 1) * h + part.first));
            }
            let done = start + t + 1;
            progress[me].0.store(done, Ordering::Release);
            for other in progress {
                let mut spins = 0u32;
                while other.0.load(Ordering::Acquire) < done {
                    spins += 1;
                    if spins < 4096 {
                        std::hint::spin_loop();
                    } else {
                        // Another program may hold the core that we are waiting for.
                        std::thread::yield_now();
                    }
                }
            }
        }
    }

    fn call(
        pool: &rayon::ThreadPool,
        parts: &[Part],
        stored: Option<&[f32]>,
        y: &mut [f32],
        h: usize,
        calls: &mut usize,
    ) {
        assert_eq!(y.len(), (STEPS + 1) * h);
        let start = *calls;
        let new = |_: &Part| Progress(AtomicUsize::new(start));
        let progress: Vec<Progress> = parts.iter().map(new).collect();
        let shared = Shared(y.as_mut_ptr());
        let run = |me: usize| work(&parts[me], stored, me, shared, h, &progress, start);
        if parts.len() == 1 {
            run(0);
        } else {
            pool.broadcast(|ctx| run(ctx.index()));
        }
        *calls += STEPS;
    }

    /// Plain `f64` version of the same recurrence.
    fn reference(w: &[f32], projected: &[f32], h: usize) -> Vec<f64> {
        let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
        let (mut state, mut cells, mut y) = (vec![0.0; h], vec![0.0; h], Vec::new());
        for step in projected.chunks_exact(4 * h) {
            let z: Vec<f64> = (0..4 * h)
                .map(|r| {
                    let row = &w[r * h..][..h];
                    let sum: f64 = row.iter().zip(&state).map(|(&a, b)| f64::from(a) * b).sum();
                    f64::from(step[r]) + sum
                })
                .collect();
            for u in 0..h {
                cells[u] = sigmoid(z[h + u]) * cells[u] + sigmoid(z[u]) * z[2 * h + u].tanh();
                state[u] = sigmoid(z[3 * h + u]) * cells[u].tanh();
            }
            y.extend_from_slice(&state);
        }
        y
    }

    /// Median milliseconds per call, back to back and after a pause of 2 ms.
    fn time(mut f: impl FnMut()) -> (f64, f64) {
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        for _ in 0..200 {
            f();
        }
        let blocks = (0..60).map(|_| {
            let t = Instant::now();
            for _ in 0..50 {
                f();
            }
            t.elapsed().as_secs_f64() * 1e3 / 50.0
        });
        let busy = median(blocks.collect());
        let single = (0..200).map(|_| {
            std::thread::sleep(Duration::from_millis(2));
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        });
        (busy, median(single.collect()))
    }

    /// The library's LSTM with one input value per step, so that the projection costs very little.
    fn library(pool: &rayon::ThreadPool, w: &[f32], h: usize) -> (f64, f64) {
        let (x, w_ih) = (values(5, STEPS, 1.0), values(6, 4 * h, 1.0));
        let (zeros, sizes) = (vec![0.0; h], [1; STEPS]);
        let input = LstmInput {
            x: &x,
            batch_sizes: &sizes,
            h_0: &zeros,
            c_0: &zeros,
            w_ih: &w_ih,
            w_hh: w,
            b_ih: None,
            b_hh: None,
            input_size: 1,
            hidden_size: h,
        };
        let (mut y, mut h_n, mut c_n) = (vec![0.0; STEPS * h], vec![0.0; h], vec![0.0; h]);
        pool.install(|| {
            time(|| packed_lstm_forward_into(&input, &mut y, &mut h_n, &mut c_n, None).unwrap())
        })
    }

    pub fn run() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            println!("needs AVX2 and FMA");
            return;
        }
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        println!("{cores} logical cores, {STEPS} steps, one sequence, recurrence only");
        println!("Speedups are against one thread with panels.");
        println!(
            "    H  weights    threads   ms, back to back        ms, after 2 ms pause    weights per thread"
        );
        let mut decision = None;
        for h in [128, 256, 512] {
            let (w, projected) = (
                values(1, 4 * h * h, 2.0 / (h as f32).sqrt()),
                values(2, STEPS * 4 * h, 1.0),
            );
            let want = reference(&w, &projected, h);
            let pools = THREADS.map(|n| {
                let builder = rayon::ThreadPoolBuilder::new().num_threads(n);
                builder.build().expect("thread pool")
            });
            let mut one = (0.0, 0.0);
            for stored in [None, Some(&w[..])] {
                let name = if stored.is_none() {
                    "panels"
                } else {
                    "as stored"
                };
                let mut first: Vec<f32> = Vec::new();
                for (pool, n) in pools.iter().zip(THREADS) {
                    let parts = split(&w, &projected, h, n);
                    let mut y = vec![0.0f32; (STEPS + 1) * h];
                    let mut calls = 0;
                    call(pool, &parts, stored, &mut y, h, &mut calls);
                    let pairs = y[h..].iter().zip(&want);
                    let error = pairs
                        .map(|(&a, b)| (f64::from(a) - b).abs())
                        .fold(0.0, f64::max);
                    assert!(error < 1e-4, "H={h}, {n} threads: wrong by {error}");
                    if n == 1 {
                        first.clone_from(&y);
                    }
                    assert!(y == first, "H={h}: {n} threads change the result");
                    if n > cores {
                        println!("{h:5}  {name:9}  {n:7}   correct, not timed: too few cores");
                        continue;
                    }
                    let (busy, paused) = time(|| call(pool, &parts, stored, &mut y, h, &mut calls));
                    if n == 1 && stored.is_none() {
                        one = (busy, paused);
                    }
                    let (gain, gain_paused) = (one.0 / busy, one.1 / paused);
                    println!(
                        "{h:5}  {name:9}  {n:7}   {busy:8.4}  ({gain:4.2}x)       {paused:8.4}  ({gain_paused:4.2}x)       {:5} KB",
                        4 * h * h * 4 / n / 1024
                    );
                    if h == 256 && n == 4 && stored.is_none() {
                        decision = Some((gain, gain_paused));
                    }
                }
            }
            let (busy, paused) = library(&pools[3], &w, h);
            println!(
                "{h:5}  today's library       {busy:8.4}  ({:4.2}x)       {paused:8.4}  ({:4.2}x)       one input value per step",
                one.0 / busy,
                one.1 / paused
            );
        }
        match decision {
            Some((gain, paused)) => println!(
                "\n{}: H=256, 4 threads reach {gain:.2}x of one thread (needed: {GATE}x); {paused:.2}x after a pause.",
                if gain >= GATE { "GO ON" } else { "STOP" }
            ),
            None => println!("\nNO DECISION: needs at least 4 logical cores."),
        }
    }
}
