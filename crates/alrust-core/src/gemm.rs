// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fast GEMM dispatch supporting both `faer` and `matrixmultiply` backends.

use crate::error::{AlRustError, Result};
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};

/// Supported pure-Rust GEMM backends for A/B benchmarking and runtime selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GemmBackend {
    /// The packed AVX2 engine in `native` for `f32` RNNs where the CPU supports it, else `Faer`.
    #[default]
    Auto,
    Faer,
    MatrixMultiply,
}

/// Scalar trait implemented for `f32` and `f64` kernels in `alrust-core`.
pub trait KernelFloat:
    Copy + Send + Sync + PartialEq + Default + std::ops::AddAssign + faer::traits::RealField + 'static
{
    fn zero_val() -> Self;
    fn one_val() -> Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn tanh_val(self) -> Self;
    fn exp_val(self) -> Self;
    fn ln_1p_val(self) -> Self;
    fn abs_val(self) -> Self;
    fn max_val(self, other: Self) -> Self;
    fn erf_val(self) -> Self;
    /// `exp`, written so that loops over it vectorize. For `f32` a polynomial with an error of about
    /// one unit in the last place; for `f64` the standard library's `exp`, so that gradient checks
    /// in double precision stay exact.
    #[inline(always)]
    fn exp_fast(self) -> Self {
        self.exp_val()
    }
    /// `exp(self) - 1`, accurate near zero; for `f32` written so that loops over it vectorize.
    fn exp_m1_fast(self) -> Self;
    fn sqrt_val(self) -> Self;

    #[allow(clippy::too_many_arguments)]
    fn mm_gemm(
        m: usize,
        k: usize,
        n: usize,
        alpha: Self,
        a: &[Self],
        rsa: isize,
        csa: isize,
        b: &[Self],
        rsb: isize,
        csb: isize,
        beta: Self,
        c: &mut [Self],
        rsc: isize,
        csc: isize,
    );
}

/// `exp` for `f32` (Cephes `expf`): range reduction by `ln 2`, a degree-6 polynomial, and `2^n`
/// built from the bits of the rounding constant. Branch-free and without float-to-int casts, so
/// loops over it vectorize. Relative error below 1e-7; NaN stays NaN; results are clamped to the
/// normal range, so `exp(-inf)` is about `1.6e-38` instead of 0.
#[inline(always)]
fn exp_f32(x: f32) -> f32 {
    // `clamp` keeps NaN.
    let x = x.clamp(-87.0, 88.0);
    // Adding 1.5 * 2^23 rounds to an integer `n` and leaves `n` in the low bits of `t`.
    const MAGIC: f32 = 12_582_912.0;
    let t = x * std::f32::consts::LOG2_E + MAGIC;
    let n = t - MAGIC;
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let p = ((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r
        + 1.666_666_5e-1)
        * r
        + 0.5;
    let y = p * r * r + r + 1.0;
    // The bits of `t` are 0x4B40_0000 + n for |n| < 2^22; n in [-126, 127] after the clamp gives a
    // biased exponent in [1, 254].
    let exponent = t.to_bits().wrapping_sub(0x4B40_0000 - 127) << 23;
    y * f32::from_bits(exponent)
}

impl KernelFloat for f32 {
    #[inline(always)]
    fn zero_val() -> Self {
        0.0
    }
    #[inline(always)]
    fn one_val() -> Self {
        1.0
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn tanh_val(self) -> Self {
        self.tanh()
    }
    #[inline(always)]
    fn exp_val(self) -> Self {
        self.exp()
    }
    #[inline(always)]
    fn ln_1p_val(self) -> Self {
        self.ln_1p()
    }
    #[inline(always)]
    fn abs_val(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn max_val(self, other: Self) -> Self {
        self.max(other)
    }
    #[inline(always)]
    fn erf_val(self) -> Self {
        libm::erff(self)
    }
    #[inline(always)]
    fn exp_fast(self) -> Self {
        exp_f32(self)
    }
    #[inline(always)]
    fn exp_m1_fast(self) -> Self {
        // Taylor series to the 7th power: relative error below 2e-7 for |x| < 0.5. Both branches
        // are computed and one is selected.
        let x = self;
        let series = x + x
            * x
            * (0.5
                + x * (1.0 / 6.0
                    + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x * (1.0 / 720.0 + x / 5040.0)))));
        let direct = exp_f32(x) - 1.0;
        if x.abs() < 0.5 { series } else { direct }
    }
    #[inline(always)]
    fn sqrt_val(self) -> Self {
        self.sqrt()
    }

    #[inline]
    fn mm_gemm(
        m: usize,
        k: usize,
        n: usize,
        alpha: Self,
        a: &[Self],
        rsa: isize,
        csa: isize,
        b: &[Self],
        rsb: isize,
        csb: isize,
        beta: Self,
        c: &mut [Self],
        rsc: isize,
        csc: isize,
    ) {
        // SAFETY: Caller (`gemm_rm`) validates that `a`, `b`, and `c` cover the exact
        // `[M, K]`, `[K, N]`, and `[M, N]` index ranges implied by the row/column strides.
        unsafe {
            matrixmultiply::sgemm(
                m,
                k,
                n,
                alpha,
                a.as_ptr(),
                rsa,
                csa,
                b.as_ptr(),
                rsb,
                csb,
                beta,
                c.as_mut_ptr(),
                rsc,
                csc,
            );
        }
    }
}

impl KernelFloat for f64 {
    #[inline(always)]
    fn zero_val() -> Self {
        0.0
    }
    #[inline(always)]
    fn one_val() -> Self {
        1.0
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn tanh_val(self) -> Self {
        self.tanh()
    }
    #[inline(always)]
    fn exp_val(self) -> Self {
        self.exp()
    }
    #[inline(always)]
    fn ln_1p_val(self) -> Self {
        self.ln_1p()
    }
    #[inline(always)]
    fn abs_val(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn max_val(self, other: Self) -> Self {
        self.max(other)
    }
    #[inline(always)]
    fn erf_val(self) -> Self {
        libm::erf(self)
    }
    #[inline(always)]
    fn sqrt_val(self) -> Self {
        self.sqrt()
    }
    #[inline(always)]
    fn exp_m1_fast(self) -> Self {
        self.exp_m1()
    }

    #[inline]
    fn mm_gemm(
        m: usize,
        k: usize,
        n: usize,
        alpha: Self,
        a: &[Self],
        rsa: isize,
        csa: isize,
        b: &[Self],
        rsb: isize,
        csb: isize,
        beta: Self,
        c: &mut [Self],
        rsc: isize,
        csc: isize,
    ) {
        // SAFETY: Caller (`gemm_rm`) validates that `a`, `b`, and `c` cover the exact
        // `[M, K]`, `[K, N]`, and `[M, N]` index ranges implied by the row/column strides.
        unsafe {
            matrixmultiply::dgemm(
                m,
                k,
                n,
                alpha,
                a.as_ptr(),
                rsa,
                csa,
                b.as_ptr(),
                rsb,
                csb,
                beta,
                c.as_mut_ptr(),
                rsc,
                csc,
            );
        }
    }
}

/// GEMMs with `m * k * n` below this always run on the calling thread.
pub const GEMM_PAR_THRESHOLD: usize = 524_288;

/// Select `faer` parallelism level. Uses Rayon only from [`GEMM_PAR_THRESHOLD`]
/// and the `rayon` feature is enabled.
#[inline]
pub(crate) fn select_par(m: usize, k: usize, n: usize, allow_parallel: bool) -> Par {
    if !allow_parallel {
        return Par::Seq;
    }
    #[cfg(feature = "rayon")]
    {
        if m.saturating_mul(k).saturating_mul(n) >= GEMM_PAR_THRESHOLD {
            Par::rayon(0)
        } else {
            Par::Seq
        }
    }
    #[cfg(not(feature = "rayon"))]
    {
        let _ = (m, k, n);
        Par::Seq
    }
}

/// Row-major GEMM: `C = alpha * op(A) * op(B) + beta * C`.
///
/// - If `trans_a` is false, `a` is `[m, k]` row-major; if true, `a` is `[k, m]` row-major.
/// - If `trans_b` is false, `b` is `[k, n]` row-major; if true, `b` is `[n, k]` row-major.
/// - `c` is always `[m, n]` row-major.
/// - `accumulate`: false overwrites `C` (`beta = 0`), true adds to `C` (`beta = 1`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_rm<T: KernelFloat>(
    backend: GemmBackend,
    m: usize,
    k: usize,
    n: usize,
    a: &[T],
    trans_a: bool,
    b: &[T],
    trans_b: bool,
    c: &mut [T],
    accumulate: bool,
    allow_parallel: bool,
) -> Result<()> {
    let expected_a = m
        .checked_mul(k)
        .ok_or_else(|| AlRustError::InvalidShape("GEMM dimensions m*k overflow".to_string()))?;
    let expected_b = k
        .checked_mul(n)
        .ok_or_else(|| AlRustError::InvalidShape("GEMM dimensions k*n overflow".to_string()))?;
    let expected_c = m
        .checked_mul(n)
        .ok_or_else(|| AlRustError::InvalidShape("GEMM dimensions m*n overflow".to_string()))?;

    if a.len() < expected_a {
        return Err(AlRustError::InvalidShape(format!(
            "GEMM lhs slice too short: expected >= {expected_a}, got {}",
            a.len()
        )));
    }
    if b.len() < expected_b {
        return Err(AlRustError::InvalidShape(format!(
            "GEMM rhs slice too short: expected >= {expected_b}, got {}",
            b.len()
        )));
    }
    if c.len() < expected_c {
        return Err(AlRustError::InvalidShape(format!(
            "GEMM dst slice too short: expected >= {expected_c}, got {}",
            c.len()
        )));
    }

    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        if !accumulate {
            c[..expected_c].fill(T::zero_val());
        }
        return Ok(());
    }

    let a_slice = &a[..expected_a];
    let b_slice = &b[..expected_b];
    let c_slice = &mut c[..expected_c];

    match backend {
        GemmBackend::Auto | GemmBackend::Faer => {
            let lhs: MatRef<'_, T> = if trans_a {
                MatRef::from_row_major_slice(a_slice, k, m).transpose()
            } else {
                MatRef::from_row_major_slice(a_slice, m, k)
            };
            let rhs: MatRef<'_, T> = if trans_b {
                MatRef::from_row_major_slice(b_slice, n, k).transpose()
            } else {
                MatRef::from_row_major_slice(b_slice, k, n)
            };
            let dst = MatMut::from_row_major_slice_mut(c_slice, m, n);
            let accum = if accumulate {
                Accum::Add
            } else {
                Accum::Replace
            };
            let par = select_par(m, k, n, allow_parallel);
            matmul(dst, accum, lhs, rhs, T::one_val(), par);
        }
        GemmBackend::MatrixMultiply => {
            let (rsa, csa) = if trans_a {
                (1isize, m as isize)
            } else {
                (k as isize, 1isize)
            };
            let (rsb, csb) = if trans_b {
                (1isize, k as isize)
            } else {
                (n as isize, 1isize)
            };
            let beta = if accumulate {
                T::one_val()
            } else {
                T::zero_val()
            };
            T::mm_gemm(
                m,
                k,
                n,
                T::one_val(),
                a_slice,
                rsa,
                csa,
                b_slice,
                rsb,
                csb,
                beta,
                c_slice,
                n as isize,
                1,
            );
        }
    }

    Ok(())
}
