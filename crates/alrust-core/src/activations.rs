// SPDX-License-Identifier: MIT OR Apache-2.0
//! Custom fused activation kernels (`GELU`, `SiLU`, `Mish`) forward and backward.
//!
//! Includes:
//! - Exact scalar implementations (`f32` and `f64`) for maximum precision (`gradcheck`).
//! - Runtime-detected x86_64 AVX2+FMA fast SIMD path for `f32` behind the `simd` feature flag
//!   (all activations and the fused RNN `tanh`).
//! - Thresholded Rayon chunk parallelism behind the `rayon` feature flag.

use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Supported activation functions in `alrust-core`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationKind {
    GeluExact,
    GeluTanh,
    SiLU,
    Mish,
}

const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
const GELU_COEFF: f64 = 0.044_715;

#[inline(always)]
fn scalar_sigmoid<T: KernelFloat>(x: T) -> T {
    let one = T::one_val();
    let zero = T::zero_val();
    // Numerically stable sigmoid without overflow for extreme negative x.
    if x.to_f64() >= 0.0 {
        one / (one + (zero - x).exp_val())
    } else {
        let ex = x.exp_val();
        ex / (one + ex)
    }
}

#[inline(always)]
fn scalar_softplus<T: KernelFloat>(x: T) -> T {
    let ax = x.abs_val();
    let zero = T::zero_val();
    (zero - ax).exp_val().ln_1p_val() + x.max_val(zero)
}

#[inline(always)]
fn scalar_fwd<T: KernelFloat>(kind: ActivationKind, x: T) -> T {
    let half = T::from_f64(0.5);
    let one = T::one_val();
    match kind {
        ActivationKind::GeluExact => {
            let cdf = half * (one + (x * T::from_f64(INV_SQRT_2)).erf_val());
            x * cdf
        }
        ActivationKind::GeluTanh => {
            let k = T::from_f64(SQRT_2_OVER_PI);
            let c = T::from_f64(GELU_COEFF);
            let inner = k * (x + c * x * x * x);
            half * x * (one + inner.tanh_val())
        }
        ActivationKind::SiLU => x * scalar_sigmoid(x),
        ActivationKind::Mish => x * scalar_softplus(x).tanh_val(),
    }
}

#[inline(always)]
fn scalar_bwd<T: KernelFloat>(kind: ActivationKind, x: T, grad_out: T) -> T {
    let half = T::from_f64(0.5);
    let one = T::one_val();
    let deriv = match kind {
        ActivationKind::GeluExact => {
            let cdf = half * (one + (x * T::from_f64(INV_SQRT_2)).erf_val());
            let pdf = T::from_f64(INV_SQRT_2PI) * (T::from_f64(-0.5) * x * x).exp_val();
            cdf + x * pdf
        }
        ActivationKind::GeluTanh => {
            let k = T::from_f64(SQRT_2_OVER_PI);
            let c = T::from_f64(GELU_COEFF);
            let c3 = T::from_f64(3.0 * GELU_COEFF);
            let inner = k * (x + c * x * x * x);
            let t = inner.tanh_val();
            let sech2 = one - t * t;
            let dinner = k * (one + c3 * x * x);
            half * (one + t) + half * x * sech2 * dinner
        }
        ActivationKind::SiLU => {
            let sig = scalar_sigmoid(x);
            sig * (one + x * (one - sig))
        }
        ActivationKind::Mish => {
            let sp = scalar_softplus(x);
            let tsp = sp.tanh_val();
            let sig = scalar_sigmoid(x);
            tsp + x * (one - tsp * tsp) * sig
        }
    };
    grad_out * deriv
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod simd_x86 {
    use super::ActivationKind;
    use std::arch::x86_64::*;

    /// Fast AVX2+FMA `exp(x)`, accurate to about 2 ULP for normal `f32` results.
    /// Clamps the input to `[-87.3, 88.7]`; NaN inputs propagate to the output.
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` CPU features are enabled.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn fast_exp_ps(x: __m256) -> __m256 {
        let min_x = _mm256_set1_ps(-87.336_55);
        let max_x = _mm256_set1_ps(88.722_84);
        // `max_ps`/`min_ps` return the SECOND operand when either is NaN, so `x` must come second.
        let xc = _mm256_min_ps(max_x, _mm256_max_ps(min_x, x));

        let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
        let ln2_hi = _mm256_set1_ps(0.693_145_75);
        let ln2_lo = _mm256_set1_ps(1.428_606_8e-6);

        let n = _mm256_round_ps(
            _mm256_mul_ps(xc, log2e),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, xc));

        // Degree-5 minimax polynomial on r in [-ln2/2, ln2/2], relative error < 1e-7.
        let mut p = _mm256_set1_ps(8.297_648e-3);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.191_543e-2));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_757_5e-1));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.499_988_94));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(9.999_997e-1));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.000_000_1));

        let ni = _mm256_cvtps_epi32(n);
        let bias = _mm256_set1_epi32(127);
        let exp_bits = _mm256_slli_epi32(_mm256_add_epi32(ni, bias), 23);
        let pow2n = _mm256_castsi256_ps(exp_bits);
        _mm256_mul_ps(p, pow2n)
    }

    /// Fast AVX2+FMA `tanh(x)`; NaN inputs propagate to the output.
    ///
    /// `|x| < 0.625` uses the Cephes odd polynomial (keeps relative accuracy near zero);
    /// larger inputs use `sign(x) * (1 - 2 / (exp(2|x|) + 1))`, saturated at `|x| >= 10`.
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` CPU features are enabled.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn fast_tanh_ps(x: __m256) -> __m256 {
        let two = _mm256_set1_ps(2.0);
        let one = _mm256_set1_ps(1.0);
        let sign_mask = _mm256_set1_ps(-0.0);
        let sign = _mm256_and_ps(x, sign_mask);
        let ax = _mm256_andnot_ps(sign_mask, x);

        // Large |x|. `ax` is the second operand of `min_ps` so that NaN propagates.
        let axc = _mm256_min_ps(_mm256_set1_ps(10.0), ax);
        // SAFETY: `avx2` and `fma` are active in this function.
        let e2x = unsafe { fast_exp_ps(_mm256_mul_ps(two, axc)) };
        let big = _mm256_sub_ps(one, _mm256_div_ps(two, _mm256_add_ps(e2x, one)));
        let big = _mm256_or_ps(big, sign);

        // Small |x|: x + x^3 * P(x^2)
        let z = _mm256_mul_ps(x, x);
        let mut p = _mm256_set1_ps(-5.704_988_7e-3);
        p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.063_909e-2));
        p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-5.373_971_5e-2));
        p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.333_144_2e-1));
        p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-3.333_328e-1));
        let small = _mm256_fmadd_ps(_mm256_mul_ps(p, z), x, x);

        let is_small = _mm256_cmp_ps(ax, _mm256_set1_ps(0.625), _CMP_LT_OQ);
        _mm256_blendv_ps(big, small, is_small)
    }

    /// `y[i] = tanh(y[i] + hh[i] + bias[i])` for one RNN row of `f32`.
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` are supported and that all slices have equal length.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn fused_bias_tanh_f32_avx2(y: &mut [f32], hh: &[f32], bias: &[f32]) {
        let len = y.len();
        let y_ptr = y.as_mut_ptr();
        let tail = len - len % 8;
        for offset in (0..tail).step_by(8) {
            // SAFETY: `offset + 8 <= tail <= len` and all three slices have length `len`.
            unsafe {
                let v = _mm256_add_ps(
                    _mm256_add_ps(
                        _mm256_loadu_ps(y_ptr.add(offset)),
                        _mm256_loadu_ps(hh.as_ptr().add(offset)),
                    ),
                    _mm256_loadu_ps(bias.as_ptr().add(offset)),
                );
                _mm256_storeu_ps(y_ptr.add(offset), fast_tanh_ps(v));
            }
        }
        for idx in tail..len {
            y[idx] = (y[idx] + hh[idx] + bias[idx]).tanh();
        }
    }

    /// `0.5 * erfc(|x| / sqrt(2))` and `exp(-x^2 / 2)` (Abramowitz & Stegun 7.1.26, |err| < 1.5e-7).
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` CPU features are enabled.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn upper_tail_ps(x: __m256) -> (__m256, __m256) {
        let one = _mm256_set1_ps(1.0);
        let ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0), x);
        let neg_half_x2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(-0.5), x), x);
        // SAFETY: `avx2` and `fma` are active in this function.
        let e = unsafe { fast_exp_ps(neg_half_x2) };
        // 0.3275911 / sqrt(2)
        let t = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_set1_ps(0.231_641_9), ax, one));
        let mut p = _mm256_set1_ps(1.061_405_4);
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.453_152));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.421_413_8));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.284_496_74));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.254_829_6));
        let q = _mm256_mul_ps(_mm256_mul_ps(p, t), _mm256_mul_ps(_mm256_set1_ps(0.5), e));
        (q, e)
    }

    /// Normal CDF and `exp(-x^2 / 2)`.
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` CPU features are enabled.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn normal_cdf_ps(x: __m256) -> (__m256, __m256) {
        // SAFETY: `avx2` and `fma` are active in this function.
        let (q, e) = unsafe { upper_tail_ps(x) };
        // `blendv` picks by the sign bit of `x`.
        let cdf = _mm256_blendv_ps(_mm256_sub_ps(_mm256_set1_ps(1.0), q), q, x);
        (cdf, e)
    }

    /// Apply `$body` to 8 lanes at a time; `$tail` handles the last `len % 8` elements.
    macro_rules! map_lanes {
        ($len:expr, $out:expr, |$offset:ident| $body:expr, |$idx:ident| $tail:expr) => {{
            let len: usize = $len;
            let simd = len - len % 8;
            let mut $offset = 0;
            while $offset < simd {
                // SAFETY: `offset + 8 <= len`, every slice has length `len`, `out` is uniquely
                // borrowed, and `avx2` + `fma` are enabled in the calling function.
                unsafe { _mm256_storeu_ps($out.as_mut_ptr().add($offset), $body) };
                $offset += 8;
            }
            for $idx in simd..len {
                $out[$idx] = $tail;
            }
        }};
    }

    /// AVX2+FMA forward activation for `f32` slices.
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` CPU features are supported on the host CPU.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn forward_f32_avx2(kind: ActivationKind, input: &[f32], output: &mut [f32]) {
        let len = input.len();
        assert_eq!(len, output.len());
        let ptr = input.as_ptr();
        let one = _mm256_set1_ps(1.0);
        let half = _mm256_set1_ps(0.5);
        let two = _mm256_set1_ps(2.0);
        let sign_mask = _mm256_set1_ps(-0.0);
        let scalar = |idx: usize| super::scalar_fwd(kind, input[idx]);

        match kind {
            ActivationKind::SiLU => map_lanes!(
                len,
                output,
                |i| {
                    let x = _mm256_loadu_ps(ptr.add(i));
                    let e = fast_exp_ps(_mm256_xor_ps(x, sign_mask));
                    _mm256_mul_ps(x, _mm256_div_ps(one, _mm256_add_ps(one, e)))
                },
                |idx| scalar(idx)
            ),
            ActivationKind::GeluTanh => {
                let k = _mm256_set1_ps(super::SQRT_2_OVER_PI as f32);
                let c = _mm256_set1_ps(super::GELU_COEFF as f32);
                map_lanes!(
                    len,
                    output,
                    |i| {
                        let x = _mm256_loadu_ps(ptr.add(i));
                        let x3 = _mm256_mul_ps(_mm256_mul_ps(x, x), x);
                        let t = fast_tanh_ps(_mm256_mul_ps(k, _mm256_fmadd_ps(c, x3, x)));
                        _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, t))
                    },
                    |idx| scalar(idx)
                )
            }
            ActivationKind::GeluExact => map_lanes!(
                len,
                output,
                |i| {
                    let x = _mm256_loadu_ps(ptr.add(i));
                    _mm256_mul_ps(x, normal_cdf_ps(x).0)
                },
                |idx| scalar(idx)
            ),
            ActivationKind::Mish => {
                let hi = _mm256_set1_ps(40.0);
                map_lanes!(
                    len,
                    output,
                    |i| {
                        // With u = e^x and a = u(u + 2): tanh(ln(1 + u)) = a / (a + 2), so no log
                        // is needed. u is capped at e^40 (u^2 stays finite; the ratio is 1.0).
                        let x = _mm256_loadu_ps(ptr.add(i));
                        let u = fast_exp_ps(_mm256_min_ps(hi, x));
                        let a = _mm256_mul_ps(u, _mm256_add_ps(u, two));
                        _mm256_mul_ps(x, _mm256_div_ps(a, _mm256_add_ps(a, two)))
                    },
                    |idx| scalar(idx)
                )
            }
        }
    }

    /// AVX2+FMA backward activation for `f32` slices.
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` CPU features are supported on the host CPU.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn backward_f32_avx2(
        kind: ActivationKind,
        input: &[f32],
        grad_out: &[f32],
        grad_in: &mut [f32],
    ) {
        let len = input.len();
        assert!(len == grad_out.len() && len == grad_in.len());
        let ptr = input.as_ptr();
        let go = grad_out.as_ptr();
        let one = _mm256_set1_ps(1.0);
        let half = _mm256_set1_ps(0.5);
        let two = _mm256_set1_ps(2.0);
        let sign_mask = _mm256_set1_ps(-0.0);
        let scalar = |idx: usize| super::scalar_bwd(kind, input[idx], grad_out[idx]);

        match kind {
            ActivationKind::SiLU => map_lanes!(
                len,
                grad_in,
                |i| {
                    let x = _mm256_loadu_ps(ptr.add(i));
                    let e = fast_exp_ps(_mm256_xor_ps(x, sign_mask));
                    let sig = _mm256_div_ps(one, _mm256_add_ps(one, e));
                    let d = _mm256_mul_ps(sig, _mm256_fmadd_ps(x, _mm256_sub_ps(one, sig), one));
                    _mm256_mul_ps(_mm256_loadu_ps(go.add(i)), d)
                },
                |idx| scalar(idx)
            ),
            ActivationKind::GeluTanh => {
                let k = _mm256_set1_ps(super::SQRT_2_OVER_PI as f32);
                let c = _mm256_set1_ps(super::GELU_COEFF as f32);
                let c3 = _mm256_set1_ps((3.0 * super::GELU_COEFF) as f32);
                map_lanes!(
                    len,
                    grad_in,
                    |i| {
                        let x = _mm256_loadu_ps(ptr.add(i));
                        let x2 = _mm256_mul_ps(x, x);
                        let x3 = _mm256_mul_ps(x2, x);
                        let t = fast_tanh_ps(_mm256_mul_ps(k, _mm256_fmadd_ps(c, x3, x)));
                        let sech2 = _mm256_fnmadd_ps(t, t, one);
                        let dinner = _mm256_mul_ps(k, _mm256_fmadd_ps(c3, x2, one));
                        let term1 = _mm256_mul_ps(half, _mm256_add_ps(one, t));
                        let term2 =
                            _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_mul_ps(sech2, dinner));
                        _mm256_mul_ps(_mm256_loadu_ps(go.add(i)), _mm256_add_ps(term1, term2))
                    },
                    |idx| scalar(idx)
                )
            }
            ActivationKind::GeluExact => {
                let norm = _mm256_set1_ps(super::INV_SQRT_2PI as f32);
                map_lanes!(
                    len,
                    grad_in,
                    |i| {
                        let x = _mm256_loadu_ps(ptr.add(i));
                        let (cdf, e) = normal_cdf_ps(x);
                        let d = _mm256_fmadd_ps(x, _mm256_mul_ps(norm, e), cdf);
                        _mm256_mul_ps(_mm256_loadu_ps(go.add(i)), d)
                    },
                    |idx| scalar(idx)
                )
            }
            ActivationKind::Mish => {
                let hi = _mm256_set1_ps(40.0);
                map_lanes!(
                    len,
                    grad_in,
                    |i| {
                        // t + x * (1 - t^2) * sigmoid(x), rewritten with u = e^x, a = u(u + 2):
                        // (1 - t^2) * sigmoid(x) = [2(1 + u) / (a + 2)] * [2u / (a + 2)]
                        let x = _mm256_loadu_ps(ptr.add(i));
                        let u = fast_exp_ps(_mm256_min_ps(hi, x));
                        let a = _mm256_mul_ps(u, _mm256_add_ps(u, two));
                        let inv = _mm256_div_ps(one, _mm256_add_ps(a, two));
                        let f1 = _mm256_mul_ps(_mm256_mul_ps(two, _mm256_add_ps(one, u)), inv);
                        let f2 = _mm256_mul_ps(_mm256_mul_ps(two, u), inv);
                        let d = _mm256_fmadd_ps(x, _mm256_mul_ps(f1, f2), _mm256_mul_ps(a, inv));
                        _mm256_mul_ps(_mm256_loadu_ps(go.add(i)), d)
                    },
                    |idx| scalar(idx)
                )
            }
        }
    }

    /// `y[i] = tanh(y[i] + bias[i])`.
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` are supported and both slices have equal length.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn bias_tanh_f32_avx2(y: &mut [f32], bias: &[f32]) {
        let ptr = y.as_ptr();
        map_lanes!(
            y.len(),
            y,
            |i| fast_tanh_ps(_mm256_add_ps(
                _mm256_loadu_ps(ptr.add(i)),
                _mm256_loadu_ps(bias.as_ptr().add(i))
            )),
            |idx| (y[idx] + bias[idx]).tanh()
        );
    }

    /// Fast AVX2+FMA logistic sigmoid; NaN inputs propagate to the output.
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` CPU features are enabled.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn sigmoid_ps(x: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        // SAFETY: `avx2` and `fma` are active in this function.
        let e = unsafe { fast_exp_ps(_mm256_xor_ps(x, _mm256_set1_ps(-0.0))) };
        _mm256_div_ps(one, _mm256_add_ps(one, e))
    }

    /// See [`super::lstm_row_f32`].
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` are supported, `z` and `bias` hold `4 * y.len()` values
    /// and `c` holds `y.len()`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn lstm_row_avx2(z: &mut [f32], bias: &[f32], c: &mut [f32], y: &mut [f32]) {
        let h = y.len();
        let simd = h - h % 8;
        let zp = z.as_mut_ptr();
        for at in (0..simd).step_by(8) {
            // SAFETY: `at + 8 <= h`, so `gate * h + at + 8 <= 4 * h`.
            unsafe {
                let sum = |gate: usize| {
                    _mm256_add_ps(
                        _mm256_loadu_ps(zp.add(gate * h + at)),
                        _mm256_loadu_ps(bias.as_ptr().add(gate * h + at)),
                    )
                };
                let (i, f) = (sigmoid_ps(sum(0)), sigmoid_ps(sum(1)));
                let (g, o) = (fast_tanh_ps(sum(2)), sigmoid_ps(sum(3)));
                let cp = c.as_mut_ptr().add(at);
                let cell = _mm256_fmadd_ps(f, _mm256_loadu_ps(cp), _mm256_mul_ps(i, g));
                _mm256_storeu_ps(cp, cell);
                _mm256_storeu_ps(y.as_mut_ptr().add(at), _mm256_mul_ps(o, fast_tanh_ps(cell)));
                for (gate, v) in [i, f, g, o].into_iter().enumerate() {
                    _mm256_storeu_ps(zp.add(gate * h + at), v);
                }
            }
        }
        super::lstm_row_scalar(z, bias, c, y, simd);
    }

    /// See [`super::gru_row_f32`].
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` are supported, `zx`, `zh` and both biases hold
    /// `3 * y.len()` values and `prev` holds `y.len()`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn gru_row_avx2(
        zx: &mut [f32],
        zh: &mut [f32],
        bias: (&[f32], &[f32]),
        prev: &[f32],
        y: &mut [f32],
    ) {
        let h = y.len();
        let simd = h - h % 8;
        let (xp, hp) = (zx.as_mut_ptr(), zh.as_mut_ptr());
        for at in (0..simd).step_by(8) {
            // SAFETY: `at + 8 <= h`, so `gate * h + at + 8 <= 3 * h`.
            unsafe {
                let add = |v: *const f32, b: &[f32], gate: usize| {
                    _mm256_add_ps(
                        _mm256_loadu_ps(v.add(gate * h + at)),
                        _mm256_loadu_ps(b.as_ptr().add(gate * h + at)),
                    )
                };
                let sum = |gate| _mm256_add_ps(add(xp, bias.0, gate), add(hp, bias.1, gate));
                let (r, z) = (sigmoid_ps(sum(0)), sigmoid_ps(sum(1)));
                let q = add(hp, bias.1, 2);
                let n = fast_tanh_ps(_mm256_fmadd_ps(r, q, add(xp, bias.0, 2)));
                let old = _mm256_loadu_ps(prev.as_ptr().add(at));
                let new = _mm256_fmadd_ps(z, _mm256_sub_ps(old, n), n);
                _mm256_storeu_ps(y.as_mut_ptr().add(at), new);
                for (gate, v) in [r, z, n].into_iter().enumerate() {
                    _mm256_storeu_ps(xp.add(gate * h + at), v);
                }
                _mm256_storeu_ps(hp.add(2 * h + at), q);
            }
        }
        super::gru_row_scalar(zx, zh, bias, prev, y, simd);
    }

    /// See [`super::gru_row_grad_f32`].
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` are supported, `gates` holds `4 * h` values, `dzx` and
    /// `dzh` hold `3 * h` and the other slices `h`, where `h = dh.len()`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn gru_row_grad_avx2(
        gates: &[f32],
        prev: &[f32],
        grad_y: &[f32],
        dh: &mut [f32],
        dzx: &mut [f32],
        dzh: &mut [f32],
    ) {
        let h = dh.len();
        let simd = h - h % 8;
        for at in (0..simd).step_by(8) {
            // SAFETY: `at + 8 <= h`, so `gate * h + at + 8` stays within each slice.
            unsafe {
                let one = _mm256_set1_ps(1.0);
                let gate = |k: usize| _mm256_loadu_ps(gates.as_ptr().add(k * h + at));
                let (r, z, n, q) = (gate(0), gate(1), gate(2), gate(3));
                let dp = dh.as_mut_ptr().add(at);
                let d = _mm256_add_ps(
                    _mm256_loadu_ps(grad_y.as_ptr().add(at)),
                    _mm256_loadu_ps(dp),
                );
                let not_z = _mm256_sub_ps(one, z);
                let dn = _mm256_mul_ps(_mm256_mul_ps(d, not_z), _mm256_fnmadd_ps(n, n, one));
                let step = _mm256_sub_ps(_mm256_loadu_ps(prev.as_ptr().add(at)), n);
                let dz = _mm256_mul_ps(_mm256_mul_ps(d, step), _mm256_mul_ps(z, not_z));
                let slope = _mm256_mul_ps(r, _mm256_sub_ps(one, r));
                let dr = _mm256_mul_ps(_mm256_mul_ps(dn, q), slope);
                for (k, v) in [dr, dz, dn].into_iter().enumerate() {
                    _mm256_storeu_ps(dzx.as_mut_ptr().add(k * h + at), v);
                }
                for (k, v) in [dr, dz, _mm256_mul_ps(dn, r)].into_iter().enumerate() {
                    _mm256_storeu_ps(dzh.as_mut_ptr().add(k * h + at), v);
                }
                _mm256_storeu_ps(dp, _mm256_mul_ps(d, z));
            }
        }
        super::gru_row_grad_scalar(gates, prev, grad_y, dh, dzx, dzh, simd);
    }

    /// See [`super::lstm_row_grad_f32`].
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` are supported, `gates` and `dz` hold `4 * h` values and
    /// every other slice `h`, where `h = dh.len()`.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lstm_row_grad_avx2(
        gates: &[f32],
        cell: &[f32],
        c_prev: &[f32],
        grad_y: &[f32],
        dh: &[f32],
        dc: &mut [f32],
        dz: &mut [f32],
    ) {
        let h = dh.len();
        let simd = h - h % 8;
        let one = _mm256_set1_ps(1.0);
        for at in (0..simd).step_by(8) {
            // SAFETY: `at + 8 <= h`, so `gate * h + at + 8 <= 4 * h`.
            unsafe {
                let load = |s: &[f32]| _mm256_loadu_ps(s.as_ptr().add(at));
                let gate = |k: usize| _mm256_loadu_ps(gates.as_ptr().add(k * h + at));
                let (i, f, g, o) = (gate(0), gate(1), gate(2), gate(3));
                let tc = fast_tanh_ps(load(cell));
                let dh = _mm256_add_ps(load(grad_y), load(dh));
                let dho = _mm256_mul_ps(dh, o);
                let slope = _mm256_fnmadd_ps(tc, tc, one);
                let d = _mm256_fmadd_ps(dho, slope, _mm256_loadu_ps(dc.as_ptr().add(at)));
                let di =
                    _mm256_mul_ps(_mm256_mul_ps(d, g), _mm256_mul_ps(i, _mm256_sub_ps(one, i)));
                let df = _mm256_mul_ps(
                    _mm256_mul_ps(d, load(c_prev)),
                    _mm256_mul_ps(f, _mm256_sub_ps(one, f)),
                );
                let dg = _mm256_mul_ps(_mm256_mul_ps(d, i), _mm256_fnmadd_ps(g, g, one));
                let d_o = _mm256_mul_ps(_mm256_mul_ps(dho, tc), _mm256_sub_ps(one, o));
                for (k, v) in [di, df, dg, d_o].into_iter().enumerate() {
                    _mm256_storeu_ps(dz.as_mut_ptr().add(k * h + at), v);
                }
                _mm256_storeu_ps(dc.as_mut_ptr().add(at), _mm256_mul_ps(d, f));
            }
        }
        super::lstm_row_grad_scalar(gates, cell, c_prev, grad_y, dh, dc, dz, simd);
    }
}

/// One GRU step for one row, from element `from` on. See [`gru_row_f32`].
pub(crate) fn gru_row_scalar<T: KernelFloat>(
    zx: &mut [T],
    zh: &mut [T],
    bias: (&[T], &[T]),
    prev: &[T],
    y: &mut [T],
    from: usize,
) {
    let (h, (bx, bh)) = (y.len(), bias);
    for k in from..h {
        let sum = |at: usize| zx[at] + bx[at] + zh[at] + bh[at];
        let (r, z) = (scalar_sigmoid(sum(k)), scalar_sigmoid(sum(h + k)));
        let q = zh[2 * h + k] + bh[2 * h + k];
        let n = (zx[2 * h + k] + bx[2 * h + k] + r * q).tanh_val();
        y[k] = n + z * (prev[k] - n);
        (zx[k], zx[h + k], zx[2 * h + k], zh[2 * h + k]) = (r, z, n, q);
    }
}

/// Backward of one GRU step for one row, from element `from` on. See [`gru_row_grad_f32`].
pub(crate) fn gru_row_grad_scalar<T: KernelFloat>(
    gates: &[T],
    prev: &[T],
    grad_y: &[T],
    dh: &mut [T],
    dzx: &mut [T],
    dzh: &mut [T],
    from: usize,
) {
    let (h, one) = (dh.len(), T::one_val());
    for k in from..h {
        let (r, z, n, q) = (gates[k], gates[h + k], gates[2 * h + k], gates[3 * h + k]);
        let d = grad_y[k] + dh[k];
        let dn = d * (one - z) * (one - n * n);
        let dz = d * (prev[k] - n) * z * (one - z);
        let dr = dn * q * r * (one - r);
        (dzx[k], dzx[h + k], dzx[2 * h + k]) = (dr, dz, dn);
        (dzh[k], dzh[h + k], dzh[2 * h + k]) = (dr, dz, dn * r);
        dh[k] = d * z;
    }
}

/// One GRU step for one row. `zx` and `zh` (`[3h]` each) enter as `W_ih x` and `W_hh h`; `zx`
/// leaves as the gates `r, z, n` and the last third of `zh` as `W_hn h + b_hn`. `y` receives the
/// new hidden state.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn gru_row_f32(
    zx: &mut [f32],
    zh: &mut [f32],
    bias: (&[f32], &[f32]),
    prev: &[f32],
    y: &mut [f32],
) {
    let h = y.len();
    assert!(crate::native::available());
    assert!(zx.len() == 3 * h && zh.len() == 3 * h && prev.len() == h);
    assert!(bias.0.len() == 3 * h && bias.1.len() == 3 * h);
    // SAFETY: CPU support and lengths are asserted above.
    unsafe { simd_x86::gru_row_avx2(zx, zh, bias, prev, y) }
}

/// Backward of one GRU step for one row. `gates` holds `r, z, n, W_hn h + b_hn`. `dh` enters as the
/// gradient of the new hidden state and leaves as the part of the previous one's that does not go
/// through `W_hh`. `dzx` and `dzh` receive the gradients of `W_ih x` and `W_hh h`.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn gru_row_grad_f32(
    gates: &[f32],
    prev: &[f32],
    grad_y: &[f32],
    dh: &mut [f32],
    dzx: &mut [f32],
    dzh: &mut [f32],
) {
    let h = dh.len();
    assert!(crate::native::available());
    assert!(gates.len() == 4 * h && dzx.len() == 3 * h && dzh.len() == 3 * h);
    assert!(prev.len() == h && grad_y.len() == h);
    // SAFETY: CPU support and lengths are asserted above.
    unsafe { simd_x86::gru_row_grad_avx2(gates, prev, grad_y, dh, dzx, dzh) }
}

/// One LSTM step for one row, from element `from` on. See [`lstm_row_f32`].
pub(crate) fn lstm_row_scalar<T: KernelFloat>(
    z: &mut [T],
    bias: &[T],
    c: &mut [T],
    y: &mut [T],
    from: usize,
) {
    let h = y.len();
    for k in from..h {
        let i = scalar_sigmoid(z[k] + bias[k]);
        let f = scalar_sigmoid(z[h + k] + bias[h + k]);
        let g = (z[2 * h + k] + bias[2 * h + k]).tanh_val();
        let o = scalar_sigmoid(z[3 * h + k] + bias[3 * h + k]);
        c[k] = f * c[k] + i * g;
        y[k] = o * c[k].tanh_val();
        (z[k], z[h + k], z[2 * h + k], z[3 * h + k]) = (i, f, g, o);
    }
}

/// Backward of one LSTM step for one row, from element `from` on. See [`lstm_row_grad_f32`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn lstm_row_grad_scalar<T: KernelFloat>(
    gates: &[T],
    cell: &[T],
    c_prev: &[T],
    grad_y: &[T],
    dh: &[T],
    dc: &mut [T],
    dz: &mut [T],
    from: usize,
) {
    let (h, one) = (dh.len(), T::one_val());
    for k in from..h {
        let (i, f, g, o) = (gates[k], gates[h + k], gates[2 * h + k], gates[3 * h + k]);
        let tc = cell[k].tanh_val();
        let dho = (grad_y[k] + dh[k]) * o;
        let d = dc[k] + dho * (one - tc * tc);
        dz[k] = d * g * i * (one - i);
        dz[h + k] = d * c_prev[k] * f * (one - f);
        dz[2 * h + k] = d * i * (one - g * g);
        dz[3 * h + k] = dho * tc * (one - o);
        dc[k] = d * f;
    }
}

/// One LSTM step for one row. `z` (`[4h]`) enters as `W_ih x + W_hh h` and leaves as the gates
/// `i, f, g, o`; `c` is updated in place and `y` receives the new hidden state.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn lstm_row_f32(z: &mut [f32], bias: &[f32], c: &mut [f32], y: &mut [f32]) {
    let h = y.len();
    assert!(crate::native::available());
    assert!(z.len() == 4 * h && bias.len() == 4 * h && c.len() == h);
    // SAFETY: CPU support and lengths are asserted above.
    unsafe { simd_x86::lstm_row_avx2(z, bias, c, y) }
}

/// Backward of one LSTM step for one row. `dc` enters as the gradient of the new cell state and
/// leaves as that of the previous one; `dz` (`[4h]`) receives the gradient of the gate inputs.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn lstm_row_grad_f32(
    gates: &[f32],
    cell: &[f32],
    c_prev: &[f32],
    grad_y: &[f32],
    dh: &[f32],
    dc: &mut [f32],
    dz: &mut [f32],
) {
    let h = dh.len();
    assert!(crate::native::available());
    assert!(gates.len() == 4 * h && dz.len() == 4 * h);
    assert!(cell.len() == h && c_prev.len() == h && grad_y.len() == h && dc.len() == h);
    // SAFETY: CPU support and lengths are asserted above.
    unsafe { simd_x86::lstm_row_grad_avx2(gates, cell, c_prev, grad_y, dh, dc, dz) }
}

/// `y[i] = tanh(y[i] + bias[i])`; requires AVX2+FMA (checked).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn bias_tanh_f32(y: &mut [f32], bias: &[f32]) {
    assert!(y.len() == bias.len() && crate::native::available());
    // SAFETY: CPU support and equal lengths are asserted above.
    unsafe { simd_x86::bias_tanh_f32_avx2(y, bias) }
}

/// Fused RNN step for one row: `y[i] = tanh(y[i] + hh[i] + bias[i])`.
///
/// # Panics
/// Panics if the slices differ in length.
#[inline]
pub(crate) fn fused_bias_tanh<T: KernelFloat>(y: &mut [T], hh: &[T], bias: &[T]) {
    assert!(y.len() == hh.len() && y.len() == bias.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>()
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            // SAFETY: TypeId equality guarantees `T` is `f32`, so the casts keep size, alignment
            // and layout; `y` is uniquely borrowed; lengths are equal (asserted above); and
            // `avx2` + `fma` were detected at runtime.
            unsafe {
                simd_x86::fused_bias_tanh_f32_avx2(
                    std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut f32, y.len()),
                    std::slice::from_raw_parts(hh.as_ptr() as *const f32, hh.len()),
                    std::slice::from_raw_parts(bias.as_ptr() as *const f32, bias.len()),
                );
            }
            return;
        }
    }
    for ((y_v, &h_v), &b_v) in y.iter_mut().zip(hh).zip(bias) {
        *y_v = (*y_v + h_v + b_v).tanh_val();
    }
}

#[inline]
pub(crate) fn forward_chunk<T: KernelFloat>(kind: ActivationKind, input: &[T], output: &mut [T]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>()
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            // SAFETY: TypeId equality guarantees `T` is `f32` (same size/align/layout),
            // and runtime detection verified `avx2` + `fma`.
            let in_f32 =
                unsafe { std::slice::from_raw_parts(input.as_ptr() as *const f32, input.len()) };
            // SAFETY: TypeId equality guarantees `T` is `f32`, and `output` is uniquely borrowed.
            let out_f32 = unsafe {
                std::slice::from_raw_parts_mut(output.as_mut_ptr() as *mut f32, output.len())
            };
            // SAFETY: `avx2` and `fma` detected above.
            unsafe { simd_x86::forward_f32_avx2(kind, in_f32, out_f32) };
            return;
        }
    }

    for (&x, y) in input.iter().zip(output.iter_mut()) {
        *y = scalar_fwd(kind, x);
    }
}

#[inline]
pub(crate) fn backward_chunk<T: KernelFloat>(
    kind: ActivationKind,
    input: &[T],
    grad_out: &[T],
    grad_in: &mut [T],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>()
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            // SAFETY: TypeId equality guarantees `T` is `f32`.
            let in_f32 =
                unsafe { std::slice::from_raw_parts(input.as_ptr() as *const f32, input.len()) };
            // SAFETY: TypeId equality guarantees `T` is `f32`.
            let go_f32 = unsafe {
                std::slice::from_raw_parts(grad_out.as_ptr() as *const f32, grad_out.len())
            };
            // SAFETY: TypeId equality guarantees `T` is `f32`, and `grad_in` is uniquely borrowed.
            let gi_f32 = unsafe {
                std::slice::from_raw_parts_mut(grad_in.as_mut_ptr() as *mut f32, grad_in.len())
            };
            // SAFETY: `avx2` and `fma` detected above.
            unsafe { simd_x86::backward_f32_avx2(kind, in_f32, go_f32, gi_f32) };
            return;
        }
    }

    for ((&x, &go), gi) in input.iter().zip(grad_out.iter()).zip(grad_in.iter_mut()) {
        *gi = scalar_bwd(kind, x, go);
    }
}

/// Inputs with fewer elements than this always run on the calling thread.
pub const ACTIVATION_PAR_THRESHOLD: usize = 4 * ACTIVATION_GRAIN;

/// Smallest parallel task. Fewer than four of them do not pay for waking the workers.
const ACTIVATION_GRAIN: usize = 16_384;

/// Elements per parallel task: an even share per thread, in whole cache lines.
#[cfg(feature = "rayon")]
fn par_chunk_len(len: usize) -> usize {
    len.div_ceil(rayon::current_num_threads())
        .next_multiple_of(16)
        .max(ACTIVATION_GRAIN)
}

/// Elementwise activation forward pass into `output`.
pub fn activation_forward_into<T: KernelFloat>(
    kind: ActivationKind,
    input: &[T],
    output: &mut [T],
) -> Result<()> {
    if input.len() != output.len() {
        return Err(AlRustError::InvalidShape(format!(
            "input length ({}) != output length ({})",
            input.len(),
            output.len()
        )));
    }
    #[cfg(feature = "rayon")]
    if input.len() >= ACTIVATION_PAR_THRESHOLD {
        let chunk = par_chunk_len(input.len());
        input
            .par_chunks(chunk)
            .zip(output.par_chunks_mut(chunk))
            .for_each(|(in_c, out_c)| forward_chunk(kind, in_c, out_c));
        return Ok(());
    }
    forward_chunk(kind, input, output);
    Ok(())
}

/// Elementwise activation backward pass into `grad_in`.
pub fn activation_backward_into<T: KernelFloat>(
    kind: ActivationKind,
    input: &[T],
    grad_out: &[T],
    grad_in: &mut [T],
) -> Result<()> {
    if input.len() != grad_out.len() || input.len() != grad_in.len() {
        return Err(AlRustError::InvalidShape(format!(
            "input length ({}), grad_out length ({}) and grad_in length ({}) differ",
            input.len(),
            grad_out.len(),
            grad_in.len()
        )));
    }
    #[cfg(feature = "rayon")]
    if input.len() >= ACTIVATION_PAR_THRESHOLD {
        let chunk = par_chunk_len(input.len());
        input
            .par_chunks(chunk)
            .zip(grad_out.par_chunks(chunk))
            .zip(grad_in.par_chunks_mut(chunk))
            .for_each(|((in_c, go_c), gi_c)| backward_chunk(kind, in_c, go_c, gi_c));
        return Ok(());
    }
    backward_chunk(kind, input, grad_out, grad_in);
    Ok(())
}

/// Elementwise activation forward pass into a newly allocated buffer.
pub fn activation_forward<T: KernelFloat>(kind: ActivationKind, input: &[T]) -> Vec<T> {
    let mut output = vec![T::zero_val(); input.len()];
    activation_forward_into(kind, input, &mut output).expect("lengths are equal");
    output
}

/// Elementwise activation backward pass into a newly allocated buffer.
pub fn activation_backward<T: KernelFloat>(
    kind: ActivationKind,
    input: &[T],
    grad_out: &[T],
) -> Result<Vec<T>> {
    let mut grad_in = vec![T::zero_val(); input.len()];
    activation_backward_into(kind, input, grad_out, &mut grad_in)?;
    Ok(grad_in)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sweep() -> Vec<f32> {
        let mut xs: Vec<f32> = (-120_000..=120_000).map(|i| i as f32 * 1e-3).collect();
        for e in -37..=37 {
            let v = 10f32.powi(e);
            xs.extend([v, -v]);
        }
        xs.extend([0.0, -0.0, 0.624_999, 0.625, 0.625_001]);
        xs
    }

    /// The SIMD path must match an f64 reference in relative terms, including near zero.
    #[test]
    fn fused_tanh_f32_matches_f64_reference() {
        let xs = sweep();
        let zeros = vec![0.0f32; xs.len()];
        let mut ys = xs.clone();
        fused_bias_tanh(&mut ys, &zeros, &zeros);
        for (&x, &y) in xs.iter().zip(&ys) {
            let want = f64::from(x).tanh();
            let err = (f64::from(y) - want).abs();
            assert!(
                err <= 4e-7 * want.abs() + 1e-38,
                "tanh({x}) = {y}, want {want}"
            );
        }
    }

    #[test]
    fn fused_tanh_propagates_nan_and_saturates() {
        for n in [3usize, 8, 19] {
            let zeros = vec![0.0f32; n];
            let mut y = vec![f32::INFINITY; n];
            y[0] = f32::NAN;
            y[1] = f32::NEG_INFINITY;
            fused_bias_tanh(&mut y, &zeros, &zeros);
            assert!(
                y[0].is_nan(),
                "a NaN input must never become a finite value"
            );
            assert_eq!(y[1], -1.0);
            assert!(y[2..].iter().all(|&v| v == 1.0));
        }
    }

    #[test]
    fn simd_activations_match_f64_reference() {
        let xs = sweep();
        let xs64: Vec<f64> = xs.iter().map(|&x| f64::from(x)).collect();
        let ones = vec![1.0f32; xs.len()];
        let ones64 = vec![1.0f64; xs.len()];
        for kind in [
            ActivationKind::SiLU,
            ActivationKind::GeluTanh,
            ActivationKind::GeluExact,
            ActivationKind::Mish,
        ] {
            let y = activation_forward(kind, &xs);
            let y64 = activation_forward(kind, &xs64);
            let g = activation_backward(kind, &xs, &ones).unwrap();
            let g64 = activation_backward(kind, &xs64, &ones64).unwrap();
            for i in 0..xs.len() {
                // f32 cubes overflow for |x| > 1e12 in GeluTanh's derivative; PyTorch does the same.
                if xs[i].abs() > 1e12 {
                    continue;
                }
                let ey = (f64::from(y[i]) - y64[i]).abs();
                assert!(
                    ey <= 1e-6 * (1.0 + y64[i].abs()),
                    "{kind:?} fwd x={}",
                    xs[i]
                );
                let eg = (f64::from(g[i]) - g64[i]).abs();
                assert!(eg <= 2e-6, "{kind:?} bwd x={} err={eg}", xs[i]);
            }
        }
    }
}
