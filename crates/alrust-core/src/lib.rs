// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust CPU kernels for `alrust`.
//!
//! This crate intentionally has zero dependency on `pyo3` or Python C-API types.

pub mod activations;
pub mod cells;
pub mod error;
pub mod gemm;
pub mod graph;
pub mod gru;
pub mod lstm;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub mod native;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod native_gru;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod native_lstm;
#[cfg(all(feature = "simd", feature = "rayon", target_arch = "x86_64"))]
mod native_split;
pub mod rnn;
pub mod scan;
pub mod stack;

pub use activations::ActivationKind;
pub use error::{AlRustError, Result};
pub use gemm::GemmBackend;
pub use graph::{NeighborSampleOutput, SubgraphOutput};
