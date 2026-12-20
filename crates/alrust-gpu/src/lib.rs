// SPDX-License-Identifier: MIT OR Apache-2.0
//! Conditional v2 GPU backend (`cuda` feature) for `alrust`.

#[cfg(feature = "cuda")]
pub mod cuda_backend;
