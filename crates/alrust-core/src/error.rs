// SPDX-License-Identifier: MIT OR Apache-2.0
use thiserror::Error;

/// Unified error type returned by all `alrust-core` kernels.
#[derive(Debug, Error)]
pub enum AlRustError {
    #[error("invalid shape: {0}")]
    InvalidShape(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("index out of bounds: {0}")]
    IndexOutOfBounds(String),

    #[error("unsupported configuration: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, AlRustError>;
