// SPDX-License-Identifier: MIT OR Apache-2.0
//! With the `host-test` feature, compiles the CUDA kernel source as ordinary C++ so that
//! `tests/host_kernels.rs` can run it on any machine. Does nothing otherwise.

fn main() {
    println!("cargo::rerun-if-changed=src/kernels.cu");
    println!("cargo::rerun-if-changed=tests/host_shim.cpp");
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "host-test")]
    cc::Build::new()
        .cpp(true)
        .file("tests/host_shim.cpp")
        .include("src")
        .warnings(false)
        .compile("alrust_host_kernels");
}
