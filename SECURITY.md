# Security Policy

## Reporting a Vulnerability

If you discover a memory safety issue, out-of-bounds access in an `unsafe` kernel or FFI boundary, or a panic across the PyO3 FFI boundary, please report it privately: on GitHub, open **Security > Report a vulnerability**
(https://github.com/alhasanmolla/alrust/security/advisories/new). Please do not open a public issue first.

## Safety Guarantees

- All public Python entry points validate dtype, shape, contiguity, indices, and CSR bounds before entering hot loops.
- `alrust-core` avoids unnecessary `unsafe`; every `unsafe` block (e.g., SIMD intrinsics, DLPack/CUDA pointer interop) requires a documented `// SAFETY:` proof and Miri / unit-test coverage.
