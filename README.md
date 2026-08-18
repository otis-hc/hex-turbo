# Hex Turbo

[![Crates.io](https://img.shields.io/crates/v/hex-turbo.svg)](https://crates.io/crates/hex-turbo)
[![License](https://img.shields.io/crates/l/hex-turbo.svg)](https://crates.io/crates/hex-turbo)

**The fastest memory-safe Hex implementation.**

`hex-turbo` is a production-grade library engineered for **High Frequency Trading (HFT)**, **Mission-Critical Servers**, and **Embedded Systems** where CPU cycles are scarce and Undefined Behavior (UB) is unacceptable.

It aligns with **modern hardware reality** without sacrificing portability. It automatically detects the best algorithm at runtime:
*   **x86_64:** Uses AVX512 or AVX2 intrinsics.
*   **ARM / Other:** Falls back to a highly optimized Scalar kernel.

## Quick Start

### Installation
**Requires Rust 1.89+** (Due to stabilized AVX512 intrinsics).

```toml
[dependencies]
hex-turbo = "0.1"
```

### Encoding

```rust
use hex_turbo::LOWER_CASE;

fn main() {
    let data = b"Hello world";
    let encoded = LOWER_CASE.encode(data);
    assert_eq!(encoded, "48656c6c6f20776f726c64");
}
```

### Decoding

```rust
use hex_turbo::LOWER_CASE;

fn main() {
    let encoded = "48656c6c6f20776f726c64";

    // Returns Result<Vec<u8>, Error>
    let decoded = LOWER_CASE.decode(encoded).unwrap();

    assert_eq!(decoded, b"Hello world");
}
```

### Zero-Allocation (Stack)

For scenarios where heap allocation is too slow (e.g., HFT hot paths), write directly to stack buffers:

```rust
use hex_turbo::LOWER_CASE;

fn main() {
    let input = b"Raw bytes";
    let mut output = [0u8; 64];

    // Returns Result<usize, Error>
    let len = LOWER_CASE.encode_into(input, &mut output).unwrap();

    assert_eq!(&output[..len], b"526177206279746573");
}
```

## Compatibility & Stability

### Minimum Supported Rust Version (MSRV)
**This crate requires Rust 1.89.0 or newer.**
We rely on recently stabilized AVX512 intrinsics in the standard library to guarantee safety without external dependencies.
*   We **do not** plan to lower this requirement in the future.
*   We **do not** plan to support older compilers via feature flags.

### Public API Stability
The public API (traits, structs, and error types) is considered **Stable**.
*   We adhere to **Semantic Versioning**.
*   The current API surface will remain valid and backward-compatible throughout the `0.1.x` lifecycle.

## Performance

`hex-turbo` is designed to saturate the CPU pipeline. On modern hardware supporting **AVX512**, it achieves throughput near the theoretical limits of the memory controller.

### Cloud / Server (AMD EPYC Genoa)
*Executed on Zen 4 architecture with AVX512.*

| Operation | Throughput | vs `hex-simd` |
| :--- | :--- | :--- |
| **Decoding** | **84.02 GiB/s** | **+137%** (2.3x faster) |
| **Encoding** | **81.86 GiB/s** | **+51%** (1.5x faster) |
| **Latency (32B)** | **2.24 ns** | **Lowest in class** |

### Scaling Comparison
Performance scales linearly across payload sizes, outperforming all other Rust implementations in both raw throughput and small-input latency.

![Benchmark Graph](https://tee-git.com/hacer-bark/hex-turbo/blob/main/benches/img/hex_amd.png?raw=true)

**[See Full Benchmark Reports](https://tee-git.com/hacer-bark/hex-turbo/tree/main/docs/benchmarks)**

## Safety & Verification

Achieving maximum throughput must not cost memory safety. While we leverage `unsafe` intrinsics for SIMD, we have mathematically proven the absence of bugs using a "Swiss Cheese" model of verification layers.

*   **Kani Verified:** Mathematical proofs ensure no input (0..∞ bytes) can cause panics or overflows.
*   **MIRI Verified:** Validates that no Undefined Behavior (UB) occurs during execution across all architectures.
*   **MSan Audited:** MemorySanitizer confirms no logic is ever performed on uninitialized memory.
*   **Fuzz Tested:** Over 2.5 billion iterations with zero failures.

**Verified Architectures:**

| Architecture | MIRI | MSan | Kani | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Scalar** | ✅ | ✅ | ✅ | **Formally Verified** |
| **AVX2** | ✅ | ✅ | ✅ | **Formally Verified** |
| **AVX512** | ✅ | ✅ | ✅ | **Formally Verified** |

**[Read the Verification Audit](https://tee-git.com/hacer-bark/hex-turbo/blob/main/docs/verification.md)**

## Ecosystem Comparison

`hex-turbo` bridges the gap between the extreme speed of C libraries and the memory safety of Rust.

| Library | Implementation | Verified | Throughput |
| :--- | :--- | :---: | :--- |
| **hex-turbo** | SIMD (AVX512/AVX2) | ✅ | **~84 GiB/s** |
| [hex-simd](https://crates.io/crates/hex-simd) | SIMD (core::simd) | ❌ | ~35 GiB/s |
| [faster-hex](https://crates.io/crates/faster-hex) | SIMD (AVX2) | ❌ | ~37 GiB/s |
| [hex](https://crates.io/crates/hex) | Scalar | ✅ | ~0.8 GiB/s |

**[Read the Full Comparison](./docs/ecosystem_comparison.md)**

## Feature Flags

| Feature | Default | Description |
| :--- | :---: | :--- |
| `std` | ✅ | Enables `String` and `Vec` support. Disable for `no_std` environments. |
| `simd` | ✅ | Enables runtime detection for AVX512 and AVX2 intrinsics. |
| `unstable` | ❌ | Exposes raw `unsafe` internal functions (e.g., `encode_avx2`). |

## Documentation

*   [**Safety & Verification**](https://tee-git.com/hacer-bark/hex-turbo/blob/main/docs/verification.md) - Proofs, MIRI logs, and audit strategy.
*   [**Benchmarks & Methodology**](https://tee-git.com/hacer-bark/hex-turbo/tree/main/docs/benchmarks) - Hardware specs and reproduction steps.
*   [**Architecture & Design**](https://tee-git.com/hacer-bark/hex-turbo/blob/main/docs/design.md) - Internal data flow and SIMD selection logic.
*   [**Ecosystem Comparison**](https://tee-git.com/hacer-bark/hex-turbo/blob/main/docs/ecosystem_comparison.md) - Comparison of top Rust and C libs.
*   [**FAQ**](https://tee-git.com/hacer-bark/hex-turbo/blob/main/docs/faq.md) - Common questions about `no_std`, NEON, and embedded support.

## License

This project licensed under either the [MIT License](https://tee-git.com/hacer-bark/hex-turbo/blob/main/LICENSE-MIT) or the [Apache License, Version 2.0](https://tee-git.com/hacer-bark/hex-turbo/blob/main/LICENSE-APACHE) at your option.
