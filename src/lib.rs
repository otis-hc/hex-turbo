//! # Hex Turbo
//!
//! A hex codec that peaks past 150 GiB/s, with every vector load and store of
//! its SIMD kernels proven by the [Kani](https://github.com/model-checking/kani)
//! model checker.
//!
//! The best kernel is picked per call: **AVX-512 VBMI** or **AVX2** on x86 via
//! runtime detection, and a scalar kernel in safe Rust everywhere else.
//! `no_std` is supported. Soft-float x86 targets (`x86_64-unknown-none`,
//! `*-uefi`) run scalar only, as rustc refuses vector features there.
//!
//! ## Usage
//!
//! ```rust
//! # #[cfg(feature = "std")]
//! # {
//! use hex_turbo::LOWER_CASE;
//!
//! let encoded = LOWER_CASE.encode(b"Hello world");
//! assert_eq!(encoded, "48656c6c6f20776f726c64");
//! assert_eq!(LOWER_CASE.decode(&encoded).unwrap(), b"Hello world");
//! # }
//! ```
//!
//! The slice APIs write into a caller-provided buffer and need no allocator:
//!
//! ```rust
//! use hex_turbo::LOWER_CASE;
//!
//! let mut output = [0u8; 64];
//! let len = LOWER_CASE.encode_slice(b"Raw bytes", &mut output).unwrap();
//! assert_eq!(&output[..len], b"526177206279746573");
//! ```
//!
//! [`UPPER_CASE`] encodes to `[0-9A-F]`; both engines decode either case.
//!
//! ## Feature Flags
//!
//! | Feature | Default | Description |
//! |---------|---------|-------------|
//! | **`std`** | Yes | `String`/`Vec` APIs. The slice APIs and every SIMD kernel work without it. |
//! | **`unstable`** | No | Exposes the raw kernels (`encode_avx2`, `decode_avx512_vbmi`, …), compiled on x86 except soft-float targets; each returns `None` where the CPU lacks it. |
//!
//! ## Selecting a Backend
//!
//! On x86 both SIMD kernels are compiled in, and the best one this CPU
//! supports is picked at runtime (CPUID, read once). Target features enabled
//! at compile time are used without detection:
//!
//! ```text
//! RUSTFLAGS='-C target-cpu=native' cargo build
//! RUSTFLAGS='-C target-feature=+avx512f,+avx512bw,+avx512vbmi' cargo build
//! ```
//!
//! The crate is `#![forbid(unsafe_code)]`. Feature detection, kernel entry
//! and the vector loads, stores and prefetches come from
//! [`cpu_dispatch`](https://docs.rs/cpu-dispatch): a kernel is entered only
//! with a token that exists where its CPU features are enabled or detected,
//! and every vector load and store moves a whole array of exactly its width.
//!
//! ## Safety & Verification
//!
//! The [README](https://crates.io/crates/hex-turbo) lists exactly what the
//! Kani proofs, tests and fuzzing cover, and what they don't.

#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![forbid(elided_lifetimes_in_paths, unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

#[cfg(all(doctest, feature = "std"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod engine;
mod error;
mod scalar;

// cpu-dispatch's own gate on its `x86` module: x86 targets that may use
// vector registers, which excludes soft-float ones (`x86_64-unknown-none`,
// `*-uefi`).
#[cfg(any(
    target_feature = "sse2",
    all(target_arch = "x86", not(any(target_os = "none", target_os = "uefi")))
))]
mod simd;
#[cfg(not(any(
    target_feature = "sse2",
    all(target_arch = "x86", not(any(target_os = "none", target_os = "uefi")))
)))]
#[path = "simd/none.rs"]
mod simd;

pub use engine::{Engine, LOWER_CASE, UPPER_CASE};
pub use error::Error;

pub(crate) use engine::Config;

/// Encodes `input` with [`LOWER_CASE`].
#[cfg(feature = "std")]
#[inline]
pub fn encode<T: AsRef<[u8]>>(input: T) -> String {
    LOWER_CASE.encode(input)
}

/// Encodes `input` with [`UPPER_CASE`].
#[cfg(feature = "std")]
#[inline]
pub fn encode_upper<T: AsRef<[u8]>>(input: T) -> String {
    UPPER_CASE.encode(input)
}

/// Decodes `input`, in either case.
///
/// # Errors
///
/// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
/// valid hex.
#[cfg(feature = "std")]
#[inline]
pub fn decode<T: AsRef<[u8]>>(input: T) -> Result<Vec<u8>, Error> {
    LOWER_CASE.decode(input)
}
