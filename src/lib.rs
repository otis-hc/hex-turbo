//! # Hex Turbo
//!
//! A hex codec that peaks past 150 GiB/s, with every vector load and store of
//! its SIMD kernels proven by the [Kani](https://github.com/model-checking/kani)
//! model checker.
//!
//! The best kernel is picked per call: **AVX-512 VBMI**, **AVX2** or
//! **SSSE3** on x86 via runtime detection, **NEON** on `aarch64`, **SIMD128**
//! on `wasm32` when enabled at build time, and a scalar kernel in safe Rust
//! everywhere else. `no_std` is supported. Soft-float
//! targets (`x86_64-unknown-none`, `*-uefi`, `aarch64-unknown-none-softfloat`)
//! run scalar only, as rustc refuses vector features there; so does `i586`,
//! whose CPUs have no SSSE3.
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
//! ## Engines
//!
//! | Engine | Encodes to | Decodes |
//! |--------|------------|---------|
//! | [`LOWER_CASE`] | `[0-9a-f]` | `[0-9a-fA-F]` |
//! | [`UPPER_CASE`] | `[0-9A-F]` | `[0-9a-fA-F]` |
//! | [`LOWER_CASE_STRICT`] | `[0-9a-f]` | `[0-9a-f]` |
//! | [`UPPER_CASE_STRICT`] | `[0-9A-F]` | `[0-9A-F]` |
//! | [`Engine::custom`] | its alphabet | exactly its alphabet |
//!
//! ## Custom Alphabets
//!
//! [`Alphabet::new`] is a `const fn`, so its lookup tables are built at compile
//! time into a `static`:
//!
//! ```rust
//! use hex_turbo::{Alphabet, Engine};
//!
//! // Yubico's ModHex
//! static MODHEX: Alphabet = match Alphabet::new(b"cbdefghijklnrtuv") {
//!     Some(a) => a,
//!     None => unreachable!(),
//! };
//! static ENGINE: Engine = Engine::custom(&MODHEX);
//!
//! # #[cfg(feature = "std")] {
//! assert_eq!(ENGINE.encode(b"hi"), "hjhk");
//! # }
//! ```
//!
//! A custom alphabet decodes exactly its 16 characters. Every SIMD kernel
//! encodes and decodes it; AVX2, SSSE3 and SIMD128 decode one lookup per
//! high nibble it uses. See [`Engine::custom`].
//!
//! ## Feature Flags
//!
//! | Feature | Default | Description |
//! |---------|---------|-------------|
//! | **`std`** | Yes | `String`/`Vec` APIs. The slice APIs and every SIMD kernel work without it. |
//! | **`unstable`** | No | Exposes the raw kernels (`encode_avx2`, `decode_avx512_vbmi`, …), which return `None` when unavailable. On x86 without SSE2, the AVX2 and AVX-512 methods remain available on hosted targets and always return `None`. |
//! | **`wasm-simd`** | No | SIMD128 kernels on `wasm32`, with no target flag. The module then loads only on engines with SIMD. No effect on other targets. |
//!
//! ## Selecting a Backend
//!
//! Every kernel the target architecture has is compiled in, and the best one
//! this CPU supports is picked at runtime (CPUID, read once, on x86; NEON is
//! baseline on `aarch64`). Target features enabled at compile time are used
//! without detection:
//!
//! ```text
//! RUSTFLAGS='-C target-cpu=native' cargo build
//! RUSTFLAGS='-C target-feature=+avx512f,+avx512bw,+avx512vbmi' cargo build
//! ```
//!
//! On bare metal (`target_os = "none"` or `"uefi"`) with SSE2 enabled,
//! detection waits until the program calls the `unsafe`
//! [`cpu_dispatch::detect_bare_metal`](https://docs.rs/cpu-dispatch/0.2/cpu_dispatch/fn.detect_bare_metal.html);
//! until then only the target's own features count.
//!
//! WebAssembly has no runtime detection: an engine without SIMD rejects the
//! whole module. The SIMD128 kernels are compiled in where the `wasm-simd`
//! feature or the target enables `simd128`; otherwise wasm runs scalar.
//! The `relaxed-simd` target feature, a build flag only, swaps in its swizzle
//! and dot product, which skip the index fix-ups engines add on x86. Output is
//! identical, but Safari ships relaxed SIMD only behind a flag and won't load
//! such a module.
//!
//! ```text
//! cargo build --target wasm32-unknown-unknown --features wasm-simd
//! RUSTFLAGS='-C target-feature=+simd128,+relaxed-simd' cargo build --target wasm32-unknown-unknown
//! ```
//!
//! The crate is `#![forbid(unsafe_code)]`. Feature detection, kernel entry
//! and the vector loads, stores and prefetches come from
//! [`cpu_dispatch`](https://docs.rs/cpu-dispatch): a kernel is entered only
//! with a token that exists where its CPU features are enabled or detected,
//! and every vector load and store moves a whole array of exactly its width.
//! On wasm none of them needs `unsafe`, so SIMD128 uses neither tokens nor
//! `cpu_dispatch`.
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

mod alphabet;
mod engine;
mod error;
mod scalar;

// Soft-float targets (`x86_64-unknown-none`, `*-uefi`, `aarch64-unknown-none-softfloat`)
// can't enable SSE or NEON in a kernel (rust-lang/rust#117938, #134375).
#[cfg(any(
    target_feature = "sse2",
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    )
))]
mod simd;

/// No vector kernels on this target: every call runs scalar.
#[cfg(not(any(
    target_feature = "sse2",
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    )
)))]
mod simd {
    use crate::{Config, Error};

    #[inline]
    pub(crate) const fn encode(_: Config, _: &[u8], _: &mut [u8]) -> bool {
        false
    }

    #[inline]
    pub(crate) const fn decode(_: Config, _: &[u8], _: &mut [u8]) -> Option<Result<(), Error>> {
        None
    }

    // Keep the raw methods exposed by 0.4.2 on hosted x86 without SSE2.
    #[cfg(all(
        feature = "unstable",
        target_arch = "x86",
        not(any(target_os = "none", target_os = "uefi"))
    ))]
    impl crate::Engine {
        /// Returns `None` without writing because this build omits the AVX2 kernel.
        #[must_use]
        pub const fn encode_avx2(&self, _: &[u8], _: &mut [u8]) -> Option<()> {
            None
        }

        /// Returns `None` without writing because this build omits the AVX2 kernel.
        #[must_use]
        pub const fn decode_avx2(&self, _: &[u8], _: &mut [u8]) -> Option<Result<usize, Error>> {
            None
        }

        /// Returns `None` without writing because this build omits the AVX-512 VBMI kernel.
        #[must_use]
        pub const fn encode_avx512_vbmi(&self, _: &[u8], _: &mut [u8]) -> Option<()> {
            None
        }

        /// Returns `None` without writing because this build omits the AVX-512 VBMI kernel.
        #[must_use]
        pub const fn decode_avx512_vbmi(
            &self,
            _: &[u8],
            _: &mut [u8],
        ) -> Option<Result<usize, Error>> {
            None
        }
    }
}

pub use alphabet::Alphabet;
pub use engine::{Engine, LOWER_CASE, LOWER_CASE_STRICT, UPPER_CASE, UPPER_CASE_STRICT};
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
