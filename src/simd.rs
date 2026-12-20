//! Vector kernels, the pieces they share, and the per-call choice between
//! them.
//!
//! Kernels index their buffers like any safe code, and move whole arrays in
//! and out of registers with `cpu_dispatch`, which holds every `unsafe`. On
//! wasm neither detection nor lane moves need `unsafe`.

use crate::{Config, Error};

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use cpu_dispatch::tier::Neon;
#[cfg(target_feature = "sse2")]
use cpu_dispatch::tier::{Avx2, Ssse3};
#[cfg(target_feature = "sse2")]
use cpu_dispatch::{Cpu, features};

#[cfg(target_arch = "x86")]
use core::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as arch;

#[cfg(target_feature = "sse2")]
mod avx2;
#[cfg(target_feature = "sse2")]
mod avx512_vbmi;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon;
#[cfg(all(
    target_arch = "wasm32",
    any(target_feature = "simd128", feature = "wasm-simd")
))]
mod simd128;
#[cfg(target_feature = "sse2")]
mod ssse3;

#[cfg(test)]
mod testutil;

/// AVX-512 F, BW and VBMI.
#[cfg(target_feature = "sse2")]
type Avx512Vbmi = Cpu<{ features!("avx512f", "avx512bw", "avx512vbmi") }>;

// A kernel is entered only once it beats the one below it: VBMI needs a
// whole 64-byte step, AVX2 a 32-byte one. SSSE3 (Coffee Lake), NEON
// (Graviton4) and SIMD128 (V8 on Coffee Lake) beat scalar from their first
// vector: 16 bytes to encode, 32 characters to decode.

/// Encodes with the best vector kernel for this CPU and length, or returns
/// `false`, writing nothing, when scalar is best.
#[cfg(target_feature = "sse2")]
#[inline]
pub(crate) fn encode(config: Config, input: &[u8], dst: &mut [u8]) -> bool {
    let len = input.len();
    if len >= 64
        && let Some(vbmi) = Avx512Vbmi::get()
    {
        avx512_vbmi::encode_slice_avx512_vbmi(vbmi, config, input, dst);
    } else if len >= 32
        && let Some(avx2) = Avx2::get()
    {
        avx2::encode_slice_avx2(avx2, config, input, dst);
    } else {
        return encode_fallback(config, input, dst);
    }
    true
}

/// As [`encode`]; `None` when scalar is best. `input` has an even length.
#[cfg(target_feature = "sse2")]
#[inline]
pub(crate) fn decode(config: Config, input: &[u8], dst: &mut [u8]) -> Option<Result<(), Error>> {
    let len = input.len();
    if len >= 64
        && let Some(vbmi) = Avx512Vbmi::get()
    {
        Some(avx512_vbmi::decode_slice_avx512_vbmi(
            vbmi, config, input, dst,
        ))
    } else if len >= 32
        && let Some(avx2) = Avx2::get()
    {
        Some(avx2::decode_slice_avx2(avx2, config, input, dst))
    } else {
        decode_fallback(config, input, dst)
    }
}

// SSSE3 serves CPUs without AVX2, and inputs below AVX2's threshold. Out of
// line: inlined, it keeps LLVM from inlining the dispatch above, which
// costs every call ~7 cycles.

#[cfg(target_feature = "sse2")]
#[inline(never)]
fn encode_fallback(config: Config, input: &[u8], dst: &mut [u8]) -> bool {
    if input.len() >= 16
        && let Some(ssse3) = Ssse3::get()
    {
        ssse3::encode_slice_ssse3(ssse3, config, input, dst);
        return true;
    }
    false
}

#[cfg(target_feature = "sse2")]
#[inline(never)]
fn decode_fallback(config: Config, input: &[u8], dst: &mut [u8]) -> Option<Result<(), Error>> {
    if input.len() >= 32 {
        return Some(ssse3::decode_slice_ssse3(Ssse3::get()?, config, input, dst));
    }
    None
}

/// Encodes with the NEON kernel, or returns `false`, writing nothing, when
/// scalar is best.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
pub(crate) fn encode(config: Config, input: &[u8], dst: &mut [u8]) -> bool {
    if input.len() >= 16
        && let Some(neon) = Neon::get()
    {
        neon::encode_slice_neon(neon, config, input, dst);
        return true;
    }
    false
}

/// As [`encode`]; `None` when scalar is best. `input` has an even length.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
pub(crate) fn decode(config: Config, input: &[u8], dst: &mut [u8]) -> Option<Result<(), Error>> {
    if input.len() >= 32 {
        return Some(neon::decode_slice_neon(Neon::get()?, config, input, dst));
    }
    None
}

/// Encodes with the SIMD128 kernel, or returns `false`, writing nothing, when
/// scalar is best.
#[cfg(all(
    target_arch = "wasm32",
    any(target_feature = "simd128", feature = "wasm-simd")
))]
#[inline]
pub(crate) fn encode(config: Config, input: &[u8], dst: &mut [u8]) -> bool {
    if input.len() >= 16 {
        simd128::encode_slice_simd128(config, input, dst);
        return true;
    }
    false
}

/// As [`encode`]; `None` when scalar is best. `input` has an even length.
#[cfg(all(
    target_arch = "wasm32",
    any(target_feature = "simd128", feature = "wasm-simd")
))]
#[inline]
pub(crate) fn decode(config: Config, input: &[u8], dst: &mut [u8]) -> Option<Result<(), Error>> {
    if input.len() >= 32 {
        return Some(simd128::decode_slice_simd128(config, input, dst));
    }
    None
}

/// The raw x86 kernels.
#[cfg(all(feature = "unstable", target_feature = "sse2"))]
impl crate::Engine {
    /// Encodes with the AVX2 kernel directly.
    ///
    /// Returns `None`, writing nothing, where this CPU has no AVX2.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`](crate::Engine::encoded_len).
    #[must_use]
    pub fn encode_avx2(&self, input: &[u8], dst: &mut [u8]) -> Option<()> {
        avx2::encode_slice_avx2(Avx2::get()?, self.config, input, dst);
        Some(())
    }

    /// Decodes with the AVX2 kernel directly, returning the bytes written.
    ///
    /// Returns `None`, writing nothing, where this CPU has no AVX2.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len`](crate::Engine::decoded_len).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid hex.
    pub fn decode_avx2(&self, input: &[u8], dst: &mut [u8]) -> Option<Result<usize, Error>> {
        let avx2 = Avx2::get()?;
        Some(crate::engine::decode_raw(input, dst, |i, d| {
            avx2::decode_slice_avx2(avx2, self.config, i, d)
        }))
    }

    /// Encodes with the AVX-512 VBMI kernel directly.
    ///
    /// Returns `None`, writing nothing, where this CPU lacks any of
    /// `avx512f`, `avx512bw` and `avx512vbmi`.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`](crate::Engine::encoded_len).
    #[must_use]
    pub fn encode_avx512_vbmi(&self, input: &[u8], dst: &mut [u8]) -> Option<()> {
        avx512_vbmi::encode_slice_avx512_vbmi(Avx512Vbmi::get()?, self.config, input, dst);
        Some(())
    }

    /// Decodes with the AVX-512 VBMI kernel directly, returning the bytes
    /// written.
    ///
    /// Returns `None`, writing nothing, where this CPU lacks any of
    /// `avx512f`, `avx512bw` and `avx512vbmi`.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len`](crate::Engine::decoded_len).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid hex.
    pub fn decode_avx512_vbmi(&self, input: &[u8], dst: &mut [u8]) -> Option<Result<usize, Error>> {
        let vbmi = Avx512Vbmi::get()?;
        Some(crate::engine::decode_raw(input, dst, |i, d| {
            avx512_vbmi::decode_slice_avx512_vbmi(vbmi, self.config, i, d)
        }))
    }

    /// Encodes with the SSSE3 kernel directly.
    ///
    /// Returns `None`, writing nothing, where this CPU has no SSSE3.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`](crate::Engine::encoded_len).
    #[must_use]
    pub fn encode_ssse3(&self, input: &[u8], dst: &mut [u8]) -> Option<()> {
        ssse3::encode_slice_ssse3(Ssse3::get()?, self.config, input, dst);
        Some(())
    }

    /// Decodes with the SSSE3 kernel directly, returning the bytes written.
    ///
    /// Returns `None`, writing nothing, where this CPU has no SSSE3.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len`](crate::Engine::decoded_len).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid hex.
    pub fn decode_ssse3(&self, input: &[u8], dst: &mut [u8]) -> Option<Result<usize, Error>> {
        let ssse3 = Ssse3::get()?;
        Some(crate::engine::decode_raw(input, dst, |i, d| {
            ssse3::decode_slice_ssse3(ssse3, self.config, i, d)
        }))
    }
}

/// The raw `AArch64` kernels.
#[cfg(all(feature = "unstable", target_arch = "aarch64", target_feature = "neon"))]
impl crate::Engine {
    /// Encodes with the NEON kernel directly.
    ///
    /// Returns `None`, writing nothing, where this CPU has no NEON.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`](crate::Engine::encoded_len).
    #[must_use]
    pub fn encode_neon(&self, input: &[u8], dst: &mut [u8]) -> Option<()> {
        neon::encode_slice_neon(Neon::get()?, self.config, input, dst);
        Some(())
    }

    /// Decodes with the NEON kernel directly, returning the bytes written.
    ///
    /// Returns `None`, writing nothing, where this CPU has no NEON.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len`](crate::Engine::decoded_len).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid hex.
    pub fn decode_neon(&self, input: &[u8], dst: &mut [u8]) -> Option<Result<usize, Error>> {
        let neon = Neon::get()?;
        Some(crate::engine::decode_raw(input, dst, |i, d| {
            neon::decode_slice_neon(neon, self.config, i, d)
        }))
    }
}

/// The raw WebAssembly kernels.
#[cfg(all(
    feature = "unstable",
    target_arch = "wasm32",
    any(target_feature = "simd128", feature = "wasm-simd")
))]
impl crate::Engine {
    /// Encodes with the SIMD128 kernel directly.
    ///
    /// Always `Some`: wasm has no runtime detection, so this exists only where
    /// the target or the `wasm-simd` feature enables `simd128`.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`](crate::Engine::encoded_len).
    #[must_use]
    pub fn encode_simd128(&self, input: &[u8], dst: &mut [u8]) -> Option<()> {
        simd128::encode_slice_simd128(self.config, input, dst);
        Some(())
    }

    /// Decodes with the SIMD128 kernel directly, returning the bytes written.
    ///
    /// Always `Some`, as [`Engine::encode_simd128`](crate::Engine::encode_simd128).
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len`](crate::Engine::decoded_len).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid hex.
    pub fn decode_simd128(&self, input: &[u8], dst: &mut [u8]) -> Option<Result<usize, Error>> {
        Some(crate::engine::decode_raw(input, dst, |i, d| {
            simd128::decode_slice_simd128(self.config, i, d)
        }))
    }
}

/// `s[at..at + N]`, as an array; panics past the end, like indexing.
#[inline]
fn window<const N: usize>(s: &[u8], at: usize) -> &[u8; N] {
    let Some(w) = s[at..at + N].first_chunk() else {
        unreachable!()
    };
    w
}

/// As [`window`], mutably.
#[inline]
fn window_mut<const N: usize>(s: &mut [u8], at: usize) -> &mut [u8; N] {
    let Some(w) = s[at..at + N].first_chunk_mut() else {
        unreachable!()
    };
    w
}
