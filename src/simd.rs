//! Vector kernels, the pieces they share, and the per-call choice between
//! them.
//!
//! Kernels index their buffers like any safe code, and move whole arrays in
//! and out of registers with `cpu_dispatch`, which holds every `unsafe`.

use crate::{Config, Error};
use cpu_dispatch::tier::Avx2;
use cpu_dispatch::{Cpu, features};

#[cfg(target_arch = "x86")]
use core::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as arch;

mod avx2;
mod avx512_vbmi;

#[cfg(test)]
mod testutil;

/// AVX-512 F, BW and VBMI.
type Avx512Vbmi = Cpu<{ features!("avx512f", "avx512bw", "avx512vbmi") }>;

// A kernel is entered only once it beats the one below it: VBMI needs a
// whole 64-byte step, AVX2 a 32-byte one.

/// Encodes with the best vector kernel for this CPU and length, or returns
/// `false`, writing nothing, when scalar is best.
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
        return false;
    }
    true
}

/// As [`encode`]; `None` when scalar is best. `input` has an even length.
#[inline]
pub(crate) fn decode(input: &[u8], dst: &mut [u8]) -> Option<Result<(), Error>> {
    let len = input.len();
    if len >= 64
        && let Some(vbmi) = Avx512Vbmi::get()
    {
        Some(avx512_vbmi::decode_slice_avx512_vbmi(vbmi, input, dst))
    } else if len >= 32
        && let Some(avx2) = Avx2::get()
    {
        Some(avx2::decode_slice_avx2(avx2, input, dst))
    } else {
        None
    }
}

/// The raw vector kernels, compiled wherever this module is: x86 with SSE2.
#[cfg(feature = "unstable")]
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
            avx2::decode_slice_avx2(avx2, i, d)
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
            avx512_vbmi::decode_slice_avx512_vbmi(vbmi, i, d)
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
