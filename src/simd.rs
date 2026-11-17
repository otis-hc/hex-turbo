//! Vector kernels and the pieces they share.
//!
//! Kernels index their buffers like any safe code, and move whole arrays in
//! and out of registers with `cpu_dispatch`, which holds every `unsafe`.

use cpu_dispatch::{Cpu, features};

pub(crate) mod avx2;
pub(crate) mod avx512_vbmi;

pub(crate) use cpu_dispatch::tier::Avx2;
/// AVX-512 F, BW and VBMI.
pub(crate) type Avx512Vbmi = Cpu<{ features!("avx512f", "avx512bw", "avx512vbmi") }>;

#[cfg(test)]
mod testutil;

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
