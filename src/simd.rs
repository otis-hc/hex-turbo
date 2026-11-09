//! Vector kernels and the pieces they share.
//!
//! Kernels index their buffers like any safe code; `x86` moves whole arrays
//! in and out of registers, so the only `unsafe` left is the intrinsics' own,
//! behind those moves and [`crate::cpu::kernel!`].

pub(crate) mod avx2;
pub(crate) mod avx512_vbmi;
mod x86;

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
