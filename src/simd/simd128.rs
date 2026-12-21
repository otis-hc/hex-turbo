//! WebAssembly SIMD128 kernels.
//!
//! An engine without SIMD rejects the whole module that holds one SIMD
//! instruction, so there is no runtime detection: these are compiled in where
//! the target or the `wasm-simd` feature enables `simd128`. Each function
//! enables it itself, so the feature needs no global flag; on wasm a
//! `target_feature` function is safe to call.
//!
//! The SSSE3 algorithms on `v128`, custom alphabets' per-row lookups
//! included. Every [`lookup`] index is a nibble, where
//! `relaxed-simd`'s swizzle gives the same bytes without the range fix-up
//! engines add to `swizzle` on x86. Inputs end on one vector overlapping the
//! previous instead of a scalar tail.

use super::{window, window_mut};
use crate::alphabet::Row;
use crate::{Config, Error, scalar};

use core::arch::wasm32::{
    i8x16_swizzle, u8x16, u8x16_add, u8x16_all_true, u8x16_min, u8x16_narrow_i16x8, u8x16_shr,
    u8x16_shuffle, u8x16_splat, u16x8_splat, u64x2, u64x2_extract_lane, v128, v128_and, v128_or,
    v128_xor,
};

#[cfg(test)]
mod tests;

/// Safe code has no `v128.load`; LLVM fuses the two lanes into one.
#[inline]
#[target_feature(enable = "simd128")]
fn load(src: &[u8; 16]) -> v128 {
    u64x2(
        u64::from_le_bytes(*window(src, 0)),
        u64::from_le_bytes(*window(src, 8)),
    )
}

/// As [`load`], for `v128.store`.
#[inline]
#[target_feature(enable = "simd128")]
fn store(dst: &mut [u8; 16], v: v128) {
    *window_mut(dst, 0) = u64x2_extract_lane::<0>(v).to_le_bytes();
    *window_mut(dst, 8) = u64x2_extract_lane::<1>(v).to_le_bytes();
}

/// `table[i]` for each byte `i` of `idx`; every `i` must be below 16.
#[cfg(target_feature = "relaxed-simd")]
#[inline]
#[target_feature(enable = "simd128")]
fn lookup(table: v128, idx: v128) -> v128 {
    core::arch::wasm32::i8x16_relaxed_swizzle(table, idx)
}

/// `table[i]` for each byte `i` of `idx`; every `i` must be below 16.
#[cfg(not(target_feature = "relaxed-simd"))]
#[inline]
#[target_feature(enable = "simd128")]
fn lookup(table: v128, idx: v128) -> v128 {
    core::arch::wasm32::i8x16_swizzle(table, idx)
}

/// 16 bytes -> 32 characters: one lookup per nibble plane, then interleaved.
#[inline]
#[target_feature(enable = "simd128")]
fn encode16(table: v128, src: &[u8; 16], dst: &mut [u8; 32]) {
    let v = load(src);
    let hi = lookup(table, u8x16_shr(v, 4));
    let lo = lookup(table, v128_and(v, u8x16_splat(0x0F)));
    store(
        window_mut(dst, 0),
        u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(hi, lo),
    );
    store(
        window_mut(dst, 16),
        u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(hi, lo),
    );
}

/// Encodes `input` into `dst`, which must hold `2 * input.len()` bytes.
#[target_feature(enable = "simd128")]
pub(crate) fn encode_slice_simd128(config: Config, input: &[u8], dst: &mut [u8]) {
    let len = input.len();
    if len < 16 {
        return scalar::encode_slice(config, input, dst);
    }
    let table = load(config.alphabet.as_bytes());
    let dst = &mut dst[..2 * len];

    for (src, out) in input
        .as_chunks::<16>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0)
    {
        encode16(table, src, out);
    }
    if !len.is_multiple_of(16) {
        let at = len - 16;
        encode16(table, window(input, at), window_mut(dst, 2 * at));
    }
}

// The AVX2 classification: a character is valid iff its `LUT_HI` and
// `LUT_LO` entries share a bit. 128 marks the digit row, 73 both letter
// rows, and doubles as the letters' +9 nibble bias below bit 4.
const LUT_HI: v128 = u8x16(0, 0, 0, 128, 73, 0, 73, 0, 0, 0, 0, 0, 0, 0, 0, 0);
const LUT_LO: v128 = u8x16(
    128, 192, 192, 192, 192, 192, 192, 128, 128, 128, 0, 0, 0, 0, 0, 0,
);

/// Nibbles `a`, `b` in each 16-bit lane -> `a << 4 | b`.
#[cfg(target_feature = "relaxed-simd")]
#[inline]
#[target_feature(enable = "simd128")]
fn merge_pairs(nibbles: v128) -> v128 {
    // The multipliers fit `i7`, where every engine gives the same result.
    core::arch::wasm32::i16x8_relaxed_dot_i8x16_i7x16(nibbles, u16x8_splat(0x0110))
}

/// Nibbles `a`, `b` in each 16-bit lane -> `a << 4 | b`.
#[cfg(not(target_feature = "relaxed-simd"))]
#[inline]
#[target_feature(enable = "simd128")]
fn merge_pairs(nibbles: v128) -> v128 {
    use core::arch::wasm32::{i16x8_shl, u16x8_shr};
    v128_or(
        v128_and(i16x8_shl(nibbles, 4), u16x8_splat(0x00F0)),
        u16x8_shr(nibbles, 8),
    )
}

/// 16 RFC 4648 characters -> 8 bytes in `u16` lanes, plus each character's
/// validity (zero where invalid).
#[inline]
#[target_feature(enable = "simd128")]
fn decode16(src: &[u8; 16]) -> (v128, v128) {
    let v = load(src);
    let lo = v128_and(v, u8x16_splat(0x0F));
    let hi_props = lookup(LUT_HI, u8x16_shr(v, 4));
    let lo_props = lookup(LUT_LO, lo);
    let nibbles = v128_and(u8x16_add(lo, hi_props), u8x16_splat(0x0F));
    (merge_pairs(nibbles), v128_and(hi_props, lo_props))
}

/// As [`decode16`], for a custom alphabet: each `(key, table)` is one of its
/// [`Row`]s. XOR-ing the key out leaves a row's characters below 16, and the
/// strict `swizzle`, never [`lookup`]'s relaxed one, returns 0 for every
/// other byte.
#[inline]
#[target_feature(enable = "simd128")]
fn decode16_rows<const N: usize>(rows: &[(v128, v128); N], src: &[u8; 16]) -> (v128, v128) {
    let v = load(src);
    let mut found = u8x16_splat(0);
    for &(key, table) in rows {
        found = v128_or(found, i8x16_swizzle(table, v128_xor(v, key)));
    }
    let nibbles = v128_and(found, u8x16_splat(0x0F));
    (merge_pairs(nibbles), found)
}

/// 32 characters -> 16 bytes through `classify`, [`decode16`] or
/// [`decode16_rows`], folding their validity into `valid`.
#[inline]
#[target_feature(enable = "simd128")]
fn decode32<C: Fn(&[u8; 16]) -> (v128, v128)>(
    classify: &C,
    src: &[u8; 32],
    dst: &mut [u8; 16],
    valid: v128,
) -> v128 {
    let (r0, a0) = classify(window(src, 0));
    let (r1, a1) = classify(window(src, 16));
    store(dst, u8x16_narrow_i16x8(r0, r1));
    u8x16_min(valid, u8x16_min(a0, a1))
}

/// Decodes at least 32 characters, an even number, through `classify`.
#[inline]
#[target_feature(enable = "simd128")]
fn decode<C: Fn(&[u8; 16]) -> (v128, v128)>(
    classify: &C,
    input: &[u8],
    dst: &mut [u8],
) -> Result<(), Error> {
    let len = input.len();
    let dst = &mut dst[..len / 2];

    let mut valid = u8x16_splat(0xFF);
    for (src, out) in input
        .as_chunks::<32>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<16>().0)
    {
        valid = decode32(classify, src, out, valid);
    }
    if !len.is_multiple_of(32) {
        let at = len - 32;
        valid = decode32(classify, window(input, at), window_mut(dst, at / 2), valid);
    }

    if !u8x16_all_true(valid) {
        return Err(Error::InvalidCharacter);
    }
    Ok(())
}

/// A custom alphabet, unrolled over its `N` rows.
#[inline]
#[target_feature(enable = "simd128")]
fn decode_rows<const N: usize>(rows: &[Row], input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    let Ok(rows) = <&[Row; N]>::try_from(rows) else {
        unreachable!()
    };
    let rows = rows.map(|row| (u8x16_splat(row.key), load(&row.table)));
    decode(&|src| decode16_rows(&rows, src), input, dst)
}

#[inline(never)]
#[target_feature(enable = "simd128")]
fn decode_custom(rows: &[Row], input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    match rows.len() {
        1 => decode_rows::<1>(rows, input, dst),
        2 => decode_rows::<2>(rows, input, dst),
        3 => decode_rows::<3>(rows, input, dst),
        4 => decode_rows::<4>(rows, input, dst),
        5 => decode_rows::<5>(rows, input, dst),
        _ => decode_rows::<6>(rows, input, dst),
    }
}

/// Decodes `input` into `dst`, which must hold `input.len() / 2` bytes.
#[target_feature(enable = "simd128")]
pub(crate) fn decode_slice_simd128(
    config: Config,
    input: &[u8],
    dst: &mut [u8],
) -> Result<(), Error> {
    let len = input.len();
    // An odd length would misalign the overlapping vector's pairs.
    if len < 32 || !len.is_multiple_of(2) {
        return scalar::decode_slice(config, input, dst);
    }
    if config.alphabet.decodes_either_case() {
        decode(&|src| decode16(src), input, dst)
    } else {
        decode_custom(config.alphabet.rows(), input, dst)
    }
}
