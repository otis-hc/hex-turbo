//! SSSE3 kernels, for x86 CPUs without AVX2.
//!
//! The AVX2 algorithms on 128-bit vectors, with the AVX2 tables, whose two
//! halves are the same, and its per-row lookups for custom alphabets. Inputs
//! end on one vector overlapping the previous instead of a scalar tail.

use super::arch::{
    __m128i, _mm_add_epi8, _mm_adds_epu8, _mm_and_si128, _mm_cmpeq_epi8, _mm_maddubs_epi16,
    _mm_min_epu8, _mm_movemask_epi8, _mm_or_si128, _mm_packus_epi16, _mm_set1_epi8,
    _mm_setzero_si128, _mm_shuffle_epi8, _mm_srli_epi16, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    _mm_xor_si128,
};
use super::avx2::{LUT_HI, LUT_LO, WEIGHTS};
use super::{window, window_mut};
use crate::alphabet::Row;
use crate::{Config, Error, scalar};
use cpu_dispatch::{kernel, load, store};

#[cfg(test)]
mod tests;

/// 16 bytes -> 32 characters: one lookup per nibble plane, then interleaved.
#[inline]
#[target_feature(enable = "ssse3")]
fn encode16(table: __m128i, src: &[u8; 16], dst: &mut [u8; 32]) {
    let mask = _mm_set1_epi8(0x0F);
    let v = load(src);
    let lo = _mm_shuffle_epi8(table, _mm_and_si128(v, mask));
    let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(v), mask));
    store(window_mut(dst, 0), _mm_unpacklo_epi8(hi, lo));
    store(window_mut(dst, 16), _mm_unpackhi_epi8(hi, lo));
}

kernel! { "ssse3" =>
    /// Encodes `input` into `dst`, which must hold `2 * input.len()` bytes.
    pub(crate) fn encode_slice_ssse3(config: Config, input: &[u8], dst: &mut [u8]) {
        let len = input.len();
        if len < 16 {
            return scalar::encode_slice(config, input, dst);
        }
        let table = load(config.alphabet.as_bytes());
        let dst = &mut dst[..2 * len];

        for (src, out) in input.as_chunks::<16>().0.iter().zip(dst.as_chunks_mut::<32>().0) {
            encode16(table, src, out);
        }
        if !len.is_multiple_of(16) {
            let at = len - 16;
            encode16(table, window(input, at), window_mut(dst, 2 * at));
        }
    }
}

struct DecodeConstants {
    lut_hi: __m128i,
    lut_lo: __m128i,
    weights: __m128i,
    mask: __m128i,
}

/// 16 RFC 4648 characters -> 8 bytes in `u16` lanes, plus each character's
/// validity (zero where invalid). As AVX2's `decode32`.
#[inline]
#[target_feature(enable = "ssse3")]
fn decode16(k: &DecodeConstants, src: &[u8; 16]) -> (__m128i, __m128i) {
    let v = load(src);
    let lo = _mm_and_si128(v, k.mask);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), k.mask);

    let hi_props = _mm_shuffle_epi8(k.lut_hi, hi);
    let lo_props = _mm_shuffle_epi8(k.lut_lo, lo);
    let nibbles = _mm_and_si128(_mm_add_epi8(lo, hi_props), k.mask);

    (
        _mm_maddubs_epi16(nibbles, k.weights),
        _mm_and_si128(hi_props, lo_props),
    )
}

/// As [`decode16`], for a custom alphabet's rows; see AVX2's
/// `decode32_rows`.
#[inline]
#[target_feature(enable = "ssse3")]
fn decode16_rows<const N: usize>(
    rows: &[(__m128i, __m128i); N],
    weights: __m128i,
    src: &[u8; 16],
) -> (__m128i, __m128i) {
    let v = load(src);
    let mut found = _mm_setzero_si128();
    for &(key, table) in rows {
        let idx = _mm_adds_epu8(_mm_xor_si128(v, key), _mm_set1_epi8(0x70));
        found = _mm_or_si128(found, _mm_shuffle_epi8(table, idx));
    }
    let nibbles = _mm_and_si128(found, _mm_set1_epi8(0x0F));
    (_mm_maddubs_epi16(nibbles, weights), found)
}

/// 32 characters -> 16 bytes through `classify`, [`decode16`] or
/// [`decode16_rows`], folding their validity into `valid`.
#[inline]
#[target_feature(enable = "ssse3")]
fn decode32<C: Fn(&[u8; 16]) -> (__m128i, __m128i)>(
    classify: &C,
    src: &[u8; 32],
    dst: &mut [u8; 16],
    valid: &mut __m128i,
) {
    let (r0, a0) = classify(window(src, 0));
    let (r1, a1) = classify(window(src, 16));
    *valid = _mm_min_epu8(*valid, _mm_min_epu8(a0, a1));
    store(dst, _mm_packus_epi16(r0, r1));
}

/// Decodes at least 32 characters, an even number, through `classify`.
#[inline]
#[target_feature(enable = "ssse3")]
fn decode<C: Fn(&[u8; 16]) -> (__m128i, __m128i)>(
    classify: &C,
    input: &[u8],
    dst: &mut [u8],
) -> Result<(), Error> {
    let len = input.len();
    let dst = &mut dst[..len / 2];

    let mut valid = _mm_set1_epi8(-1);
    for (src, out) in input
        .as_chunks::<32>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<16>().0)
    {
        decode32(classify, src, out, &mut valid);
    }
    if !len.is_multiple_of(32) {
        let at = len - 32;
        decode32(
            classify,
            window(input, at),
            window_mut(dst, at / 2),
            &mut valid,
        );
    }

    if _mm_movemask_epi8(_mm_cmpeq_epi8(valid, _mm_setzero_si128())) != 0 {
        return Err(Error::InvalidCharacter);
    }
    Ok(())
}

/// A custom alphabet, unrolled over its `N` rows.
#[inline]
#[target_feature(enable = "ssse3")]
fn decode_rows<const N: usize>(rows: &[Row], input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    let Ok(rows) = <&[Row; N]>::try_from(rows) else {
        unreachable!()
    };
    let rows = rows.map(|row| (_mm_set1_epi8(row.key.cast_signed()), load(&row.table)));
    let weights = load(window(&WEIGHTS, 0));
    decode(&|src| decode16_rows(&rows, weights, src), input, dst)
}

#[inline(never)]
#[target_feature(enable = "ssse3")]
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

kernel! { "ssse3" =>
    /// Decodes `input` into `dst`, which must hold `input.len() / 2` bytes.
    pub(crate) fn decode_slice_ssse3(config: Config, input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
        let len = input.len();
        // An odd length would misalign the overlapping vector's pairs.
        if len < 32 || !len.is_multiple_of(2) {
            return scalar::decode_slice(config, input, dst);
        }
        if !config.alphabet.decodes_either_case() {
            return decode_custom(config.alphabet.rows(), input, dst);
        }
        let k = DecodeConstants {
            lut_hi: load(window(&LUT_HI, 0)),
            lut_lo: load(window(&LUT_LO, 0)),
            weights: load(window(&WEIGHTS, 0)),
            mask: _mm_set1_epi8(0x0F),
        };
        decode(&|src| decode16(&k, src), input, dst)
    }
}
