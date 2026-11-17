//! AVX2 kernels.
//!
//! Encode widens each byte to the 16-bit lane its two characters fill, so one
//! `vpshufb` emits both in output order. Decode classifies a character and
//! derives its nibble from two nibble lookups, and folds validity across the
//! whole input with `vpminub`, tested once after the loops.

use super::{window, window_mut};
use crate::{Config, Error, scalar};
use cpu_dispatch::x86::{prefetch_t0, stream256_with};
use cpu_dispatch::{kernel, load, store};

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m256i, _mm_packus_epi16, _mm256_add_epi8, _mm256_and_si256, _mm256_castsi256_si128,
    _mm256_cmpeq_epi8, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_maddubs_epi16,
    _mm256_min_epu8, _mm256_movemask_epi8, _mm256_or_si256, _mm256_packus_epi16,
    _mm256_permute2x128_si256, _mm256_permute4x64_epi64, _mm256_set1_epi8, _mm256_set1_epi16,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_epi16, _mm256_srli_epi16,
    _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256i, _mm_packus_epi16, _mm256_add_epi8, _mm256_and_si256, _mm256_castsi256_si128,
    _mm256_cmpeq_epi8, _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_maddubs_epi16,
    _mm256_min_epu8, _mm256_movemask_epi8, _mm256_or_si256, _mm256_packus_epi16,
    _mm256_permute2x128_si256, _mm256_permute4x64_epi64, _mm256_set1_epi8, _mm256_set1_epi16,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_epi16, _mm256_srli_epi16,
    _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
};

#[cfg(test)]
mod tests;

const TABLE_LOWER: [u8; 32] = *b"0123456789abcdef0123456789abcdef";
const TABLE_UPPER: [u8; 32] = *b"0123456789ABCDEF0123456789ABCDEF";

/// 128 for the digit row, 73 for both letter rows. A character is valid iff
/// its `LUT_HI` and `LUT_LO` entries share a bit, and 73 doubles as the
/// letters' +9 nibble bias below bit 4.
const LUT_HI: [u8; 32] = [
    0, 0, 0, 128, 73, 0, 73, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 73, 0, 73, 0, 0, 0, 0, 0, 0,
    0, 0, 0,
];
const LUT_LO: [u8; 32] = [
    128, 192, 192, 192, 192, 192, 192, 128, 128, 128, 0, 0, 0, 0, 0, 0, 128, 192, 192, 192, 192,
    192, 192, 128, 128, 128, 0, 0, 0, 0, 0, 0,
];
/// `vpmaddubsw` weights: each character pair folds to `hi * 16 + lo`.
const WEIGHTS: [u8; 32] = [
    16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16,
    1, 16, 1, 16, 1,
];

/// Input bytes per encode block, characters per decode block.
const BLOCK: usize = 128;

// Memory-hierarchy gates, measured on Coffee Lake (i7-8750H, 9 MiB L3)
// against a cold cache.

/// Prefetching the load stream is worth ~12% from 32 KiB through 1 MiB, and
/// costs ~3% at 4 KiB.
const PREFETCH_MIN: usize = 32 * 1024;
/// Blocks between a block and the one it prefetches: 512 bytes, which beat
/// 256 everywhere it mattered.
const PREFETCH_AHEAD: usize = 512 / BLOCK;

/// Encode streams its output from here: it writes twice what it reads, so
/// skipping the read-for-ownership is worth ~43% from 4 MiB. Below ~2 MiB
/// the output still fits in L3 and streaming loses. Decode gains nothing.
const NONTEMPORAL_MIN: usize = 2 * 1024 * 1024;

// Out of line: inlined, the scalar kernel's register demand makes every call
// save five callee-saved registers, ~10% on short inputs.
#[cold]
#[inline(never)]
fn encode_tail(config: Config, src: &[u8], dst: &mut [u8]) {
    scalar::encode_slice(config, src, dst);
}

#[cold]
#[inline(never)]
fn decode_tail(src: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    scalar::decode_slice(src, dst)
}

/// How many of `blocks` blocks prefetch one [`PREFETCH_AHEAD`] further on.
const fn prefetched(input_len: usize, blocks: usize) -> usize {
    if input_len >= PREFETCH_MIN {
        blocks.saturating_sub(PREFETCH_AHEAD)
    } else {
        0
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn encode_table(config: Config) -> __m256i {
    load(if config.uppercase {
        &TABLE_UPPER
    } else {
        &TABLE_LOWER
    })
}

/// 16 bytes -> 32 characters with one `vpshufb`: the two shifts put each
/// byte's high nibble in the low half of its lane and its low nibble in the
/// high half. Two port-5 uops per 16 bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn encode16(table: __m256i, src: &[u8; 16]) -> __m256i {
    let w = _mm256_cvtepu8_epi16(load(src));
    // `vpshufb` ignores index bits 4-6 but zeroes on bit 7, so mask both nibbles.
    let idx = _mm256_and_si256(
        _mm256_or_si256(_mm256_slli_epi16::<8>(w), _mm256_srli_epi16::<4>(w)),
        _mm256_set1_epi16(0x0F0F),
    );
    _mm256_shuffle_epi8(table, idx)
}

/// 32 bytes -> 64 characters: one lookup per nibble plane, then interleaved.
/// More port-5 uops than two [`encode16`] but fewer overall, which suits the
/// short remainders it serves.
#[inline]
#[target_feature(enable = "avx2")]
fn encode32(table: __m256i, src: &[u8; 32], dst: &mut [u8; 64]) {
    let mask = _mm256_set1_epi8(0x0F);
    let v = load(src);
    let lo = _mm256_shuffle_epi8(table, _mm256_and_si256(v, mask));
    let hi = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask));

    // `vpunpck` works within 128-bit lanes; `vperm2i128` repairs the split.
    let a = _mm256_unpacklo_epi8(hi, lo);
    let b = _mm256_unpackhi_epi8(hi, lo);
    store(window_mut(dst, 0), _mm256_permute2x128_si256::<0x20>(a, b));
    store(window_mut(dst, 32), _mm256_permute2x128_si256::<0x31>(a, b));
}

/// [`BLOCK`] bytes -> `2 * BLOCK` characters.
#[inline]
#[target_feature(enable = "avx2")]
fn encode_block(table: __m256i, src: &[u8; BLOCK], dst: &mut [u8; 2 * BLOCK]) {
    for (src, out) in src
        .as_chunks::<16>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0)
    {
        store(out, encode16(table, src));
    }
}

/// The encoder, compiled once per tier set so each copy carries only what
/// it uses: without blocks it holds no value across a call, so short inputs
/// save no callee-saved registers. The block tier is written inline, not as a
/// helper, since LLVM outlines a helper called from more than one copy.
#[inline]
#[target_feature(enable = "avx2")]
fn encode<const BLOCKS: bool, const STREAM: bool>(config: Config, input: &[u8], dst: &mut [u8]) {
    let table = encode_table(config);
    let mut input = input;
    let mut dst = &mut dst[..2 * input.len()];

    if BLOCKS {
        if STREAM {
            // Every step moves `dst` by a multiple of 32, so it is aligned
            // once, up front.
            let head = ((32 - (dst.as_ptr().addr() & 31)) & 31) / 2;
            let (head_src, rest) = input.split_at(head);
            let (head_dst, rest_dst) = core::mem::take(&mut dst).split_at_mut(2 * head);
            encode_tail(config, head_src, head_dst);
            (input, dst) = (rest, rest_dst);
        }

        let (blocks, rest) = input.as_chunks::<BLOCK>();
        let (block_dst, rest_dst) = core::mem::take(&mut dst).as_chunks_mut::<{ 2 * BLOCK }>();

        // The first blocks also prefetch the one `PREFETCH_AHEAD` further on.
        let prefetched = prefetched(input.len(), blocks.len());
        let ahead = blocks.get(PREFETCH_AHEAD..).unwrap_or_default();
        if STREAM {
            let out = block_dst.as_flattened_mut().as_chunks_mut::<32>().0;
            stream256_with(out, |stream| {
                for (i, src) in blocks.iter().enumerate() {
                    if let Some(ahead) = ahead.get(i)
                        && i < prefetched
                    {
                        for line in ahead.as_chunks::<64>().0 {
                            prefetch_t0(line);
                        }
                    }
                    for src in src.as_chunks::<16>().0 {
                        stream.push(encode16(table, src));
                    }
                }
            });
        } else {
            let (head_src, tail_src) = blocks.split_at(prefetched);
            let (head_dst, tail_dst) = block_dst.split_at_mut(prefetched);
            for ((src, out), ahead) in head_src.iter().zip(head_dst).zip(ahead) {
                for line in ahead.as_chunks::<64>().0 {
                    prefetch_t0(line);
                }
                encode_block(table, src, out);
            }
            for (src, out) in tail_src.iter().zip(tail_dst) {
                encode_block(table, src, out);
            }
        }
        (input, dst) = (rest, rest_dst);
    }

    let (steps, mut rest) = input.as_chunks::<32>();
    let (step_dst, mut rest_dst) = dst.as_chunks_mut::<64>();
    for (src, out) in steps.iter().zip(step_dst) {
        encode32(table, src, out);
    }

    // Without this, a 16..31-byte remainder costs ~8x per byte in scalar.
    if let Some((src, tail)) = rest.split_first_chunk::<16>() {
        let (out, tail_dst) = core::mem::take(&mut rest_dst).split_at_mut(32);
        store(window_mut(out, 0), encode16(table, src));
        (rest, rest_dst) = (tail, tail_dst);
    }

    if !rest.is_empty() {
        encode_tail(config, rest, rest_dst);
    }
}

#[inline(never)]
#[target_feature(enable = "avx2")]
fn encode_long(config: Config, input: &[u8], dst: &mut [u8]) {
    encode::<true, false>(config, input, dst);
}

#[inline(never)]
#[target_feature(enable = "avx2")]
fn encode_stream(config: Config, input: &[u8], dst: &mut [u8]) {
    encode::<true, true>(config, input, dst);
}

kernel! { "avx2" =>
    /// Encodes `input` into `dst`, which must hold `2 * input.len()` bytes.
    #[inline]
    pub(crate) fn encode_slice_avx2(config: Config, input: &[u8], dst: &mut [u8]) {
        // An odd `dst` never reaches the streaming stores' alignment, since
        // every step moves it by an even amount, so it stays plain.
        if input.len() >= NONTEMPORAL_MIN && dst.as_ptr().addr().is_multiple_of(2) {
            encode_stream(config, input, dst);
        } else if input.len() >= BLOCK {
            encode_long(config, input, dst);
        } else {
            encode::<false, false>(config, input, dst);
        }
    }
}

struct DecodeConstants {
    lut_hi: __m256i,
    lut_lo: __m256i,
    weights: __m256i,
    mask: __m256i,
}

impl DecodeConstants {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new() -> Self {
        Self {
            lut_hi: load(&LUT_HI),
            lut_lo: load(&LUT_LO),
            weights: load(&WEIGHTS),
            mask: _mm256_set1_epi8(0x0F),
        }
    }
}

/// Whether no lane of a `vpminub`-folded validity vector is zero.
#[inline]
#[target_feature(enable = "avx2")]
fn all_valid(valid: __m256i) -> bool {
    _mm256_movemask_epi8(_mm256_cmpeq_epi8(valid, _mm256_setzero_si256())) == 0
}

/// 32 characters -> 16 bytes in `u16` lanes, plus each character's validity
/// (zero where invalid).
///
/// Masking the sum rather than the lookup bounds each nibble by 15, so LLVM
/// drops the `vpminsw` clamp it otherwise emits before every `vpackuswb`
/// (~9% of the loop).
#[inline]
#[target_feature(enable = "avx2")]
fn decode32(k: &DecodeConstants, src: &[u8; 32]) -> (__m256i, __m256i) {
    let v = load(src);
    let lo = _mm256_and_si256(v, k.mask);
    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), k.mask);

    let hi_props = _mm256_shuffle_epi8(k.lut_hi, hi);
    let lo_props = _mm256_shuffle_epi8(k.lut_lo, lo);
    let nibbles = _mm256_and_si256(_mm256_add_epi8(lo, hi_props), k.mask);

    (
        _mm256_maddubs_epi16(nibbles, k.weights),
        _mm256_and_si256(hi_props, lo_props),
    )
}

/// 64 characters -> 32 bytes. `vpackuswb` packs within 128-bit lanes, so one
/// `vpermq` restores the order.
#[inline]
#[target_feature(enable = "avx2")]
fn decode64(k: &DecodeConstants, src: &[u8; 64], dst: &mut [u8; 32], valid: &mut __m256i) {
    let (r0, a0) = decode32(k, window(src, 0));
    let (r1, a1) = decode32(k, window(src, 32));
    *valid = _mm256_min_epu8(*valid, _mm256_min_epu8(a0, a1));
    store(
        dst,
        _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r0, r1)),
    );
}

/// [`BLOCK`] characters -> `BLOCK / 2` bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn decode_block(
    k: &DecodeConstants,
    src: &[u8; BLOCK],
    dst: &mut [u8; BLOCK / 2],
    valid: &mut __m256i,
) {
    decode64(k, window(src, 0), window_mut(dst, 0), valid);
    decode64(k, window(src, 64), window_mut(dst, 32), valid);
}

/// Every whole block; the first `prefetched` also prefetch the block
/// [`PREFETCH_AHEAD`] further on.
#[inline]
#[target_feature(enable = "avx2")]
fn decode_blocks(
    k: &DecodeConstants,
    src: &[[u8; BLOCK]],
    dst: &mut [[u8; BLOCK / 2]],
    prefetched: usize,
    valid: &mut __m256i,
) {
    let (head_src, tail_src) = src.split_at(prefetched);
    let (head_dst, tail_dst) = dst.split_at_mut(prefetched);
    let ahead = src.get(PREFETCH_AHEAD..).unwrap_or_default();

    for ((src, out), ahead) in head_src.iter().zip(head_dst).zip(ahead) {
        for line in ahead.as_chunks::<64>().0 {
            prefetch_t0(line);
        }
        decode_block(k, src, out, valid);
    }
    for (src, out) in tail_src.iter().zip(tail_dst) {
        decode_block(k, src, out, valid);
    }
}

/// The decoder, with or without the block tier; see [`encode`].
#[inline]
#[target_feature(enable = "avx2")]
fn decode<const BLOCKS: bool>(input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    let k = DecodeConstants::new();
    let mut input = input;
    let mut dst = &mut dst[..input.len() / 2];

    // `vpminub` keeps the weakest byte seen, so one zero anywhere survives to
    // the single test after the loops.
    let mut valid = _mm256_set1_epi8(-1);

    if BLOCKS {
        let (blocks, rest) = input.as_chunks::<BLOCK>();
        let (block_dst, rest_dst) = core::mem::take(&mut dst).as_chunks_mut::<{ BLOCK / 2 }>();
        let prefetched = prefetched(input.len(), blocks.len());
        decode_blocks(&k, blocks, block_dst, prefetched, &mut valid);
        (input, dst) = (rest, rest_dst);
    }

    let (steps, rest) = input.as_chunks::<32>();
    let (step_dst, rest_dst) = dst.as_chunks_mut::<16>();
    for (src, out) in steps.iter().zip(step_dst) {
        let (pairs, a) = decode32(&k, src);
        valid = _mm256_min_epu8(valid, a);
        let packed = _mm_packus_epi16(
            _mm256_castsi256_si128(pairs),
            _mm256_extracti128_si256::<1>(pairs),
        );
        store(out, packed);
    }

    if !all_valid(valid) {
        return Err(Error::InvalidCharacter);
    }

    if !rest.is_empty() {
        decode_tail(rest, rest_dst)?;
    }
    Ok(())
}

#[inline(never)]
#[target_feature(enable = "avx2")]
fn decode_long(input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    decode::<true>(input, dst)
}

kernel! { "avx2" =>
    /// Decodes `input` into `dst`, which must hold `input.len() / 2` bytes.
    #[inline]
    pub(crate) fn decode_slice_avx2(input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
        if input.len() >= BLOCK {
            decode_long(input, dst)
        } else {
            decode::<false>(input, dst)
        }
    }
}
