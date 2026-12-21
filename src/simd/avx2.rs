//! AVX2 kernels.
//!
//! Encode widens each byte to the 16-bit lane its two characters fill, so one
//! `vpshufb` emits both in output order. Decode classifies an RFC 4648
//! character and derives its nibble from two nibble lookups, or a custom
//! alphabet's through one lookup per high nibble it uses, and folds validity
//! across the whole input with `vpminub`, tested once after the loops.

use super::arch::{
    __m256i, _mm_packus_epi16, _mm256_add_epi8, _mm256_adds_epu8, _mm256_and_si256,
    _mm256_broadcastsi128_si256, _mm256_castsi256_si128, _mm256_cmpeq_epi8, _mm256_cvtepu8_epi16,
    _mm256_extracti128_si256, _mm256_maddubs_epi16, _mm256_min_epu8, _mm256_movemask_epi8,
    _mm256_or_si256, _mm256_packus_epi16, _mm256_permute2x128_si256, _mm256_permute4x64_epi64,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_shuffle_epi8,
    _mm256_slli_epi16, _mm256_srli_epi16, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
    _mm256_xor_si256,
};
use super::{window, window_mut};
use crate::alphabet::Row;
use crate::{Config, Error, scalar};
use cpu_dispatch::x86::{prefetch_t0, stream256_with};
use cpu_dispatch::{kernel, load, store};

#[cfg(test)]
mod tests;

/// 128 for the digit row, 73 for both letter rows. A character is valid iff
/// its `LUT_HI` and `LUT_LO` entries share a bit, and 73 doubles as the
/// letters' +9 nibble bias below bit 4.
pub(super) const LUT_HI: [u8; 32] = [
    0, 0, 0, 128, 73, 0, 73, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 73, 0, 73, 0, 0, 0, 0, 0, 0,
    0, 0, 0,
];
pub(super) const LUT_LO: [u8; 32] = [
    128, 192, 192, 192, 192, 192, 192, 128, 128, 128, 0, 0, 0, 0, 0, 0, 128, 192, 192, 192, 192,
    192, 192, 128, 128, 128, 0, 0, 0, 0, 0, 0,
];
/// `vpmaddubsw` weights: each character pair folds to `hi * 16 + lo`.
pub(super) const WEIGHTS: [u8; 32] = [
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
fn decode_tail(config: Config, src: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    scalar::decode_slice(config, src, dst)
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
    _mm256_broadcastsi128_si256(load(config.alphabet.as_bytes()))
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
    let len = input.len();
    let dst = &mut dst[..2 * len];
    if len < 16 {
        return encode_tail(config, input, dst);
    }
    // Input bytes encoded so far.
    let mut done = 0;

    if BLOCKS {
        if STREAM {
            // Every step moves `dst` by a multiple of 32, so it is aligned
            // once, up front.
            done = ((32 - (dst.as_ptr().addr() & 31)) & 31) / 2;
            encode_tail(config, &input[..done], &mut dst[..2 * done]);
        }

        let (blocks, _) = input[done..].as_chunks::<BLOCK>();
        let (block_dst, _) = dst[2 * done..].as_chunks_mut::<{ 2 * BLOCK }>();

        // The first blocks also prefetch the one `PREFETCH_AHEAD` further on.
        let prefetched = prefetched(len - done, blocks.len());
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
        done += blocks.len() * BLOCK;
    }

    let (steps, _) = input[done..].as_chunks::<32>();
    let (step_dst, _) = dst[2 * done..].as_chunks_mut::<64>();
    for (src, out) in steps.iter().zip(step_dst) {
        encode32(table, src, out);
    }
    done += steps.len() * 32;

    // Up to 31 bytes left: whole 16-byte vectors, then one ending at `len`
    // that rewrites part of the one before. Scalar costs ~8x per byte here.
    while done < len {
        let at = done.min(len - 16);
        store(window_mut(dst, 2 * at), encode16(table, window(input, at)));
        done = at + 16;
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

/// 32 RFC 4648 characters -> 16 bytes in `u16` lanes, plus each character's
/// validity (zero where invalid).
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

/// As [`decode32`], for a custom alphabet: each `(key, table)` is one of its
/// [`Row`]s, broadcast. XOR-ing the key out leaves a row's characters below
/// 16, and the saturating add sets bit 7, which makes `vpshufb` return 0, for
/// every other byte, `>= 0x80` included.
#[inline]
#[target_feature(enable = "avx2")]
fn decode32_rows<const N: usize>(
    rows: &[(__m256i, __m256i); N],
    weights: __m256i,
    src: &[u8; 32],
) -> (__m256i, __m256i) {
    let v = load(src);
    let mut found = _mm256_setzero_si256();
    for &(key, table) in rows {
        let idx = _mm256_adds_epu8(_mm256_xor_si256(v, key), _mm256_set1_epi8(0x70));
        found = _mm256_or_si256(found, _mm256_shuffle_epi8(table, idx));
    }
    let nibbles = _mm256_and_si256(found, _mm256_set1_epi8(0x0F));
    (_mm256_maddubs_epi16(nibbles, weights), found)
}

/// 64 characters -> 32 bytes. `vpackuswb` packs within 128-bit lanes, so one
/// `vpermq` restores the order.
#[inline]
#[target_feature(enable = "avx2")]
fn decode64<C: Fn(&[u8; 32]) -> (__m256i, __m256i)>(
    classify: &C,
    src: &[u8; 64],
    dst: &mut [u8; 32],
    valid: &mut __m256i,
) {
    let (r0, a0) = classify(window(src, 0));
    let (r1, a1) = classify(window(src, 32));
    *valid = _mm256_min_epu8(*valid, _mm256_min_epu8(a0, a1));
    store(
        dst,
        _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r0, r1)),
    );
}

/// [`BLOCK`] characters -> `BLOCK / 2` bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn decode_block<C: Fn(&[u8; 32]) -> (__m256i, __m256i)>(
    classify: &C,
    src: &[u8; BLOCK],
    dst: &mut [u8; BLOCK / 2],
    valid: &mut __m256i,
) {
    decode64(classify, window(src, 0), window_mut(dst, 0), valid);
    decode64(classify, window(src, 64), window_mut(dst, 32), valid);
}

/// Every whole block; the first `prefetched` also prefetch the block
/// [`PREFETCH_AHEAD`] further on.
#[inline]
#[target_feature(enable = "avx2")]
fn decode_blocks<C: Fn(&[u8; 32]) -> (__m256i, __m256i)>(
    classify: &C,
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
        decode_block(classify, src, out, valid);
    }
    for (src, out) in tail_src.iter().zip(tail_dst) {
        decode_block(classify, src, out, valid);
    }
}

/// 32 characters -> 16 bytes, folding their validity into `valid`.
#[inline]
#[target_feature(enable = "avx2")]
fn decode_step<C: Fn(&[u8; 32]) -> (__m256i, __m256i)>(
    classify: &C,
    src: &[u8; 32],
    dst: &mut [u8; 16],
    valid: &mut __m256i,
) {
    let (pairs, a) = classify(src);
    *valid = _mm256_min_epu8(*valid, a);
    store(
        dst,
        _mm_packus_epi16(
            _mm256_castsi256_si128(pairs),
            _mm256_extracti128_si256::<1>(pairs),
        ),
    );
}

/// The decoder over `classify`, [`decode32`] or [`decode32_rows`], with or
/// without the block tier; see [`encode`].
#[inline]
#[target_feature(enable = "avx2")]
fn decode<C: Fn(&[u8; 32]) -> (__m256i, __m256i), const BLOCKS: bool>(
    config: Config,
    classify: &C,
    input: &[u8],
    dst: &mut [u8],
) -> Result<(), Error> {
    let len = input.len();
    let dst = &mut dst[..len / 2];
    // Characters decoded so far.
    let mut done = 0;

    // `vpminub` keeps the weakest byte seen, so one zero anywhere survives to
    // the single test after the loops.
    let mut valid = _mm256_set1_epi8(-1);

    if BLOCKS {
        let (blocks, _) = input.as_chunks::<BLOCK>();
        let (block_dst, _) = dst.as_chunks_mut::<{ BLOCK / 2 }>();
        let prefetched = prefetched(len, blocks.len());
        decode_blocks(classify, blocks, block_dst, prefetched, &mut valid);
        done = blocks.len() * BLOCK;
    }

    let (steps, rest) = input[done..].as_chunks::<32>();
    for (src, out) in steps.iter().zip(dst[done / 2..].as_chunks_mut::<16>().0) {
        decode_step(classify, src, out, &mut valid);
    }

    // The rest ends on one step overlapping the last; an odd length would
    // misalign its pairs.
    if !rest.is_empty() {
        if len < 32 || !len.is_multiple_of(2) {
            let done = len - rest.len();
            return decode_tail(config, rest, &mut dst[done / 2..]);
        }
        let at = len - 32;
        decode_step(
            classify,
            window(input, at),
            window_mut(dst, at / 2),
            &mut valid,
        );
    }

    if !all_valid(valid) {
        return Err(Error::InvalidCharacter);
    }
    Ok(())
}

#[inline(never)]
#[target_feature(enable = "avx2")]
fn decode_long(config: Config, input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    let k = DecodeConstants::new();
    decode::<_, true>(config, &|src| decode32(&k, src), input, dst)
}

/// A custom alphabet, unrolled over its `N` rows.
#[inline]
#[target_feature(enable = "avx2")]
fn decode_rows<const N: usize>(
    config: Config,
    rows: &[Row],
    input: &[u8],
    dst: &mut [u8],
) -> Result<(), Error> {
    let Ok(rows) = <&[Row; N]>::try_from(rows) else {
        unreachable!()
    };
    let rows = rows.map(|row| {
        (
            _mm256_set1_epi8(row.key.cast_signed()),
            _mm256_broadcastsi128_si256(load(&row.table)),
        )
    });
    let weights = load(&WEIGHTS);
    let classify = |src: &[u8; 32]| decode32_rows(&rows, weights, src);
    if input.len() >= BLOCK {
        decode::<_, true>(config, &classify, input, dst)
    } else {
        decode::<_, false>(config, &classify, input, dst)
    }
}

#[inline(never)]
#[target_feature(enable = "avx2")]
fn decode_custom(config: Config, input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    let rows = config.alphabet.rows();
    match rows.len() {
        1 => decode_rows::<1>(config, rows, input, dst),
        2 => decode_rows::<2>(config, rows, input, dst),
        3 => decode_rows::<3>(config, rows, input, dst),
        4 => decode_rows::<4>(config, rows, input, dst),
        5 => decode_rows::<5>(config, rows, input, dst),
        _ => decode_rows::<6>(config, rows, input, dst),
    }
}

kernel! { "avx2" =>
    /// Decodes `input` into `dst`, which must hold `input.len() / 2` bytes.
    #[inline]
    pub(crate) fn decode_slice_avx2(config: Config, input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
        if !config.alphabet.decodes_either_case() {
            decode_custom(config, input, dst)
        } else if input.len() >= BLOCK {
            decode_long(config, input, dst)
        } else {
            let k = DecodeConstants::new();
            decode::<_, false>(config, &|src| decode32(&k, src), input, dst)
        }
    }
}
