//! AVX-512 VBMI kernels.
//!
//! Encode is three vector uops per 32 bytes: `vpmovzxbw` widens each byte to
//! the lane its characters fill, one `vpmultishiftqb` cuts both nibbles out
//! in output order, and `vpermb` maps them to ASCII. Decode is one `vpermi2b`
//! over a 128-entry table, which yields a character's value and its validity
//! in the same lookup.

use super::window;
use crate::{Config, Error, scalar};
use cpu_dispatch::x86::{prefetch_t0, stream256_with};
use cpu_dispatch::{kernel, load, store};

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m256i, __m512i, _mm512_cvtepi16_epi8, _mm512_cvtepu8_epi16, _mm512_maddubs_epi16,
    _mm512_movepi8_mask, _mm512_multishift_epi64_epi8, _mm512_or_si512, _mm512_permutex2var_epi8,
    _mm512_permutexvar_epi8,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256i, __m512i, _mm512_cvtepi16_epi8, _mm512_cvtepu8_epi16, _mm512_maddubs_epi16,
    _mm512_movepi8_mask, _mm512_multishift_epi64_epi8, _mm512_or_si512, _mm512_permutex2var_epi8,
    _mm512_permutexvar_epi8,
};

#[cfg(test)]
mod tests;

// The alphabet four times over: `vpermb` reads only index bits 5:0, so a
// table repeating every 16 bytes leaves bits 5:4 free, and the encoder never
// masks its nibbles.
const TABLE_LOWER: [u8; 64] = *b"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const TABLE_UPPER: [u8; 64] = *b"0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF";

/// `vpmultishiftqb` control. Each qword is the `vpmovzxbw` image of four
/// bytes, `[b0, 0, b1, 0, b2, 0, b3, 0]`: the window at bit `16 * i + 4`
/// carries `b_i`'s high nibble, the one at `16 * i` carries `b_i` itself.
const MULTISHIFT_CTL: [u8; 64] = [
    4, 0, 20, 16, 36, 32, 52, 48, 4, 0, 20, 16, 36, 32, 52, 48, 4, 0, 20, 16, 36, 32, 52, 48, 4, 0,
    20, 16, 36, 32, 52, 48, 4, 0, 20, 16, 36, 32, 52, 48, 4, 0, 20, 16, 36, 32, 52, 48, 4, 0, 20,
    16, 36, 32, 52, 48, 4, 0, 20, 16, 36, 32, 52, 48,
];

/// ASCII -> nibble, `0xFF` for everything else. `vpermi2b` ignores bit 7, so
/// bytes `>= 0x80` alias onto this table and are rejected from the input.
const DECODE_TABLE: [u8; 128] = [
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 255, 255, 255,
    255, 255, 255, 255, 10, 11, 12, 13, 14, 15, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 10, 11, 12, 13,
    14, 15, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255,
];

/// `vpmaddubsw` weights: each character pair folds to `hi * 16 + lo`.
const WEIGHTS: [u8; 64] = [
    16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16,
    1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1,
    16, 1, 16, 1, 16, 1, 16, 1, 16, 1,
];

const ENC_BLOCK: usize = 128;
const DEC_BLOCK: usize = 256;

// Memory-hierarchy gates, measured on Zen 5 (EPYC 9R45, 1 MiB L2, 8 MiB L3)
// against a cold cache. The two directions want opposite treatment, and the
// AVX2 kernel on Coffee Lake the opposite of both.

/// Encode prefetches from here (~9% from 1 MiB); below it the hardware
/// prefetcher keeps up. Decode gains nothing from prefetching.
const PREFETCH_MIN: usize = 512 * 1024;
/// Blocks between a block and the one it prefetches: 512 bytes.
const PREFETCH_AHEAD: usize = 512 / ENC_BLOCK;

/// Decode streams its output from here (~15% at 1 MiB, ~16% at 4 MiB; a
/// 256 KiB output lost 1.5%). Encode never streams: two bytes written per byte
/// read thrash the write-combining buffers, 33-50% slower at every size tried.
const NONTEMPORAL_MIN: usize = 1024 * 1024;

// Out of line, so the scalar tail's register demand stays off the hot path,
// but with the kernel's features: at baseline the scalar loop loses its
// auto-vectorization, 35-100% slower on most lengths. Not `#[cold]`, which
// would also optimize it for size.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn encode_tail(config: Config, src: &[u8], dst: &mut [u8]) {
    scalar::encode_slice(config, src, dst);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode_tail(src: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    scalar::decode_slice(src, dst)
}

/// 32 bytes -> 64 characters.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn encode32(table: __m512i, ctl: __m512i, src: &[u8; 32]) -> __m512i {
    let widened = _mm512_cvtepu8_epi16(load(src));
    let nibbles = _mm512_multishift_epi64_epi8(ctl, widened);
    _mm512_permutexvar_epi8(nibbles, table)
}

kernel! { "avx512f", "avx512bw", "avx512vbmi" =>
    /// Encodes `input` into `dst`, which must hold `2 * input.len()` bytes.
    #[inline]
    pub(crate) fn encode_slice_avx512_vbmi(config: Config, input: &[u8], dst: &mut [u8]) {
        let table: __m512i = load(if config.uppercase { &TABLE_UPPER } else { &TABLE_LOWER });
        let ctl: __m512i = load(&MULTISHIFT_CTL);
        let dst = &mut dst[..2 * input.len()];

        let encode_block = |src: &[u8; ENC_BLOCK], dst: &mut [u8; 2 * ENC_BLOCK]| {
            for (src, out) in src.as_chunks::<32>().0.iter().zip(dst.as_chunks_mut::<64>().0) {
                store(out, encode32(table, ctl, src));
            }
        };

        let (blocks, rest) = input.as_chunks::<ENC_BLOCK>();
        let (block_dst, rest_dst) = dst.as_chunks_mut::<{ 2 * ENC_BLOCK }>();
        // Short inputs skip the block tier.
        if !blocks.is_empty() {
            let prefetched = if input.len() >= PREFETCH_MIN {
                blocks.len().saturating_sub(PREFETCH_AHEAD)
            } else {
                0
            };
            let (head_src, tail_src) = blocks.split_at(prefetched);
            let (head_dst, tail_dst) = block_dst.split_at_mut(prefetched);
            let ahead = blocks.get(PREFETCH_AHEAD..).unwrap_or_default();

            for ((src, out), ahead) in head_src.iter().zip(head_dst).zip(ahead) {
                for line in ahead.as_chunks::<64>().0 {
                    prefetch_t0(line);
                }
                encode_block(src, out);
            }
            for (src, out) in tail_src.iter().zip(tail_dst) {
                encode_block(src, out);
            }
        }

        let (steps, rest) = rest.as_chunks::<32>();
        let (step_dst, rest_dst) = rest_dst.as_chunks_mut::<64>();
        for (src, out) in steps.iter().zip(step_dst) {
            store(out, encode32(table, ctl, src));
        }

        if !rest.is_empty() {
            encode_tail(config, rest, rest_dst);
        }
    }
}

struct DecodeConstants {
    lut_lo: __m512i,
    lut_hi: __m512i,
    weights: __m512i,
}

/// 64 characters -> 32 bytes in `u16` lanes, plus evidence: bit 7 is set in
/// every lane whose character is invalid, by the table's `0xFF` or by the
/// input byte itself.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode64(k: &DecodeConstants, src: &[u8; 64]) -> (__m512i, __m512i) {
    let chars: __m512i = load(src);
    let values = _mm512_permutex2var_epi8(k.lut_lo, chars, k.lut_hi);
    (
        _mm512_maddubs_epi16(values, k.weights),
        _mm512_or_si512(values, chars),
    )
}

/// [`DEC_BLOCK`] characters -> `DEC_BLOCK / 2` bytes in four vectors, or
/// `None` if any character is invalid. One mask test per block; LLVM
/// contracts the evidence ORs into `vpternlog`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn decode_block(k: &DecodeConstants, src: &[u8; DEC_BLOCK]) -> Option<[__m256i; 4]> {
    let (p0, s0) = decode64(k, window(src, 0));
    let (p1, s1) = decode64(k, window(src, 64));
    let (p2, s2) = decode64(k, window(src, 128));
    let (p3, s3) = decode64(k, window(src, 192));

    let bad = _mm512_or_si512(_mm512_or_si512(s0, s1), _mm512_or_si512(s2, s3));
    (_mm512_movepi8_mask(bad) == 0).then(|| {
        [
            _mm512_cvtepi16_epi8(p0),
            _mm512_cvtepi16_epi8(p1),
            _mm512_cvtepi16_epi8(p2),
            _mm512_cvtepi16_epi8(p3),
        ]
    })
}

kernel! { "avx512f", "avx512bw", "avx512vbmi" =>
    /// Decodes `input` into `dst`, which must hold `input.len() / 2` bytes.
    #[inline]
    pub(crate) fn decode_slice_avx512_vbmi(input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
        let k = DecodeConstants {
            lut_lo: load(window(&DECODE_TABLE, 0)),
            lut_hi: load(window(&DECODE_TABLE, 64)),
            weights: load(&WEIGHTS),
        };
        let mut input = input;
        let mut dst = &mut dst[..input.len() / 2];

        // Every step moves `dst` by a multiple of 32, so it is aligned once,
        // up front: two characters per output byte.
        let stream = input.len() >= NONTEMPORAL_MIN;
        if stream {
            let head = (32 - (dst.as_ptr().addr() & 31)) & 31;
            let (head_src, rest) = input.split_at(2 * head);
            let (head_dst, rest_dst) = core::mem::take(&mut dst).split_at_mut(head);
            decode_tail(head_src, head_dst)?;
            (input, dst) = (rest, rest_dst);
        }

        let (blocks, rest) = input.as_chunks::<DEC_BLOCK>();
        let (block_dst, rest_dst) = dst.as_chunks_mut::<{ DEC_BLOCK / 2 }>();
        if stream {
            let out = block_dst.as_flattened_mut().as_chunks_mut::<32>().0;
            stream256_with(out, |stream| {
                blocks.iter().try_for_each(|src| {
                    decode_block(&k, src)?.into_iter().for_each(|v| stream.push(v));
                    Some(())
                })
            })
            .ok_or(Error::InvalidCharacter)?;
        } else {
            for (src, out) in blocks.iter().zip(block_dst) {
                let bytes = decode_block(&k, src).ok_or(Error::InvalidCharacter)?;
                for (out, v) in out.as_chunks_mut::<32>().0.iter_mut().zip(bytes) {
                    store(out, v);
                }
            }
        }

        let (steps, rest) = rest.as_chunks::<64>();
        let (step_dst, rest_dst) = rest_dst.as_chunks_mut::<32>();
        for (src, out) in steps.iter().zip(step_dst) {
            let (pairs, evidence) = decode64(&k, src);
            if _mm512_movepi8_mask(evidence) != 0 {
                return Err(Error::InvalidCharacter);
            }
            store(out, _mm512_cvtepi16_epi8(pairs));
        }

        if !rest.is_empty() {
            decode_tail(rest, rest_dst)?;
        }
        Ok(())
    }
}
