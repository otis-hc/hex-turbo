//! NEON kernels.
//!
//! Encode looks both nibble planes up with `tbl` and interleaves them with
//! `st2`. Decode splits pairs with `ld2` and looks each character up with one
//! `tbl4` over the 64 characters from the alphabet's lowest (`'0'..='o'` for
//! RFC 4648), whose entries carry a validity flag in their high nibble; `sli`
//! merges the two nibbles and drops the flags. Alphabets spanning more get a
//! `tbx4` over the next 64. Inputs end on one vector overlapping the previous
//! instead of a scalar tail.

use super::{window, window_mut};
use crate::{Config, Error, scalar};
use cpu_dispatch::aarch64::{load_interleaved, store_interleaved};
use cpu_dispatch::{kernel, load, store};

use core::arch::aarch64::{
    uint8x16_t, uint8x16x2_t, uint8x16x4_t, vandq_u8, vdupq_n_u8, vminvq_u8, vqtbl1q_u8,
    vqtbl4q_u8, vqtbx4q_u8, vshrq_n_u8, vsliq_n_u8, vsubq_u8,
};

#[cfg(test)]
mod tests;

/// Set in every valid entry of [`DecodeTable::table`].
const VALID: u8 = 0xF0;

/// The decoder's tables.
#[derive(Clone, Copy)]
pub(crate) struct DecodeTable {
    /// The first character covered; `tbl4` returns 0 and `tbx4` keeps its
    /// input past the 64th, and characters below wrap past both.
    start: u8,
    /// Whether the alphabet spans more than 64 characters, so the second
    /// half of `table` is read.
    wide: bool,
    /// Character minus `start` -> `VALID | nibble`, or 0 if invalid.
    table: [u8; 128],
}

/// Builds the tables from character -> nibble, `0xFF` if invalid, for an
/// alphabet of visible ASCII, which spans at most 94 characters.
#[allow(clippy::cast_possible_truncation)] // indices below 256
pub(crate) const fn decode_table(decode: &[u8; 256]) -> DecodeTable {
    let (mut first, mut last) = (255, 0);
    let mut c = 0;
    while c < 256 {
        if decode[c] != 0xFF {
            if c < first {
                first = c;
            }
            last = c;
        }
        c += 1;
    }
    let mut table = [0u8; 128];
    let mut c = first;
    while c <= last {
        if decode[c] != 0xFF {
            table[c - first] = VALID | decode[c];
        }
        c += 1;
    }
    DecodeTable {
        start: first as u8,
        wide: last - first >= 64,
        table,
    }
}

/// 16 bytes -> 32 characters.
#[inline]
#[target_feature(enable = "neon")]
fn encode16(table: uint8x16_t, src: &[u8; 16], dst: &mut [u8; 32]) {
    let v = load(src);
    let hi = vqtbl1q_u8(table, vshrq_n_u8::<4>(v));
    let lo = vqtbl1q_u8(table, vandq_u8(v, vdupq_n_u8(0x0F)));
    store_interleaved(dst, uint8x16x2_t(hi, lo));
}

kernel! { "neon" =>
    /// Encodes `input` into `dst`, which must hold `2 * input.len()` bytes.
    pub(crate) fn encode_slice_neon(config: Config, input: &[u8], dst: &mut [u8]) {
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

/// Each character's [`DecodeTable::table`] entry, `idx` being it minus the
/// start; `WIDE` reads the second half too.
#[inline]
#[target_feature(enable = "neon")]
fn lookup<const WIDE: bool>(table: &[uint8x16x4_t; 2], idx: uint8x16_t) -> uint8x16_t {
    let entry = vqtbl4q_u8(table[0], idx);
    if WIDE {
        vqtbx4q_u8(entry, table[1], vsubq_u8(idx, vdupq_n_u8(64)))
    } else {
        entry
    }
}

/// 32 characters -> 16 bytes, AND-ing their table entries into `valid`.
#[inline]
#[target_feature(enable = "neon")]
fn decode32<const WIDE: bool>(
    table: &[uint8x16x4_t; 2],
    start: uint8x16_t,
    src: &[u8; 32],
    dst: &mut [u8; 16],
    valid: uint8x16_t,
) -> uint8x16_t {
    let uint8x16x2_t(hi, lo) = load_interleaved(src);
    let hi = lookup::<WIDE>(table, vsubq_u8(hi, start));
    let lo = lookup::<WIDE>(table, vsubq_u8(lo, start));
    store(dst, vsliq_n_u8::<4>(lo, hi));
    vandq_u8(valid, vandq_u8(hi, lo))
}

/// Decodes at least 32 characters, an even number.
#[inline]
#[target_feature(enable = "neon")]
fn decode<const WIDE: bool>(
    tables: &DecodeTable,
    input: &[u8],
    dst: &mut [u8],
) -> Result<(), Error> {
    let len = input.len();
    let table = [
        load::<uint8x16x4_t>(window(&tables.table, 0)),
        load::<uint8x16x4_t>(window(&tables.table, 64)),
    ];
    let start = vdupq_n_u8(tables.start);
    let dst = &mut dst[..len / 2];

    let mut valid = vdupq_n_u8(0xFF);
    for (src, out) in input
        .as_chunks::<32>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<16>().0)
    {
        valid = decode32::<WIDE>(&table, start, src, out, valid);
    }
    if !len.is_multiple_of(32) {
        let at = len - 32;
        valid = decode32::<WIDE>(
            &table,
            start,
            window(input, at),
            window_mut(dst, at / 2),
            valid,
        );
    }

    if vminvq_u8(valid) < VALID {
        return Err(Error::InvalidCharacter);
    }
    Ok(())
}

kernel! { "neon" =>
    /// Decodes `input` into `dst`, which must hold `input.len() / 2` bytes.
    pub(crate) fn decode_slice_neon(config: Config, input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
        let len = input.len();
        // An odd length would misalign the overlapping vector's pairs.
        if len < 32 || !len.is_multiple_of(2) {
            return scalar::decode_slice(config, input, dst);
        }
        let table = config.alphabet.neon_decode_table();
        if table.wide {
            decode::<true>(table, input, dst)
        } else {
            decode::<false>(table, input, dst)
        }
    }
}
