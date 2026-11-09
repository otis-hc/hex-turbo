//! Scalar kernels, in safe Rust.
//!
//! The two directions are bound by opposite halves of the core (`llvm-mca`
//! on Skylake, cross-checked with TSC-derived cycles), so they use different
//! shapes:
//!
//! * encode is load-bound: a 256-entry table maps a byte straight to its two
//!   characters, one load per byte. Arithmetic instead measured ~55% slower.
//! * decode is ALU-bound: nibbles are split arithmetically inside a `u64` and
//!   validated by re-encoding, one load per 8 characters. Four independent
//!   groups per iteration overlap their dependency chains.
//!
//! Rejected on measurement: mixing table and arithmetic per iteration (decode
//! -10%) and unrolling decode to eight groups (-29%).

#![forbid(unsafe_code)]

use crate::{Config, Error};

const LOWER_ALPHABET: [u8; 16] = *b"0123456789abcdef";
const UPPER_ALPHABET: [u8; 16] = *b"0123456789ABCDEF";

/// Maps one byte straight to the two characters it encodes, packed
/// little-endian so the first character lands in the low byte.
const fn pair_table(alphabet: [u8; 16]) -> [u16; 256] {
    let mut table = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (alphabet[i >> 4] as u16) | ((alphabet[i & 0x0F] as u16) << 8);
        i += 1;
    }
    table
}

static LOWER_PAIRS: [u16; 256] = pair_table(LOWER_ALPHABET);
static UPPER_PAIRS: [u16; 256] = pair_table(UPPER_ALPHABET);

/// One set bit per byte lane.
const ONES: u64 = 0x0101_0101_0101_0101;

/// `b'a' - b'0' - 10`: the distance from `'0' + n` to the letter for `n >= 10`.
const LOWER_BIAS: u64 = 39;

const HEX_DECODE_TABLE: [u8; 256] = {
    let mut table = [0xFFu8; 256];

    let mut i = 0u8;
    while i < 10 {
        table[(b'0' + i) as usize] = i;
        i += 1;
    }
    while i < 16 {
        table[(b'a' + i - 10) as usize] = i;
        table[(b'A' + i - 10) as usize] = i;
        i += 1;
    }
    table
};

/// Maps eight nibbles (one per byte, each `<= 0x0F`) to ASCII hex,
/// branchlessly. `letter_bias` is [`LOWER_BIAS`] for lowercase.
#[inline]
const fn nibbles_to_ascii(nib: u64, letter_bias: u64) -> u64 {
    // `n + 6` carries into bit 4 exactly when `n >= 10`.
    let letters = (nib.wrapping_add(0x0606_0606_0606_0606) >> 4) & ONES;

    // Each `letters` byte is 0 or 1, so the multiply cannot carry across lanes.
    nib.wrapping_add(0x3030_3030_3030_3030)
        .wrapping_add(letters.wrapping_mul(letter_bias))
}

/// Encodes `input` into `dst`, which must hold `2 * input.len()` bytes;
/// anything past that is left untouched.
///
/// # Panics
///
/// If `dst` is too small.
#[inline]
pub(crate) fn encode_slice(config: Config, input: &[u8], dst: &mut [u8]) {
    let len = input.len();
    if len == 0 {
        return;
    }

    let pairs: &[u16; 256] = if config.uppercase {
        &UPPER_PAIRS
    } else {
        &LOWER_PAIRS
    };

    let len_aligned = len & !7;
    let (body_in, tail_in) = input.split_at(len_aligned);
    let (body_out, tail_out) = dst[..len * 2].split_at_mut(len_aligned * 2);

    for (src, out) in body_in
        .as_chunks::<8>()
        .0
        .iter()
        .zip(body_out.as_chunks_mut::<16>().0)
    {
        let lo = u64::from(pairs[usize::from(src[0])])
            | u64::from(pairs[usize::from(src[1])]) << 16
            | u64::from(pairs[usize::from(src[2])]) << 32
            | u64::from(pairs[usize::from(src[3])]) << 48;
        let hi = u64::from(pairs[usize::from(src[4])])
            | u64::from(pairs[usize::from(src[5])]) << 16
            | u64::from(pairs[usize::from(src[6])]) << 32
            | u64::from(pairs[usize::from(src[7])]) << 48;

        out[..8].copy_from_slice(&lo.to_le_bytes());
        out[8..].copy_from_slice(&hi.to_le_bytes());
    }

    for (&b, out) in tail_in.iter().zip(tail_out.as_chunks_mut::<2>().0) {
        *out = pairs[usize::from(b)].to_le_bytes();
    }
}

/// Decodes 8 little-endian packed characters into 4 bytes, and a value that
/// is non-zero iff any of the 8 is not a hex digit.
///
/// Validation is a re-encode: hex is injective, so anything that is not a hex
/// digit fails to round-trip, replacing three SWAR range checks with one.
#[inline]
const fn decode_u64(chars: u64) -> (u32, u64) {
    // Bit 6 is set for letters (and neighbours like `@`, which the round-trip
    // rejects), clear for digits.
    let letters = (chars >> 6) & ONES;

    // `'a' & 0x0F == 1`, so letters need +9 to land on 10..=15.
    let nibbles = (chars & 0x0F0F_0F0F_0F0F_0F0F).wrapping_add(letters.wrapping_mul(9));

    // Fold `A-F` onto `a-f`, so one lowercase re-encode covers both cases.
    let folded = chars | letters.wrapping_mul(0x20);

    // A nibble past 4 bits (`'g'..='o'` land on 16..=24, and 16 re-encodes to
    // `'g'`), or any round-trip mismatch, high-bit bytes included.
    let bad = (nibbles & 0xF0F0_F0F0_F0F0_F0F0) | (nibbles_to_ascii(nibbles, LOWER_BIAS) ^ folded);

    // `(c0 << 4) | c1` per 16-bit lane, then gather the four lanes.
    let fused = (nibbles << 4) | (nibbles >> 8);
    let mut packed = fused & 0x00FF_00FF_00FF_00FF;
    packed = (packed | (packed >> 8)) & 0x0000_FFFF_0000_FFFF;
    packed = (packed | (packed >> 16)) & 0x0000_0000_FFFF_FFFF;

    let [b0, b1, b2, b3, ..] = packed.to_le_bytes();
    (u32::from_le_bytes([b0, b1, b2, b3]), bad)
}

/// Decodes `input` into `dst`, which must hold `input.len() / 2` bytes. On
/// `Err`, the contents of `dst` are unspecified.
///
/// # Panics
///
/// If `dst` is too small.
#[inline]
pub(crate) fn decode_slice(input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    let len = input.len();
    if len == 0 {
        return Ok(());
    }
    if !len.is_multiple_of(2) {
        return Err(Error::InvalidLength);
    }

    let len_aligned = len & !31;
    let (body_in, rest_in) = input.split_at(len_aligned);
    let (body_out, rest_out) = dst[..len / 2].split_at_mut(len_aligned / 2);

    for (src, out) in body_in
        .as_chunks::<32>()
        .0
        .iter()
        .zip(body_out.as_chunks_mut::<16>().0)
    {
        let [c0, c1, c2, c3] = src.as_chunks::<8>().0 else {
            unreachable!()
        };
        let (g0, bad0) = decode_u64(u64::from_le_bytes(*c0));
        let (g1, bad1) = decode_u64(u64::from_le_bytes(*c1));
        let (g2, bad2) = decode_u64(u64::from_le_bytes(*c2));
        let (g3, bad3) = decode_u64(u64::from_le_bytes(*c3));

        if bad0 | bad1 | bad2 | bad3 != 0 {
            return Err(Error::InvalidCharacter);
        }

        out[0..4].copy_from_slice(&g0.to_le_bytes());
        out[4..8].copy_from_slice(&g1.to_le_bytes());
        out[8..12].copy_from_slice(&g2.to_le_bytes());
        out[12..16].copy_from_slice(&g3.to_le_bytes());
    }

    // Up to three 8-character groups, then fewer than 8 characters.
    let mid_len = rest_in.len() & !7;
    let (mid_in, tail_in) = rest_in.split_at(mid_len);
    let (mid_out, tail_out) = rest_out.split_at_mut(mid_len / 2);

    for (src, out) in mid_in
        .as_chunks::<8>()
        .0
        .iter()
        .zip(mid_out.as_chunks_mut::<4>().0)
    {
        let (word, bad) = decode_u64(u64::from_le_bytes(*src));
        if bad != 0 {
            return Err(Error::InvalidCharacter);
        }
        *out = word.to_le_bytes();
    }

    for (src, out) in tail_in.as_chunks::<2>().0.iter().zip(tail_out.iter_mut()) {
        let high = HEX_DECODE_TABLE[usize::from(src[0])];
        let low = HEX_DECODE_TABLE[usize::from(src[1])];
        if (high | low) & 0xF0 != 0 {
            return Err(Error::InvalidCharacter);
        }
        *out = (high << 4) | low;
    }

    Ok(())
}
