//! AVX-512 VBMI hardware tests. Each skips on CPUs without VBMI.

use super::*;
use crate::simd::Avx512Vbmi;
use crate::simd::testutil::{
    CONFIGS, LOWER, bytes, check_decode, check_encode, check_rejects_invalid,
};

macro_rules! require_vbmi {
    () => {{
        let Some(vbmi) = Avx512Vbmi::get() else {
            eprintln!("skipping: host CPU lacks AVX-512-VBMI");
            return;
        };
        vbmi
    }};
}

/// Every length through each step and handoff, then through the prefetching
/// encode tier and the streaming decode tier.
#[test]
fn avx512_vbmi_length_sweep() {
    let vbmi = require_vbmi!();
    let lengths = (0..=600).chain([4_099, PREFETCH_MIN + 4099, NONTEMPORAL_MIN]);
    for len in lengths {
        for config in CONFIGS {
            check_encode(
                config,
                |c, i, d| encode_slice_avx512_vbmi(vbmi, c, i, d),
                len,
            );
            check_decode(
                config,
                |i, d| decode_slice_avx512_vbmi(vbmi, config, i, d),
                len,
            );
        }
    }
}

/// Every byte outside the alphabet at the edges of each decode tier,
/// `>= 0x80` included, which only the input-side evidence catches. 300 bytes
/// encode to 600 characters: two blocks, one 64-character step, then a
/// scalar tail of 24.
#[test]
fn avx512_vbmi_decode_rejects_invalid_in_every_tier() {
    let vbmi = require_vbmi!();
    for config in CONFIGS {
        let decode = |i: &[u8], d: &mut [u8]| decode_slice_avx512_vbmi(vbmi, config, i, d);
        check_rejects_invalid(config, decode, 300, &[0, 255, 256, 511, 512, 575, 576, 599]);
    }
}

/// The streaming decode tier across destination misalignments, then its
/// rejection of invalid characters.
#[test]
fn avx512_vbmi_decode_streaming_tier_at_every_alignment() {
    let vbmi = require_vbmi!();
    let decode = |i: &[u8], d: &mut [u8]| decode_slice_avx512_vbmi(vbmi, LOWER, i, d);
    let input = bytes(NONTEMPORAL_MIN / 2 + 4099);
    let encoded = hex::encode(&input).into_bytes();
    for off in [0usize, 1, 2, 8, 15, 16, 17, 30, 31] {
        let mut dst = vec![0u8; input.len() + off];
        assert_eq!(decode(&encoded, &mut dst[off..]), Ok(()), "dst+{off}");
        assert_eq!(&dst[off..], &input[..], "dst+{off}");
    }

    let len = NONTEMPORAL_MIN / 2;
    check_rejects_invalid(LOWER, decode, len, &[0, 1000, 2 * len - 1]);
}
