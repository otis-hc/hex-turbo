//! AVX2 hardware tests. Each skips on CPUs without AVX2.

use super::*;
use crate::simd::Avx2;
use crate::simd::testutil::{
    CONFIGS, bytes, check_decode, check_encode, check_rejects_invalid, oracle_encode,
};

macro_rules! require_avx2 {
    () => {{
        let Some(avx2) = Avx2::get() else {
            eprintln!("skipping: no AVX2 on this machine");
            return;
        };
        avx2
    }};
}

/// Every length through each step and handoff, then through the prefetching
/// tier.
#[test]
fn avx2_length_sweep() {
    let avx2 = require_avx2!();
    let lengths = (0..=300).chain([1_000, PREFETCH_MIN, PREFETCH_MIN + 4099]);
    for len in lengths {
        for config in CONFIGS {
            check_encode(config, |c, i, d| encode_slice_avx2(avx2, c, i, d), len);
            check_decode(config, |i, d| decode_slice_avx2(avx2, config, i, d), len);
        }
    }
}

/// Every byte outside the alphabet at the edges of each decode tier. 300 bytes encode to
/// 600 characters: four blocks, two 32-character steps, then one at 568
/// overlapping the last, the only one reading 576..600. The second sweep hits
/// the prefetching tier.
#[test]
fn avx2_decode_rejects_invalid_in_every_tier() {
    let avx2 = require_avx2!();
    for config in CONFIGS {
        let decode = |i: &[u8], d: &mut [u8]| decode_slice_avx2(avx2, config, i, d);
        check_rejects_invalid(
            config,
            decode,
            300,
            &[0, 127, 128, 511, 512, 567, 568, 575, 576, 599],
        );
        check_rejects_invalid(
            config,
            decode,
            PREFETCH_MIN,
            &[0, PREFETCH_MIN, 2 * PREFETCH_MIN - 1],
        );
    }
}

/// The streaming encode tier across destination misalignments; odd ones take
/// plain stores.
#[test]
fn avx2_encode_streaming_tier_at_every_alignment() {
    let avx2 = require_avx2!();
    let pool = bytes(NONTEMPORAL_MIN + 4099);
    for len in [NONTEMPORAL_MIN, NONTEMPORAL_MIN + 4099] {
        let input = &pool[..len];
        for config in CONFIGS {
            let expected = oracle_encode(config, input);
            for off in [0usize, 1, 2, 8, 15, 16, 17, 30, 31] {
                let mut dst = vec![0u8; expected.len() + off];
                encode_slice_avx2(avx2, config, input, &mut dst[off..]);
                assert_eq!(
                    &dst[off..],
                    expected.as_bytes(),
                    "len {len}, dst+{off}, {config:?}"
                );
            }
        }
    }
}
