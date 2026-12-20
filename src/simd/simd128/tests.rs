//! SIMD128 tests, run under a wasm engine.

use super::*;
use crate::simd::testutil::{CONFIGS, check_decode, check_encode, check_rejects_invalid};

/// Every length through the scalar handoff, whole vectors and the
/// overlapping last one.
#[test]
fn simd128_length_sweep() {
    for len in (0..=300).chain([1_000, 10_007]) {
        for config in CONFIGS {
            check_encode(config, |c, i, d| encode_slice_simd128(c, i, d), len);
            check_decode(config, |i, d| decode_slice_simd128(config, i, d), len);
        }
    }
}

/// Every byte outside the alphabet at the edges of each decode tier, laid
/// out as in the SSSE3 test.
#[test]
fn simd128_decode_rejects_invalid_in_every_tier() {
    for config in CONFIGS {
        check_rejects_invalid(
            config,
            |i, d| decode_slice_simd128(config, i, d),
            100,
            &[0, 31, 32, 167, 168, 191, 192, 199],
        );
    }
}
