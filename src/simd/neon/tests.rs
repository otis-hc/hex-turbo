//! NEON hardware tests.

use super::*;
use crate::simd::testutil::{CONFIGS, check_decode, check_encode, check_rejects_invalid};
use cpu_dispatch::tier::Neon;

fn neon() -> Neon {
    Neon::get().expect("NEON is enabled on every target these tests run")
}

/// Every length through the scalar handoff, whole vectors and the
/// overlapping last one.
#[test]
fn neon_length_sweep() {
    for len in (0..=300).chain([1_000, 10_007]) {
        for config in CONFIGS {
            check_encode(config, |c, i, d| encode_slice_neon(neon(), c, i, d), len);
            check_decode(config, |i, d| decode_slice_neon(neon(), config, i, d), len);
        }
    }
}

/// Every byte outside the alphabet at the edges of each decode tier, laid
/// out as in the SSSE3 test.
#[test]
fn neon_decode_rejects_invalid_in_every_tier() {
    for config in CONFIGS {
        let decode = |i: &[u8], d: &mut [u8]| decode_slice_neon(neon(), config, i, d);
        check_rejects_invalid(config, decode, 100, &[0, 31, 32, 167, 168, 191, 192, 199]);
    }
}
