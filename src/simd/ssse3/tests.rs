//! SSSE3 hardware tests. Each skips on CPUs without SSSE3.

use super::*;
use crate::simd::testutil::{CONFIGS, check_decode, check_encode, check_rejects_invalid};
use cpu_dispatch::tier::Ssse3;

macro_rules! require_ssse3 {
    () => {{
        let Some(ssse3) = Ssse3::get() else {
            eprintln!("skipping: no SSSE3 on this machine");
            return;
        };
        ssse3
    }};
}

/// Every length through the scalar handoff, whole vectors and the
/// overlapping last one.
#[test]
fn ssse3_length_sweep() {
    let ssse3 = require_ssse3!();
    for len in (0..=300).chain([1_000, 10_007]) {
        for config in CONFIGS {
            check_encode(config, |c, i, d| encode_slice_ssse3(ssse3, c, i, d), len);
            check_decode(config, |i, d| decode_slice_ssse3(ssse3, config, i, d), len);
        }
    }
}

/// Every byte outside the alphabet at the edges of each decode tier. 100 bytes encode to
/// 200 characters: six whole vectors, then one at 168 overlapping the last,
/// the only one reading 192..200.
#[test]
fn ssse3_decode_rejects_invalid_in_every_tier() {
    let ssse3 = require_ssse3!();
    for config in CONFIGS {
        let decode = |i: &[u8], d: &mut [u8]| decode_slice_ssse3(ssse3, config, i, d);
        check_rejects_invalid(config, decode, 100, &[0, 31, 32, 167, 168, 191, 192, 199]);
    }
}
