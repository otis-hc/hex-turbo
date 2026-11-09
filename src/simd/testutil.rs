//! Shared helpers for the per-kernel test suites. Each suite passes in its own
//! kernel; the inputs, oracle and checks are common.

use crate::{Config, Error};
use rand::RngExt;

pub(crate) const LOWER: Config = Config { uppercase: false };
pub(crate) const UPPER: Config = Config { uppercase: true };
pub(crate) const CONFIGS: [Config; 2] = [LOWER, UPPER];

pub(crate) fn bytes(len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len];
    rand::rng().fill(&mut bytes[..]);
    bytes
}

/// The `hex` crate's encoding of `input` in `config`'s case.
pub(crate) fn oracle_encode(config: Config, input: &[u8]) -> String {
    if config.uppercase {
        hex::encode_upper(input)
    } else {
        hex::encode(input)
    }
}

/// Encodes `len` random bytes into an exactly sized buffer and compares with
/// the oracle.
pub(crate) fn check_encode(config: Config, encode: impl Fn(Config, &[u8], &mut [u8]), len: usize) {
    let input = bytes(len);
    let expected = oracle_encode(config, &input);
    let mut dst = vec![0u8; expected.len()];
    encode(config, &input, &mut dst);
    assert_eq!(dst, expected.as_bytes(), "encode, len {len}, {config:?}");
}

/// Decodes the encoding of `len` random bytes, in lower, upper and random
/// mixed case, into exactly sized buffers.
pub(crate) fn check_decode(decode: impl Fn(&[u8], &mut [u8]) -> Result<(), Error>, len: usize) {
    let mut rng = rand::rng();
    let input = bytes(len);
    let lower = hex::encode(&input).into_bytes();
    let upper = lower.to_ascii_uppercase();
    let mixed = lower
        .iter()
        .zip(&upper)
        .map(|(&l, &u)| if rng.random() { l } else { u })
        .collect();

    for encoded in [lower, upper, mixed] {
        let mut dst = vec![0u8; len];
        let result = decode(&encoded, &mut dst);
        assert_eq!(result, Ok(()), "decode, len {len}");
        assert_eq!(dst, input, "decode, len {len}");
    }
}

/// Plants every non-hex byte at each of `positions` in the encoding of `len`
/// random bytes; every one must be rejected.
pub(crate) fn check_rejects_invalid(
    decode: impl Fn(&[u8], &mut [u8]) -> Result<(), Error>,
    len: usize,
    positions: &[usize],
) {
    let mut input = hex::encode(bytes(len)).into_bytes();
    let mut dst = vec![0u8; len];

    for &pos in positions {
        let valid = input[pos];
        for bad in (0..=u8::MAX).filter(|b| !b.is_ascii_hexdigit()) {
            input[pos] = bad;
            assert_eq!(
                decode(&input, &mut dst),
                Err(Error::InvalidCharacter),
                "byte {bad:#04x} at {pos} accepted, len {len}"
            );
        }
        input[pos] = valid;
    }
}
