//! Shared helpers for the per-kernel test suites. Each suite passes in its own
//! kernel; the inputs, oracle and checks are common.

use crate::alphabet::{LOWER_STRICT_TABLE, LOWER_TABLE, UPPER_STRICT_TABLE, UPPER_TABLE};
use crate::{Alphabet, Config, Error};
use rand::RngExt;

/// Yubico's `ModHex`. It shares no character position with RFC 4648, so a
/// kernel that fell back to the built-in tables would fail at once.
static MODHEX_TABLE: Alphabet = match Alphabet::new(b"cbdefghijklnrtuv") {
    Some(a) => a,
    None => unreachable!(),
};

/// Every high nibble of visible ASCII, out of order, wider than NEON's first
/// table: the custom decoders' widest case.
static WIDE_TABLE: Alphabet = match Alphabet::new(b"z!A0#~cP3%Ea5Z&C") {
    Some(a) => a,
    None => unreachable!(),
};

pub(crate) const LOWER: Config = Config {
    alphabet: &LOWER_TABLE,
};
pub(crate) const UPPER: Config = Config {
    alphabet: &UPPER_TABLE,
};
pub(crate) const LOWER_STRICT: Config = Config {
    alphabet: &LOWER_STRICT_TABLE,
};
pub(crate) const UPPER_STRICT: Config = Config {
    alphabet: &UPPER_STRICT_TABLE,
};
pub(crate) const MODHEX: Config = Config {
    alphabet: &MODHEX_TABLE,
};
pub(crate) const WIDE: Config = Config {
    alphabet: &WIDE_TABLE,
};
pub(crate) const CONFIGS: [Config; 6] = [LOWER, UPPER, LOWER_STRICT, UPPER_STRICT, MODHEX, WIDE];

pub(crate) fn bytes(len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len];
    rand::rng().fill(&mut bytes[..]);
    bytes
}

/// The `hex` crate's encoding of `input`, mapped onto `config`'s alphabet.
pub(crate) fn oracle_encode(config: Config, input: &[u8]) -> String {
    let chars = config.alphabet.as_bytes();
    hex::encode(input)
        .chars()
        .map(|c| char::from(chars[c.to_digit(16).unwrap() as usize]))
        .collect()
}

/// Whether `config` accepts `byte`: RFC 4648 hex in either case, or exactly
/// a strict or custom alphabet's characters.
fn accepts(config: Config, byte: u8) -> bool {
    if config.alphabet.decodes_either_case() {
        byte.is_ascii_hexdigit()
    } else {
        config.alphabet.as_bytes().contains(&byte)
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

/// Decodes the encoding of `len` random bytes into exactly sized buffers:
/// in lower, upper and random mixed case where either decodes, as is otherwise.
pub(crate) fn check_decode(
    config: Config,
    decode: impl Fn(&[u8], &mut [u8]) -> Result<(), Error>,
    len: usize,
) {
    let mut rng = rand::rng();
    let input = bytes(len);
    let encoded = oracle_encode(config, &input).into_bytes();
    let variants = if config.alphabet.decodes_either_case() {
        let upper = encoded.to_ascii_uppercase();
        let lower = encoded.to_ascii_lowercase();
        let mixed = lower
            .iter()
            .zip(&upper)
            .map(|(&l, &u)| if rng.random() { l } else { u })
            .collect();
        vec![lower, upper, mixed]
    } else {
        vec![encoded]
    };

    for encoded in variants {
        let mut dst = vec![0u8; len];
        let result = decode(&encoded, &mut dst);
        assert_eq!(result, Ok(()), "decode, len {len}, {config:?}");
        assert_eq!(dst, input, "decode, len {len}, {config:?}");
    }
}

/// Plants every byte `config` doesn't accept at each of `positions` in the
/// encoding of `len` random bytes; every one must be rejected.
pub(crate) fn check_rejects_invalid(
    config: Config,
    decode: impl Fn(&[u8], &mut [u8]) -> Result<(), Error>,
    len: usize,
    positions: &[usize],
) {
    let mut input = oracle_encode(config, &bytes(len)).into_bytes();
    let mut dst = vec![0u8; len];

    for &pos in positions {
        let valid = input[pos];
        for bad in (0..=u8::MAX).filter(|&b| !accepts(config, b)) {
            input[pos] = bad;
            assert_eq!(
                decode(&input, &mut dst),
                Err(Error::InvalidCharacter),
                "byte {bad:#04x} at {pos} accepted, len {len}, {config:?}"
            );
        }
        input[pos] = valid;
    }
}
