//! Custom alphabets through the public API, checked against the `hex` crate's
//! output mapped onto the same alphabet.
#![allow(clippy::unwrap_used, clippy::expect_used, missing_docs)]

use hex_turbo::{Alphabet, Engine, Error, LOWER_CASE, UPPER_CASE};
use rand::RngExt;

/// Yubico's `ModHex`. It shares no character position with RFC 4648, so a
/// kernel that fell back to the built-in tables would fail at once.
static MODHEX: Alphabet = match Alphabet::new(b"cbdefghijklnrtuv") {
    Some(a) => a,
    None => unreachable!(),
};

/// Every high nibble of visible ASCII, and more than NEON's first table.
static WIDE: Alphabet = match Alphabet::new(b"z!A0#~cP3%Ea5Z&C") {
    Some(a) => a,
    None => unreachable!(),
};

fn random_bytes(len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len];
    rand::rng().fill(&mut bytes[..]);
    bytes
}

fn oracle(chars: &[u8; 16], input: &[u8]) -> Vec<u8> {
    hex::encode(input)
        .chars()
        .map(|c| chars[c.to_digit(16).unwrap() as usize])
        .collect()
}

/// The slice APIs, so this file runs unchanged without `std`.
fn encode(engine: Engine, input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; engine.encoded_len(input.len())];
    let written = engine.encode_slice(input, &mut out).unwrap();
    out.truncate(written);
    out
}

fn decode(engine: Engine, input: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = vec![0u8; engine.decoded_len(input.len())];
    let written = engine.decode_slice(input, &mut out)?;
    out.truncate(written);
    Ok(out)
}

/// Every length up to 300 covers each kernel's thresholds, steps and tails;
/// the last reaches the AVX2 and VBMI streaming tiers.
fn lengths() -> impl Iterator<Item = usize> {
    (0..=300).chain([1_023, 65_535, 1_100_000])
}

#[test]
fn custom_alphabets_match_oracle() {
    for alphabet in [&MODHEX, &WIDE] {
        let engine = Engine::custom(alphabet);
        for len in lengths() {
            let input = random_bytes(len);
            let encoded = encode(engine, &input);
            assert_eq!(
                encoded,
                oracle(alphabet.as_bytes(), &input),
                "encode, len {len}, {alphabet:?}"
            );
            assert_eq!(
                decode(engine, &encoded).unwrap(),
                input,
                "decode, len {len}, {alphabet:?}"
            );
        }
    }
}

/// The RFC 4648 characters through the custom API are the built-in alphabet:
/// same output, and either case decodes.
#[test]
fn rfc4648_chars_via_custom_api_match_builtin() {
    static UPPER: Alphabet = match Alphabet::new(b"0123456789ABCDEF") {
        Some(a) => a,
        None => unreachable!(),
    };
    let engine = Engine::custom(&UPPER);
    for len in lengths() {
        let input = random_bytes(len);
        let encoded = encode(engine, &input);
        assert_eq!(encoded, encode(UPPER_CASE, &input), "len {len}");
        assert_eq!(
            decode(engine, &encoded.to_ascii_lowercase()).unwrap(),
            input,
            "len {len}"
        );
    }
}

/// Every byte outside each alphabet, planted where each kernel tier reads
/// it, is rejected; a custom alphabet is case-sensitive.
#[test]
fn custom_alphabets_reject_every_other_byte() {
    for alphabet in [&MODHEX, &WIDE] {
        let engine = Engine::custom(alphabet);
        for len in [16usize, 32, 48, 300] {
            let valid = oracle(alphabet.as_bytes(), &random_bytes(len));
            for pos in [0, len - 1, len, 2 * len - 1] {
                for byte in (0..=u8::MAX).filter(|b| !alphabet.as_bytes().contains(b)) {
                    let mut input = valid.clone();
                    input[pos] = byte;
                    assert_eq!(
                        decode(engine, &input),
                        Err(Error::InvalidCharacter),
                        "len {len}, pos {pos}, byte {byte:#04x}, {alphabet:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn engines_reject_each_others_output() {
    let input = random_bytes(100);
    let modhex = Engine::custom(&MODHEX);
    // Every hex digit and every ModHex letter appears in a 200-character
    // encoding with overwhelming odds; one foreign character is enough.
    assert!(decode(modhex, &encode(LOWER_CASE, &input)).is_err());
    assert!(decode(LOWER_CASE, &encode(modhex, &input)).is_err());
}

#[test]
fn invalid_alphabets_are_rejected() {
    let cases: [(&[u8; 16], &str); 5] = [
        (b"0023456789abcdef", "duplicate character"),
        (b" 123456789abcdef", "space"),
        (b"\x7f123456789abcdef", "DEL"),
        (b"\t123456789abcdef", "control character"),
        (b"\x80123456789abcdef", "non-ASCII"),
    ];
    for (chars, why) in cases {
        assert!(Alphabet::new(chars).is_none(), "{why}");
    }
    assert_eq!(MODHEX.as_bytes(), b"cbdefghijklnrtuv");
}
