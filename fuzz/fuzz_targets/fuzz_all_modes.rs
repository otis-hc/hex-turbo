#![no_main]

use hex_turbo::{
    Alphabet, Engine, Error, LOWER_CASE, LOWER_CASE_STRICT, UPPER_CASE, UPPER_CASE_STRICT,
};
use libfuzzer_sys::fuzz_target;

type RawEncode = fn(&Engine, &[u8], &mut [u8]) -> Option<()>;
type RawDecode = fn(&Engine, &[u8], &mut [u8]) -> Option<Result<usize, Error>>;

/// Every raw kernel of this architecture; each returns `None` where the
/// CPU cannot run it.
const KERNELS: &[(&str, RawEncode, RawDecode)] = &[
    (
        "scalar",
        |e, i, d| {
            e.encode_scalar(i, d);
            Some(())
        },
        |e, i, d| Some(e.decode_scalar(i, d)),
    ),
    #[cfg(target_feature = "sse2")]
    ("avx2", Engine::encode_avx2, Engine::decode_avx2),
    #[cfg(target_feature = "sse2")]
    (
        "avx512-vbmi",
        Engine::encode_avx512_vbmi,
        Engine::decode_avx512_vbmi,
    ),
    #[cfg(target_feature = "sse2")]
    ("ssse3", Engine::encode_ssse3, Engine::decode_ssse3),
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    ("neon", Engine::encode_neon, Engine::decode_neon),
];

/// Yubico's `ModHex`, sharing no character position with RFC 4648.
static MODHEX: Alphabet = match Alphabet::new(b"cbdefghijklnrtuv") {
    Some(a) => a,
    None => unreachable!(),
};

/// Every high nibble of visible ASCII: the widest custom decoders.
static WIDE: Alphabet = match Alphabet::new(b"z!A0#~cP3%Ea5Z&C") {
    Some(a) => a,
    None => unreachable!(),
};

/// The engines, and whether each decodes exactly its alphabet, not either case.
const ENGINES: [(Engine, bool); 6] = [
    (LOWER_CASE, false),
    (UPPER_CASE, false),
    (LOWER_CASE_STRICT, true),
    (UPPER_CASE_STRICT, true),
    (Engine::custom(&MODHEX), true),
    (Engine::custom(&WIDE), true),
];

fuzz_target!(|data: &[u8]| {
    let Some((&selector, payload)) = data.split_first() else {
        return;
    };
    let (engine, exact) = ENGINES[usize::from(selector) % ENGINES.len()];
    let chars = engine.alphabet().as_bytes();
    let expected: String = hex::encode(payload)
        .chars()
        .map(|c| char::from(chars[c.to_digit(16).unwrap() as usize]))
        .collect();

    let encoded = engine.encode(payload);
    assert_eq!(encoded, expected);
    assert_eq!(engine.decode(&encoded).unwrap(), payload);

    // The other engines decode either case.
    if !exact {
        assert_eq!(
            engine.decode(encoded.to_ascii_lowercase()).unwrap(),
            payload
        );
        assert_eq!(
            engine.decode(encoded.to_ascii_uppercase()).unwrap(),
            payload
        );
    }

    check_slice_apis(&engine, exact, payload, encoded.as_bytes());
    for &(name, encode, decode) in KERNELS {
        check_kernel(
            &engine,
            exact,
            name,
            encode,
            decode,
            payload,
            encoded.as_bytes(),
        );
    }
});

/// `input` mapped from `engine`'s alphabet onto lowercase hex, for `hex` to
/// judge. Other bytes stay for the engines that take either case, and become
/// invalid for the exact ones.
fn as_rfc4648(engine: &Engine, exact: bool, input: &[u8]) -> Vec<u8> {
    let chars = engine.alphabet().as_bytes();
    input
        .iter()
        .map(|b| match chars.iter().position(|c| c == b) {
            Some(i) => b"0123456789abcdef"[i],
            None if exact => b'x',
            None => *b,
        })
        .collect()
}

fn check_slice_apis(engine: &Engine, exact: bool, payload: &[u8], encoded: &[u8]) {
    let mut out = vec![0u8; encoded.len()];
    assert_eq!(engine.encode_slice(payload, &mut out), Ok(encoded.len()));
    assert_eq!(out, encoded);

    if !encoded.is_empty() {
        assert_eq!(
            engine.encode_slice(payload, &mut out[..encoded.len() - 1]),
            Err(Error::BufferTooSmall)
        );
    }

    let mut out = vec![0u8; payload.len()];
    assert_eq!(engine.decode_slice(encoded, &mut out), Ok(payload.len()));
    assert_eq!(out, payload);

    // Arbitrary bytes may decode or not, but must agree with `hex` and never panic.
    let mut out = vec![0u8; engine.decoded_len(payload.len())];
    let ours = engine.decode_slice(payload, &mut out);
    let theirs = hex::decode(as_rfc4648(engine, exact, payload));
    assert_eq!(ours.is_ok(), theirs.is_ok(), "{ours:?}");
    if let Ok(n) = ours {
        assert_eq!(out[..n], theirs.unwrap());
    }
}

/// Runs a raw kernel on buffers of exactly the capacity it documents, so a
/// store past it panics. Invalid input may leave garbage in the buffer, but
/// must still return.
fn check_kernel(
    engine: &Engine,
    exact: bool,
    name: &str,
    encode: RawEncode,
    decode: RawDecode,
    payload: &[u8],
    encoded: &[u8],
) {
    let mut out = vec![0u8; encoded.len()];
    if encode(engine, payload, &mut out).is_none() {
        return;
    }
    assert_eq!(out, encoded, "{name}: encode");

    let mut out = vec![0u8; payload.len()];
    let written = decode(engine, encoded, &mut out)
        .unwrap_or_else(|| panic!("{name}: unavailable after encoding"))
        .unwrap_or_else(|e| panic!("{name}: {e} on valid input"));
    assert_eq!(written, payload.len(), "{name}: decoded length");
    assert_eq!(out, payload, "{name}: decode");

    let mut out = vec![0u8; engine.decoded_len(payload.len())];
    let ours = decode(engine, payload, &mut out).unwrap_or_else(|| panic!("{name}: unavailable"));
    assert_eq!(
        ours.is_ok(),
        hex::decode(as_rfc4648(engine, exact, payload)).is_ok(),
        "{name}: {ours:?}"
    );
}
