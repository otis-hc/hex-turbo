#![no_main]

use hex_turbo::{Engine, Error, LOWER_CASE, UPPER_CASE};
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
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    ("avx2", Engine::encode_avx2, Engine::decode_avx2),
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    (
        "avx512-vbmi",
        Engine::encode_avx512_vbmi,
        Engine::decode_avx512_vbmi,
    ),
];

fuzz_target!(|data: &[u8]| {
    let Some((&selector, payload)) = data.split_first() else {
        return;
    };
    let uppercase = selector & 1 == 1;
    let (engine, expected) = if uppercase {
        (UPPER_CASE, hex::encode_upper(payload))
    } else {
        (LOWER_CASE, hex::encode(payload))
    };

    let encoded = engine.encode(payload);
    assert_eq!(encoded, expected);
    assert_eq!(engine.decode(&encoded).unwrap(), payload);

    // Either engine decodes either case.
    let flipped = if uppercase {
        encoded.to_ascii_lowercase()
    } else {
        encoded.to_ascii_uppercase()
    };
    assert_eq!(engine.decode(&flipped).unwrap(), payload);

    check_slice_apis(&engine, payload, encoded.as_bytes());
    for &(name, encode, decode) in KERNELS {
        check_kernel(&engine, name, encode, decode, payload, encoded.as_bytes());
    }
});

fn check_slice_apis(engine: &Engine, payload: &[u8], encoded: &[u8]) {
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
    assert_eq!(ours.is_ok(), hex::decode(payload).is_ok(), "{ours:?}");
    if let Ok(n) = ours {
        assert_eq!(out[..n], hex::decode(payload).unwrap());
    }
}

/// Runs a raw kernel on buffers of exactly the capacity it documents, so a
/// store past it panics. Invalid input may leave garbage in the buffer, but
/// must still return.
fn check_kernel(
    engine: &Engine,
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
        hex::decode(payload).is_ok(),
        "{name}: {ours:?}"
    );
}
