//! The public API, checked against the `hex` crate.
#![allow(clippy::unwrap_used, clippy::expect_used, missing_docs)]

use hex_turbo::{Engine, Error, LOWER_CASE, LOWER_CASE_STRICT, UPPER_CASE, UPPER_CASE_STRICT};
use rand::RngExt;

fn random_bytes(len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len];
    rand::rng().fill(&mut bytes[..]);
    bytes
}

/// Every length up to 300 covers each kernel's thresholds, steps and tails;
/// then the edges of the unrolled blocks and a few multi-pass sizes.
fn lengths() -> Vec<usize> {
    (0..=300)
        .chain([511, 512, 513, 1023, 1024, 4095, 16384, 65535])
        .collect()
}

/// Encodes and decodes `input` through both the slice and allocating APIs.
#[track_caller]
fn assert_matches_reference(input: &[u8], engine: Engine, expected: &str) {
    let mut encoded = vec![0u8; engine.encoded_len(input.len())];
    let written = engine.encode_slice(input, &mut encoded).unwrap();
    assert_eq!(&encoded[..written], expected.as_bytes(), "encode_slice");

    let mut decoded = vec![0u8; engine.decoded_len(expected.len())];
    let written = engine.decode_slice(expected, &mut decoded).unwrap();
    assert_eq!(&decoded[..written], input, "decode_slice");

    #[cfg(feature = "std")]
    {
        assert_eq!(engine.encode(input), expected, "encode");
        assert_eq!(engine.decode(expected).unwrap(), input, "decode");
    }
}

#[test]
fn matches_reference() {
    let every_byte: Vec<u8> = (0..=u8::MAX).collect();
    for input in std::iter::once(every_byte).chain(lengths().into_iter().map(random_bytes)) {
        let lower = hex::encode(&input);
        let upper = hex::encode_upper(&input);
        assert_matches_reference(&input, LOWER_CASE, &lower);
        assert_matches_reference(&input, UPPER_CASE, &upper);

        // Either engine decodes either case.
        let mut decoded = vec![0u8; input.len()];
        LOWER_CASE.decode_slice(&upper, &mut decoded).unwrap();
        assert_eq!(decoded, input, "lowercase engine on uppercase input");
    }
}

/// Every byte value at the edges of a block wide enough to reach each
/// kernel's main loop, accepted or rejected exactly as `hex` does.
#[test]
fn validity_matches_reference_for_every_byte() {
    let mut out = [0u8; 128];
    for len in [2usize, 8, 32, 64, 66, 256] {
        let valid = hex::encode(random_bytes(len / 2)).into_bytes();
        for pos in [0, 1, len / 2, len - 2, len - 1] {
            for byte in 0..=u8::MAX {
                let mut input = valid.clone();
                input[pos] = byte;
                let ours = LOWER_CASE.decode_slice(&input, &mut out);
                let theirs = hex::decode(&input);
                assert_eq!(
                    ours.is_ok(),
                    theirs.is_ok(),
                    "len {len}, pos {pos}, byte {byte:#04x}"
                );
                if ours.is_err() {
                    assert_eq!(ours, Err(Error::InvalidCharacter));
                }
            }
        }
    }
}

/// A strict engine takes its own output and no byte outside its alphabet,
/// the other case's letters included.
#[test]
fn strict_engines_decode_only_their_case() {
    let mut out = [0u8; 128];
    for engine in [LOWER_CASE_STRICT, UPPER_CASE_STRICT] {
        let chars = engine.alphabet().as_bytes();
        for len in [2usize, 8, 32, 64, 66, 256] {
            let input = random_bytes(len / 2);
            let mut encoded = vec![0u8; len];
            engine.encode_slice(&input, &mut encoded).unwrap();
            assert_eq!(engine.decode_slice(&encoded, &mut out), Ok(len / 2));
            assert_eq!(out[..len / 2], input);

            for pos in [0, len / 2, len - 1] {
                for byte in 0..=u8::MAX {
                    let mut input = encoded.clone();
                    input[pos] = byte;
                    let expected = if chars.contains(&byte) {
                        Ok(len / 2)
                    } else {
                        Err(Error::InvalidCharacter)
                    };
                    assert_eq!(
                        engine.decode_slice(&input, &mut out),
                        expected,
                        "len {len}, pos {pos}, byte {byte:#04x}, {engine:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn length_helpers() {
    for len in 0..=64 {
        assert_eq!(LOWER_CASE.encoded_len(len), 2 * len);
        assert_eq!(LOWER_CASE.decoded_len(2 * len), len);
    }
    // Only a fabricated length gets here; a real slice's double still fits.
    assert_eq!(LOWER_CASE.encoded_len(usize::MAX), usize::MAX);
}

#[test]
fn rejects_odd_lengths() {
    let mut buf = [0u8; 128];
    for len in [1usize, 3, 31, 33, 63, 65, 129] {
        let input = "a".repeat(len);
        assert_eq!(
            LOWER_CASE.decode_slice(&input, &mut buf),
            Err(Error::InvalidLength),
            "len {len}"
        );
    }
}

#[test]
fn buffer_too_small() {
    let input = random_bytes(40);
    let encoded = hex::encode(&input);
    let mut buf = [0u8; 128];

    assert_eq!(
        LOWER_CASE.encode_slice(&input, &mut buf[..79]),
        Err(Error::BufferTooSmall)
    );
    assert_eq!(
        LOWER_CASE.decode_slice(&encoded, &mut buf[..39]),
        Err(Error::BufferTooSmall)
    );
}

#[test]
fn slice_apis_write_only_their_output() {
    let input = random_bytes(100);
    let encoded = hex::encode(&input);

    let mut buf = [0xAAu8; 400];
    assert_eq!(LOWER_CASE.encode_slice(&input, &mut buf), Ok(200));
    assert!(buf[200..].iter().all(|&b| b == 0xAA), "encode overran");

    let mut buf = [0xAAu8; 400];
    assert_eq!(LOWER_CASE.decode_slice(&encoded, &mut buf), Ok(100));
    assert!(buf[100..].iter().all(|&b| b == 0xAA), "decode overran");
}

#[test]
#[cfg(feature = "std")]
fn appending_apis() {
    let input = random_bytes(100);
    let encoded = hex::encode(&input);

    let mut s = String::from("0x");
    LOWER_CASE.encode_string(&input, &mut s);
    assert_eq!(s, format!("0x{encoded}"));

    let mut v = vec![1, 2, 3];
    LOWER_CASE.decode_vec(&encoded, &mut v).unwrap();
    assert_eq!(v[..3], [1, 2, 3]);
    assert_eq!(v[3..], input);

    // On error, the destination is left as it was.
    let mut v = vec![1, 2, 3];
    assert_eq!(
        LOWER_CASE.decode_vec(format!("{encoded}zz"), &mut v),
        Err(Error::InvalidCharacter)
    );
    assert_eq!(v, [1, 2, 3]);

    assert_eq!(hex_turbo::encode(&input), encoded);
    assert_eq!(
        hex_turbo::encode_upper(&input),
        encoded.to_ascii_uppercase()
    );
    assert_eq!(hex_turbo::decode(&encoded).unwrap(), input);
}

/// Every raw kernel this machine has against the reference, with buffers of
/// exactly the documented capacity.
#[test]
#[cfg(feature = "unstable")]
fn raw_kernels() {
    use hex_turbo::Alphabet;

    type RawEncode = fn(&Engine, &[u8], &mut [u8]) -> Option<()>;
    type RawDecode = fn(&Engine, &[u8], &mut [u8]) -> Option<Result<usize, Error>>;
    static MODHEX: Alphabet = match Alphabet::new(b"cbdefghijklnrtuv") {
        Some(a) => a,
        None => unreachable!(),
    };
    let kernels: &[(&str, RawEncode, RawDecode)] = &[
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
        #[cfg(all(
            target_arch = "wasm32",
            any(target_feature = "simd128", feature = "wasm-simd")
        ))]
        ("simd128", Engine::encode_simd128, Engine::decode_simd128),
    ];

    let engines = [LOWER_CASE, Engine::custom(&MODHEX)];

    for &(name, encode, decode) in kernels {
        'engines: for engine in &engines {
            let chars = engine.alphabet().as_bytes();
            for len in lengths() {
                let input = random_bytes(len);
                let expected: Vec<u8> = hex::encode(&input)
                    .chars()
                    .map(|c| chars[c.to_digit(16).unwrap() as usize])
                    .collect();

                let mut out = vec![0u8; 2 * len];
                if encode(engine, &input, &mut out).is_none() {
                    eprintln!("skipping {name}: not on this machine");
                    break 'engines;
                }
                assert_eq!(out, expected, "{name}: encode, len {len}, {engine:?}");

                let mut out = vec![0u8; len];
                let written = decode(engine, &expected, &mut out);
                assert_eq!(
                    written,
                    Some(Ok(len)),
                    "{name}: decode, len {len}, {engine:?}"
                );
                assert_eq!(out, input, "{name}: decode, len {len}, {engine:?}");
            }
        }

        let odd = decode(&LOWER_CASE, b"abc", &mut [0u8; 1]);
        assert!(
            matches!(odd, None | Some(Err(Error::InvalidLength))),
            "{name}"
        );
    }
}
