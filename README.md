# hex-turbo

[![crates.io](https://img.shields.io/crates/v/hex-turbo)](https://crates.io/crates/hex-turbo)
[![docs.rs](https://img.shields.io/docsrs/hex-turbo)](https://docs.rs/hex-turbo)
[![MSRV](https://img.shields.io/crates/msrv/hex-turbo)](https://crates.io/crates/hex-turbo)
[![License](https://img.shields.io/crates/l/hex-turbo)](https://crates.io/crates/hex-turbo)

**A hex codec that peaks past 150 GiB/s, without a line of `unsafe` of its own.**

* **Fast.** AVX-512 VBMI, AVX2, SSSE3 and NEON kernels, picked at runtime, and SIMD128
  on WebAssembly. 152 GiB/s decode on AMD Zen 5, up to ~4x faster than the next crate.
* **Proven.** `#![forbid(unsafe_code)]`. CPU-feature tokens and vector moves come from
  [`cpu-dispatch`](https://crates.io/crates/cpu-dispatch), where Kani proves every memory
  access exact. It's the only runtime dependency.
* **Standard.** RFC 4648 §8 hex, byte for byte what the `hex` crate produces. Decodes
  either case, or strictly one.
* **`no_std`.** The slice APIs need no allocator.
* **Custom alphabets**, built at compile time.

## Quick start

```rust
use hex_turbo::LOWER_CASE;

let encoded = LOWER_CASE.encode(b"Hello world"); // String
assert_eq!(encoded, "48656c6c6f20776f726c64");

let decoded = LOWER_CASE.decode(&encoded).unwrap(); // Vec<u8>
assert_eq!(decoded, b"Hello world");
```

`UPPER_CASE` encodes to `[0-9A-F]`.

### Strict decoding

`LOWER_CASE` and `UPPER_CASE` decode either case. `LOWER_CASE_STRICT` and
`UPPER_CASE_STRICT` decode only the case they encode to:

```rust
use hex_turbo::{Error, LOWER_CASE_STRICT};

assert_eq!(LOWER_CASE_STRICT.decode("beef").unwrap(), [0xBE, 0xEF]);
assert_eq!(
    LOWER_CASE_STRICT.decode("BEEF"),
    Err(Error::InvalidCharacter)
);
```

### Without allocating

`encoded_len` and `decoded_len` are exact:

```rust
use hex_turbo::LOWER_CASE;

let input = b"Raw bytes";

let mut enc_buf = [0u8; 64];
let enc_len = LOWER_CASE.encode_slice(input, &mut enc_buf).unwrap();
assert_eq!(&enc_buf[..enc_len], b"526177206279746573");

let mut dec_buf = [0u8; 32];
let dec_len = LOWER_CASE.decode_slice(&enc_buf[..enc_len], &mut dec_buf).unwrap();
assert_eq!(&dec_buf[..dec_len], input);
```

```toml
[dependencies]
hex-turbo = { version = "0.5", default-features = false }
```

### Custom alphabets

Any 16 distinct visible ASCII characters. `Alphabet::new` is a `const fn`, so the tables
(under 1 KiB) are built at compile time:

```rust
use hex_turbo::{Alphabet, Engine};

// Yubico's ModHex
static MODHEX: Alphabet = match Alphabet::new(b"cbdefghijklnrtuv") {
    Some(a) => a,
    None => unreachable!(),
};
static ENGINE: Engine = Engine::custom(&MODHEX);

let encoded = ENGINE.encode(b"hi");
assert_eq!(encoded, "hjhk");
assert_eq!(ENGINE.decode(&encoded).unwrap(), b"hi");
```

A custom alphabet decodes exactly its 16 characters, case included. Every SIMD kernel
encodes and decodes it. AVX-512 VBMI and NEON look characters up in one table; AVX2, SSSE3
and SIMD128 use one lookup per high nibble (`0x2_`..`0x7_`) the alphabet touches. At
64 KiB on Coffee Lake (AVX2), ModHex's two decode at 14.0 GB/s like the built-in alphabet,
and all six at 5.5 GB/s, ~3.7x scalar.

## Benchmarks

`cargo bench` ([criterion.rs](https://github.com/bheisler/criterion.rs)), every library on
the same core, writing lowercase into a preallocated buffer. Encode / decode at
**64 KiB**, in GiB/s, on `c8a.large` (AMD EPYC 9R45, Zen 5) ‡:

| Library | Lang | Verified `unsafe` | Encode / Decode |
| :--- | :---: | :--- | ---: |
| **hex-turbo** | Rust | Kani + Fuzz | **64.4** / **140.6** |
| [hex-simd](https://crates.io/crates/hex-simd) | Rust | none published | 54.1 / 35.5 |
| [faster-hex](https://crates.io/crates/faster-hex) | Rust | none published | 36.8 / 13.3 |
| [hex](https://crates.io/crates/hex) | Rust | no `unsafe` | 2.2 / 0.3 |

* **Peak:** 74.3 GiB/s encode (4 KiB), 151.8 GiB/s decode (512 B). At 32 B, latency is
  ~2.5 ns to encode and ~2.2 ns to decode.
* **`hex-simd`** is the closest. It wins encode at 32 B. From 512 B to 1 MiB we lead both
  directions.
* **Past ~1 MB**, encode is memory-bound and the SIMD crates land within ~10% of each
  other. Decode keeps a 1.3x+ lead at every size.

‡ Measured on 0.3.0, before the kernels moved to safe code. Algorithms and strides are
unchanged.

<details>
<summary>Reproducing</summary>

On a fresh Ubuntu machine, from a checkout:

```bash
sudo apt-get install -y build-essential git
curl --proto '=https' --tlsv1.3 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

BENCH_TARGET=all cargo bench | python3 benches/scripts/clean_bench.py
```

`BENCH_TARGET` takes a comma-separated list of `turbo` (default), `simd`, `fast`, `std`,
or `all`. Raw results are in `benches/results/`.

</details>

## Safety

This crate has no `unsafe`. What `unsafe` it relies on lives in `cpu-dispatch`, in two
places that don't depend on kernel logic:

* **Entering a kernel.** A kernel takes a token (`Cpu<{ features!("avx2") }>`) that exists
  only if the CPU supports those features, so it can't hit an illegal instruction.
* **Moving vectors.** Loads and stores take arrays exactly a vector wide, and streaming
  stores check their alignment. Kani proves each one reads or writes exactly what it
  claims.

All other indexing is bounds-checked, so a kernel bug means a panic or wrong output, never
memory corruption. Correctness is tested against the `hex` crate at every length through
every tier, in lower, upper and mixed case, and fuzzed with `cargo-fuzz`.

<details>
<summary>What isn't proven</summary>

* Streaming stores are proven against models transcribed line by line from the Intel
  Intrinsics Guide, and the models are tested against the real hardware.
* Prefetches take an in-bounds reference and are hints only (Intel SDM Vol. 2B).
* Detection is proven sound for any CPUID and XCR0 value. It still trusts the CPU to
  report its features truthfully.
* The kernels' logic is tested, not proven.

</details>

## FAQ

**Why does the AVX-512 tier need VBMI?** `vpmultishiftqb` and `vpermb` are why it beats
AVX2. That means Ice Lake or newer, or Zen 4 or newer. Older AVX-512 CPUs take the AVX2
path.

**Is NEON production-ready?** Best-effort. Its memory accesses are checked like the x86
ones, and it is tested on Graviton4, but it isn't fuzzed. There it encodes 4.0x and
decodes 3.5x faster than scalar at 64 KiB.

**CPUs without AVX2?** They get the SSSE3 kernel (Intel since Core 2, AMD since Bobcat and
Bulldozer). On Coffee Lake at 64 KiB it encodes at 79% of AVX2's speed and decodes at
51%, 4.3x and 3.1x scalar's. Older CPUs run scalar.

**WebAssembly?** Wasm can't detect features at runtime, so SIMD is opt-in. Enable
`features = ["wasm-simd"]`; the module then needs an engine with SIMD, which every
current browser, Node and Wasmtime have. In V8 on Coffee Lake at 64 KiB it encodes 4.4x
and decodes 3.0x faster than scalar. `-C target-feature=+relaxed-simd` decodes ~37%
faster still, but Safari won't load it. Without either, wasm runs scalar. Tested under
Node, not fuzzed.

**Can I pick the kernel at build time?** Yes: `-C target-cpu=native` or
`-C target-feature=+avx512f,+avx512bw,+avx512vbmi` selects that tier without detection.

**`serde`?** Not included, to keep the dependency tree small. Wrap the slice APIs in
`serialize_with` / `deserialize_with`.

## License

Licensed under either [0BSD](https://opensource.org/license/0bsd) or
[Apache-2.0](https://opensource.org/license/apache-2-0), at your option. Unless you
explicitly state otherwise, any contribution intentionally submitted for inclusion in this
crate shall be licensed as above, without any additional terms or conditions.
