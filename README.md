# hex-turbo

[![docs.rs](https://img.shields.io/docsrs/hex-turbo)](https://docs.rs/hex-turbo)
[![MSRV](https://img.shields.io/crates/msrv/hex-turbo)](https://crates.io/crates/hex-turbo)
[![License](https://img.shields.io/crates/l/hex-turbo)](https://crates.io/crates/hex-turbo)

A hex codec for Rust that peaks past 150 GiB/s (decoding at 512 B on an AMD EPYC 9R45,
see [Benchmarks](#benchmarks)). The crate is `#![forbid(unsafe_code)]`: detection
tokens, kernel entry and every vector move come from
[`cpu-dispatch`](https://crates.io/crates/cpu-dispatch), whose fixed-size moves the Kani
model checker proves exact. That is its only runtime dependency, and only on x86.

## Quick Start

```rust
use hex_turbo::LOWER_CASE;

let encoded = LOWER_CASE.encode(b"Hello world"); // String
assert_eq!(encoded, "48656c6c6f20776f726c64");

let decoded = LOWER_CASE.decode(&encoded).unwrap(); // Vec<u8>
assert_eq!(decoded, b"Hello world");
```

`UPPER_CASE` encodes to `[0-9A-F]`. Both engines decode either case, and the output is
standard hex (RFC 4648 §8), byte for byte what the `hex` crate produces.

### Without allocating (`no_std`)

The slice APIs write into your own buffer and don't need an allocator. Size the buffers
with `encoded_len` and `decoded_len`, which are exact:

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
hex-turbo = { version = "0.4", default-features = false }
```

## Benchmarks

Numbers come from `cargo bench` ([criterion.rs](https://github.com/bheisler/criterion.rs),
5 s warm-up, 15 s measurement). Every library ran on the same machine and core, writing
lowercase into a preallocated buffer. Encode / decode at **64 KiB**, in GiB/s, on
`c8a.large` (AMD EPYC 9R45, Zen 5) ‡:

| Library | Lang | Verified `unsafe` | Encode / Decode |
| :--- | :---: | :--- | ---: |
| **hex-turbo** | Rust | Kani + Fuzz | **64.4** / **140.6** |
| [hex-simd](https://crates.io/crates/hex-simd) | Rust | none published | 54.1 / 35.5 |
| [faster-hex](https://crates.io/crates/faster-hex) | Rust | none published | 36.8 / 13.3 |
| [hex](https://crates.io/crates/hex) | Rust | no `unsafe` | 2.2 / 0.3 |

| | `c8a.large` |
| :--- | :---: |
| Peak, encode / decode | 74.3 (4 KiB) / 151.8 (512 B) GiB/s |
| 32 B latency, encode / decode | ~2.5 / ~2.2 ns |

Some notes on the competition:

* **`hex-simd`** is the closest. It wins encode at 32 B (~2.0 vs ~2.5 ns) and ties
  decode there; from 512 B to 1 MiB we're ahead on both, by up to ~4x on decode.
* **Past ~1 MB**, once the data leaves L2, encode is memory bound and the three SIMD
  crates land within ~10% of each other; `hex-simd` and `faster-hex` lead at 10 MB.
  Decode keeps a lead of 1.3x or more at every size.
* **`hex`** is scalar only, and the right answer if you want no `unsafe` at all.

‡ Measured on 0.3.0, before the kernels moved to safe code. The algorithms, strides and
memory tiers are unchanged.

<details>
<summary>Reproducing</summary>

From a checkout of the source, on a fresh Ubuntu machine:

```bash
sudo apt-get install -y build-essential git
curl --proto '=https' --tlsv1.3 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

BENCH_TARGET=all cargo bench | python3 benches/scripts/clean_bench.py
```

`BENCH_TARGET` takes a comma-separated list of `turbo` (the default), `simd`
(`hex-simd`), `fast` (`faster-hex`), `std` (`hex`), or just `all`. The raw output is in
the source tree, under `benches/results/`.

</details>

## Safety & Verification

Safety comes first, then performance, then convenience. The crate is
`#![forbid(unsafe_code)]`; its `unsafe` lives in
[`cpu-dispatch`](https://crates.io/crates/cpu-dispatch), in two places that don't depend
on kernel logic:

* **Entering a kernel.** A kernel takes a token (`Cpu<{ features!("avx2") }>`) that
  exists only where the target enables its features or CPUID reports them (with the OS's
  XCR0 state), so calling it can't hit an illegal instruction.
* **Moving vectors.** Loads and stores take arrays exactly a vector wide, which the
  compiler checks; streaming stores check their alignment and otherwise fall back to a
  plain store, and are fenced before the buffer is released.

Everything else indexes its buffers like any safe code, so an off-by-one panics instead of
corrupting memory. That leaves the moves as the only memory accesses the compiler can't
check, and **Kani proves every one of them** in `cpu-dispatch`: for any contents, each
reads or writes exactly its array and moves the bytes it claims, and each streaming store
is proven aligned, or else it takes the plain-store fallback.

Correctness, as opposed to memory safety, is covered by tests and fuzzing. Each kernel's
output is compared with the `hex` crate at every length through every tier and both
memory tiers, decoding lower, upper and mixed case, with every non-hex byte planted at
each tier edge. A `cargo-fuzz` target compares every engine and raw kernel with the `hex`
crate.

<details>
<summary>What isn't covered</summary>

* **Kani can't run the streaming instructions**, so `cpu-dispatch` proves them against
  models transcribed line by line from the Intel Intrinsics Guide, and tests the models
  against the real instructions.
* **Prefetches** aren't proven. They take a reference to an in-bounds cache line, and
  PREFETCHh is a hint that doesn't affect program behavior (Intel SDM Vol. 2B).
* **Kernel entry** trusts the CPU: `cpu-dispatch` proves detection sound for any CPUID and
  XCR0 values, not that a CPU reports its features truthfully.
* **The kernels' logic** isn't proven. A bug there means a panic or wrong output, never
  memory corruption.

</details>

## FAQ

**Why no NEON, SSE or WASM backends?** Every backend is one more kernel to verify. The
crate targets x86 with AVX2 or AVX-512 VBMI; everything else runs the scalar kernel.

**Why does the AVX-512 tier need VBMI?** `vpmultishiftqb`, `vpermb` and `vpermi2b` are
the whole reason it beats AVX2. A CPU with AVX-512 but no VBMI (Skylake-SP, Cascade Lake)
takes the AVX2 path. VBMI means Ice Lake and newer on Intel, Zen 4 and newer on AMD.

**Where is the `unsafe`?** Not in this crate, which is `#![forbid(unsafe_code)]`. CPU
feature detection, kernel entry and the array-sized loads, stores and prefetches come from
`cpu-dispatch`.

**Can I pick the kernel at build time?** Enable the features: with
`-C target-cpu=native` or `-C target-feature=+avx512f,+avx512bw,+avx512vbmi`, that tier is
used without detection, and the tiers below it are never selected.

**What about CPUs without AVX2?** Runtime detection falls back to the scalar kernel. It's
slower, but never unsafe.

**Do you support `serde`?** No, to keep the dependency tree minimal. Wrap the slice APIs in
your own `serialize_with` / `deserialize_with` if you need it.

## License

Licensed under either [0BSD](https://opensource.org/license/0bsd) or
[Apache-2.0](https://opensource.org/license/apache-2-0), at your option. Unless
you explicitly state otherwise, any contribution intentionally submitted for
inclusion in this crate shall be licensed as above, without any additional
terms or conditions.
