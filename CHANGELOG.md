# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Pre-1.0, a minor bump (`0.x`) is where breaking changes land; patch releases stay
compatible.

## 0.5.0

### Added

* **Strict decoding**: `LOWER_CASE_STRICT` and `UPPER_CASE_STRICT` encode as
  `LOWER_CASE` and `UPPER_CASE` do, but decode only their own case; the other
  case's letters are an `Error::InvalidCharacter`. They decode through the
  custom-alphabet paths of every kernel. On Coffee Lake, against the default
  engines: AVX2 is equal from 256 characters and ~1.5 ns slower at 32 to 64,
  SSSE3 within ~11%, scalar up to 1.6x slower on long inputs.

### Changed

* `Alphabet`'s `Debug` output says whether it decodes either case.

## 0.4.3

### Added

* **Custom alphabets**: `Alphabet::new` builds one from any 16 distinct
  visible ASCII characters at compile time, `Engine::custom` an engine over
  it, and `Engine::alphabet` returns an engine's. A custom alphabet decodes
  exactly its characters; the RFC 4648 characters in either case yield the
  built-in alphabet, which decodes both. Every SIMD kernel encodes and
  decodes a custom alphabet:
  * AVX-512 VBMI and NEON through their decode tables, NEON with a second
    `tbx4` lookup when the characters span 64 code points or more.
  * AVX2, SSSE3 and SIMD128 through one lookup per high nibble the alphabet
    uses (one to six): `pshufb`/`swizzle` over a 16-byte row table, indexed so
    that every byte outside the row reads 0. One code path per row
    count, chosen per call. At 64 KiB, against the built-in alphabet: AVX2 on
    Coffee Lake 14.0 GB/s for ModHex's two rows (equal) and 5.5 GB/s for six
    (scalar: 1.5); SSSE3 6.9 and 2.8 (built-in 6.8); SIMD128 in V8 5.5 and
    2.4 (built-in 4.5, scalar 0.8). Below 64 characters, five or six rows
    only break even with scalar on SSSE3 and SIMD128. NEON's wide path is
    tested under QEMU only.
  * Scalar through a 256-entry table, ~1.4 GB/s against 2.0 GB/s for the
    built-in scalar decoder.
* **NEON kernels on `aarch64`**, from 16 bytes to encode and 32 characters to
  decode, where they overtake scalar. Encode looks both nibbles up with `tbl`
  and stores with `st2`; decode loads with `ld2` and validates through one
  `tbl4` lookup per character. On Graviton4 at 64 KiB, against scalar: encode
  4.0x, decode 3.5x. Tested on Graviton4 and under QEMU, not fuzzed.
* **SSSE3 kernels for x86 CPUs without AVX2**, the AVX2 algorithms on 128-bit
  vectors, from the same lengths. On Coffee Lake at 64 KiB, against scalar:
  encode 4.3x, decode 3.1x. On AVX2 CPUs they also encode 16 to 31 bytes,
  below AVX2's threshold.
* **SIMD128 kernels for `wasm32`**, compiled in by the new `wasm-simd`
  feature or the `simd128` target feature; wasm has no runtime detection.
  The SSSE3 algorithms on `v128`, from the same lengths. With the
  `relaxed-simd` target feature they use the relaxed swizzle and dot product,
  which skip the index fix-ups engines add on x86. In V8 on Coffee Lake at
  64 KiB, against scalar: encode 4.4x and decode 3.0x, or 4.7x and 4.1x with
  relaxed SIMD. Tested under Node, not fuzzed.
* `unstable`: `Engine::encode_ssse3`, `Engine::decode_ssse3`,
  `Engine::encode_neon`, `Engine::decode_neon`, `Engine::encode_simd128` and
  `Engine::decode_simd128`.

### Changed

* **Requires `cpu-dispatch` 0.2** on SSE2 and AArch64 NEON targets.
  On bare metal (`target_os = "none"` or `"uefi"`)
  with SSE2 enabled, it detects CPU features only once the program calls
  `cpu_dispatch::detect_bare_metal`.
* **The x86 SIMD kernels need SSE2 at compile time**, as in `base64-turbo`.
  Default `i586` builds run scalar only. The raw AVX2 and AVX-512 VBMI
  methods exposed in 0.4.2 remain available and return `None`.
* **AVX2 ends on one overlapping vector** instead of a scalar tail, for
  lengths that aren't a multiple of its step. On Coffee Lake, through the
  public API: up to 32% fewer cycles to encode from 32 to 100 bytes, and
  21-48% fewer to decode from 20 to 100 bytes and 11% at 1,000. Exact
  multiples of 32 characters decode within a cycle of before, measured with
  branches aligned on both sides; Coffee Lake's JCC erratum otherwise swings
  these short paths by several cycles with code layout.

### Internal

* The scalar-only `simd` stub is inline in `lib.rs`; `simd/none.rs` is gone.
* The tests and the fuzz target gate the raw SIMD kernels on SSE2 or NEON, as
  the crate does, instead of on the architecture.
* The SSSE3 fallback is dispatched out of line: inlined, it stopped LLVM from
  inlining the dispatch itself, which cost every call ~7 cycles.
* `criterion` is a dev-dependency only off wasm, so the tests build and run
  on `wasm32-wasip1`.

### Fixed

* Default and `no_std` tests compile without the `unstable` feature.
* Wasm builds skip the Criterion benchmark so `--all-targets` works on WASI.

## 0.4.2

### Fixed

* **Soft-float x86 targets build again.** `x86_64-unknown-none` and `*-uefi`
  failed to compile against `cpu-dispatch` 0.1.2 and later, which offers its
  `x86` module only where vector registers may be used; rustc refuses vector
  target features there anyway. The SIMD kernels now compile under the same
  gate, and those targets run the scalar kernel. Every other x86 target,
  `i586` included, keeps runtime dispatch.

### Changed

* **`cpu-dispatch` is required as `0.1.3`**, instead of `0.1.1`. It no longer
  runs CPUID inside SGX enclaves, where it faults, and makes the streaming
  writer `!Send`, so a non-temporal store can't escape its fence on another
  thread.
* The raw SIMD kernels (`unstable`) are compiled where the SIMD kernels are:
  on x86, except soft-float targets.
* `Error` implements `core::error::Error`, so it is an error type under
  `no_std` too.
* The published crate includes `tests/`.

### Internal

* The SIMD gate is written once, in `lib.rs`: it picks `simd.rs`, which now
  holds the per-call kernel choice, or `simd/none.rs`, which always defers to
  scalar. `engine.rs` has no target cfgs left.
* Each SIMD kernel imports its intrinsics once, through a `simd::arch` alias,
  instead of twice behind `x86` / `x86_64` cfgs.

## 0.4.1

### Changed

* **MSRV is now 1.93**, up from 1.89.
* **The crate is `#![forbid(unsafe_code)]` on every target.** Detection, kernel
  entry, vector loads and stores, prefetches and streaming stores now come from
  [`cpu-dispatch`](https://crates.io/crates/cpu-dispatch) 0.1.1, a dependency
  on x86 / x86-64 only. Its Kani proofs replace this crate's own; the kernels are
  unchanged.
* The `repository` field links to
  [tee-git.com/hacer-bark/hex-turbo](https://tee-git.com/hacer-bark/hex-turbo).
* A shorter README.

## 0.4.0

### Changed (breaking)

* **License is now `0BSD OR Apache-2.0`**, replacing `0BSD` alone. The texts
  ship as `LICENSE-0BSD` and `LICENSE-APACHE`; 0BSD users are unaffected.
* **The SIMD kernel features are gone.** `avx2`, `avx512-vbmi` and `simd` have
  been removed, along with `build.rs`; a build that names any of them now fails
  with an unknown-feature error. Both x86 kernels are always compiled in and
  chosen at runtime; target features enabled at compile time
  (`-C target-cpu=native`, `-C target-feature=+avx2`, …) select their tier
  without detection. The remaining features are `std` and `unstable`, and the
  scalar-only `forbid(unsafe_code)` build now applies to non-x86 targets.
* **The x86 SIMD kernels work under `no_std`.** They previously forced `std`
  for `is_x86_feature_detected!`; features are now read with CPUID directly
  (Intel SDM Vol. 2A; XCR0 per Vol. 1 §13.3, §15.2), once, and cached.
* The `unstable` raw kernels (`encode_avx2`, `decode_avx2`,
  `encode_avx512_vbmi`, `decode_avx512_vbmi`) are safe. They are compiled only
  on x86 / x86-64, return `None` where the CPU lacks them, and panic on an
  undersized `dst` instead of requiring it as a safety precondition. The raw
  decoders reject an odd-length input with `InvalidLength`, as the slice API
  does.
* `Error` is `#[non_exhaustive]`, so a `match` on it needs a wildcard arm.
* `Error`'s `Display` messages are lowercase and no longer claim a divisor:
  `invalid hex input length`, `invalid character in hex input`,
  `destination buffer is too small`.

### Removed

* MIRI and MemorySanitizer runs, and every Miri-only path: the
  `vpmultishiftqb` model, the streaming-store and `sfence` shims, the lowered
  Miri thresholds and the Miri test suites. With every memory access either
  bounds-checked safe code or a Kani-proven move, they no longer check anything
  the compiler and the proofs don't.
* The GitHub Actions badges, the issue-tracker URL, the `repository` field and
  every link to the GitHub repository, from the manifest, README and crate
  docs. The README badges now show docs.rs, MSRV and license.

### Internal

* The SIMD kernels are safe code. A kernel is entered only with a tier token
  that exists where its features are enabled or detected (`cpu::kernel!` holds
  the one `unsafe` call), and every vector load, store and prefetch goes
  through `simd::x86`, which moves whole arrays of exactly the vector width.
  Kernels index their buffers instead of walking raw pointers, so an
  out-of-range access panics rather than corrupting memory. `unsafe_code` is
  denied crate-wide, with a commented `allow` at each remaining site.
* Kani proves each vector load and store in `simd::x86`: for any contents, it
  touches exactly its array and moves the bytes it claims, and a streaming
  store is aligned or falls back to a plain one. The streaming and `sfence`
  intrinsics are modeled from the Intel Intrinsics Guide, and
  `models_match_hardware` checks the models against the CPU. The suite runs in
  under a minute (`cargo kani -Z stubbing --lib`).
* The kernels walk `as_chunks` pairs of input and output instead of indexing,
  so their steps carry no bounds checks. The AVX2 kernels are compiled in
  short, long and streaming variants chosen on entry, so short inputs save no
  callee-saved registers for tiers they never reach.
* Dispatch goes through the tier tokens' cached CPUID bits instead of
  self-patching function-pointer slots, which took a `transmute` of a data
  pointer back into a function pointer.
* Streaming stores check their destination's alignment and fall back to a
  plain store, so a missed alignment peel can no longer fault. They take an
  `NtFence`, which runs `sfence` on drop, so pending non-temporal stores are
  fenced on every exit, the early `Err` return and unwinding included.
* `Engine::encode` builds its `String` with `String::from_utf8` instead of
  `from_utf8_unchecked`, and `encode` / `decode` allocate zeroed buffers
  instead of uninitialized ones: a kernel bug can no longer turn into UB.
* Source split into `engine.rs`, `error.rs`, `cpu/` and `simd/x86.rs`; each
  kernel's hardware tests live in `tests.rs` beside it, sharing
  `simd/testutil.rs`. New sweeps cover every length up to 300 for AVX2 and 600
  for AVX-512 VBMI, both memory tiers, lower, upper and random mixed case, and
  every non-hex byte at each tier edge.
* Integration tests are now one `tests/engines.rs`, replacing the overlapping
  `tests/differential.rs` and `tests/test-classic.rs`, and cover the appending
  APIs and every available raw kernel.
* The fuzz target drives every raw kernel through one function, replacing a
  macro plus a hand-copied scalar block, and checks that arbitrary input is
  accepted exactly when the `hex` crate accepts it.
* `benches/scripts/clean_bench.py` is a plain stdin-to-stdout filter.
* Comments trimmed throughout; README restructured and rewritten.

## Earlier releases

`0.1.0` through `0.3.0` predate this file. See the commit history for what
changed.
