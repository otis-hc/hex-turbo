# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Pre-1.0, a minor bump (`0.x`) is where breaking changes land; patch releases stay
compatible.

## Unreleased

### Changed

* **Requires `cpu-dispatch` 0.2**, now a dependency on every target: 0.2
  builds on all of them, soft-float included, so the target-specific
  dependency table is gone. On bare metal (`target_os = "none"` or `"uefi"`)
  with SSE2 enabled, it detects CPU features only once the program calls
  `cpu_dispatch::detect_bare_metal`.
* **The SIMD kernels need SSE2 at compile time**, as in `base64-turbo`.
  `i586` targets now run scalar only, reversing 0.4.2: no CPU they run on has
  AVX2.

### Internal

* The scalar-only `simd` stub is inline in `lib.rs`; `simd/none.rs` is gone.
* The tests and the fuzz target gate the raw SIMD kernels on SSE2, as the
  crate does, instead of on the architecture.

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
