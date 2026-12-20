//! Criterion requires a non-wasm target.
#[cfg(not(target_family = "wasm"))]
#[path = "encoding_bench/native.rs"]
mod native;

#[cfg(not(target_family = "wasm"))]
criterion::criterion_main!(native::benches);

#[cfg(target_family = "wasm")]
fn main() {}
