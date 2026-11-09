//! Kani proofs for every memory access in [`super`]: each reads or writes
//! exactly its array, and moves the bytes it claims.
//!
//! Kani cannot run the streaming instructions, so their proofs swap in models
//! transcribed line by line from the Intel Intrinsics Guide; the models are
//! checked against the real instructions by `models_match_hardware`.

// The models access memory through raw pointers, as the pseudocode does.
#![allow(unsafe_code)]

use super::arch::__m128i;

#[cfg_attr(kani, allow(dead_code, reason = "reached only through `kani::stub`"))]
mod models {
    use super::__m128i;

    // STUB: _mm_stream_si128
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_stream_si128
    pub(super) unsafe fn stream_si128_model(mem_addr: *mut __m128i, a: __m128i) {
        // NOTE: from the description, which the pseudocode omits: "mem_addr must
        // be aligned on a 16-byte boundary or a general-protection exception may
        // be generated."
        assert!(
            mem_addr.addr().is_multiple_of(16),
            "movntdq: unaligned mem_addr"
        );

        // MEM[mem_addr+127:mem_addr] := a[127:0]
        unsafe { mem_addr.write_unaligned(a) };
    }

    // STUB: _mm_sfence
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_sfence
    //
    // NOTE: the guide gives no pseudocode; the fence orders stores and changes
    // no memory, which a single-threaded proof cannot observe.
    #[cfg(kani)]
    pub(super) fn sfence_model() {}
}

#[cfg(kani)]
mod proofs {
    use super::super::*;
    #[allow(unused_imports, reason = "used only in `kani::stub` paths")]
    use super::models as m;

    fn bytes<const N: usize>(v: &[u8]) -> [u8; N] {
        let mut out = [0; N];
        out.copy_from_slice(&v[..N]);
        out
    }

    #[kani::proof]
    fn fixed_width_moves() {
        let a: [u8; 64] = kani::any();
        let a32: [u8; 32] = bytes(&a);
        let a16: [u8; 16] = bytes(&a);

        let mut out128 = [0u8; 16];
        let mut out256 = [0u8; 32];
        let mut out512 = [0u8; 64];
        unsafe {
            store512(&mut out512, load512(&a));
            assert_eq!(out512, a);

            store256(&mut out256, load256(&a32));
            assert_eq!(out256, a32);

            store128(&mut out128, load128(&a16));
            assert_eq!(out128, a16);

            store128(&mut out128, _mm256_castsi256_si128(load256(&a32)));
            assert_eq!(out128, a16);
        }
    }

    /// `N` bytes at an arbitrary offset into a 64-byte-aligned buffer, so the
    /// streaming and fallback branches are both reached.
    #[repr(align(64))]
    struct Aligned([u8; 128]);

    fn any_window<const N: usize>(buf: &mut Aligned) -> &mut [u8; N] {
        let at: usize = kani::any();
        kani::assume(at <= 128 - N);
        crate::simd::window_mut(&mut buf.0, at)
    }

    #[kani::proof]
    #[kani::stub(_mm_stream_si128, m::stream_si128_model)]
    #[kani::stub(_mm_sfence, m::sfence_model)]
    fn stream256_writes_only_its_array() {
        let v: [u8; 32] = kani::any();
        let mut buf = Aligned([0; 128]);
        let dst = any_window::<32>(&mut buf);
        kani::cover!(dst.as_ptr().addr().is_multiple_of(16), "streams");
        unsafe {
            let fence = NtFence::new();
            stream256(&fence, dst, load256(&v));
        }
        assert_eq!(*dst, v);
    }
}

#[cfg(test)]
mod tests {
    use super::super::arch::{_mm_sfence, _mm_stream_si128};
    use super::__m128i;
    use super::models as m;
    use core::mem::transmute;
    use rand::RngExt;

    #[repr(align(64))]
    struct Aligned([u8; 64]);

    #[test]
    fn models_match_hardware() {
        let value: [u8; 16] = rand::rng().random();
        let value = unsafe { transmute::<[u8; 16], __m128i>(value) };
        let (mut real, mut model) = (Aligned([0; 64]), Aligned([0; 64]));
        unsafe {
            _mm_stream_si128(real.0.as_mut_ptr().cast(), value);
            _mm_sfence();
            m::stream_si128_model(model.0.as_mut_ptr().cast(), value);
        }
        assert_eq!(real.0, model.0, "stream_si128");
    }
}
