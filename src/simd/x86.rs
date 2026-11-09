//! Loads and stores between byte arrays and x86 vector registers: the only
//! memory accesses of the x86 kernels. Each moves exactly its array, so a
//! wrong size fails to compile.

#[cfg(target_arch = "x86")]
use core::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as arch;

use arch::{
    __m128i, __m256i, __m512i, _MM_HINT_T0, _mm_loadu_si128, _mm_prefetch, _mm_sfence,
    _mm_storeu_si128, _mm_stream_si128, _mm256_castsi256_si128, _mm256_extracti128_si256,
    _mm256_loadu_si256, _mm256_storeu_si256, _mm512_loadu_si512, _mm512_storeu_si512,
};

#[cfg(any(kani, test))]
mod verify;

/// Defines loads (`load fn: array => vector`) and stores (`store fn: vector
/// => array`) through one unaligned load or store intrinsic.
macro_rules! moves {
    ($(
        $feature:literal $intrinsic:ident:
        $(load $load:ident: $from:ty => $vector:ty;)*
        $(store $store:ident: $v:ty => $to:ty;)*
    )+) => {$(
        $(
            #[inline]
            #[target_feature(enable = $feature)]
            pub(crate) fn $load(array: &$from) -> $vector {
                const { core::assert!(size_of::<$from>() == size_of::<$vector>()) };
                #[allow(unsafe_code, reason = "unaligned vector load")]
                // SAFETY: reads `size_of::<$vector>()` bytes, all of `array`.
                unsafe {
                    $intrinsic(core::ptr::from_ref(array).cast())
                }
            }
        )*
        $(
            #[inline]
            #[target_feature(enable = $feature)]
            pub(crate) fn $store(array: &mut $to, v: $v) {
                const { core::assert!(size_of::<$to>() == size_of::<$v>()) };
                #[allow(unsafe_code, reason = "unaligned vector store")]
                // SAFETY: writes `size_of::<$v>()` bytes, all of `array`.
                unsafe {
                    $intrinsic(core::ptr::from_mut(array).cast(), v);
                }
            }
        )*
    )+};
}

moves! {
    "sse2" _mm_loadu_si128:
        load load128: [u8; 16] => __m128i;
    "sse2" _mm_storeu_si128:
        store store128: __m128i => [u8; 16];
    "avx" _mm256_loadu_si256:
        load load256: [u8; 32] => __m256i;
    "avx" _mm256_storeu_si256:
        store store256: __m256i => [u8; 32];
    "avx512f" _mm512_loadu_si512:
        load load512: [u8; 64] => __m512i;
    "avx512f" _mm512_storeu_si512:
        store store512: __m512i => [u8; 64];
}

/// Hints the cache line holding `line` into every cache level.
#[inline]
#[target_feature(enable = "sse")]
pub(crate) fn prefetch(line: &[u8; 64]) {
    // `_mm_prefetch` is safe on newer compilers.
    #[allow(unsafe_code, unused_unsafe, reason = "prefetch hint")]
    // SAFETY: `line` is a live reference. PREFETCHh is a hint that does not
    // affect program behavior (Intel SDM Vol. 2B, PREFETCHh).
    unsafe {
        _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast());
    }
}

/// Fences pending non-temporal stores with `sfence` when dropped, unwinding
/// included. Streaming stores take one, so none can go unfenced.
pub(crate) struct NtFence(());

impl NtFence {
    /// Callable only with SSE enabled, so a fence proves `sfence` is usable.
    #[inline]
    #[target_feature(enable = "sse")]
    pub(crate) const fn new() -> Self {
        Self(())
    }
}

impl Drop for NtFence {
    #[inline]
    fn drop(&mut self) {
        #[allow(unsafe_code, reason = "`drop` cannot carry a target feature")]
        // SAFETY: `new`, the only constructor, needs SSE enabled.
        unsafe {
            _mm_sfence();
        }
    }
}

/// A non-temporal store where `dst` is 16-byte aligned, else a plain one.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn stream256(_: &NtFence, dst: &mut [u8; 32], v: __m256i) {
    if dst.as_ptr().addr().is_multiple_of(16) {
        let (lo, hi) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        #[allow(clippy::cast_ptr_alignment, reason = "alignment checked above")]
        let dst = dst.as_mut_ptr().cast::<__m128i>();
        #[allow(unsafe_code, reason = "non-temporal vector store")]
        // SAFETY: two 16-byte stores fill all 32 bytes of `dst`, whose
        // alignment was just checked.
        unsafe {
            _mm_stream_si128(dst, lo);
            _mm_stream_si128(dst.add(1), hi);
        }
        return;
    }
    store256(dst, v);
}
