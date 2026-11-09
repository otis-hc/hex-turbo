//! CPUID feature flags, read once.

#[cfg(target_arch = "x86")]
use core::arch::x86::{__cpuid_count, _xgetbv, CpuidResult};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__cpuid_count, _xgetbv, CpuidResult};
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// One bit per Rust target feature a tier lists. A bit is set only when the
/// CPU and OS support the feature and everything rustc enables with it (see
/// `rustc --print cfg -C target-feature=+...`).
pub(super) mod bits {
    pub(in crate::cpu) const AVX2: u32 = 1 << 0;
    pub(in crate::cpu) const AVX512F: u32 = 1 << 1;
    pub(in crate::cpu) const AVX512BW: u32 = 1 << 2;
    pub(in crate::cpu) const AVX512VBMI: u32 = 1 << 3;
}

/// The detection bit of a target feature; any other feature fails to compile.
macro_rules! feature_bit {
    ("avx2") => {
        $crate::cpu::detect::bits::AVX2
    };
    ("avx512f") => {
        $crate::cpu::detect::bits::AVX512F
    };
    ("avx512bw") => {
        $crate::cpu::detect::bits::AVX512BW
    };
    ("avx512vbmi") => {
        $crate::cpu::detect::bits::AVX512VBMI
    };
}
pub(super) use feature_bit;

const DETECTED: u32 = 1 << 31;

/// Whether CPUID reports every feature in `bits`.
#[inline]
pub(super) fn detected(bits: u32) -> bool {
    static CACHE: AtomicU32 = AtomicU32::new(0);

    let mut features = CACHE.load(Relaxed);
    if features & DETECTED == 0 {
        features = detect() | DETECTED;
        CACHE.store(features, Relaxed);
    }
    features & bits == bits
}

// `__cpuid_count` is safe from Rust 1.94 but `unsafe` at the 1.89 MSRV.
#[allow(unused_unsafe)]
fn cpuid(leaf: u32, sub_leaf: u32) -> CpuidResult {
    #[allow(unsafe_code, reason = "CPUID")]
    // SAFETY: every x86-64 CPU, and every 32-bit one Rust targets, has CPUID.
    unsafe {
        __cpuid_count(leaf, sub_leaf)
    }
}

/// CPU flags and OS register state, per the Intel SDM (Vol. 2A, CPUID;
/// Vol. 1, §13.3 and §15.2 on XCR0).
#[cold]
#[inline(never)]
fn detect() -> u32 {
    let bit = |reg: u32, n: u32| (reg >> n) & 1 == 1;
    let leaf1 = cpuid(1, 0);
    let leaf7 = if cpuid(0, 0).eax >= 7 {
        cpuid(7, 0)
    } else {
        CpuidResult {
            eax: 0,
            ebx: 0,
            ecx: 0,
            edx: 0,
        }
    };

    let xcr0 = if bit(leaf1.ecx, 27) {
        #[allow(unsafe_code, reason = "calls the XSAVE-enabled XGETBV wrapper")]
        // SAFETY: CPUID.1:ECX.OSXSAVE[27] says the OS enabled XSAVE/XGETBV.
        unsafe {
            xgetbv0()
        }
    } else {
        0
    };
    // XMM and YMM state; then opmask, ZMM_Hi256 and Hi16_ZMM state.
    let os_avx = xcr0 & 0b110 == 0b110;
    let os_avx512 = os_avx && xcr0 & 0b1110_0000 == 0b1110_0000;

    // SSE and SSE2 (not baseline on 32-bit x86); SSE3, SSSE3, SSE4.1, SSE4.2.
    let sse2 = bit(leaf1.edx, 25) && bit(leaf1.edx, 26);
    let up_to_sse42 = sse2 && [0, 9, 19, 20].iter().all(|&n| bit(leaf1.ecx, n));
    let avx = up_to_sse42 && os_avx && bit(leaf1.ecx, 28);
    let avx2 = avx && bit(leaf7.ebx, 5);
    // rustc's `avx512f` also enables FMA and F16C.
    let fma_f16c = bit(leaf1.ecx, 12) && bit(leaf1.ecx, 29);
    let avx512f = avx2 && fma_f16c && os_avx512 && bit(leaf7.ebx, 16);
    let avx512bw = avx512f && bit(leaf7.ebx, 30);
    let avx512vbmi = avx512bw && bit(leaf7.ecx, 1);

    let mut features = 0;
    for (on, feature) in [
        (avx2, bits::AVX2),
        (avx512f, bits::AVX512F),
        (avx512bw, bits::AVX512BW),
        (avx512vbmi, bits::AVX512VBMI),
    ] {
        if on {
            features |= feature;
        }
    }
    features
}

#[target_feature(enable = "xsave")]
fn xgetbv0() -> u64 {
    // `_xgetbv` is safe on newer compilers.
    #[allow(unsafe_code, unused_unsafe, reason = "XGETBV")]
    // SAFETY: XCR0 exists whenever XSAVE is enabled, which the caller checked.
    unsafe {
        _xgetbv(0)
    }
}
